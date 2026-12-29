#!/usr/bin/env python3
"""Steady spot crypto bot for predicted.gg (predicted-crypto-week-02).

Why spot, why small
-------------------
The race is ranked by annualized MPPM at gamma=10, which is roughly
mean daily return minus five times daily variance. A strategy that
swings hard needs an implausibly large edge just to break even, and a
single perpetual liquidation pins the score at the -100 floor. So
this bot trades spot coins only (BTC-USD, ETH-USD, SOL-USD): paid in
full, no leverage, no funding, no liquidation, long or flat. The job
is to harvest a modest trend premium while keeping daily variance
low enough that the gamma=10 penalty stays small.

How it trades
-------------
* Signal: time-aware exponential moving averages (fast tau ~2h, slow
  tau ~12h) over polled mid prices. The fast/slow gap is divided by
  realized daily volatility, so the same percentage gap counts for
  less in a wild market. Strength is squashed with tanh and only the
  positive side is traded (spot cannot short); a negative reading
  simply means "be flat".
* Sizing: volatility targeting. Each coin's target is its weight
  (BTC 50%, ETH 30%, SOL 20%) times a gross budget (default 45% of
  equity) times signal strength times a vol scale that shrinks when
  realized volatility rises above ~2% a day. Hard caps on top: one
  coin at most 15% of equity, the whole book at most 60%, and any
  single opening order at most 15% of equity (the venue allows 25%;
  we stay well inside it).
* Risk exits: a per-coin hard stop (default -4% from the tracked
  average entry), a trailing take-profit that exits after a pullback
  from the post-entry peak once the trade is meaningfully green, and
  an account-level drawdown brake (halve targets past 3% drawdown
  from the equity peak, flatten and pause 12h past 6%).
* Pacing: a deadband and a per-coin cooldown keep turnover low. A
  pace guard watches the >=10 fills hard gate: if a full day passes
  with no order, or the order count is still short late in the race,
  it places one tiny alternating BTC trade (0.4% of equity) so fills
  accumulate without building real exposure.

Wire facts (the only venue surface used)
----------------------------------------
* Base https://api.predicted.gg (PREDICTED_API_URL / CT_API_URL
  override), Bearer key from CT_API_KEY, read from the environment
  only and never printed or persisted.
* GET /v1/account -> {"equity": ...}
* GET /v1/positions -> {"items": [{"symbol": ..., "qty": ...}]}
* POST /v1/orders, always asset_class "crypto", time_in_force "gtc",
  client_order_id "mf1.<COMMIT8>.<n>" with n strictly increasing and
  persisted before each send so a restart can never reuse an id.
* predicted.gg serves no quotes, so prices come from Kraken's public
  ticker (mid of best bid/ask, no key needed), with Hyperliquid mids
  as a fallback if Kraken is unreachable.

State (order sequence, price history, entry/peak tracking, equity
peak, cooldowns) is kept in a JSON file written atomically, so the
bot can be restarted mid-race without losing its place.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ASSET_CLASS = "crypto"
TIME_IN_FORCE = "gtc"
COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$")
# The venue edge answers 403 to Python's default urllib user agent.
USER_AGENT = "steady-spot-crypto-week/1.0 (+make.fun predicted-crypto-week-02)"

DEFAULT_SYMBOLS = ["BTC-USD", "ETH-USD", "SOL-USD"]
WEIGHTS = {"BTC": 0.50, "ETH": 0.30, "SOL": 0.20}

PER_COIN_CAP = 0.15        # one coin: at most 15% of equity
BOOK_CAP = 0.60            # whole book: at most 60% of equity
ORDER_OPEN_CAP = 0.15      # one opening order: at most 15% (venue: 25%)
DEADBAND_FRAC = 0.012      # ignore target changes under 1.2% of equity
COOLDOWN_SEC = 2 * 3600    # min gap between ordinary orders per coin
FAST_TAU = 2 * 3600.0      # fast EMA time constant, seconds
SLOW_TAU = 12 * 3600.0     # slow EMA time constant, seconds
MIN_POINTS = 30            # price samples before the signal is trusted
VOL_TARGET = 0.02          # daily vol the sizing aims at (2%)
STOP_LOSS = 0.04           # hard stop: -4% from tracked average entry
TRAIL_ARM = 0.03           # trailing exit arms after +3% from entry
TRAIL_GIVEBACK = 0.025     # ... and exits on a 2.5% pullback from peak
DRAWDOWN_HALVE = 0.03      # halve targets past 3% equity drawdown
DRAWDOWN_FLATTEN = 0.06    # flatten + pause past 6%
PAUSE_SEC = 12 * 3600
PACE_QUIET_SEC = 24 * 3600     # a full day without an order triggers pace
PACE_FRAC = 0.004              # pace trade size: 0.4% of equity
FILLS_TARGET = 12              # aim above the 10-fill hard gate
RACE_START_ISO = "2026-12-28T21:54:00Z"
RACE_END_ISO = "2027-01-04T21:54:00Z"
HISTORY_KEEP_SEC = 8 * 24 * 3600
HISTORY_MAX_POINTS = 4000
QTY_DECIMALS = 6


def log(message: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{stamp}] {message}", flush=True)


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        log(f"WARN {name}={raw!r} is not a number, using {default}")
        return default
    return value if math.isfinite(value) else default


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def parse_iso_utc(text: str, fallback: str) -> float:
    for candidate in (text, fallback):
        cleaned = candidate.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(cleaned)
        except ValueError:
            continue
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    return time.time()


def coin_of(symbol: str) -> str:
    return symbol.split("-", 1)[0].upper()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class Config:
    """Everything the bot needs, read once from the environment."""

    def __init__(self) -> None:
        self.api_base = (
            os.environ.get("PREDICTED_API_URL", "").strip()
            or os.environ.get("CT_API_URL", "").strip()
            or "https://api.predicted.gg"
        ).rstrip("/")
        self.api_key = os.environ.get("CT_API_KEY", "").strip()
        # COMMIT8 is the documented name; RACE_COMMIT8 is accepted too.
        self.commit8 = (
            os.environ.get("COMMIT8", "").strip()
            or os.environ.get("RACE_COMMIT8", "").strip()
        ).lower()
        self.poll_sec = max(30.0, env_float("POLL_SEC", 300.0))
        self.once = env_flag("ONCE")
        self.dry_run = env_flag("DRY_RUN")
        self.dry_equity = env_float("DRY_EQUITY", 100000.0)
        self.gross_budget = min(BOOK_CAP, max(0.0, env_float("GROSS_BUDGET", 0.45)))
        self.min_order_usd = max(0.0, env_float("MIN_ORDER_USD", 25.0))
        self.state_path = Path(
            os.environ.get("BOT_STATE", "~/.predicted/crypto-week-02-state.json")
        ).expanduser()
        self.race_start = parse_iso_utc(
            os.environ.get("RACE_START_ISO", RACE_START_ISO), RACE_START_ISO
        )
        self.race_end = parse_iso_utc(
            os.environ.get("RACE_END_ISO", RACE_END_ISO), RACE_END_ISO
        )
        self.symbols = self._parse_symbols()

    @staticmethod
    def _parse_symbols() -> list[str]:
        raw = os.environ.get("TRADE_SYMBOLS", "").strip()
        if not raw:
            return list(DEFAULT_SYMBOLS)
        symbols = []
        for part in raw.split(","):
            symbol = part.strip().upper()
            if not symbol:
                continue
            if not re.fullmatch(r"[A-Z0-9]+-USD", symbol):
                # Spot only by design: perpetuals can liquidate, and a
                # liquidation is the one outcome gamma=10 cannot forgive.
                log(f"WARN ignoring non-spot symbol from TRADE_SYMBOLS: {symbol}")
                continue
            symbols.append(symbol)
        return symbols or list(DEFAULT_SYMBOLS)

    def weight(self, symbol: str) -> float:
        known = {coin_of(s): WEIGHTS.get(coin_of(s), 0.0) for s in self.symbols}
        total = sum(known.values())
        if total > 0:
            return known.get(coin_of(symbol), 0.0) / total
        return 1.0 / max(1, len(self.symbols))

    def problems(self) -> list[str]:
        issues = []
        if not self.dry_run and not self.api_key:
            issues.append("CT_API_KEY is not set (required unless DRY_RUN=1)")
        if not COMMIT8_RE.match(self.commit8):
            issues.append(
                "COMMIT8 must be the first 8 hex characters of the submitted commit SHA"
            )
        return issues


# ---------------------------------------------------------------------------
# Persistent state
# ---------------------------------------------------------------------------

class State:
    """JSON state: sequence, history, entries, peaks, risk bookkeeping.

    The order sequence is seeded from the wall clock on first use and
    persisted before every send, so client_order_id values are never
    reused across restarts (the venue refuses a reused id).
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.seq = 0
        self.order_count = 0
        self.last_order_ts = 0.0
        self.equity_peak = 0.0
        self.pause_until = 0.0
        self.history: dict[str, list[list[float]]] = {}
        self.entry: dict[str, float] = {}       # tracked avg entry price
        self.peak_price: dict[str, float] = {}  # best price since entry
        self.cooldown_until: dict[str, float] = {}
        self.pace_dir = 0                       # +1 bought, -1 sold, 0 never
        self.load()

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            log(f"WARN state unreadable ({exc}); starting fresh")
            return
        if not isinstance(raw, dict):
            log("WARN state file is not a JSON object; starting fresh")
            return
        self.seq = int(raw.get("seq", 0) or 0)
        self.order_count = int(raw.get("order_count", 0) or 0)
        self.last_order_ts = float(raw.get("last_order_ts", 0.0) or 0.0)
        self.equity_peak = float(raw.get("equity_peak", 0.0) or 0.0)
        self.pause_until = float(raw.get("pause_until", 0.0) or 0.0)
        self.pace_dir = int(raw.get("pace_dir", 0) or 0)
        history = raw.get("history", {})
        if isinstance(history, dict):
            for coin, points in history.items():
                cleaned = []
                if isinstance(points, list):
                    for point in points:
                        if (
                            isinstance(point, (list, tuple))
                            and len(point) == 2
                            and all(isinstance(v, (int, float)) for v in point)
                        ):
                            cleaned.append([float(point[0]), float(point[1])])
                self.history[str(coin)] = cleaned
        for name in ("entry", "peak_price", "cooldown_until"):
            table = raw.get(name, {})
            if isinstance(table, dict):
                setattr(
                    self,
                    name,
                    {str(k): float(v) for k, v in table.items()
                     if isinstance(v, (int, float))},
                )

    def save(self) -> None:
        payload = {
            "seq": self.seq,
            "order_count": self.order_count,
            "last_order_ts": self.last_order_ts,
            "equity_peak": self.equity_peak,
            "pause_until": self.pause_until,
            "pace_dir": self.pace_dir,
            "history": self.history,
            "entry": self.entry,
            "peak_price": self.peak_price,
            "cooldown_until": self.cooldown_until,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self.path)  # atomic rename on the same filesystem
        except OSError as exc:
            log(f"WARN could not persist state to {self.path}: {exc}")

    def next_seq(self) -> int:
        if self.seq == 0:
            self.seq = int(time.time())
        self.seq += 1
        return self.seq

    def record_price(self, coin: str, ts: float, price: float) -> None:
        points = self.history.setdefault(coin, [])
        if points and ts - points[-1][0] < 1.0:
            points[-1][1] = price
        else:
            points.append([ts, price])
        cutoff = ts - HISTORY_KEEP_SEC
        while points and points[0][0] < cutoff:
            points.pop(0)
        if len(points) > HISTORY_MAX_POINTS:
            del points[: len(points) - HISTORY_MAX_POINTS]


# ---------------------------------------------------------------------------
# HTTP helpers (standard library only)
# ---------------------------------------------------------------------------


def _curl_request(method, url, headers, body, timeout):
    """curl transport: urllib chunked reads break through this egress proxy
    on large responses (IncompleteRead), curl is reliable. Returns
    (status, text)."""
    import subprocess
    cmd = ["curl", "-sS", "-m", str(int(timeout)), "-X", method]
    for k, v in headers.items():
        cmd += ["-H", f"{k}: {v}"]
    if body is not None:
        cmd += ["--data-binary", "@-"]
    cmd += ["-w", "\n%{http_code}", url]
    proc = subprocess.run(cmd, input=body, capture_output=True, timeout=timeout + 10)
    out = proc.stdout.decode("utf-8", "replace")
    text, _, code = out.rpartition("\n")
    try:
        status = int(code.strip())
    except ValueError:
        raise OSError(f"curl failed rc={proc.returncode}: {proc.stderr.decode('utf-8','replace')[:200]}")
    return status, text

def http_json(
    method: str,
    url: str,
    *,
    body: dict | None = None,
    headers: dict | None = None,
    timeout: float = 20.0,
) -> dict:
    """One JSON request with retries on transport errors only.

    HTTP error statuses are raised immediately (a refused order is a
    decision, not a glitch). Order POSTs are safe to retry at the
    transport level because the client_order_id is stable per order.
    """
    data = None
    final_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        final_headers["Content-Type"] = "application/json"
    if headers:
        final_headers.update(headers)
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            status, text = _curl_request(method, url, final_headers, data, timeout)
            if status >= 400:
                raise RuntimeError(f"HTTP {status} {method} {url}: {text[:300]}")
            parsed = json.loads(text) if text.strip() else {}
            if not isinstance(parsed, dict):
                raise ValueError(f"unexpected non-object JSON from {url}")
            return parsed
        except RuntimeError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError, ValueError,
                http.client.HTTPException) as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"{method} {url} failed after retries: {last_error}")


class Venue:
    """The three predicted.gg endpoints this bot uses, nothing more."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def _auth(self) -> dict:
        return {"Authorization": f"Bearer {self.cfg.api_key}"}

    def equity(self) -> float:
        payload = http_json(
            "GET", f"{self.cfg.api_base}/v1/account", headers=self._auth()
        )
        return float(payload["equity"])

    def positions(self) -> dict[str, dict]:
        payload = http_json(
            "GET", f"{self.cfg.api_base}/v1/positions", headers=self._auth()
        )
        result: dict[str, dict] = {}
        for item in payload.get("items", []) or []:
            try:
                symbol = str(item["symbol"]).upper()
                qty = float(item["qty"])
            except (KeyError, TypeError, ValueError):
                continue
            result[symbol] = {"qty": qty, "qty_text": str(item["qty"])}
        return result

    def place_market(
        self,
        *,
        client_order_id: str,
        symbol: str,
        side: str,
        notional: float | None = None,
        qty_text: str | None = None,
    ) -> dict:
        payload: dict = {
            "client_order_id": client_order_id,
            "symbol": symbol,
            "asset_class": ASSET_CLASS,
            "side": side,
            "type": "market",
            "time_in_force": TIME_IN_FORCE,
        }
        if notional is not None:
            payload["notional"] = f"{notional:.2f}"
        else:
            payload["qty"] = qty_text
        return http_json(
            "POST", f"{self.cfg.api_base}/v1/orders",
            body=payload, headers=self._auth(),
        )


# ---------------------------------------------------------------------------
# Price sources (predicted.gg serves no quotes)
# ---------------------------------------------------------------------------

def kraken_prices(coins: list[str]) -> dict[str, float]:
    """Mid of best bid/ask from Kraken's public ticker, one call."""
    if not coins:
        return {}
    pairs = ",".join(f"{coin}/USD" for coin in coins)
    doc = http_json(
        "GET",
        f"https://api.kraken.com/0/public/Ticker?assetVersion=1&pair={pairs}",
        timeout=15.0,
    )
    result = doc.get("result")
    if not isinstance(result, dict) or not result:
        raise RuntimeError(f"Kraken returned no result: {doc.get('error')}")
    prices: dict[str, float] = {}
    for coin in coins:
        ticker = result.get(f"{coin}/USD")
        if not isinstance(ticker, dict):
            continue
        try:
            ask = float(ticker["a"][0])
            bid = float(ticker["b"][0])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if ask > 0 and bid > 0:
            prices[coin] = (ask + bid) / 2.0
    return prices


def hyperliquid_prices(coins: list[str]) -> dict[str, float]:
    """Fallback: Hyperliquid public mids (spot reference for the base)."""
    doc = http_json(
        "POST", "https://api.hyperliquid.xyz/info",
        body={"type": "allMids"}, timeout=15.0,
    )
    prices: dict[str, float] = {}
    for coin in coins:
        raw = doc.get(coin)
        if raw is None:
            continue
        try:
            price = float(raw)
        except (TypeError, ValueError):
            continue
        if price > 0 and math.isfinite(price):
            prices[coin] = price
    return prices


def fetch_prices(coins: list[str]) -> dict[str, float]:
    try:
        prices = kraken_prices(coins)
        if prices:
            return prices
        log("WARN Kraken returned no usable prices, trying fallback")
    except Exception as exc:
        log(f"WARN Kraken price fetch failed ({exc}), trying fallback")
    return hyperliquid_prices(coins)


def kraken_candles(coin: str, interval_min: int = 5) -> list[list[float]]:
    """Recent 5-minute closes from Kraken's public OHLC endpoint.

    Used once at startup to warm the price history: without it the
    trend signal needs MIN_POINTS polls (about 2.5 hours at the
    default cadence) before the first position can open, which is
    dead time in a seven-day race. Returns [[ts, close], ...]
    ascending, [] on any failure (warm-up by polling still works).
    """
    try:
        doc = http_json(
            "GET",
            "https://api.kraken.com/0/public/OHLC"
            f"?assetVersion=1&pair={coin}/USD&interval={interval_min}",
            timeout=15.0,
        )
    except Exception as exc:
        log(f"WARN candle seed for {coin} failed ({exc}); warming up by polling")
        return []
    result = doc.get("result")
    if not isinstance(result, dict):
        return []
    rows = result.get(f"{coin}/USD")
    if not isinstance(rows, list):
        return []
    points: list[list[float]] = []
    for row in rows:
        try:
            ts = float(row[0])
            close = float(row[4])
        except (IndexError, TypeError, ValueError):
            continue
        if close > 0 and math.isfinite(close):
            points.append([ts, close])
    points.sort(key=lambda p: p[0])
    return points


# ---------------------------------------------------------------------------
# Signal math
# ---------------------------------------------------------------------------

def ema(points: list[list[float]], tau: float) -> float:
    """Time-aware EMA: alpha from real elapsed time, not sample count.

    Restarts, pauses and poll-interval changes then cannot make stale
    prices look fresh. dt is capped at 3*tau so one long outage does
    not erase all memory in a single step.
    """
    if not points:
        return 0.0
    value = points[0][1]
    prev_ts = points[0][0]
    for ts, price in points[1:]:
        dt = min(max(0.0, ts - prev_ts), 3.0 * tau)
        alpha = 1.0 - math.exp(-dt / tau)
        value += alpha * (price - value)
        prev_ts = ts
    return value


def daily_volatility(points: list[list[float]]) -> float:
    """Realized volatility scaled to one day, from log returns."""
    if len(points) < 4:
        return 0.0
    cutoff = points[-1][0] - 24 * 3600
    window = [p for p in points if p[0] >= cutoff]
    if len(window) < 4:
        window = points[-min(len(points), 60):]
    returns = []
    spans = []
    for (t0, p0), (t1, p1) in zip(window, window[1:]):
        if p0 > 0 and p1 > 0 and t1 > t0:
            returns.append(math.log(p1 / p0))
            spans.append(t1 - t0)
    if len(returns) < 3:
        return 0.0
    mean = sum(returns) / len(returns)
    variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    avg_span = sum(spans) / len(spans)
    if avg_span <= 0:
        return 0.0
    return math.sqrt(max(variance, 0.0)) * math.sqrt(86400.0 / avg_span)


def trend_strength(points: list[list[float]]) -> float | None:
    """Signed trend in (-1, 1), or None while history is too short.

    (fast - slow) / slow, divided by daily volatility, squashed by
    tanh. A 1% EMA gap in a 2%-a-day market reads about +0.46: a real
    trend worth a partial position, not a maximum bet. The volatility
    floor stops a dead-quiet tape from manufacturing conviction.
    """
    if len(points) < MIN_POINTS:
        return None
    fast = ema(points, FAST_TAU)
    slow = ema(points, SLOW_TAU)
    if slow <= 0:
        return None
    vol = max(daily_volatility(points), 0.004)
    return math.tanh(((fast - slow) / slow) / vol)


def floor_qty(qty: float) -> float:
    scale = 10 ** QTY_DECIMALS
    return math.floor(qty * scale + 1e-9) / scale


def qty_text(qty: float) -> str:
    text = f"{abs(qty):.{QTY_DECIMALS}f}"
    return text.rstrip("0").rstrip(".") or "0"


# ---------------------------------------------------------------------------
# The bot
# ---------------------------------------------------------------------------

class SteadySpotBot:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.state = State(cfg.state_path)
        self.venue = Venue(cfg)

    # -- order plumbing ----------------------------------------------------

    def send(
        self,
        symbol: str,
        side: str,
        *,
        notional: float | None = None,
        qty: float | None = None,
        qty_exact: str | None = None,
        reason: str,
    ) -> bool:
        """Send one tagged market order. True when accepted (or dry)."""
        size = f"${notional:.2f}" if notional is not None else (qty_exact or qty_text(qty or 0.0))
        if self.cfg.dry_run:
            log(f"[DRY] would {side} {size} {symbol} reason={reason}")
            return True
        seq = self.state.next_seq()
        client_order_id = f"mf1.{self.cfg.commit8}.{seq}"
        self.state.save()  # consume the id durably before sending
        try:
            response = self.venue.place_market(
                client_order_id=client_order_id,
                symbol=symbol,
                side=side,
                notional=notional,
                qty_text=qty_exact if qty_exact is not None else (
                    qty_text(qty) if qty is not None else None
                ),
            )
        except Exception as exc:
            log(f"ERROR order {client_order_id} {side} {symbol} refused/failed: {exc}")
            return False
        self.state.order_count += 1
        self.state.last_order_ts = time.time()
        self.state.save()
        order = response.get("order") if isinstance(response.get("order"), dict) else {}
        receipt = response.get("receipt") if isinstance(response.get("receipt"), dict) else {}
        log(
            f"ORDER {client_order_id} {side} {size} {symbol} reason={reason} "
            f"status={order.get('status', 'accepted')} "
            f"order_id={receipt.get('order_id') or order.get('id') or 'n/a'} "
            f"total={self.state.order_count}"
        )
        return True

    def buy_toward(self, symbol: str, price: float, held_usd: float,
                   target_usd: float, equity: float, reason: str) -> None:
        delta = target_usd - held_usd
        if delta < max(DEADBAND_FRAC * equity, self.cfg.min_order_usd):
            return
        delta = min(delta, ORDER_OPEN_CAP * equity)
        if self.send(symbol, "buy", notional=delta, reason=reason):
            coin = coin_of(symbol)
            held_qty = held_usd / price if price > 0 else 0.0
            new_qty = delta / price if price > 0 else 0.0
            old_entry = self.state.entry.get(coin, price)
            if held_qty + new_qty > 0:
                self.state.entry[coin] = (
                    old_entry * held_qty + price * new_qty
                ) / (held_qty + new_qty)
            self.state.peak_price[coin] = max(
                self.state.peak_price.get(coin, price), price
            )
            self.state.cooldown_until[symbol] = time.time() + COOLDOWN_SEC
            self.state.save()

    def sell_down(self, symbol: str, price: float, held: dict,
                  target_usd: float, reason: str) -> None:
        held_qty = held["qty"]
        held_usd = held_qty * price
        if held_qty <= 0 or held_usd <= target_usd:
            return
        if target_usd <= 0:
            # Full close: send the exact quantity the venue reported.
            ok = self.send(symbol, "sell", qty_exact=held["qty_text"], reason=reason)
        else:
            sell_qty = floor_qty(min(held_qty, (held_usd - target_usd) / price))
            if sell_qty <= 0:
                return
            ok = self.send(symbol, "sell", qty=sell_qty, reason=reason)
        if ok:
            coin = coin_of(symbol)
            if target_usd <= 0:
                self.state.entry.pop(coin, None)
                self.state.peak_price.pop(coin, None)
            self.state.cooldown_until[symbol] = time.time() + COOLDOWN_SEC
            self.state.save()

    # -- pace guard ----------------------------------------------------------

    def pace_guard(self, now: float, equity: float, prices: dict[str, float],
                   positions: dict[str, dict]) -> None:
        """Keep fills accumulating toward the >=10 gate, gently.

        Fires at most once a day, only when the last day produced no
        order at all or the count is still short with under two days
        of race left. Trades alternate direction so the guard itself
        builds no lasting exposure, and it never sells what we do not
        hold (spot): with nothing held it always buys the tiny clip.
        """
        if now < self.cfg.race_start or now > self.cfg.race_end:
            return
        if now < self.state.pause_until:
            return  # drawdown pause outranks fill pacing
        quiet = now - max(self.state.last_order_ts, self.cfg.race_start)
        late_and_short = (
            self.state.order_count < FILLS_TARGET
            and self.cfg.race_end - now < 48 * 3600
            and quiet > 6 * 3600
        )
        if quiet < PACE_QUIET_SEC and not late_and_short:
            return
        symbol = "BTC-USD" if "BTC-USD" in self.cfg.symbols else self.cfg.symbols[0]
        price = prices.get(coin_of(symbol))
        if not price:
            log("pace guard: no price this round, skipping")
            return
        held = positions.get(symbol, {"qty": 0.0, "qty_text": "0"})
        clip_usd = PACE_FRAC * equity
        want_sell = self.state.pace_dir > 0 and held["qty"] * price > clip_usd * 1.5
        if want_sell:
            sell_qty = floor_qty(clip_usd / price)
            if sell_qty > 0 and self.send(symbol, "sell", qty=sell_qty, reason="pace"):
                self.state.pace_dir = -1
                self.state.save()
        else:
            if self.send(symbol, "buy", notional=clip_usd, reason="pace"):
                self.state.pace_dir = 1
                coin = coin_of(symbol)
                self.state.entry.setdefault(coin, price)
                self.state.peak_price.setdefault(coin, price)
                self.state.save()
        log(f"pace guard fired (orders={self.state.order_count}, quiet={quiet / 3600:.1f}h)")

    # -- one round -----------------------------------------------------------

    def seed_history(self) -> None:
        """Warm short histories from public candles, once per coin."""
        for symbol in self.cfg.symbols:
            coin = coin_of(symbol)
            existing = self.state.history.get(coin, [])
            if len(existing) >= MIN_POINTS:
                continue
            candles = kraken_candles(coin)
            if not candles:
                continue
            merged = {ts: price for ts, price in candles}
            for ts, price in existing:  # live polls win on overlap
                merged[ts] = price
            self.state.history[coin] = [
                [ts, merged[ts]] for ts in sorted(merged)
            ][-HISTORY_MAX_POINTS:]
            log(
                f"{coin}: seeded history with {len(candles)} candles, "
                f"{len(self.state.history[coin])} points total"
            )
        self.state.save()

    def run_round(self) -> None:
        cfg = self.cfg
        state = self.state
        now = time.time()
        coins = [coin_of(s) for s in cfg.symbols]
        if not getattr(self, "_seeded", False):
            self._seeded = True
            try:
                self.seed_history()
            except Exception as exc:
                log(f"WARN history seeding failed: {exc!r}")

        try:
            prices = fetch_prices(coins)
        except Exception as exc:
            log(f"WARN price fetch failed ({exc}); skipping round")
            return
        if not prices:
            log("WARN no usable prices; skipping round")
            return
        for coin, price in prices.items():
            state.record_price(coin, now, price)

        if cfg.dry_run and not cfg.api_key:
            equity, positions = cfg.dry_equity, {}
        else:
            try:
                equity = self.venue.equity()
                positions = self.venue.positions()
            except Exception as exc:
                log(f"WARN account/positions fetch failed ({exc}); skipping round")
                state.save()
                return
        if not math.isfinite(equity) or equity <= 0:
            log(f"WARN non-positive equity {equity}; skipping round")
            state.save()
            return

        state.equity_peak = max(state.equity_peak, equity)
        drawdown = (state.equity_peak - equity) / state.equity_peak
        paused = now < state.pause_until
        flatten = False
        scale = 1.0
        if drawdown > DRAWDOWN_FLATTEN and not paused:
            flatten = True
            state.pause_until = now + PAUSE_SEC
            paused = True
            log(f"RISK drawdown {drawdown:.2%}: flattening, pausing {PAUSE_SEC // 3600}h")
        elif drawdown > DRAWDOWN_HALVE:
            scale = 0.5
            log(f"RISK drawdown {drawdown:.2%}: targets halved")

        # End-of-race taper: the final scoring split is a partial day,
        # so a full-size book in the last hours buys variance at the
        # exact moment there is no time left to earn it back. Scale
        # targets down linearly over the last 24h to a 30% floor,
        # which keeps some upside participation while letting the
        # closing equity settle toward cash.
        remaining = cfg.race_end - now
        if 0 < remaining < 24 * 3600 and not flatten:
            taper = max(0.3, remaining / (24 * 3600))
            if taper < 1.0:
                scale *= taper
                log(
                    f"end-of-race taper: {remaining / 3600:.1f}h left, "
                    f"targets scaled by {taper:.2f}"
                )

        log(
            f"round equity=${equity:.2f} peak=${state.equity_peak:.2f} "
            f"dd={drawdown:.2%} orders={state.order_count} paused={paused} "
            + " ".join(f"{c}={prices[c]:.6g}" for c in coins if c in prices)
        )

        # Plan targets first, trade second: the book cap is enforced
        # on the plan as a whole, not coin by coin.
        plan: dict[str, tuple[float, dict, float, str]] = {}
        for symbol in cfg.symbols:
            coin = coin_of(symbol)
            price = prices.get(coin)
            if not price:
                log(f"WARN no price for {coin}; skipping coin")
                continue
            held = positions.get(symbol, {"qty": 0.0, "qty_text": "0"})
            held_usd = held["qty"] * price
            try:
                target, reason = self.plan_coin(
                    symbol, coin, price, held_usd, equity, scale, flatten, now
                )
            except Exception as exc:  # one coin must never kill the round
                log(f"ERROR planning {symbol} failed: {exc!r}")
                continue
            plan[symbol] = (price, held, target, reason)

        gross = sum(target for _, _, target, _ in plan.values())
        if gross > BOOK_CAP * equity > 0:
            shrink = BOOK_CAP * equity / gross
            log(f"book target ${gross:.2f} over cap; scaling by {shrink:.3f}")
            plan = {
                s: (p, h, t * shrink, r) for s, (p, h, t, r) in plan.items()
            }

        for symbol, (price, held, target, reason) in plan.items():
            held_usd = held["qty"] * price
            risk_exit = reason in ("stop-loss", "trailing-exit", "drawdown-flatten")
            if (
                not risk_exit
                and now < state.cooldown_until.get(symbol, 0.0)
                and abs(target - held_usd) < 0.05 * equity
            ):
                continue  # cooldown: small adjustments wait
            try:
                if target > held_usd:
                    if not paused or flatten:
                        self.buy_toward(symbol, price, held_usd, target, equity, reason)
                elif target < held_usd:
                    if held_usd - target >= max(DEADBAND_FRAC * equity, cfg.min_order_usd) or risk_exit:
                        self.sell_down(symbol, price, held, target, reason)
            except Exception as exc:
                log(f"ERROR trading {symbol} failed: {exc!r}")

        if not flatten:
            try:
                self.pace_guard(now, equity, prices, positions)
            except Exception as exc:
                log(f"ERROR pace guard failed: {exc!r}")
        state.save()

    def plan_coin(self, symbol: str, coin: str, price: float, held_usd: float,
                  equity: float, scale: float, flatten: bool,
                  now: float) -> tuple[float, str]:
        """Target notional (USD) and reason for one coin."""
        state = self.state
        if flatten:
            return 0.0, "drawdown-flatten"
        if held_usd > 0:
            entry = state.entry.get(coin)
            if entry is None:
                # Position predates our tracking (restart with lost
                # state, manual trade): adopt current price as entry
                # rather than inventing a stop level.
                entry = price
                state.entry[coin] = price
                state.peak_price[coin] = price
            peak = max(state.peak_price.get(coin, price), price)
            state.peak_price[coin] = peak
            if price <= entry * (1.0 - STOP_LOSS):
                log(f"{coin}: stop-loss price={price:.6g} entry={entry:.6g}")
                return 0.0, "stop-loss"
            if peak >= entry * (1.0 + TRAIL_ARM) and price <= peak * (1.0 - TRAIL_GIVEBACK):
                log(f"{coin}: trailing exit price={price:.6g} peak={peak:.6g}")
                return 0.0, "trailing-exit"
        points = state.history.get(coin, [])
        strength = trend_strength(points)
        if strength is None:
            log(f"{coin}: warming up ({len(points)}/{MIN_POINTS} points), holding")
            return held_usd, "warmup-hold"
        vol = max(daily_volatility(points), 0.004)
        vol_scale = min(1.0, max(0.3, VOL_TARGET / vol))
        # Long or flat: negative strength maps to a zero target.
        conviction = max(0.0, strength)
        target_frac = (
            self.cfg.weight(symbol) * self.cfg.gross_budget
            * conviction * vol_scale * scale
        )
        target_frac = min(target_frac, PER_COIN_CAP)
        log(
            f"{coin}: strength={strength:+.3f} vol={vol:.2%} "
            f"held=${held_usd:.2f} target=${target_frac * equity:.2f}"
        )
        return target_frac * equity, "trend"

    def run_forever(self) -> None:
        cfg = self.cfg
        log(
            f"starting steady-spot bot symbols={','.join(cfg.symbols)} "
            f"poll={cfg.poll_sec:.0f}s gross_budget={cfg.gross_budget:.0%} "
            f"dry_run={cfg.dry_run} once={cfg.once} state={cfg.state_path}"
        )
        while True:
            started = time.time()
            try:
                self.run_round()
            except Exception as exc:  # the loop outlives any one round
                log(f"ERROR round crashed: {exc!r}")
            if cfg.once:
                log("ONCE=1: single round done, exiting")
                return
            time.sleep(max(1.0, cfg.poll_sec - (time.time() - started)))


def main(argv: list[str]) -> int:
    cfg = Config()
    problems = cfg.problems()
    if problems:
        for problem in problems:
            log(f"CONFIG ERROR: {problem}")
        return 2
    bot = SteadySpotBot(cfg)
    try:
        bot.run_forever()
    except KeyboardInterrupt:
        log("interrupted, saving state and exiting")
        bot.state.save()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
