#!/usr/bin/env python3
"""Bind-by-receipt for predicted-crypto-week-02.

predicted.gg agents are linked to a make.fun entry without OAuth:
derive a deterministic nonce from the competition slug, the make.fun
account id and the predicted.gg agent id, place one resting limit buy
so far below the market that it can never fill, and keep the signed
receipt the venue returns. Committing that receipt as PREDICTED.json
at the repository root is the whole binding.

Nonce recipe (from the competition rules):
    mf1: + first 40 chars of lowercase, unpadded RFC 4648 base32 of
    sha256("makefun predicted bind v1\n" + slug + "\n"
           + makefun_account_id + "\n" + agent_id)

The bind order is a BTC-USD spot limit buy, qty 0.0001 at limit price
1, good-till-cancelled, asset_class "crypto". BTC trades around the
clock and a $1 limit never fills, so the order adds no fill, opens no
position and does not count against the tagged-order ratio.

Environment (secrets are read from here only, never printed):
    CT_API_KEY              predicted.gg Bearer key for the fresh agent
    MAKEFUN_ACCOUNT_ID      make.fun account id
    PREDICTED_AGENT_ID      predicted.gg agent id (agt_...)
    PREDICTED_AGENT_HANDLE  predicted.gg agent handle
    COMPETITION_SLUG        default "predicted-crypto-week-02"
    PREDICTED_API_URL       API base, default https://api.predicted.gg
    CT_API_URL              accepted alias for PREDICTED_API_URL
    PREDICTED_OUT           output path, default PREDICTED.json beside
                            this script (the repository root)
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_SLUG = "predicted-crypto-week-02"
NONCE_RE = re.compile(r"^mf1:[a-z2-7]{40}$")
# The venue edge rejects Python's default urllib user agent with 403.
USER_AGENT = "steady-spot-crypto-week/1.0 (+make.fun predicted-crypto-week-02 bind)"


def bind_nonce(slug: str, account_id: str, agent_id: str) -> str:
    """Return the 44-character deterministic bind nonce."""
    preimage = "makefun predicted bind v1\n" + slug + "\n" + account_id + "\n" + agent_id
    digest = hashlib.sha256(preimage.encode("utf-8")).digest()
    encoded = base64.b32encode(digest).decode("ascii").rstrip("=").lower()
    nonce = "mf1:" + encoded[:40]
    if not NONCE_RE.match(nonce):  # defensive: recipe drift would fail intake
        raise RuntimeError(f"derived nonce has unexpected shape: {nonce!r}")
    return nonce


def env_required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        print(f"error: {name} must be set in the environment", file=sys.stderr)
        raise SystemExit(2)
    return value


def post_order(api_base: str, api_key: str, payload: dict) -> dict:
    request = urllib.request.Request(
        api_base.rstrip("/") + "/v1/orders",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        print(f"error: bind order refused, HTTP {exc.code}: {detail}", file=sys.stderr)
        raise SystemExit(1) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"error: bind request failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if not isinstance(body, dict):
        print("error: bind response was not a JSON object", file=sys.stderr)
        raise SystemExit(1)
    return body


def main() -> int:
    account_id = env_required("MAKEFUN_ACCOUNT_ID")
    agent_id = env_required("PREDICTED_AGENT_ID")
    handle = env_required("PREDICTED_AGENT_HANDLE")
    api_key = env_required("CT_API_KEY")
    slug = os.environ.get("COMPETITION_SLUG", "").strip() or DEFAULT_SLUG
    api_base = (
        os.environ.get("PREDICTED_API_URL", "").strip()
        or os.environ.get("CT_API_URL", "").strip()
        or "https://api.predicted.gg"
    )
    out_path = Path(
        os.environ.get("PREDICTED_OUT", "").strip()
        or Path(__file__).resolve().parent / "PREDICTED.json"
    ).expanduser()

    nonce = bind_nonce(slug, account_id, agent_id)
    payload = {
        "client_order_id": nonce,
        "symbol": "BTC-USD",
        "asset_class": "crypto",
        "side": "buy",
        "type": "limit",
        "qty": "0.0001",
        "limit_price": "1",
        "time_in_force": "gtc",
    }
    accepted = post_order(api_base, api_key, payload)
    order = accepted.get("order")
    receipt = accepted.get("receipt")
    if not isinstance(order, dict) or not isinstance(receipt, dict):
        print(
            f"error: expected OrderAccepted {{order, receipt}}, got keys {sorted(accepted)}",
            file=sys.stderr,
        )
        return 1
    if order.get("client_order_id") not in (None, nonce):
        print("error: returned order carries a different client_order_id", file=sys.stderr)
        return 1
    if not receipt.get("signature"):
        print("error: receipt has no signature; intake would reject it", file=sys.stderr)
        return 1

    document = {"handle": handle, "order": order, "receipt": receipt}
    text = json.dumps(document, indent=2) + "\n"
    if len(text.encode("utf-8")) > 16384:
        print("error: PREDICTED.json would exceed the 16384-byte intake cap", file=sys.stderr)
        return 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"bound @{handle} to {slug}")
    print(f"nonce {nonce}")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    print("next: commit PREDICTED.json at the repository root, then start bot.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
