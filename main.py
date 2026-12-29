#!/usr/bin/env python3
"""Sandbox entrypoint for predicted-crypto-week-02.

The make.fun grading sandbox is network-isolated and scores nothing
this program computes. Its only job is to hand over the bind receipt:
copy PREDICTED.json from the repository mount (/bot) to the output
mount (/output), byte for byte, so the sealed scorer can verify the
bind and read the agent's signed performance window from predicted.gg.

Local fallback: when /bot does not exist (running from a checkout),
look for PREDICTED.json next to this file and write it to ./output/
(or $OUTPUT_DIR when set). No secrets are read; the live bot is
bot.py and runs outside the sandbox.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def candidate_sources() -> list[Path]:
    """Where PREDICTED.json may live, most specific first."""
    here = Path(__file__).resolve().parent
    return [
        Path("/bot/PREDICTED.json"),
        here / "PREDICTED.json",
        Path.cwd() / "PREDICTED.json",
    ]


def destination() -> Path:
    override = os.environ.get("OUTPUT_DIR", "").strip()
    if override:
        return Path(override).expanduser() / "PREDICTED.json"
    if Path("/output").is_dir() or Path("/bot").is_dir():
        return Path("/output/PREDICTED.json")
    return Path.cwd() / "output" / "PREDICTED.json"


def main() -> int:
    source = next((p for p in candidate_sources() if p.is_file()), None)
    if source is None:
        looked = ", ".join(str(p) for p in candidate_sources())
        print(f"error: PREDICTED.json not found (looked in: {looked})", file=sys.stderr)
        return 1
    target = destination()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            # Byte-identical copy: the sandbox runs this twice and
            # requires identical output both times.
            shutil.copyfile(source, target)
    except OSError as exc:
        print(f"error: could not copy {source} to {target}: {exc}", file=sys.stderr)
        return 1
    print(f"copied {source} -> {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
