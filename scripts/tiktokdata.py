#!/usr/bin/env python3
"""
tiktok.py

Convert the actual TikTok export (a JSON array of post dicts) to the
synthetic_posts.jsonl format consumed by the rest of the brand-monitoring
pipeline.

Usage:
    python tiktok.py input.json output.jsonl [--followers followers.csv]

followers.csv (optional) supplies the two fields that are NOT present in the
raw TikTok post export. One row per account:
    account,follower_count,measured_at_iso8601
Example:
    tertiarycoffee,28000,2026-02-13T22:30:38.570753+00:00

If the CSV is omitted, or an account is missing from it, follower_count and
account_followers_at are emitted as null. `lang` defaults to "fr".
"""

import argparse
import csv
import json
import sys
from pathlib import Path
import logging

from datetime import datetime, timedelta, timezone
import random

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


DEFAULT_LANG = "fr"


def load_followers(path: Path) -> dict[str, dict]:
    """Load account -> {follower_count, measured_at} from a CSV."""
    out: dict[str, dict] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            account = row[0].strip()
            try:
                count = int(row[1])
            except (IndexError, ValueError):
                continue
            measured_at = row[2].strip() if len(row) > 2 else None
            out[account] = {
                "follower_count": count,
                "account_followers_at": measured_at,
            }
    return out

def _simulate_timestamp(rng: random.Random, anchor: datetime, window_days: int) -> str:
    """Random UTC timestamp within `window_days` before `anchor`, ISO-8601."""
    offset = timedelta(seconds=rng.randint(0, window_days * 86400))
    return (anchor - offset).isoformat()


def convert_one(
    src: dict,
    idx: int,
    followers: dict[str, dict],
    rng: random.Random,
    anchor: datetime,
    window_days: int,
) -> tuple[dict, bool]:
    """Map one TikTok post; returns (record, simulated_timestamp_flag)."""
    account = src.get("Account") or ""
    text = src.get("Title") or src.get("Description") or ""
    fr = followers.get(account, {})
 
    published = src.get("Published At")
    simulated = not published
    posted_at = published if published else _simulate_timestamp(rng, anchor, window_days)
 
    record = {
        "post_id": src.get("Post Id") or f"p{idx:05d}",
        "account_id": account,
        "platform": "tiktok",
        "posted_at": posted_at,
        "text": text,
        "lang": DEFAULT_LANG,
        "follower_count": fr.get("follower_count"),
        "account_followers_at": fr.get("account_followers_at"),
    }
    return record, simulated


# Project layout: <project>/scripts/<this file>, <project>/data/<inputs>
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "data" / "TikTokPosts.json"
DEFAULT_OUTDIR = REPO_ROOT / "data"

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, help="TikTok export JSON file", default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, help="Synthetic-format .jsonl file", default=DEFAULT_OUTDIR / "tiktok_posts.jsonl")
    ap.add_argument("--followers", type=Path, default=None,
                    help="Optional CSV: account,follower_count,measured_at")
    ap.add_argument("--simulate-window-days", type=int, default=7,
                    help="Window (in days) for simulated timestamps (default: 7)")
    ap.add_argument("--seed", type=int, default=None,
                    help="Random seed for reproducible simulated timestamps")
    args = ap.parse_args()
 
    rng = random.Random(args.seed)
    anchor = datetime.now(timezone.utc).replace(microsecond=0)
    followers = load_followers(args.followers) if args.followers else {}
 
    posts = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(posts, list):
        print("error: expected top-level JSON array", file=sys.stderr)
        return 1
 
    written = 0
    simulated = 0
    with (args.output).open("w", encoding="utf-8") as out:
        for i, post in enumerate(posts):
            record, was_simulated = convert_one(
                post, i, followers, rng, anchor, args.simulate_window_days,
            )
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            simulated += was_simulated
 
    print(f"wrote {written} posts to {args.output} "
          f"({simulated} with simulated timestamps)", file=sys.stderr)
    return 0
 
 
if __name__ == "__main__":
    main()