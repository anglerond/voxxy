#!/usr/bin/env python3
"""
tiktokdata.py

Convert the actual TikTok export (a JSON array of post dicts) to the
synthetic_posts.jsonl format used by the brand-monitoring pipeline.

When `Published At` is missing on a source post, a timestamp is simulated
(random instant within the last `--simulate-window-days` days, UTC). Use
`--seed` for reproducibility.
"""

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import logging


DEFAULT_LANG = "fr"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")





def load_followers(path: Path) -> dict[str, dict]:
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


def _stratified_timestamps(
    rng: random.Random, anchor: datetime, window_days: int, n: int,
) -> list[str]:
    """Return `n` ISO-8601 timestamps spread across `[anchor - window, anchor]`.

    The window is divided into `n` equal bins and one random instant is drawn
    from each, then the list is shuffled so assignment to posts is unrelated
    to source order. This guarantees the simulated timestamps actually span
    the full window even for small `n`.
    """
    if n <= 0:
        return []
    window_seconds = window_days * 86400
    if n == 1:
        offset = rng.randint(0, window_seconds)
        return [(anchor - timedelta(seconds=offset)).isoformat()]
    bin_size = window_seconds / n
    timestamps = []
    for i in range(n):
        lo, hi = i * bin_size, (i + 1) * bin_size
        offset = int(rng.uniform(lo, hi))
        timestamps.append((anchor - timedelta(seconds=offset)).isoformat())
    rng.shuffle(timestamps)
    return timestamps


def convert_one(
    src: dict,
    idx: int,
    followers: dict[str, dict],
    simulated_iter,
) -> tuple[dict, bool, bool]:
    """Map one TikTok post; returns (record, simulated_timestamp_flag)."""
    account = (
        src.get("Account")
        or (
            src.get("Post Url", "").split("@", 1)[-1].split("/", 1)[0]
            if "@" in src.get("Post Url", "")
            else ""
        )
    )
    extracted_from_url = not src.get("Account") and bool(account)
    text = src.get("Title") or src.get("Description") or ""
    fr = followers.get(account, {})

    published = src.get("Published At")
    simulated = not published
    posted_at = published if published else next(simulated_iter)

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
    return record, simulated, extracted_from_url


# Project layout: <project>/scripts/<this file>, <project>/data/<inputs>
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "data" / "00-raw" / "TikTokPosts.json"
DEFAULT_OUTDIR = REPO_ROOT / "data" / "01-normalize"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, help="TikTok export JSON file", default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, help="Synthetic-format .jsonl file", default=DEFAULT_OUTDIR / "tiktok_posts.jsonl")
    ap.add_argument("--followers", type=Path, default=None,
                    help="Optional CSV: account,follower_count,measured_at")
    ap.add_argument("--simulate-window-days", type=int, default=28,
                    help="Window (in days) for simulated timestamps. "
                         "Default 28 (4 weeks); minimum enforced is 28.")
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
    
    
    logging.info(f"loaded {len(followers)} follower counts from {args.followers}")
    logging.info(f"replacing {sum(1 for p in posts if not p.get('Account'))} missing accounts" 
                 f" over {sum(1 for p in posts if p.get('Account'))} total accounts ")
    logging.info(f"loaded {len(posts)} posts from {args.input} "
                 f"({sum(1 for p in posts if not p.get('Published At'))} missing timestamps)")
    logging.info(f"simulating timestamps across a window of {args.simulate_window_days} days "
                 f"with random seed {args.seed}")

    # Enforce a minimum spread of 4 weeks regardless of CLI input.
    window_days = max(args.simulate_window_days, 28)
    n_missing = sum(1 for p in posts if not p.get("Published At"))
    simulated_pool = _stratified_timestamps(rng, anchor, window_days, n_missing)
    simulated_iter = iter(simulated_pool)

    written = 0
    simulated = 0
    url_extracted = 0
    with args.output.open("w", encoding="utf-8") as out:
        for i, post in enumerate(posts):
            record, was_simulated, was_url = convert_one(
                post, i, followers, simulated_iter,
            )
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            url_extracted += was_url
            written += 1
            simulated += was_simulated

    logging.info(f"wrote {written} posts to {args.output}\n "
                 f"\t{simulated} with simulated timestamps spread across "
                 f"{window_days} days, \n"
                 f"\t{url_extracted} account_id extracted from URL")
    return 0


if __name__ == "__main__":
    main()