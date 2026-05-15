# Data contract — Brand-spread pipeline

This document is the authoritative reference for the data that flows between
stages of the brand-monitoring pipeline. If the code disagrees with this
document, the code is wrong.

Scope: from raw posts collected off-platform to the final HTML visualization.
Out of scope (for now): the API ingestion layer that produces the raw JSONL.

---

## 1. Pipeline overview

```
                              ┌──────────────────────┐
                              │ synthetic_posts      │
                              │ .jsonl               │  (Stage 0 — input)
                              └──────────┬───────────┘
                                         │
                ┌────────────────────────┼────────────────────────┐
                │                        │                        │
                ▼                        ▼                        ▼
        ┌───────────────┐       ┌───────────────┐        ┌───────────────┐
        │ analyze_      │       │ extract_      │        │ visualize_    │
        │ topics.py     │       │ keywords.py   │        │ bubbles.py    │
        │  (Stage 1)    │       │  (Stage 2)    │        │  (Stage 3)    │
        └──┬─────────┬──┘       └──┬─────────┬──┘        └─┬───────────┬─┘
           │         │             │         │             ▲           │
           ▼         ▼             ▼         ▼             │           ▼
       topics.json  accounts  keyword_  accounts.json─────┘       spread_
       post_topics  .json     spread.json                          bubbles
       .jsonl                 account_keywords.json                .html
       account_               keyword_expansions.json
       topic_mix.json         (optional)

       All three stages import shared loaders + helpers from `_io_utils.py`.
```

Each stage reads `synthetic_posts.jsonl` independently. Stage 3 also reads
`keyword_spread.json` (for keyword selection) and, when present,
`accounts.json` (for point-in-time follower lookups during the
weighted-reach calculation).

`accounts.json` is emitted by **both** Stage 1 and Stage 2, identically and
deterministically, from the same JSONL. Whichever stage runs last wins; the
content is the same either way.

All I/O concerns — JSONL parsing, default fields, follower-history
extraction, `accounts.json` reading/writing — live in `_io_utils.py` so a
change to the defaults policy touches a single place.

---

## 2. Stage 0 — Input: `synthetic_posts.jsonl`

One JSON object per line. UTF-8. Newline-delimited.

### 2.1 Schema

| Field                  | Type                | Required?    | Notes                                                                  |
|------------------------|---------------------|--------------|------------------------------------------------------------------------|
| `post_id`              | string              | **required** | Globally unique. Stable across re-ingestion.                           |
| `account_id`           | string              | **required** | Stable account identifier. Use a normalized handle, not a display name.|
| `platform`             | string (enum)       | **required** | One of `"tiktok"`, `"instagram"`, `"unknown"`. Lowercased on load.     |
| `posted_at`            | ISO 8601 timestamp  | **required** | Must be timezone-aware (UTC strongly preferred).                       |
| `text`                 | string              | **required** | Raw caption / post body. URLs and `@mentions` will be stripped at load.|
| `follower_count`       | integer ≥ 0         | recommended  | The posting account's follower count, **at the time given by** `account_followers_at`. |
| `account_followers_at` | ISO 8601 timestamp  | recommended  | When `follower_count` was sampled. **Ideally equal to `posted_at`** — that's the only way to capture historical reach accurately. Defaults to `posted_at` if absent. |
| `_ground_truth_theme`  | string              | optional     | Synthetic-data only. Used by Stage 1's purity evaluation. Ignored elsewhere. |
| _(other)_              | any                 | optional     | Passed through, not consumed. Reserved for `like_count`, `share_count`, `sentiment`, etc. — see §7. |

### 2.2 Defaults policy

The contract says `platform` and `follower_count` are required / recommended,
but real feeds drop fields. All three stages apply the **same** defensive
defaults at load time (in `_io_utils.load_posts`), with a warning logged once
per missing field:

| Missing field            | Fallback                  | Consequence                                                          |
|--------------------------|---------------------------|----------------------------------------------------------------------|
| `platform`               | `"unknown"`               | All such posts get the `square` marker symbol in Stage 3.            |
| `follower_count`         | `1`                       | Follower-weighted reach degenerates to raw account count.            |
| `account_followers_at`   | falls back to `posted_at` | History becomes effectively the per-post follower counts ordered by posting time. Lookups still work; precision is degraded for fast-growing accounts. |

The pipeline never crashes on missing optional fields. It warns and continues.

### 2.3 Example record

```json
{
  "post_id": "p_00042",
  "account_id": "fashion_co_a",
  "platform": "instagram",
  "posted_at": "2025-10-12T09:23:00+00:00",
  "text": "obsessing over quiet luxury this season, thoughts? #fashion",
  "follower_count": 1150000,
  "account_followers_at": "2025-10-12T09:23:00+00:00"
}
```

---

## 3. Stage 1 — `analyze_topics.py`

Reads `synthetic_posts.jsonl`, fits BERTopic, writes four JSON artifacts plus
a sanity-check HTML chart.

### 3.1 `topics.json`

List of topic records.

| Field        | Type           | Notes                                              |
|--------------|----------------|----------------------------------------------------|
| `topic_id`   | integer        | `-1` = outlier bucket (posts that didn't cluster). |
| `label`      | string         | `"term1 / term2 / term3"`, or `"(outliers)"`.      |
| `size`       | integer        | Posts in this topic.                               |
| `top_terms`  | list[string]   | Up to 10 c-TF-IDF top terms.                       |
| `exemplars`  | list[string]   | Up to 3 representative post texts.                 |

### 3.2 `post_topics.jsonl`

One record per post, in input order.

| Field            | Type               | Notes                                                          |
|------------------|--------------------|----------------------------------------------------------------|
| `post_id`        | string             | Same as Stage 0.                                               |
| `account_id`     | string             | Same as Stage 0.                                               |
| `platform`       | string             | Normalized (lowercased; `"unknown"` if missing in input).      |
| `follower_count` | integer            | Snapshot from input; `1` if missing in input.                  |
| `posted_at`      | string             | ISO 8601, as in input.                                         |
| `topic_id`       | integer            | Topic assignment; `-1` for outliers.                           |

### 3.3 `account_topic_mix.json`

Per-account topic distribution. Keys are stringified topic ids.

```json
{
  "fashion_co_a": {"0": 12, "3": 7, "-1": 2},
  "tiktoker_b":   {"1": 18, "0": 4}
}
```

### 3.4 `accounts.json`

Per-account metadata sidecar. Same shape from both stages, time-aware.

| Field                       | Type                | Notes                                                          |
|-----------------------------|---------------------|----------------------------------------------------------------|
| `platform`                  | string              | Most frequent platform value for this account.                 |
| `follower_count`            | integer             | Back-compat alias for `follower_count_latest`.                 |
| `follower_count_latest`     | integer             | Most recent known follower count (last entry in `follower_history`). |
| `follower_count_latest_at`  | ISO 8601 string     | When that count was sampled.                                   |
| `follower_history`          | list[{at, count}]   | Time-sorted, compressed time-series. See §6.1.                 |
| `n_posts`                   | integer             | Total posts from this account in the input.                    |
| `first_post_at`             | ISO 8601 string     | Earliest post timestamp.                                       |
| `last_post_at`              | ISO 8601 string     | Latest post timestamp.                                         |

Example with a growing account:

```json
{
  "rising_star": {
    "platform": "tiktok",
    "follower_count": 200000,
    "follower_count_latest": 200000,
    "follower_count_latest_at": "2025-10-29T00:00:00+00:00",
    "follower_history": [
      {"at": "2025-10-01T00:00:00+00:00", "count": 100000},
      {"at": "2025-10-29T00:00:00+00:00", "count": 200000}
    ],
    "n_posts": 56,
    "first_post_at": "2025-10-01T12:00:00+00:00",
    "last_post_at":  "2025-11-19T12:00:00+00:00"
  }
}
```

The history is **compressed**: consecutive equal counts collapse to a
single entry. Accounts whose follower count never varied produce a
one-entry history.

### 3.5 `topic_barchart.html`

Plotly HTML, BERTopic's built-in top-N bar chart. Sanity check only — not
consumed by downstream stages.

---

## 4. Stage 2 — `extract_keywords.py`

Reads `synthetic_posts.jsonl`, computes per-account keywords (c-TF-IDF) and
cross-account spread for the tracking set.

### 4.1 `account_keywords.json`

```json
{
  "fashion_co_a": [
    {"keyword": "quiet luxury", "score": 0.281},
    {"keyword": "sustainable",  "score": 0.244}
  ]
}
```

### 4.2 `keyword_spread.json`

Per-keyword spread record. Carries **two complementary "originator"
perspectives** — see §8.

| Field                                          | Type         | Notes                                                          |
|------------------------------------------------|--------------|----------------------------------------------------------------|
| `total_posts`                                  | integer      | All posts mentioning the keyword.                              |
| `n_accounts`                                   | integer      | Distinct accounts using the keyword.                           |
| **Temporal originator** ("who posted first?")  |              |                                                                |
| `originator`                                   | string\|null | Account that posted first. `null` when no matches.             |
| `originator_platform`                          | string\|null | Platform of originator.                                        |
| `originator_follower_count`                    | integer\|null| Latest known follower count of originator (back-compat).       |
| `originator_follower_count_at_first_use`       | integer\|null| **Historical** follower count of originator at the moment they posted. |
| `origin_time`                                  | string\|null | ISO 8601 timestamp of first match.                             |
| **Influence-aware originator** ("who carried the spread?") |  |                                                                |
| `top_amplifier_by_posts`                       | object\|null | Adopter with the highest `post_count`. See sub-schema below.   |
| `top_amplifier_by_reach`                       | object\|null | Adopter with the highest `follower_count_at_first_use`.         |
| **Detail**                                     |              |                                                                |
| `adoption_timeline`                            | list[obj]    | One entry per adopter, sorted by `days_after_origin`.          |
| `weekly_volume`                                | list[obj]    | `[{week_starting, post_count}]`, weeks starting Monday.        |

`top_amplifier_by_posts` / `top_amplifier_by_reach` sub-schema:

| Field                          | Type    | Notes                                                          |
|--------------------------------|---------|----------------------------------------------------------------|
| `account_id`                   | string  |                                                                |
| `platform`                     | string  |                                                                |
| `post_count`                   | integer | This adopter's matching-post count.                            |
| `follower_count_at_first_use`  | integer | Followers at this adopter's first matching post.               |

`adoption_timeline[]` entry shape:

| Field                          | Type    | Notes                                                          |
|--------------------------------|---------|----------------------------------------------------------------|
| `account_id`                   | string  |                                                                |
| `platform`                     | string  |                                                                |
| `follower_count`               | integer | Latest known (back-compat).                                    |
| `follower_count_at_first_use`  | integer | **Historical** follower count at this account's first match.   |
| `first_post_at`                | string  | ISO 8601.                                                      |
| `days_after_origin`            | float   | Days between `origin_time` and this account's first match.     |
| `post_count`                   | integer | Total matching posts from this account.                        |

### 4.3 `keyword_expansions.json` (optional, with `--expand`)

```json
{
  "quiet luxury": [
    {"term": "minimalist luxury", "similarity": 0.78},
    {"term": "understated style", "similarity": 0.71}
  ]
}
```

### 4.4 `accounts.json`

Same shape and semantics as §3.4. Re-emitted so Stage 2 is runnable without
having run Stage 1 first.

---

## 5. Stage 3 — `visualize_bubbles.py`

### 5.1 Inputs

| File                       | Required? | How it's used                                                                    |
|----------------------------|-----------|----------------------------------------------------------------------------------|
| `synthetic_posts.jsonl`    | yes       | Source of truth for per-week cumulative, velocity, account membership.            |
| `keyword_spread.json`      | yes       | Used to pick which keywords to render (`--top-n` ranks by `total_posts`).        |
| `accounts.json`            | optional  | When present, `weighted_reach` per week uses **point-in-time** follower counts from `follower_history`. When absent, the visualizer derives the same time-series from the JSONL — no functional difference if the JSONL has `account_followers_at` snapshots. |

`--accounts <path>` overrides the default location (`outputs/accounts.json`).
A missing file is non-fatal; the visualizer logs and falls back.

### 5.2 Output: `spread_bubbles.html`

Self-contained HTML (Plotly inlined). No further consumers.

---

## 6. Cross-cutting concerns

### 6.1 Follower counts are time-aware

Each post may carry `account_followers_at` (the sampling time for its
`follower_count`). At load time, `_io_utils.build_follower_history`
constructs a compressed time-sorted history per account. Anywhere we need a
"how many followers did account X have at time T?" answer, we use
`_io_utils.follower_count_at(history, T)` instead of `.max()`.

The integration points today:
- `keyword_spread.json` `adoption_timeline[].follower_count_at_first_use`
- `keyword_spread.json` `top_amplifier_by_reach` (uses historical counts)
- Stage 3's `weighted_reach` per animation frame

Degraded cases:
- **No `account_followers_at`**: every post's snapshot defaults to
  `posted_at`. The history is "follower count seen at posting time" — still
  useful, and correct for *stable* accounts. For growing accounts the
  values stored are essentially "the follower count at scrape time on the
  day each post was scraped": approximate but monotonic.
- **No `follower_count` at all**: defaults to `1` per account.
  Weighted-reach degenerates to raw account count.

When the ingestion layer becomes timestamp-aware (per-post follower
snapshot at posting time), this is the integration point — no schema
changes needed downstream.

### 6.2 Platform values

The canonical set is `{"tiktok", "instagram", "unknown"}`. All stages
lowercase the value at load time. If a new platform is added (e.g. YouTube,
X), update:
- Stage 3's `PLATFORM_SYMBOLS` map to give it a marker.
- This document's enum.

### 6.3 Timezones

All timestamps are read as UTC and serialized as ISO 8601 with offset.
Internally, Stages 1 and 2 keep timestamps tz-aware. Stage 3 strips tz
right after `load_posts` because plotly's `date_range` / `Period`
arithmetic is simpler tz-naive; the conversion is documented in the
visualizer's `load_posts` wrapper.

### 6.4 Account-id stability

`account_id` is the join key for everything in this pipeline. If you change
how it's derived (e.g. switching from handle to platform user-id), re-run
everything from Stage 0. Mixing old and new account_ids in the same
pipeline run will produce silently wrong results — there is no
schema-level check.

### 6.5 Shared I/O module

`_io_utils.py` sits next to `_french.py` in the scripts directory and is
the single source of truth for:

- `clean(text)` — text normalization
- `load_posts(path)` — JSONL → DataFrame with data-contract defaults
- `build_follower_history(df)` — per-account compressed time-series
- `follower_count_at(history, when)` — point-in-time lookup
- `account_metadata(df)` — content for `accounts.json`
- `load_accounts(path)`, `write_accounts(path, df)`

> Naming note: the obvious choice `_io.py` collides with the Python C
> extension that backs the stdlib `io` module — Python finds `_io` first
> and the import fails. The trailing `_utils` defuses the collision while
> keeping the underscore-prefix convention.

A change to the defaults policy in §2.2 now touches this file alone.

---

## 7. Reserved / future fields

These fields are not currently consumed by any stage but are reserved for
forthcoming work. Producers may emit them; consumers should ignore unknown
fields.

| Field                  | Type     | Stage that will consume    | Notes                                                  |
|------------------------|----------|----------------------------|--------------------------------------------------------|
| `like_count`           | integer  | Stage 3 (weighting)        | Engagement-weighted reach.                             |
| `comment_count`        | integer  | Stage 3 (weighting)        | Engagement-weighted reach.                             |
| `share_count`          | integer  | Stage 3 (weighting)        | Engagement-weighted reach; stronger spread signal.     |
| `view_count`           | integer  | Stage 3 (weighting)        | TikTok-only typically.                                 |
| `sentiment`            | float    | Stage 3 (encoding)         | In `[-1, 1]`; will drive bubble border hue.            |
| `language`             | string   | Stages 1/2 (filtering)     | ISO 639-1. Currently all-French is assumed.            |
| `parent_post_id`       | string   | Stage 2 (cascade)          | For threading and reply chains.                        |

---

## 8. Known issues and design notes

1. **`originator` is a temporal fact, not an influence fact.** It is the
   *first* account to post a keyword. With a small account that originates
   a topic and a large account that later amplifies it, `originator` will
   name the small one — historically accurate, but misleading if you read
   it as "the account that drove the spread." The
   `top_amplifier_by_posts` and `top_amplifier_by_reach` fields exist
   precisely to give the complementary influence-oriented answer.
   Programmatic consumers should generally read all three and decide which
   matches their question.
2. **No `account_id` validation.** Mistyped or restructured account_ids
   produce silently wrong joins. Add a checksum or registry.
3. **`weekly_volume` weeks are Monday-anchored** in Stage 2 but Stage 3's
   frames are Sunday-anchored (`.to_period("W")` default). Cosmetic for
   now; align before any cross-chart linking in Phase 2.
4. **No de-duplication** of posts. If the ingestion layer ever
   double-writes a `post_id`, every stage will double-count.
5. **`follower_count_at_first_use` requires actual history.** Without
   per-post `account_followers_at` snapshots, history is reconstructed
   from `(posted_at, follower_count)` pairs — useful for stable accounts,
   monotonic for growing accounts, but not ground truth.

---

## 9. Change log

| Date       | Change                                                                                            |
|------------|---------------------------------------------------------------------------------------------------|
| 2026-05-14 | Initial formalization. Added `follower_count` to `post_topics.jsonl`. Added `originator_platform`, `originator_follower_count`, per-`adoption_timeline` `platform` and `follower_count` to `keyword_spread.json`. Introduced `accounts.json` sidecar from both Stage 1 and Stage 2. |
| 2026-05-15 | Factored shared I/O into `_io_utils.py`. Added `account_followers_at` as a recognized input field. `accounts.json` gains `follower_count_latest`, `follower_count_latest_at`, `follower_history`. `keyword_spread.json` gains `originator_follower_count_at_first_use`, `top_amplifier_by_posts`, `top_amplifier_by_reach`; `adoption_timeline[]` gains `follower_count_at_first_use`. Stage 3 now consumes `accounts.json` for point-in-time `weighted_reach`. |
