# Brand Monitoring API — Blueprint

## 1. System overview

A pipeline with five stages: **Connect → Ingest → Store → Analyze → Serve**. Each stage is isolated behind a clear interface so any one can be replaced (e.g. swap topic-modeling backend) without touching the others.

```
[TikTok / Instagram APIs]
        │
        ▼
   Connector layer  ──► OAuth / token store
        │
        ▼
   Ingestion workers  ──► Message queue (Kafka / Redis Streams)
        │
        ▼
   Storage layer  ──► Raw posts (doc store) + metrics (time-series) + graph (followers/reposts)
        │
        ▼
   Analysis engine  ──► Topic modeling + velocity/diffusion calc
        │
        ▼
   API gateway (REST/GraphQL)  ──►  Visualization client
```

## 2. Connector layer

One module per platform implementing a common interface:

```
interface PlatformConnector {
    authenticate(credentials) → token
    fetch_account(handle) → AccountMeta
    fetch_posts(account_id, since) → [Post]
    fetch_engagement(post_id) → EngagementSnapshot
    fetch_followers(account_id, cursor) → [FollowerId]    // where permitted
}
```

Concrete implementations:
- **TikTok**: Display API for public account/post data; Research API (approval required) for richer engagement and follower-level signals. OAuth 2.0.
- **Instagram**: Graph API for business/creator accounts you have access tokens for; Basic Display API for personal accounts. OAuth 2.0 via Facebook Login.

Both APIs are rate-limited and constrained by ToS — do not scrape. The connector layer also owns: token refresh, exponential backoff, quota accounting per app/user, and a `RateLimiter` that buffers requests against the platform's published windows.

A note on language for this layer: this is mostly HTTP + JSON + OAuth state. C is workable (libcurl + cJSON + a small OAuth helper) but you'll save weeks using a language with mature HTTP/OAuth libraries (Go, Rust, Python, Node). If you keep C for the hot path, isolate it to the ingestion workers and write the connectors in a higher-level language that talks to them via the queue.

## 3. Ingestion workers

Two kinds of jobs:

- **Discovery jobs** (cron-scheduled, per monitored account): pull new posts since the last cursor. Frequency depends on the account's typical posting cadence — 15 min for high-volume accounts, hourly for the long tail.
- **Refresh jobs**: re-fetch engagement counts (likes, comments, shares, views) for posts younger than N days, at decreasing frequency (e.g. every 5 min for first hour, every hour for first day, daily after). This is what produces the time series needed for spread analysis.

All workers publish to the queue rather than writing storage directly — this decouples ingestion rate from storage write capacity and gives you a replay log.

## 4. Storage layer

Three stores, each chosen for what it does well:

- **Document store** (PostgreSQL with JSONB, or MongoDB) — raw post payloads, account metadata, normalized text. One row per post, immutable after first write.
- **Time-series store** (TimescaleDB or InfluxDB) — engagement snapshots: `(post_id, t, likes, comments, shares, views)`. This is the substrate for velocity curves.
- **Graph store** (Neo4j, or Postgres with recursive CTEs if scale is modest) — `Account —[FOLLOWS]→ Account`, `Account —[REPOSTED]→ Post`, `Topic —[APPEARS_IN]→ Post`. Used for spread/diffusion queries.

A Redis cache sits in front of read-heavy endpoints.

## 5. Analysis engine

Two pipelines, both running as background jobs triggered by new data arriving:

**Topic extraction**

1. Normalize text: language detect, strip emoji/handles/URLs (keep them as side features), lemmatize.
2. Embed posts (sentence-transformers or a hosted embedding API).
3. Cluster embeddings incrementally with BERTopic or online HDBSCAN; persist topic IDs, top terms, exemplar posts.
4. Re-cluster periodically (daily) to let topics merge/split as language drifts.

This stage really wants Python — the NLP/ML libraries aren't comparable elsewhere. Run it as a separate service the rest of the system calls over RPC.

**Diffusion / velocity**

For each (account, topic) pair, compute:
- **Velocity**: `Δ posts in topic / Δ time` across a rolling window per account.
- **Spread time**: time from first post on topic by the account to the topic appearing in posts by N% of the account's followers (or followers-of-followers if direct follower data is restricted).
- **Reach curve**: cumulative unique accounts that posted/reposted the topic over time.

Spread is constrained by what each platform exposes. Instagram and TikTok do not generally expose follower-level read access for arbitrary accounts; you'll often have to proxy spread with engagement-based signals (comments mentioning the topic, reposts/duets, hashtag co-occurrence) rather than true follower diffusion. Document this honestly in API responses — return both the metric and the method used.

## 6. API surface

REST endpoints, versioned:

```
POST   /v1/accounts                       register an account to monitor
GET    /v1/accounts/{id}                  account metadata + monitoring status
GET    /v1/accounts/{id}/posts            posts (paginated, filterable by date)
GET    /v1/accounts/{id}/topics           ranked topics for the account over a window
GET    /v1/topics/{id}                    topic definition + exemplar posts
GET    /v1/topics/{id}/spread             spread metrics: velocity, reach curve, t-to-N%
GET    /v1/topics/{id}/timeline           time-series of topic prevalence
GET    /v1/accounts/{id}/visualizations/topics   data shaped for a topic-bubble/word-cloud chart
GET    /v1/accounts/{id}/visualizations/spread   data shaped for a diffusion curve
```

Auth via API keys with per-key quota. All list endpoints cursor-paginated.

## 7. Visualization

Two design choices:

- **API returns chart-ready data** (preferred): each visualization endpoint emits a JSON shape that maps directly onto a chart spec — bubble chart for topics (size = volume, color = sentiment, x/y = embedding projection), line chart for spread, network graph for repost lineage. Clients render with D3/Recharts/Plotly.
- **API returns rendered images** (only if clients can't render): server-side render to SVG/PNG. Heavier and less interactive.

Default to the first; offer the second only as an export endpoint.

## 8. Cross-cutting concerns

- **Compliance**: TikTok and Instagram ToS prohibit scraping and restrict redistribution of post content. Surface accounts must consent to monitoring (for non-public scenarios). GDPR: posts may contain personal data — log lawful basis, support deletion requests by purging derived data downstream.
- **Rate-limit management**: central token-bucket per app, per account; never let a single tenant exhaust the global quota.
- **Backpressure**: ingestion queue depth as the primary health signal; auto-scale workers off it.
- **Observability**: structured logs, traces across connector → queue → analyzer, dashboards for ingestion lag, topic-job latency, and platform error rates.
- **Failure modes**: platform outages, token revocation, schema changes — connectors must degrade gracefully and surface "stale since" timestamps to API consumers.

## 9. Recommended build order

1. Connector + ingestion for one platform (Instagram is generally easier to start with for business accounts).
2. Document + time-series storage; verify post + engagement-over-time end-to-end.
3. Minimal API: list accounts, list posts, raw engagement curve. Ship.
4. Topic extraction pipeline, then `/topics` endpoints.
5. Spread metrics, then visualization-shaped endpoints.
6. Second platform (TikTok), reusing the connector interface.

Want me to expand any one layer — say, the connector contract, the topic-modeling job, or the spread metric definitions — into something closer to implementable spec?