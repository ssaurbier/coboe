"""CoBOE political-index pipeline — one shared, parametrized pipeline for
every CoBOE market (decision tree D3). Everything market-specific lives in
config.MARKETS; the model lives in index.py; the API client in kalshi.py;
the durable state contract in cache.py; the app-facing outputs in outputs.py.

Entry points (see each module's docstring):
  python -m pipeline.bootstrap --market r28vix   # full-history pull + build
  python -m pipeline.update                     # incremental daily refresh
  python -m pipeline.selfcheck                  # sanity / idempotency checks

Cross-contract analyses built on top of the committed caches: crossmarket.py
(X28), standoff.py (VRS) and candidate.py (CE) — all rebuilt by pipeline.update.
"""