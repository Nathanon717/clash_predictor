# config.py — paths and API credentials.
#
# The API key is read from the CR_API_KEY environment variable, falling back to
# secret.py (git-ignored) if present. Never commit a real key here.

import os

DATA_DIR = "data"
DATASET_DIR = "data/datasets"
MODEL_DIR = "models"
RESULTS_LOG = "experiments/results.jsonl"

# BFS crawl seed (any player tag, including the leading '#').
DEFAULT_SEED_TAG = "#Q2J09JUCC"

# Clash Royale API, routed through the RoyaleAPI proxy. The proxy's own IP is
# whitelisted on the developer account, so collection works from any machine.
API_BASE = "https://proxy.royaleapi.dev/v1"


def get_api_key():
    key = os.environ.get("CR_API_KEY")
    if key:
        return key.strip()
    try:
        from secret import API_KEY
        return API_KEY.strip()
    except Exception:
        raise RuntimeError(
            "No API key. Set CR_API_KEY env var or create secret.py with API_KEY = '...'"
        )
