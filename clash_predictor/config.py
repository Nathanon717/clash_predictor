# config.py — paths and API credentials.
#
# The API key is read from the CR_API_KEY environment variable, falling back to
# secret.py (git-ignored) if present. Never commit a real key here.

import os

DATA_DIR = "data"
DATASET_DIR = "data/datasets"
MODEL_DIR = "models"
LEGACY_RESULTS_LOG = "experiments/results.jsonl"
RESULTS_LOG = "experiments/local.jsonl"

# The project owner's tag. Its battles are the real-opponent test set, so the
# crawl never reads its log and never starts from it.
OWN_TAG = "#Q2J09JUCC"
EXCLUDED_TAGS = frozenset({OWN_TAG})

# Clash Royale API, routed through the RoyaleAPI proxy. The proxy's own IP is
# whitelisted on the developer account, so collection works from any machine.
API_BASE = "https://proxy.royaleapi.dev/v1"


def get_api_key() -> str:
    key = os.environ.get("CR_API_KEY")
    if key is None:
        try:
            from secret import API_KEY as key
        except (ImportError, SyntaxError, OSError):
            raise RuntimeError("Set CR_API_KEY or configure API_KEY in secret.py") from None
    if not isinstance(key, str) or key.strip() in ("", "..."):
        raise RuntimeError("Set a non-empty CR_API_KEY or configure API_KEY in secret.py")
    return key.strip()
