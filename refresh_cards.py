"""Refresh the local API catalogue without changing the model vocabulary."""

import json
import sys

from clash_predictor.config import get_api_key
from clash_predictor.data.catalogue import refresh_catalogue


def main():
    try:
        key = get_api_key()
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 2
    _, report = refresh_catalogue({"Authorization": f"Bearer {key}"}, timeout=20)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "fresh" else 2


if __name__ == "__main__":
    raise SystemExit(main())
