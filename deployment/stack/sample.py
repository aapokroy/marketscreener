"""Write a synthetic v1 envelope for the most recently closed minute to stdout."""

from __future__ import annotations

import json
from pathlib import Path
from time import time_ns


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data = json.loads((root / 'experiment/delivery/mock/request.json').read_text())
    now = time_ns() // 1_000_000
    end = now // 60_000 * 60_000 - 60_000
    data['generatedAt'] = now
    for item in data['items']:
        item['windowStartTimestamp'] = end - 63 * 60_000
        item['windowEndTimestamp'] = end
    print(json.dumps(data, allow_nan=False))


if __name__ == '__main__':
    main()
