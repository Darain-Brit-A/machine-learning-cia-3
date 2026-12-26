"""Report on the synthetic dataset and fail if it has duplicates or impossible values.

    python scripts/validate_dataset.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from heart import config  # noqa: E402
from heart.data import summarize  # noqa: E402


def main() -> int:
    data = pd.read_csv(config.DATASET)
    summary = summarize(data)
    print(json.dumps(summary, indent=2))
    print(data.drop(columns=["patient_id", "label"]).describe().T.round(2).to_string())
    problems = [
        key for key in ("duplicate_rows", "duplicate_patient_timestamps", "range_violations") if summary[key]
    ]
    if problems:
        print(f"FAILED: {', '.join(problems)}", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
