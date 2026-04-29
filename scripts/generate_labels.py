"""Lazy-labels no-op.

In the pose-first redesign, the 4 intent factors are derived on-the-fly inside
`data.dataset.collate_fn` via `data.label_generator.derive_factors_batch`, using
the per-session (p5, p95) calibration stored in `_session_meta.json`. There is
no separate label artifact to generate or validate — the labeler and the
model's factor head are the same code path.

This module remains as a compatibility shim so older launch scripts that still
call `scripts/generate_labels.py --config <cfg> [--validate-only | --force]`
stay happy. It does nothing but print a breadcrumb and exit 0.
"""

from __future__ import annotations

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="No-op: labels are computed lazily in the dataset")
    parser.add_argument("--config", required=False)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    _ = parser.parse_args()

    print(
        "[generate_labels.py] pose-first pipeline — labels are derived lazily "
        "in data/dataset.py::collate_fn by data.label_generator.derive_factors_batch. "
        "No cache to generate or validate; exiting successfully."
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
