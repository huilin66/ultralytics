"""Train the six two-modality detectors (backbone fusion) on the merged HMT dataset (v6.2).

Run ``hmt_mm_smoke.py`` first; this script runs the full 100-epoch schedule.

Usage::

    python hmt_mm_train.py
    python hmt_mm_train.py --arch yolov8x yolo26x
"""

from __future__ import annotations

import argparse

import hmt_common


def main() -> None:
    """Train every requested two-modality architecture on the merged dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", nargs="*", default=None, choices=sorted(hmt_common.ARCHS))
    args = parser.parse_args()
    hmt_common.run_merged(args.arch or list(hmt_common.ARCHS), smoke=False)


if __name__ == "__main__":
    main()
