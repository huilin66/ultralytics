"""One-epoch smoke pass for the six two-modality detectors on the merged HMT dataset (v6.2).

Checks that every model builds, initializes from COCO weights, trains and validates before the long runs.

Usage::

    python hmt_mm_smoke.py
    python hmt_mm_smoke.py --arch yolov8x yolo26x
"""

from __future__ import annotations

import argparse

import hmt_common


def main() -> None:
    """Run one epoch per requested architecture on the merged dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", nargs="*", default=None, choices=sorted(hmt_common.ARCHS))
    args = parser.parse_args()
    hmt_common.run_merged(args.arch or list(hmt_common.ARCHS), smoke=True)


if __name__ == "__main__":
    main()
