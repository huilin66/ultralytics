"""Train the six x-scale detectors on the HMT cube-projection dataset (v6.2).

Run with ``--smoke`` for a one-epoch pass over the full split before the long runs.

Usage::

    python hmt_single_cube.py --smoke
    python hmt_single_cube.py
    python hmt_single_cube.py --arch yolov8x yolo26x
"""

from __future__ import annotations

import argparse

import hmt_common


def main() -> None:
    """Parse the architecture list and train every requested model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="One epoch over the full split instead of 100.")
    parser.add_argument("--arch", nargs="*", default=None, choices=sorted(hmt_common.ARCHS))
    args = parser.parse_args()
    hmt_common.run_single("cube", args.arch or list(hmt_common.ARCHS), smoke=args.smoke)


if __name__ == "__main__":
    main()
