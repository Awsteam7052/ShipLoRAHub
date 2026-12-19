#!/root/miniconda3/envs/flux-moe/bin/python
# -*- coding: utf-8 -*-
"""
B6 阶段一：3 折小范围试点。

船型：PassengerFerry（滚装+客舱）、RescueVessels（绞车+艇型）、Dredgers（工程难例）。
结果：/mnt/LData/ShipLoraHub/B6/output/adapt_v003_pilot3/
不过关不上 20 折；过关后用 run_phase1.py 写 adapt_v003。
"""

from __future__ import annotations

import sys
from pathlib import Path

PHASE1_DIR = Path(__file__).resolve().parent
if str(PHASE1_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE1_DIR))

# 复用 run_phase1 的 CLI，强制 --pilot3
from run_phase1 import main as phase1_main  # noqa: E402


def main() -> int:
    if "--pilot3" not in sys.argv:
        sys.argv.insert(1, "--pilot3")
    return phase1_main()


if __name__ == "__main__":
    sys.exit(main())
