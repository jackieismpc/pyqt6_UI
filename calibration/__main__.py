"""python -m calibration 入口，统一转发到 hkcamera 采集与棋盘格标定 CLI。"""

from .capture import main

if __name__ == "__main__":
    raise SystemExit(main())
