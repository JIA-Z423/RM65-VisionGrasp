#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gripper_control.gripper_cli import main_with_default_command


if __name__ == "__main__":
    raise SystemExit(main_with_default_command("close_until_object"))
