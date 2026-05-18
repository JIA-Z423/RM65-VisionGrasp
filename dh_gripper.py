#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gripper_control.dh_gripper import (  # noqa: F401
    DHGripper,
    DHGripperCloseResult,
    DHGripperConfig,
    DHGripperRegisters,
    DHGripperStatus,
    GripperState,
    GripperTransportProtocol,
    InitializationDirection,
    InitState,
    RM65SDKGripperTransport,
)
from gripper_control.gripper_cli import main


if __name__ == "__main__":
    raise SystemExit(main())
