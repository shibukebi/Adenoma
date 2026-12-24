#!/usr/bin/env python3
"""Compatibility CLI; component assembly lives in agentflow.runtime.bootstrap."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from adenoma_agent.agentflow.runtime.bootstrap import *  # noqa: F401,F403,E402

if __name__ == "__main__":
    main()
