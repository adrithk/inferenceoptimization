"""Air-specific benchmarking and decoding for packed Inkling."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("INKBENCH_HOME", Path(__file__).resolve().parents[2]))
LOCAL = ROOT / ".local"
