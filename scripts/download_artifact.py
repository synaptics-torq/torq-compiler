#!/usr/bin/env python3

import runpy
from pathlib import Path

runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "python/torq/lab/_download_artifact.py"),
    run_name="__main__",
)
