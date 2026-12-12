#!/usr/bin/env python3
"""Compatibility entry point for the common-model self-play UI regression."""
from pathlib import Path
import runpy

# A/B are playing roles backed by one model and optimizer. The canonical test
# covers both roles, all game selectors, mixed training, resume and global N.
runpy.run_path(str(Path(__file__).with_name("shared_model_ui_smoke.py")), run_name="__main__")
