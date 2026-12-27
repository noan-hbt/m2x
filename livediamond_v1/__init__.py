"""LiveDiamond v1: live benchmark and evaluation suite for M2X on Minecraft 1.21.11.

The package is evaluation-only. It produces scorecards and never produces training data.
It reads the rest of the repository (executor, DSL, cognitive pilot) but writes only inside
its own folder, the output folder chosen by the caller, and temporary server sandboxes.
"""
from __future__ import annotations

__version__ = "1.0.0"
BENCHMARK_NAME = "LiveDiamond"
