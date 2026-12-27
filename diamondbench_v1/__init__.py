"""DiamondBench v1: adversarial evaluation-only suite for the M2X OMEGA DSL agent.

Nothing in this package produces training data.
"""
import sys

# Importing the benchmark must never drop __pycache__ folders next to repository modules.
sys.dont_write_bytecode = True

BENCH_VERSION = "M2X_DIAMONDBENCH_v1"
