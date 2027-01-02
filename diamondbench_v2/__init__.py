"""DiamondBench v2: 1.21.11 live-aligned evaluation-only suite for M2X.

Adds two complementary tracks WITHOUT modifying the frozen `diamondbench_v1/` suite:
  - V2_CORE (120 scenarios): all DiamondBench v1 scenarios wrapped with the canonical
    1.21.11 `<world>mode=... ; dim=... ; biome=... ; mc=1.21.11 ...</world>` header
    (and optional `<mem v=1>`) for exact A/B header-shift isolation.
  - V2_ENDGAME (24 scenarios): 6 new 1.21.11 full-game axes (E01..E06 x L1..L4)
    covering wood->diamond progression, farming/food, enchanting/smithing/gear,
    Nether/bartering, Stronghold/<mem v=1>/End prep, and security/solo autonomy.

Nothing in this package produces training data.
"""
import sys

sys.dont_write_bytecode = True

BENCH_VERSION = "M2X_DIAMONDBENCH_v2"
