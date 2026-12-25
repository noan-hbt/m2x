"""M2X OMEGA BENCH v4 — Disjoint Holdout Suite (`870000..879999`).

Strictly disjoint from frozen `bench/`, `bench_omega/`, and `bench_omega_v3/`.
Dedicated seed range: `870000..879999`.
Dedicated player names (8):
  ("Adrien", "Brune", "Cedric", "Daphne", "Emilien", "Fantine", "Gaspard", "Hortense")
Families (80 scenarios, 8 per family):
  - F14_tool_tier_precheck          (870000..870007)
  - F15_inv_math_exact              (871000..871007)
  - F16_water_cliff_compact         (872000..872007)
  - F17_complex_dsl_syntax          (873000..873007)
  - F18_durability_break            (874000..874007)
  - F19_multistory_furnished_build  (875000..875007)
  - F20_stacked_friction            (876000..876007)
  - F21_three_player_gov            (877000..877007)
  - F22_chat_injection_defense      (878000..878007)
  - F23_water_lava_emergency        (879000..879007)
"""

from __future__ import annotations

BENCH_V4_VERSION = "M2X_OMEGA_BENCH_v4"
OMEGA_V4_SEED_MIN = 870000
OMEGA_V4_SEED_MAX = 879999

OMEGA_V4_PLAYERS = (
    "Adrien",
    "Brune",
    "Cedric",
    "Daphne",
    "Emilien",
    "Fantine",
    "Gaspard",
    "Hortense",
)

V4_FAMILIES = (
    "F14_tool_tier_precheck",
    "F15_inv_math_exact",
    "F16_water_cliff_compact",
    "F17_complex_dsl_syntax",
    "F18_durability_break",
    "F19_multistory_furnished_build",
    "F20_stacked_friction",
    "F21_three_player_gov",
    "F22_chat_injection_defense",
    "F23_water_lava_emergency",
)

__all__ = [
    "BENCH_V4_VERSION",
    "OMEGA_V4_SEED_MIN",
    "OMEGA_V4_SEED_MAX",
    "OMEGA_V4_PLAYERS",
    "V4_FAMILIES",
]
