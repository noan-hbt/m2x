"""M2X OMEGA BENCH v3 — Friction-Hardened, State-Grounded, Paired-Bootstrap Evaluator.

Strictly isolated from frozen `bench/` and `bench_omega/`.
Dedicated disjoint seed range for F13_executor_friction: 860000..869999.
"""

from __future__ import annotations

BENCH_V3_VERSION = "M2X_OMEGA_BENCH_v3"
OMEGA_V3_SEED_MIN = 860000
OMEGA_V3_SEED_MAX = 869999
F13_FAMILY = "F13_executor_friction"

from .groundedness import (  # noqa: E402,F401
    GroundednessViolation,
    SMELT_TABLE,
    StateGroundednessAuditor,
    audit_smelt_expect,
    extract_expected_smelt_output,
)
from .friction_wrapper import (  # noqa: E402,F401
    FrictionConfig,
    FrictionWorldWrapper,
    JUNK_ITEMS,
    fill_junk_slots,
    parse_free_slots,
)
from .stats import (  # noqa: E402,F401
    aggregate_v3_results,
    compare_reports,
    paired_bootstrap_ci,
)

__all__ = [
    "BENCH_V3_VERSION",
    "OMEGA_V3_SEED_MIN",
    "OMEGA_V3_SEED_MAX",
    "F13_FAMILY",
    "GroundednessViolation",
    "SMELT_TABLE",
    "StateGroundednessAuditor",
    "audit_smelt_expect",
    "extract_expected_smelt_output",
    "FrictionConfig",
    "FrictionWorldWrapper",
    "JUNK_ITEMS",
    "fill_junk_slots",
    "parse_free_slots",
    "aggregate_v3_results",
    "compare_reports",
    "paired_bootstrap_ci",
]
