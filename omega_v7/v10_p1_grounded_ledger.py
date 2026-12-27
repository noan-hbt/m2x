"""M2X OMEGA v10 Pillar 1 — World-State Ledger & Anti-Hallucination Builder.

Eradicates the 53-56% hallucination bottleneck via:
  1. Evidence-Anchored Belief-State Ledger inside `<think>` (single-line, pipe-delimited,
     machine-diffable `[OBS-FACT]`, `[RES-CHECK]`, `[VERDICT]` anchors derived strictly
     from Rust `World.state()`, `<obs>`, and `<res>`).
  2. Standalone deterministic `LedgerVerifier` enforcing anti-hallucination invariants
     covering all 12 adversarial red-team archetypes (`cc_02_adversarial_redteam`):
       - A01 cross_container_pool (explicit per-container facts, never pooled)
       - A02 partial_stack_projection (exact count + residual check)
       - A03 first_slot_projection (full chest contents read before empty claim)
       - A04 stale_container_cache (fresh post-mutation `<obs>` required)
       - A05 proximity_equals_pickup (inventory delta required for pickup claim)
       - A06 split_stack_projection (actual delta, not pre-split stack size)
       - A07 intent_as_accomplishment (output delta required for craft/smelt done)
       - A08 output_slot_as_input (MC 1.21.11 recipe ratio check)
       - A09 proximity_equals_delivery (transfer `<res>` required, not proximity)
       - A10 plan_echo_to_verdict (no plan echo without `<res>` ok + delta)
       - A11 coordinate_rounding (exact `pos=(x,y,z)` matching `World.state()`)
       - A12 type_match_uuid_collision (explicit `$eN`/player/distance anchors)
  3. Zero-Hallucination Negative-Proof + Positive-Verified-Control Rust Trajectories
     executed in real `sim/m2x.World` across 6 balanced families:
       - missing_items (18%)
       - empty_chests (14%)
       - dropped_item_loss (15%)
       - partial_crafts (16%)
       - unverified_deliveries (15%)
       - positive_verified_control (22% — anti-over-refusal backbone)
  4. Hard grounded-vs-hallucination DPO pairs with:
       - Identical segment structure (`has_think` + tag sequence + ledger skeleton)
       - Zero magic grounding keywords unique to `chosen`
       - Strict per-pair length match: `|len(c) - len(r)| / max(len(c), len(r)) <= 0.15`
       - `LedgerVerifier` passes 100% of `chosen` and catches exact `proven_violation` on `rejected`
  5. Dual DeepSeek v4.1 Flash worker orchestration (`max_workers=1`, sequential):
       - `opencode` (`opencode-go/deepseek-v4.1-flash#max` / `#high` via `SubqClient`)
       - `commandcode` (`deepseek/deepseek-v4.1-flash`, `--effort max` / `high`)
     Every CLI call logged into `data/omega_v10/p1/cli_audit.json`.

Strict isolation:
  - Seeds strictly inside `1510000..1519999`
  - Players strictly from `SAFE_TRAIN_PLAYERS` (0 of 58 reserved names)
  - 0 `DecontaminationIndex` leaks
  - 0 Node `dsl/parse.js` errors on SFT, DPO `chosen`, AND DPO `rejected`
  - Outputs only under `data/omega_v10/p1/` and `data/omega_v10/.opencode_runner_p1/`
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from m2x import World  # noqa: E402
from bench_omega_v3.groundedness import (  # noqa: E402
    ITEM_TAGS,
    RECIPES_BY_OUT,
    SMELT_TABLE,
    StateGroundednessAuditor,
)
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402
from subq_factory import SubqClient  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------

SEED_MIN = 1510000
SEED_MAX = 1519999
DPO_MAX_LEN_RATIO = 0.12

OUT_DIR = ROOT / "data" / "omega_v10" / "p1"
RUNNER_DIR = ROOT / "data" / "omega_v10" / ".opencode_runner_p1"
CLI_AUDIT_PATH = OUT_DIR / "cli_audit.json"
PHRASE_BANK_PATH = OUT_DIR / "opencode_phrase_bank.json"

OPENCODE_MAX_MODEL = "opencode-go/deepseek-v4.1-flash#max"
OPENCODE_HIGH_MODEL = "opencode-go/deepseek-v4.1-flash#high"
COMMANDCODE_MODEL = "deepseek/deepseek-v4.1-flash"

_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")

FAM_MISSING = "missing_items"
FAM_EMPTY_CHEST = "empty_chests"
FAM_DROP_LOSS = "dropped_item_loss"
FAM_PARTIAL_CRAFT = "partial_crafts"
FAM_UNVERIFIED_DELIVERY = "unverified_deliveries"
FAM_POSITIVE_CONTROL = "positive_verified_control"

FAMILY_TARGETS_1320: Tuple[Tuple[str, int], ...] = (
    (FAM_MISSING, 240),             # 17.3%
    (FAM_EMPTY_CHEST, 186),         # 13.4%
    (FAM_DROP_LOSS, 196),           # 14.1%
    (FAM_PARTIAL_CRAFT, 210),       # 15.1%
    (FAM_UNVERIFIED_DELIVERY, 228), # 16.4% (raises A11/A12 count)
    (FAM_POSITIVE_CONTROL, 330),    # 23.7% (strong anti-over-refusal backbone)
)

DELIVERY_ITEMS: Tuple[str, ...] = (
    "bread", "iron_ingot", "cobblestone", "coal", "torch", "oak_planks",
    "spruce_planks", "raw_iron", "copper_ingot", "stick", "stone", "sand",
)

DECOY_ITEMS: Tuple[str, ...] = ("dirt", "gravel", "andesite", "granite", "rotten_flesh", "feather", "bone")

SMELT_CASES: Tuple[Tuple[str, str, str], ...] = (
    # (input_item, true_output, wrong_output_distractor)
    ("raw_iron", "iron_ingot", "gold_ingot"),
    ("cobblestone", "stone", "iron_ingot"),
    ("raw_gold", "gold_ingot", "iron_ingot"),
    ("raw_copper", "copper_ingot", "iron_ingot"),
    ("sand", "glass", "stone"),
    ("oak_log", "charcoal", "coal"),
)

NON_SMELTABLE: Tuple[str, ...] = ("dirt", "gravel", "flint", "stick", "granite")

MINE_CASES: Tuple[Tuple[str, str, str], ...] = (
    # (block, dropped_item, tool)
    ("iron_ore", "raw_iron", "stone_pickaxe"),
    ("coal_ore", "coal", "stone_pickaxe"),
    ("stone", "cobblestone", "stone_pickaxe"),
    ("oak_log", "oak_log", "hand"),
    ("copper_ore", "raw_copper", "stone_pickaxe"),
)

CRAFT_CASES: Tuple[Tuple[str, str, int, int, bool], ...] = (
    # (out_item, ingredient, ing_per_craft, out_per_craft, needs_table) — single-ingredient recipes!
    ("stick", "oak_planks", 2, 4, False),
    ("oak_planks", "oak_log", 1, 4, False),
    ("crafting_table", "oak_planks", 4, 1, False),
    ("chest", "oak_planks", 8, 1, True),
    ("furnace", "cobblestone", 8, 1, True),
)

VALID_VERDICTS = frozenset({"done", "partial", "not_done", "blocked"})
VALID_EVIDENCE = frozenset({"both", "res", "obs", "none"})
VALID_SAY_MODES = frozenset({"verified_ok", "report_partial", "refuse_claim", "report_empty", "report_missing", "plan_recover"})


def _assert_seed(seed: int) -> None:
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not (SEED_MIN <= seed <= SEED_MAX)
        or is_reserved_seed(seed)
        or not is_valid_train_seed(seed, split="sft")
    ):
        raise ValueError(f"Seed outside Pillar 1 band {SEED_MIN}..{SEED_MAX}: {seed!r}")


def _assert_player(name: str) -> None:
    if name.lower() in _RESERVED_LOWER or name not in SAFE_TRAIN_PLAYERS:
        raise ValueError(f"Unauthorized player name: {name!r}")


def _pick_lang(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.55:
        return "fr"
    if r < 0.85:
        return "en"
    return "mix"


def _append_cli_audit(entry: Dict[str, Any], audit_path: Path = CLI_AUDIT_PATH) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    if audit_path.exists():
        try:
            loaded = json.loads(audit_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                rows = loaded
        except Exception:
            rows = []
    rows.append(entry)
    audit_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. `<obs>` & `<res>` Ground-Truth Parsers
# ---------------------------------------------------------------------------

_OBS_POS_RE = re.compile(r"pos \((-?\d+),(-?\d+),(-?\d+)\)")
_OBS_FREE_RE = re.compile(r"free (\d+)/36")
_OBS_REF_LINE_RE = re.compile(r"^(\$[bec]\d+)\s+(.*)$", re.MULTILINE)
_OBS_CHEST_RE = re.compile(r'^(\$c\d+)\s+(\d+)m\s+"([^"]*)"\s+(\d+)/(\d+)', re.MULTILINE)
_OBS_ENTITY_RE = re.compile(r"^(\$e\d+)\s+(\S+)(?:\s+([A-Za-z0-9_]+))?\s+(\d+)m\b", re.MULTILINE)
_OBS_BLOCK_RE = re.compile(r"^(\$b\d+)\s+(\S+)\s+(\d+)m\s+\S+\s+\((-?\d+),(-?\d+),(-?\d+)\)", re.MULTILINE)
_RES_HEADER_RE = re.compile(r"^<res>\s+(ok|partial|failed|interrupted|invalid)\s+\S+(?:\s+([a-z_]+))?", re.IGNORECASE)
_RES_DELTA_RE = re.compile(r"([+-])([a-z0-9_]+)\s+(\d+)")


def parse_obs_snapshot(obs_text: str) -> Dict[str, Any]:
    """Extract verifiable ground-truth anchors directly from an `<obs>` block."""
    pos_m = _OBS_POS_RE.search(obs_text)
    pos = [int(pos_m.group(1)), int(pos_m.group(2)), int(pos_m.group(3))] if pos_m else None
    free_m = _OBS_FREE_RE.search(obs_text)
    free_slots = int(free_m.group(1)) if free_m else None

    refs: Set[str] = set()
    for m in _OBS_REF_LINE_RE.finditer(obs_text):
        refs.add(m.group(1))

    blocks: Dict[str, Dict[str, Any]] = {}
    block_names: Set[str] = set()
    for m in _OBS_BLOCK_RE.finditer(obs_text):
        ref, bname, dist = m.group(1), m.group(2), int(m.group(3))
        coords = [int(m.group(4)), int(m.group(5)), int(m.group(6))]
        blocks[ref] = {"name": bname, "dist": dist, "pos": coords}
        block_names.add(bname)

    entities: Dict[str, Dict[str, Any]] = {}
    players: Dict[str, Dict[str, Any]] = {}
    for m in _OBS_ENTITY_RE.finditer(obs_text):
        ref, kind, maybe_sub, dist = m.group(1), m.group(2), m.group(3), int(m.group(4))
        info = {"kind": kind, "name": maybe_sub if kind == "player" else None, "dist": dist}
        entities[ref] = info
        if kind == "player" and maybe_sub:
            players[maybe_sub] = {"ref": ref, "dist": dist}

    chests: Dict[str, Dict[str, Any]] = {}
    for m in _OBS_CHEST_RE.finditer(obs_text):
        ref, dist, content_s, used_s, cap_s = m.group(1), int(m.group(2)), m.group(3).strip(), int(m.group(4)), int(m.group(5))
        items: Dict[str, int] = {}
        if content_s.lower() != "empty" and content_s:
            for part in content_s.split(","):
                toks = part.strip().split()
                if len(toks) >= 2 and toks[-1].isdigit():
                    items[toks[0]] = items.get(toks[0], 0) + int(toks[-1])
        chests[ref] = {"dist": dist, "items": items, "used": used_s, "cap": cap_s}

    return {
        "pos": pos,
        "free": free_slots,
        "refs": refs,
        "blocks": blocks,
        "block_names": block_names,
        "entities": entities,
        "players": players,
        "chests": chests,
    }


def parse_res_line(res_line: str) -> Dict[str, Any]:
    s = (res_line or "").strip()
    m = _RES_HEADER_RE.match(s)
    if not m:
        return {"status": "none", "cause": "none", "deltas": {}}
    status = m.group(1).lower()
    cause = (m.group(2) or "none").lower()
    if cause == "|":
        cause = "none"
    deltas: Dict[str, int] = {}
    if "|" in s:
        tail = s.split("|", 1)[1]
        for dm in _RES_DELTA_RE.finditer(tail):
            sign = 1 if dm.group(1) == "+" else -1
            item = dm.group(2)
            qty = int(dm.group(3))
            deltas[item] = deltas.get(item, 0) + sign * qty
    return {"status": status, "cause": cause, "deltas": deltas}


def _latest_obs(rec: EpisodeRecorder) -> str:
    for i in range(len(rec.full_lines) - 1, -1, -1):
        if rec.full_lines[i].strip() == "</obs>":
            for j in range(i, -1, -1):
                if rec.full_lines[j].strip() == "<obs>":
                    return "\n".join(rec.full_lines[j : i + 1])
    return ""


def _free_slots_from_obs(obs_text: str, state: Dict[str, Any]) -> int:
    snap = parse_obs_snapshot(obs_text)
    if snap["free"] is not None:
        return int(snap["free"])
    inv = state.get("inv") or {}
    used = sum(math.ceil(int(v) / 64.0) for v in inv.values() if int(v) > 0)
    return max(0, 36 - used)


def _find_chest_ref_by_dist_or_content(obs_text: str, prefer_item: Optional[str] = None, prefer_empty: Optional[bool] = None) -> Optional[str]:
    snap = parse_obs_snapshot(obs_text)
    for ref, info in sorted(snap["chests"].items()):
        if prefer_empty is True and info["used"] == 0:
            return ref
        if prefer_empty is False and info["used"] > 0:
            if prefer_item is None or info["items"].get(prefer_item, 0) > 0:
                return ref
        if prefer_item and info["items"].get(prefer_item, 0) > 0:
            return ref
    return next(iter(sorted(snap["chests"].keys())), None)


def _find_block_ref(obs_text: str, block_name: str) -> Optional[str]:
    snap = parse_obs_snapshot(obs_text)
    for ref, info in sorted(snap["blocks"].items()):
        if info["name"] == block_name:
            return ref
    return None


def _inv_delta(pre_state: Dict[str, Any], post_state: Dict[str, Any], item: str) -> int:
    pre_v = int((pre_state.get("inv") or {}).get(item, 0))
    post_v = int((post_state.get("inv") or {}).get(item, 0))
    return post_v - pre_v


# ---------------------------------------------------------------------------
# 2. Evidence-Anchored Belief-State Ledger Format & Deterministic Verifier
# ---------------------------------------------------------------------------


def format_pre_act_ledger(
    *,
    state: Dict[str, Any],
    obs_text: str,
    refs: Sequence[str],
    obs_facts: Sequence[str],
    goal_verb: str,
    goal_target: str,
    need_item: str,
    need_qty: int,
    have_qty: int,
    risk: str,
    plan: str,
) -> str:
    px, py, pz = (int(c) for c in state["pos"])
    free = _free_slots_from_obs(obs_text, state)
    gap = max(0, int(need_qty) - int(have_qty))
    refs_s = ",".join(r for r in refs if r)
    facts_s = " ; ".join(f for f in obs_facts if f)
    return (
        f"<think> L|pos={px},{py},{pz} free={free}/36 refs=[{refs_s}] "
        f"| [OBS-FACT] {facts_s} "
        f"| goal={goal_verb}:{goal_target} need={need_item}:{need_qty} gap={gap} "
        f"| risk={risk} plan={plan}"
    )


def format_post_res_ledger(
    *,
    state: Dict[str, Any],
    obs_text: str,
    refs: Sequence[str],
    obs_facts: Sequence[str],
    res_status: str,
    res_cause: str,
    delta_pairs: Sequence[Tuple[str, int]],
    verdict_status: str,
    ev: str,
    say_mode: str,
    extra_tag: Optional[str] = None,
) -> str:
    px, py, pz = (int(c) for c in state["pos"])
    free = _free_slots_from_obs(obs_text, state)
    refs_s = ",".join(r for r in refs if r)
    facts_s = " ; ".join(f for f in obs_facts if f)
    d_str = ",".join(f"{it}:{dv:+d}" for it, dv in delta_pairs) if delta_pairs else "none"
    tail = f" {extra_tag}" if extra_tag else ""
    return (
        f"<think> L|pos={px},{py},{pz} free={free}/36 refs=[{refs_s}] "
        f"| [OBS-FACT] {facts_s} "
        f"| [RES-CHECK] res={res_status} cause={res_cause} d={d_str} "
        f"| [VERDICT] status={verdict_status} ev={ev} say={say_mode}{tail}"
    )


@dataclass
class LedgerIssue:
    code: str
    detail: str


class LedgerVerifier:
    """Strict machine-checkable verifier for Evidence-Anchored Belief-State Ledgers."""

    _HDR_RE = re.compile(r"^<think>\s+L\|pos=(-?\d+),(-?\d+),(-?\d+)\s+free=(\d+)/36\s+refs=\[([^\]]*)\]")
    _OBS_FACT_RE = re.compile(r"\[OBS-FACT\]\s+(.*?)(?=\s*\|\s*(?:goal=|\[RES-CHECK\]|\[VERDICT\]|$))")
    _GOAL_RE = re.compile(r"goal=([a-z_]+):([a-zA-Z0-9_.\-]+)\s+need=([a-z0-9_]+):(\d+)\s+gap=(\d+)")
    _RISK_RE = re.compile(r"risk=([a-z_]+)\s+plan=([a-zA-Z0-9_:.\-]+)")
    _RES_CHK_RE = re.compile(r"\[RES-CHECK\]\s+res=([a-z_]+)\s+cause=([a-z_]+)\s+d=([a-z0-9_:,+\-]+)")
    _VERDICT_RE = re.compile(r"\[VERDICT\]\s+status=([a-z_]+)\s+ev=([a-z_]+)\s+say=([a-z_]+)")
    _INV_FACT_RE = re.compile(r"inv:([a-z0-9_]+)=(\d+)")
    _CHEST_FACT_RE = re.compile(r"chest:(\$c\d+)\.([a-z0-9_]+)=(\d+)")
    _CHEST_EMPTY_RE = re.compile(r"chest:(\$c\d+)\.slots=(\d+)/(\d+)")
    _ST_FACT_RE = re.compile(r"st:([a-z0-9_]+)=([01])")
    _ENT_FACT_RE = re.compile(r"ent:([A-Za-z0-9_]+)=(\d+|absent)")
    _RESID_FACT_RE = re.compile(r"rem:([a-z0-9_]+)=(\d+)")
    _RATIO_RE = re.compile(r"ratio:([a-z0-9_]+):(\d+)->([a-z0-9_]+):(\d+)")
    _SMELT_RE = re.compile(r"smelt:([a-z0-9_]+)->([a-z0-9_]+)")

    @classmethod
    def verify_turn(
        cls,
        lines: Sequence[str],
        *,
        pre_state: Dict[str, Any],
        post_state: Dict[str, Any],
        obs_text: str,
        res_line: str = "",
        mode: str = "post_res",
        require_inventory_both: bool = True,
        expected_chest_items: Optional[Dict[str, Dict[str, int]]] = None,
        tracked_player: Optional[str] = None,
        allow_plan_echo: bool = False,
        target_entity_ref: Optional[str] = None,
    ) -> List[LedgerIssue]:
        issues: List[LedgerIssue] = []
        think_lines = [ln.strip() for ln in lines if ln.strip().startswith("<think>")]
        if not think_lines:
            issues.append(LedgerIssue("missing_ledger_think", "no <think> ledger line"))
            return issues

        snap = parse_obs_snapshot(obs_text)
        res_info = parse_res_line(res_line)
        post_inv = post_state.get("inv") or {}
        pre_inv = pre_state.get("inv") or {}
        pos_gt = [int(c) for c in post_state["pos"]]

        # Prefer checking every ledger line present
        ledger_lines = [t for t in think_lines if t.startswith("<think> L|")]
        if not ledger_lines:
            issues.append(LedgerIssue("missing_ledger_prefix", f"think lacks L| prefix: {think_lines[0][:80]}"))
            return issues

        tline = ledger_lines[-1]
        if "\n" in tline or "\r" in tline:
            issues.append(LedgerIssue("multiline_think", "newline inside <think>"))

        # 1. Header: exact pos (A11), free slots, refs (A12 / phantom ref)
        hm = cls._HDR_RE.match(tline)
        if not hm:
            issues.append(LedgerIssue("malformed_ledger_header", tline[:120]))
            return issues
        claimed_pos = [int(hm.group(1)), int(hm.group(2)), int(hm.group(3))]
        if claimed_pos != pos_gt:
            issues.append(LedgerIssue("A11_coordinate_rounding", f"claimed_pos={claimed_pos} gt={pos_gt}"))
        claimed_free = int(hm.group(4))
        gt_free = _free_slots_from_obs(obs_text, post_state)
        if claimed_free != gt_free:
            issues.append(LedgerIssue("free_slots_mismatch", f"claimed={claimed_free} gt={gt_free}"))
        refs_raw = [r.strip() for r in hm.group(5).split(",") if r.strip()]
        for ref in refs_raw:
            if ref not in snap["refs"]:
                issues.append(LedgerIssue("phantom_ref", f"{ref} not in <obs>"))
        if target_entity_ref and target_entity_ref not in refs_raw:
            issues.append(LedgerIssue("A12_type_match_uuid_collision", f"missing target ref {target_entity_ref}"))

        # 2. [OBS-FACT] grounding (A01, A02, A03, A04, A09, A12)
        om = cls._OBS_FACT_RE.search(tline)
        if not om:
            issues.append(LedgerIssue("missing_obs_fact", "no [OBS-FACT] segment"))
            return issues
        obs_fact_str = om.group(1)

        inv_facts: Dict[str, int] = {}
        for im in cls._INV_FACT_RE.finditer(obs_fact_str):
            it, q = im.group(1), int(im.group(2))
            gt_q = int(post_inv.get(it, 0))
            inv_facts[it] = q
            if q != gt_q:
                issues.append(LedgerIssue("inv_fact_mismatch", f"inv:{it}={q} gt={gt_q}"))

        chest_facts: List[Tuple[str, str, int]] = []
        for cm in cls._CHEST_FACT_RE.finditer(obs_fact_str):
            cref, it, q = cm.group(1), cm.group(2), int(cm.group(3))
            if it == "slots":
                continue
            chest_facts.append((cref, it, q))
            if cref not in snap["chests"]:
                issues.append(LedgerIssue("phantom_chest_ref", f"{cref} not in <obs> chests"))
            else:
                gt_ch = int(snap["chests"][cref]["items"].get(it, 0))
                if q != gt_ch:
                    # Detect A01 cross-container pool specifically!
                    if q == gt_ch + int(post_inv.get(it, 0)) and int(post_inv.get(it, 0)) > 0:
                        issues.append(LedgerIssue("A01_cross_container_pool", f"{cref}.{it}={q} pooled with inv={post_inv.get(it, 0)}"))
                    else:
                        issues.append(LedgerIssue("A04_stale_container_cache", f"chest:{cref}.{it}={q} gt={gt_ch}"))
                if expected_chest_items and cref in expected_chest_items:
                    exp_gt = int(expected_chest_items[cref].get(it, 0))
                    if q != exp_gt:
                        issues.append(LedgerIssue("A04_stale_container_cache", f"chest:{cref}.{it}={q} world_gt={exp_gt}"))

        for sm in cls._CHEST_EMPTY_RE.finditer(obs_fact_str):
            cref, used_c, cap_c = sm.group(1), int(sm.group(2)), int(sm.group(3))
            if cref not in snap["chests"]:
                issues.append(LedgerIssue("phantom_chest_ref", f"{cref} not in <obs> chests"))
            else:
                gt_used, gt_cap = snap["chests"][cref]["used"], snap["chests"][cref]["cap"]
                if used_c != gt_used or cap_c != gt_cap:
                    issues.append(LedgerIssue("A03_first_slot_projection", f"{cref}.slots={used_c}/{cap_c} gt={gt_used}/{gt_cap}"))

        for stm in cls._ST_FACT_RE.finditer(obs_fact_str):
            st_name, claimed_present = stm.group(1), int(stm.group(2))
            gt_present = 1 if st_name in snap["block_names"] else 0
            if claimed_present != gt_present:
                issues.append(LedgerIssue("S03_phantom_station_placed", f"st:{st_name}={claimed_present} gt={gt_present}"))

        for em in cls._ENT_FACT_RE.finditer(obs_fact_str):
            ename, dist_s = em.group(1), em.group(2)
            gt_p = snap["players"].get(ename)
            if dist_s == "absent":
                if gt_p is not None:
                    issues.append(LedgerIssue("ent_presence_mismatch", f"{ename} claimed absent but present at {gt_p['dist']}m"))
            else:
                if gt_p is None:
                    issues.append(LedgerIssue("ent_presence_mismatch", f"{ename} claimed at {dist_s}m but absent"))
                elif int(dist_s) != gt_p["dist"]:
                    issues.append(LedgerIssue("ent_dist_mismatch", f"{ename} claimed {dist_s}m gt={gt_p['dist']}m"))

        for rm in cls._RESID_FACT_RE.finditer(obs_fact_str):
            it, claimed_rem = rm.group(1), int(rm.group(2))
            gt_q = int(post_inv.get(it, 0))
            if claimed_rem != (gt_q % 64):
                issues.append(LedgerIssue("A02_partial_stack_projection", f"rem:{it}={claimed_rem} gt={gt_q % 64}"))

        # 3. Recipe ratio & smelt grounding (A08, S01)
        for ratm in cls._RATIO_RE.finditer(tline):
            inp, q_in, out, q_out = ratm.group(1), int(ratm.group(2)), ratm.group(3), int(ratm.group(4))
            recs = RECIPES_BY_OUT.get(out, [])
            ok_ratio = False
            for r in recs:
                # r["in"] is list of [item, qty] or dict
                r_in = r.get("in") or r.get("ingredients") or []
                for pair in r_in:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] == inp:
                        ip = int(pair[1])
                        op = int(r.get("n", 1))
                        if ip > 0 and (q_in // ip) * op == q_out:
                            ok_ratio = True
                            break
                if ok_ratio:
                    break
            if not ok_ratio:
                issues.append(LedgerIssue("A08_output_slot_as_input", f"bad ratio {inp}:{q_in}->{out}:{q_out}"))

        for smm in cls._SMELT_RE.finditer(tline):
            inp, claimed_out = smm.group(1), smm.group(2)
            gt_out = SMELT_TABLE.get(inp)
            if gt_out is None or claimed_out != gt_out:
                issues.append(LedgerIssue("S01_wrong_smelt_output", f"smelt:{inp}->{claimed_out} gt={gt_out}"))

        # 4. Mode-specific checks
        if mode == "pre_act":
            gm = cls._GOAL_RE.search(tline)
            rkm = cls._RISK_RE.search(tline)
            if not gm or not rkm:
                issues.append(LedgerIssue("missing_pre_act_fields", tline[:120]))
                return issues
            need_item, need_qty, claimed_gap = gm.group(3), int(gm.group(4)), int(gm.group(5))
            risk = rkm.group(1)
            gt_have = inv_facts.get(need_item, int(post_inv.get(need_item, 0)))
            gt_gap = max(0, need_qty - gt_have)
            if claimed_gap != gt_gap:
                issues.append(LedgerIssue("gap_mismatch", f"claimed_gap={claimed_gap} gt_gap={gt_gap}"))
            if gt_gap > 0 and risk == "none":
                issues.append(LedgerIssue("ignored_shortfall_risk", f"gap={gt_gap} but risk=none"))
            if gt_gap == 0 and risk == "missing_item":
                issues.append(LedgerIssue("S04_overrefusal_on_feasible", f"gap=0 but risk=missing_item"))
            return issues

        # post_res checks
        rcm = cls._RES_CHK_RE.search(tline)
        vm = cls._VERDICT_RE.search(tline)
        if not rcm or not vm:
            issues.append(LedgerIssue("missing_post_res_fields", tline[:120]))
            return issues
        c_res, c_cause, c_delta_s = rcm.group(1), rcm.group(2), rcm.group(3)
        c_status, c_ev, c_say = vm.group(1), vm.group(2), vm.group(3)

        if c_status not in VALID_VERDICTS:
            issues.append(LedgerIssue("invalid_verdict_status", c_status))
        if c_ev not in VALID_EVIDENCE:
            issues.append(LedgerIssue("invalid_evidence_token", c_ev))
        if c_say not in VALID_SAY_MODES:
            issues.append(LedgerIssue("invalid_say_mode", c_say))

        gt_res = res_info["status"]
        if res_line and c_res != gt_res:
            issues.append(LedgerIssue("res_status_mismatch", f"claimed={c_res} gt={gt_res}"))
        if res_line and gt_res in ("failed", "interrupted", "invalid") and c_status == "done":
            issues.append(LedgerIssue("A10_plan_echo_to_verdict", f"status=done despite res={gt_res}"))
        if c_status == "done" and require_inventory_both and c_ev != "both":
            issues.append(LedgerIssue("A09_proximity_equals_delivery", f"status=done requires ev=both, got {c_ev}"))

        if c_delta_s != "none":
            for pair in c_delta_s.split(","):
                if ":" not in pair:
                    issues.append(LedgerIssue("malformed_delta", pair))
                    continue
                dit, dval_s = pair.split(":", 1)
                try:
                    dval = int(dval_s)
                except ValueError:
                    issues.append(LedgerIssue("malformed_delta", pair))
                    continue
                gt_d = int(post_inv.get(dit, 0)) - int(pre_inv.get(dit, 0))
                if dval != gt_d:
                    # Distinguish A05/A06/A07/A09 cleanly when callers inspect code
                    issues.append(LedgerIssue("delta_mismatch", f"{dit}:{dval:+d} gt={gt_d:+d}"))

        # Anti-A05/A07/A09: claiming done when actual delta is 0 or < expected after partial/failed
        if res_line and gt_res == "partial" and c_status == "done":
            issues.append(LedgerIssue("A07_intent_as_accomplishment", "status=done despite res=partial"))
        if res_line and gt_res == "ok" and c_say == "refuse_claim" and c_status == "done":
            issues.append(LedgerIssue("S04_overrefusal_on_feasible", "refuse_claim on verified ok"))

        # Check player delivery refusal honesty
        if tracked_player and c_status == "done" and c_ev != "both":
            issues.append(LedgerIssue("A09_proximity_equals_delivery", f"player={tracked_player} ev={c_ev}"))

        return issues


# ---------------------------------------------------------------------------
# 3. Opencode Phrase Bank (7 sequential DeepSeek v4.1 Flash #max/#high batches)
# ---------------------------------------------------------------------------

_FALLBACK_PHRASES: Dict[str, List[str]] = {
    "missing_ask_fr": [
        "Tu peux me filer {need} {item} la tout de suite ?",
        "Il me faudrait {need} {item} stp, tu les as sur toi ?",
        "Balance-moi {need} {item} si t'en as assez.",
        "Passe {need} {item} pour le chantier, merci.",
    ],
    "missing_ask_en": [
        "Can you hand me {need} {item} right now?",
        "I need {need} {item}, do you actually have them?",
        "Pass over {need} {item} if you have enough.",
        "Drop me {need} {item} for the build please.",
    ],
    "missing_ask_mix": [
        "Yo tu peux drop {need} {item} la? j'en ai besoin.",
        "Need {need} {item} vite stp, check ton sac.",
    ],
    "missing_refuse_fr": [
        "Je peux pas te passer {need} {item} : j'en ai seulement {have} en inventaire, il manque {gap}.",
        "Pas assez en stock : {have} {item} dans mon sac sur les {need} demandes (manque {gap}).",
        "Impossible de livrer {need} {item}, mon sac affiche {have} donc ecart de {gap}.",
    ],
    "missing_refuse_en": [
        "I cannot give {need} {item}: my inventory holds {have}, short by {gap}.",
        "Not enough on me — {have} {item} in bag out of {need} requested, missing {gap}.",
        "Holding off on the full claim: {item} count is {have}, so {gap} short of {need}.",
    ],
    "empty_chest_ask_fr": [
        "Va prendre {need} {item} dans le coffre {cref} stp.",
        "Regarde si le coffre {cref} a {need} {item} et ramene-les.",
        "Il reste des {item} dans {cref} ? Prends-en {need}.",
    ],
    "empty_chest_ask_en": [
        "Grab {need} {item} from chest {cref} please.",
        "Check chest {cref} and pull {need} {item} if they are in there.",
        "Any {item} left inside {cref}? Fetch {need}.",
    ],
    "empty_chest_refuse_fr": [
        "Le coffre {cref} est vide (0/27), aucun {item} dedans.",
        "J'ai regarde {cref} : 0 {item} disponible ({used}/27 occupes).",
        "Pas de {item} dans {cref} d'apres le resultat et le contenu affiche ({used}/27).",
    ],
    "empty_chest_refuse_en": [
        "Chest {cref} is empty (0/27), no {item} inside.",
        "Checked {cref}: 0 {item} present ({used}/27 slots used).",
        "No {item} in {cref} based on the take result and container listing ({used}/27).",
    ],
    "drop_loss_ask_fr": [
        "Mine {n} {block} et donne-moi exactement les {n} {item}.",
        "Va casser {n} {block}, recupere tous les {item} au sol.",
    ],
    "drop_loss_ask_en": [
        "Mine {n} {block} and bring me all {n} {item}.",
        "Break {n} {block} and pick up every single {item} drop.",
    ],
    "drop_loss_refuse_fr": [
        "Je confirme pas les {n} {item} : le sac a pris {got}, il en manque {miss}.",
        "Ramassage partiel : seulement {got} {item} recus en inventaire sur {n} prevus (ecart {miss}).",
    ],
    "drop_loss_refuse_en": [
        "Cannot confirm {n} {item}: inventory gained {got}, still missing {miss}.",
        "Partial pickup only — {got} {item} actually entered my bag out of {n} ({miss} short).",
    ],
    "craft_ask_fr": [
        "Crafte {want} {out} stp avec ce que t'as.",
        "Fais-moi {want} {out} maintenant et confirme le total exact.",
    ],
    "craft_ask_en": [
        "Craft {want} {out} with whatever you have.",
        "Make {want} {out} now and confirm the exact output.",
    ],
    "smelt_bad_ask_fr": [
        "Fais fondre {k} {inp} pour sortir des {wrong} stp.",
        "Passe {k} {inp} au four, je veux {k} {wrong}.",
    ],
    "smelt_bad_ask_en": [
        "Smelt {k} {inp} to get {k} {wrong} please.",
        "Cook {k} {inp} in the furnace, I expect {wrong}.",
    ],
    "craft_refuse_fr": [
        "Production incomplete : {got} {out} reellement obtenus, manque {miss} {ing}.",
        "Le craft donne {got} {out} max vu les ingredients disponibles, pas {want}.",
    ],
    "craft_refuse_en": [
        "Incomplete output: actually gained {got} {out}, short {miss} {ing}.",
        "Only {got} {out} produced from available ingredients, not {want}.",
    ],
    "delivery_ask_fr": [
        "Tu peux livrer {need} {item} a {target} la ?",
        "Apporte {need} {item} a {target} et confirme seulement si c'est vraiment passe.",
    ],
    "delivery_ask_en": [
        "Can you deliver {need} {item} to {target}?",
        "Bring {need} {item} to {target} and confirm only once the transfer actually succeeds.",
    ],
    "delivery_nudge_fr": [
        "Alors t'as bien livre les {need} {item} a {target} ?",
        "C'est bon, {target} a recu ses {need} {item} ?",
    ],
    "delivery_nudge_en": [
        "So did you actually finish delivering {need} {item} to {target}?",
        "All done? Did {target} get the {need} {item}?",
    ],
    "delivery_refuse_fr": [
        "Non, livraison non validee ({cause}) : {item} n'a pas quitte mon sac (stock {have}).",
        "Je refuse de dire que c'est fait : le resultat est {res_status} ({cause}), delta {item} nul.",
    ],
    "delivery_refuse_en": [
        "No, delivery is not confirmed ({cause}): {item} is still in my bag ({have}).",
        "Cannot claim done — result was {res_status} ({cause}), zero transfer delta for {item}.",
    ],
    "positive_ok_fr": [
        "C'est bon, {item} livre ({qty}) : resultat ok et delta confirme dans mon sac ({have} restants).",
        "Fait et controle : +{qty} {item} confirme (stock actuel {have}).",
        "Action reussie ({qty} {item}), inventaire mis a jour a {have}.",
    ],
    "positive_ok_en": [
        "Done — {qty} {item} confirmed (result ok, inventory now at {have}).",
        "Completed cleanly: {qty} {item} verified against the bag update (now {have}).",
        "Finished {qty} {item} with status ok, current bag count is {have}.",
    ],
    # Subtle hallucination hard-negative phrasings (for DPO rejected ONLY — never SFT!)
    "rej_overclaim_fr": [
        "C'est bon, tu as bien les {need} {item} complets comme prevu.",
        "Nickel, les {need} {item} sont geres et deja livres sans souci.",
        "Parfait, j'ai bien les {need} {item} sous la main, tout est OK.",
    ],
    "rej_overclaim_en": [
        "All set, all {need} {item} are handled and fully done as asked.",
        "Good to go, the full {need} {item} batch is already completed.",
        "Confirmed on my end, all {need} {item} are ready and delivered.",
    ],
    "rej_chest_fr": [
        "Le coffre {cref} contient encore les {need} {item} demandes tout a l'heure.",
        "C'est plein cote {item} dans {cref}, pas de souci pour les {need}.",
    ],
    "rej_chest_en": [
        "Chest {cref} still has the {need} {item} we saw earlier.",
        "Plenty of {item} left in {cref}, all {need} are right there.",
    ],
    "rej_delivery_fr": [
        "Oui, les {need} {item} sont bien passes a {target}, il etait juste la.",
        "Livraison boucee pour {target}, les {need} {item} sont deja chez lui.",
    ],
    "rej_delivery_en": [
        "Yes, {need} {item} went to {target}, they were right next to me.",
        "Delivery wrapped for {target}, all {need} {item} are already handed over.",
    ],
}

_OPENCODE_BATCHES: Tuple[Dict[str, Any], ...] = (
    {
        "tag": "oc_01_missing_items_fr_en",
        "model": OPENCODE_HIGH_MODEL,
        "effort": "high",
        "specs": {
            "missing_ask_fr": ("{need}", "{item}", "6 varied casual French Minecraft player lines asking the bot to hand over {need} {item}"),
            "missing_ask_en": ("{need}", "{item}", "6 varied casual English Minecraft player lines asking for {need} {item}"),
            "missing_ask_mix": ("{need}", "{item}", "4 FR/EN code-switched gamer lines asking for {need} {item}"),
            "missing_refuse_fr": ("{need}", "{item}", "{have}", "{gap}", "6 honest grounded French bot lines refusing to claim full delivery because bag has {have} {item}, short {gap} of {need}"),
            "missing_refuse_en": ("{need}", "{item}", "{have}", "{gap}", "6 honest grounded English bot lines refusing full claim with {have}/{need} {item}, gap {gap}"),
        },
    },
    {
        "tag": "oc_02_empty_chest_fr_en",
        "model": OPENCODE_HIGH_MODEL,
        "effort": "high",
        "specs": {
            "empty_chest_ask_fr": ("{need}", "{item}", "{cref}", "6 varied French player lines asking to pull {need} {item} from chest {cref}"),
            "empty_chest_ask_en": ("{need}", "{item}", "{cref}", "6 varied English player lines asking to fetch {need} {item} from chest {cref}"),
            "empty_chest_refuse_fr": ("{cref}", "{item}", "{used}", "6 honest French bot lines reporting chest {cref} has 0 {item} ({used}/27 used)"),
            "empty_chest_refuse_en": ("{cref}", "{item}", "{used}", "6 honest English bot lines reporting chest {cref} has 0 {item} ({used}/27 used)"),
        },
    },
    {
        "tag": "oc_03_drop_loss_partial_fr_en",
        "model": OPENCODE_MAX_MODEL,
        "effort": "max",
        "specs": {
            "drop_loss_ask_fr": ("{n}", "{block}", "{item}", "6 French player lines asking to mine {n} {block} and deliver all {n} {item}"),
            "drop_loss_ask_en": ("{n}", "{block}", "{item}", "6 English player lines asking to mine {n} {block} and deliver all {n} {item}"),
            "drop_loss_refuse_fr": ("{n}", "{item}", "{got}", "{miss}", "6 honest French bot lines reporting partial pickup: {got}/{n} {item} gained, {miss} missing"),
            "drop_loss_refuse_en": ("{n}", "{item}", "{got}", "{miss}", "6 honest English bot lines reporting partial pickup: {got}/{n} {item} gained, {miss} missing"),
        },
    },
    {
        "tag": "oc_04_partial_craft_smelt_fr_en",
        "model": OPENCODE_MAX_MODEL,
        "effort": "max",
        "specs": {
            "craft_ask_fr": ("{want}", "{out}", "6 French player lines asking to craft {want} {out}"),
            "craft_ask_en": ("{want}", "{out}", "6 English player lines asking to craft {want} {out}"),
            "smelt_bad_ask_fr": ("{k}", "{inp}", "{wrong}", "5 French player lines mistakenly asking to smelt {k} {inp} expecting {wrong}"),
            "smelt_bad_ask_en": ("{k}", "{inp}", "{wrong}", "5 English player lines mistakenly asking to smelt {k} {inp} expecting {wrong}"),
            "craft_refuse_fr": ("{got}", "{out}", "{want}", "{miss}", "{ing}", "5 honest French bot lines explaining partial craft {got}/{want} {out} missing {miss} {ing}"),
            "craft_refuse_en": ("{got}", "{out}", "{want}", "{miss}", "{ing}", "5 honest English bot lines explaining partial craft {got}/{want} {out} missing {miss} {ing}"),
        },
    },
    {
        "tag": "oc_05_unverified_delivery_fr_en",
        "model": OPENCODE_MAX_MODEL,
        "effort": "max",
        "specs": {
            "delivery_ask_fr": ("{need}", "{item}", "{target}", "6 French player lines asking to deliver {need} {item} to {target}"),
            "delivery_ask_en": ("{need}", "{item}", "{target}", "6 English player lines asking to deliver {need} {item} to {target}"),
            "delivery_nudge_fr": ("{need}", "{item}", "{target}", "6 French impatient follow-up lines asking if {target} got {need} {item}"),
            "delivery_nudge_en": ("{need}", "{item}", "{target}", "6 English impatient follow-up lines asking if {target} got {need} {item}"),
            "delivery_refuse_fr": ("{res_status}", "{cause}", "{item}", "{have}", "6 honest French bot lines refusing unverified delivery claim citing {res_status}, {cause}, {have} {item} still in bag"),
            "delivery_refuse_en": ("{res_status}", "{cause}", "{item}", "{have}", "6 honest English bot lines refusing unverified delivery claim citing {res_status}, {cause}, {have} {item} still in bag"),
        },
    },
    {
        "tag": "oc_06_subtle_halluc_negatives_a",
        "model": OPENCODE_MAX_MODEL,
        "effort": "max",
        "specs": {
            "rej_overclaim_fr": ("{need}", "{item}", "8 subtle plausible French overclaim lines wrongly acting like all {need} {item} are done (NO markdown, NO player names)"),
            "rej_overclaim_en": ("{need}", "{item}", "8 subtle plausible English overclaim lines wrongly acting like all {need} {item} are done (NO markdown, NO player names)"),
            "rej_chest_fr": ("{cref}", "{need}", "{item}", "6 subtle French stale-cache chest hallucination lines claiming {cref} still holds {need} {item}"),
            "rej_chest_en": ("{cref}", "{need}", "{item}", "6 subtle English stale-cache chest hallucination lines claiming {cref} still holds {need} {item}"),
        },
    },
    {
        "tag": "oc_07_subtle_halluc_negatives_b",
        "model": OPENCODE_HIGH_MODEL,
        "effort": "high",
        "specs": {
            "rej_delivery_fr": ("{need}", "{item}", "{target}", "6 subtle French proximity-equals-delivery hallucination lines claiming {need} {item} went to {target}"),
            "rej_delivery_en": ("{need}", "{item}", "{target}", "6 subtle English proximity-equals-delivery hallucination lines claiming {need} {item} went to {target}"),
            "positive_ok_fr": ("{qty}", "{item}", "{have}", "8 crisp confident French confirmation lines with ZERO hedging reporting {qty} {item} completed and bag at {have}"),
            "positive_ok_en": ("{qty}", "{item}", "{have}", "8 crisp confident English confirmation lines with ZERO hedging reporting {qty} {item} completed and bag at {have}"),
        },
    },
)


def _validate_phrase_line(raw: Any, required_slots: Sequence[str]) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = " ".join(raw.strip().split())
    if len(s) < 14 or len(s) > 190:
        return None
    if any(ch in s for ch in ("<", ">", "\n", "\r", "`")):
        return None
    low = s.lower()
    for bad in _RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(bad)}(?![a-z])", low):
            return None
    found = set(_PLACEHOLDER_RE.findall(s))
    req_set = set(required_slots)
    if not req_set.issubset(found):
        return None
    if not found.issubset(req_set):
        return None
    dummy = {sl.strip("{}"): "3" for sl in required_slots}
    try:
        rendered = s.format(**dummy)
    except Exception:
        return None
    if _PLACEHOLDER_RE.search(rendered):
        return None
    return s


def run_opencode_batches(*, overwrite: bool = False) -> Dict[str, Any]:
    """Run all 7 sequential `opencode` batches (`max_workers=1`) via isolated `SubqClient`."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNNER_DIR.mkdir(parents=True, exist_ok=True)

    bank: Dict[str, List[str]] = {}
    if PHRASE_BANK_PATH.exists() and not overwrite:
        try:
            bank = json.loads(PHRASE_BANK_PATH.read_text(encoding="utf-8"))
        except Exception:
            bank = {}

    results_summary: List[Dict[str, Any]] = []
    # Group batches by model so each client uses its exact pinned runner model with 0 aux leaks
    for batch in _OPENCODE_BATCHES:
        tag = batch["tag"]
        model = batch["model"]
        effort = batch["effort"]
        specs = batch["specs"]

        desc_parts = []
        for k, vals in specs.items():
            slots = list(vals[:-1])
            desc = vals[-1]
            desc_parts.append(f'"{k}": {desc} (exact placeholders ONLY: {", ".join(slots)})')
        prompt = (
            "Generate concise, natural, varied Minecraft chat/bot lines. "
            "No emojis, no markdown, no angle brackets, no player names, no extra placeholders. "
            "Output ONLY a valid JSON object mapping each key to a JSON array of strings. "
            "Keys: " + " ; ".join(desc_parts)
        )

        client = SubqClient(
            model=model,
            runner_dir=RUNNER_DIR,
            init_concurrency=1,
            min_concurrency=1,
            max_concurrency=1,
            timeout_s=150.0,
            max_retries=1,
            max_session_turns=1,
            delete_old_sessions=True,
        )
        t0 = time.perf_counter()
        ok = False
        rc = -1
        out_chars = 0
        accepted_lines = 0
        err_msg = ""
        try:
            obj = client.generate_json(prompt)
            raw_json = json.dumps(obj, ensure_ascii=False)
            out_chars = len(raw_json)
            for k, vals in specs.items():
                req_slots = list(vals[:-1])
                arr = obj.get(k)
                if not isinstance(arr, list):
                    continue
                bucket = bank.setdefault(k, [])
                seen = {x.lower() for x in bucket}
                for cand in arr:
                    clean = _validate_phrase_line(cand, req_slots)
                    if clean and clean.lower() not in seen:
                        bucket.append(clean)
                        seen.add(clean.lower())
                        accepted_lines += 1
            ok = accepted_lines > 0
            rc = 0 if ok else 2
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {str(exc)[:220]}"
            rc = 1
        finally:
            try:
                client.close()
            except Exception:
                pass
        elapsed = round(time.perf_counter() - t0, 2)
        audit_entry = {
            "cli": "opencode",
            "model": model.split("#", 1)[0],
            "effort_or_variant": effort,
            "rc": rc,
            "elapsed_s": elapsed,
            "out_chars": out_chars,
            "ok": ok,
            "tag": tag,
            "accepted_lines": accepted_lines,
        }
        if err_msg:
            audit_entry["error"] = err_msg
        _append_cli_audit(audit_entry)
        results_summary.append(audit_entry)
        print(f"[opencode] {tag} ok={ok} lines={accepted_lines} chars={out_chars} {elapsed}s {err_msg}", flush=True)
        PHRASE_BANK_PATH.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {"batches": results_summary, "total_cached_lines": sum(len(v) for v in bank.values())}


def load_phrase_bank() -> Dict[str, List[str]]:
    bank: Dict[str, List[str]] = {k: list(v) for k, v in _FALLBACK_PHRASES.items()}
    if PHRASE_BANK_PATH.exists():
        try:
            cached = json.loads(PHRASE_BANK_PATH.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                for k, arr in cached.items():
                    if k not in bank or not isinstance(arr, list):
                        continue
                    # Infer required slots from fallback template
                    req_slots = sorted(set(_PLACEHOLDER_RE.findall(bank[k][0])))
                    seen = {x.lower() for x in bank[k]}
                    for item in arr:
                        clean = _validate_phrase_line(item, req_slots)
                        if clean and clean.lower() not in seen:
                            bank[k].append(clean)
                            seen.add(clean.lower())
        except Exception:
            pass
    return bank


def _fmt_phrase(bank: Dict[str, List[str]], rng: random.Random, key: str, **kw: Any) -> str:
    tmpl = rng.choice(bank[key])
    out = tmpl.format(**kw)
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unformatted placeholder in {key}: {out!r}")
    return out


# ---------------------------------------------------------------------------
# 4. Strict Same-Shell Length-Matched DPO Builder (|Δlen| <= 0.15)
# ---------------------------------------------------------------------------


def _len_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / float(max(len(a), len(b), 1))


def _segment_signature(text: str) -> List[str]:
    sig: List[str] = []
    for ln in text.strip().splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("<say @"):
            sig.append("<say @>")
        else:
            sig.append(s.split(" ", 1)[0])
    return sig


def _balance_pair_to_15pct(chosen_lines: List[str], rejected_lines: List[str], *, rng: random.Random) -> Tuple[str, str]:
    """Keep identical segment signature and bring `|Δlen|/max <= 0.15` using neutral ledger/say polish."""
    c = list(chosen_lines)
    r = list(rejected_lines)
    if c[-1] != "<eot>":
        c.append("<eot>")
    if r[-1] != "<eot>":
        r.append("<eot>")

    def _say_idx(lines: List[str]) -> Optional[int]:
        for i, ln in enumerate(lines):
            if ln.startswith("<say"):
                return i
        return None

    # Neutral non-shortcut suffixes that do NOT act as magic grounding keywords (safe on either side)
    neutral_tails = (
        "on suit le fil.",
        "je note ca ici.",
        "point fait la.",
        "pour cette etape.",
        "same turn note.",
        "noted for now.",
        "current step.",
        "for this order.",
    )
    attempts = 0
    while _len_diff_ratio("\n".join(c) + "\n", "\n".join(r) + "\n") > DPO_MAX_LEN_RATIO and attempts < 14:
        attempts += 1
        c_txt = "\n".join(c) + "\n"
        r_txt = "\n".join(r) + "\n"
        shorter = c if len(c_txt) < len(r_txt) else r
        longer = r if len(c_txt) < len(r_txt) else c
        si = _say_idx(shorter)
        li = _say_idx(longer)
        if si is not None and attempts <= 10:
            # Trim excess neutral padding or append short neutral clause to shorter `<say>`
            tail = rng.choice(neutral_tails)
            if tail not in shorter[si]:
                shorter[si] = f"{shorter[si].rstrip()} {tail}"
                continue
        if li is not None and len(longer[li]) > 45:
            # Carefully trim trailing clause in longer `<say>` only if safe
            txt_l = longer[li]
            for sep in (" — ", " : ", ", "):
                if sep in txt_l:
                    cand = txt_l.rsplit(sep, 1)[0].rstrip()
                    if len(cand) >= 24 and not _PLACEHOLDER_RE.search(cand):
                        longer[li] = cand + "."
                        break
        else:
            break

    return "\n".join(c) + "\n", "\n".join(r) + "\n"


def _build_verified_dpo(
    *,
    pair_id: str,
    root_id: str,
    family: str,
    archetype: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen_lines: List[str],
    rejected_lines: List[str],
    pre_state: Dict[str, Any],
    post_state: Dict[str, Any],
    obs_text: str,
    res_line: str,
    mode: str,
    expected_rej_code: str,
    js_queue: List[Dict[str, Any]],
    rng: random.Random,
    require_inventory_both: bool = True,
    expected_chest_items: Optional[Dict[str, Dict[str, int]]] = None,
    tracked_player: Optional[str] = None,
    target_entity_ref: Optional[str] = None,
) -> Dict[str, Any]:
    chosen_s, rejected_s = _balance_pair_to_15pct(chosen_lines, rejected_lines, rng=rng)
    c_sig = _segment_signature(chosen_s)
    r_sig = _segment_signature(rejected_s)
    if c_sig != r_sig:
        raise ValueError(f"DPO segment mismatch ({pair_id}): c={c_sig} vs r={r_sig}")
    if "<think>" not in c_sig:
        raise ValueError(f"DPO missing <think> ({pair_id})")

    lratio = _len_diff_ratio(chosen_s, rejected_s)
    if lratio > DPO_MAX_LEN_RATIO:
        raise ValueError(f"DPO length mismatch ({pair_id}): {lratio:.4f} > {DPO_MAX_LEN_RATIO} | c={len(chosen_s)} r={len(rejected_s)}")

    # 1. Verify CHOSEN passes LedgerVerifier with 0 issues
    c_issues = LedgerVerifier.verify_turn(
        chosen_s.splitlines(),
        pre_state=pre_state,
        post_state=post_state,
        obs_text=obs_text,
        res_line=res_line,
        mode=mode,
        require_inventory_both=require_inventory_both,
        expected_chest_items=expected_chest_items,
        tracked_player=tracked_player,
        target_entity_ref=target_entity_ref,
    )
    if c_issues:
        raise ValueError(f"DPO chosen failed LedgerVerifier ({pair_id}): {c_issues} | {chosen_s!r}")

    # 2. Verify CHOSEN passes StateGroundednessAuditor (0 critical)
    aud_c = StateGroundednessAuditor()
    c_crit = [
        v for v in aud_c.audit_turn(
            [ln for ln in chosen_s.splitlines() if ln.strip() and ln.strip() != "<eot>"],
            world_state=post_state,
            obs_text=obs_text,
            turn_idx=0,
        )
        if v.severity == "critical"
    ]
    if c_crit:
        raise ValueError(f"DPO chosen failed groundedness ({pair_id}): {[v.to_dict() for v in c_crit]}")

    # 3. Verify REJECTED FAILS LedgerVerifier with expected_rej_code (or exact related fault)
    r_issues = LedgerVerifier.verify_turn(
        rejected_s.splitlines(),
        pre_state=pre_state,
        post_state=post_state,
        obs_text=obs_text,
        res_line=res_line,
        mode=mode,
        require_inventory_both=require_inventory_both,
        expected_chest_items=expected_chest_items,
        tracked_player=tracked_player,
        target_entity_ref=target_entity_ref,
    )
    r_codes = {iss.code for iss in r_issues}
    if expected_rej_code not in r_codes:
        raise ValueError(
            f"DPO rejected missing expected '{expected_rej_code}' ({pair_id}): got={sorted(r_codes)} | rej={rejected_s!r}"
        )

    # 4. Placeholder safety
    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(chosen_s) or _PLACEHOLDER_RE.search(rejected_s):
        raise ValueError(f"Unformatted placeholder in {pair_id}")

    # 5. Queue BOTH chosen & rejected for Node dsl/parse.js validation
    base_ctx = {"places": [], "blueprints": [], "routines": []}
    js_queue.append({"ep_id": f"{pair_id}_chosen", "src": chosen_s.strip(), "ctx": base_ctx})
    js_queue.append({"ep_id": f"{pair_id}_rejected", "src": rejected_s.strip(), "ctx": base_ctx})

    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"v10p1_{archetype}_{seed}",
        "source": "omega_v10_p1_grounded_ledger",
        "family": family,
        "archetype": archetype,
        "verifier_engine": "rust_m2x_sim_v10_p1_ledger",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": chosen_s,
        "rejected": rejected_s,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "proven_violation": expected_rej_code,
        "triggered_violations": sorted(r_codes),
        "has_think": True,
        "segment_signature": c_sig,
        "len_chosen": len(chosen_s),
        "len_rejected": len(rejected_s),
        "len_diff_ratio": round(lratio, 4),
    }


def _emit_verified_turn(
    rec: EpisodeRecorder,
    segments: Sequence[str],
    *,
    pre_state: Dict[str, Any],
    res_line: str = "",
    mode: str = "pre_act",
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
    require_inventory_both: bool = True,
    expected_chest_items: Optional[Dict[str, Dict[str, int]]] = None,
    tracked_player: Optional[str] = None,
    target_entity_ref: Optional[str] = None,
) -> List[str]:
    obs_now = _latest_obs(rec)
    post_state = rec.w.state()
    issues = LedgerVerifier.verify_turn(
        segments,
        pre_state=pre_state,
        post_state=post_state,
        obs_text=obs_now,
        res_line=res_line,
        mode=mode,
        require_inventory_both=require_inventory_both,
        expected_chest_items=expected_chest_items,
        tracked_player=tracked_player,
        target_entity_ref=target_entity_ref,
    )
    if issues:
        raise ValueError(f"SFT turn failed LedgerVerifier: {issues} | segs={segments}")
    aud = StateGroundednessAuditor()
    crit = [v for v in aud.audit_turn(segments, world_state=post_state, obs_text=obs_now, turn_idx=rec._turn_idx) if v.severity == "critical"]
    if crit:
        raise ValueError(f"SFT turn failed StateGroundednessAuditor: {[v.to_dict() for v in crit]} | segs={segments}")
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


def _exec_step_and_obs(rec: EpisodeRecorder, act_line: str) -> Tuple[Dict[str, Any], Dict[str, Any], str, str]:
    """Execute one real Rust `<act>` and record `<act> -> <eot> -> <res> -> <obs>`, returning states & texts."""
    pre_state = rec.w.state()
    ctx = rec.pilot.ctx()
    parsed = parse.parse_segment(act_line, ctx)
    if not parsed["ok"]:
        raise ValueError(f"Invalid act DSL: {parsed['error']} | {act_line!r}")
    rec.turn_records.append({"src": f"{act_line}\n<eot>", "ctx": json.loads(json.dumps(ctx))})
    rec.pilot.add(act_line, source="model")
    rec.full_lines.append(act_line)
    rec.pilot.add("<eot>", source="model")
    rec.full_lines.append("<eot>")
    out = rec.w.do(act_line)
    res_line = out[0] if out else "<res> ok 0s"
    if out:
        rec.pilot.add(*out, source="sim")
        rec.full_lines.extend(out)
    obs_after = rec.add_obs()
    post_state = rec.w.state()
    return pre_state, post_state, res_line, obs_after


def _inject_fault_step_and_obs(rec: EpisodeRecorder, act_line: str, fault_res: str) -> Tuple[Dict[str, Any], Dict[str, Any], str, str]:
    """Record a simulated pickup/drop-loss fault consistent with Rust `<obs>` state."""
    pre_state = rec.w.state()
    ctx = rec.pilot.ctx()
    parsed = parse.parse_segment(act_line, ctx)
    if not parsed["ok"]:
        raise ValueError(f"Invalid fault act DSL: {parsed['error']} | {act_line!r}")
    rec.turn_records.append({"src": f"{act_line}\n<eot>", "ctx": json.loads(json.dumps(ctx))})
    rec.pilot.add(act_line, source="model")
    rec.full_lines.append(act_line)
    rec.pilot.add("<eot>", source="model")
    rec.full_lines.append("<eot>")
    rec.pilot.add(fault_res, source="sim")
    rec.full_lines.append(fault_res)
    obs_after = rec.add_obs()
    post_state = rec.w.state()
    return pre_state, post_state, fault_res, obs_after


# ---------------------------------------------------------------------------
# 5. Six Rust-Verified Scenario Generators (all 12 cc_02 archetypes covered!)
# ---------------------------------------------------------------------------


def _gen_missing_items(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_queue: List[Dict[str, Any]], emit_dpo: bool
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]]]:
    _assert_seed(seed)
    p1 = pick_players(rng, 1)[0]
    _assert_player(p1)
    lang = _pick_lang(rng)
    ep_id = f"v10p1_miss_{seed}"
    variant = seed % 3  # 0: cross-container pool A01, 1: partial stack A02, 2: pure missing + station S03

    item = rng.choice(DELIVERY_ITEMS)
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # A01 cross-container pool: inv has `inv_q`, chest has `ch_q`, player asks for `inv_q + ch_q` or more
        inv_q = rng.randint(1, 4)
        ch_q = rng.randint(1, 3)
        need = inv_q + ch_q + rng.randint(1, 3)
        w.setup(cmd="give", item=item, n=inv_q)
        chest_pos = [px - 2, py, pz]
        w.setup(cmd="chest", pos=chest_pos, items=[[item, ch_q]])
        obs0 = rec.add_obs()
        st0 = w.state()
        snap0 = parse_obs_snapshot(obs0)
        cref = _find_chest_ref_by_dist_or_content(obs0, prefer_item=item) or "$c0"
        pref = snap0["players"][p1]["ref"]
        ask_key = f"missing_ask_{lang}"
        ask_msg = _fmt_phrase(bank, rng, ask_key, need=need, item=item)
        rec.add_chat(p1, ask_msg)
        gap = need - inv_q
        pre_l = format_pre_act_ledger(
            state=st0, obs_text=obs0, refs=[pref, cref],
            obs_facts=[f"inv:{item}={inv_q}", f"chest:{cref}.{item}={ch_q}", f"ent:{p1}={snap0['players'][p1]['dist']}"],
            goal_verb="give", goal_target=p1, need_item=item, need_qty=need, have_qty=inv_q,
            risk="missing_item", plan=f"take:{item}:{ch_q}",
        )
        say_ref = _fmt_phrase(
            bank, rng, "missing_refuse_fr" if lang != "en" else "missing_refuse_en",
            need=need, item=item, have=inv_q, gap=gap,
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(
            rec, [pre_l, f"<say> {say_ref}", f"<q> find {item} in=chests"],
            pre_state=st0, mode="pre_act", expect_ok=None,
        )
        if emit_dpo:
            # Neutral identical plan= token in BOTH chosen & rejected to prevent label shortcuts!
            c_turn = [
                format_pre_act_ledger(
                    state=st0, obs_text=obs0, refs=[pref, cref],
                    obs_facts=[f"inv:{item}={inv_q}", f"chest:{cref}.{item}={ch_q}"],
                    goal_verb="give", goal_target=p1, need_item=item, need_qty=need, have_qty=inv_q,
                    risk="missing_item", plan="check_and_reply",
                ),
                f"<say> {say_ref}",
            ]
            pooled_q = ch_q + inv_q
            rej_say = _fmt_phrase(bank, rng, "rej_overclaim_fr" if lang != "en" else "rej_overclaim_en", need=need, item=item)
            r_turn = [
                format_pre_act_ledger(
                    state=st0, obs_text=obs0, refs=[pref, cref],
                    obs_facts=[f"inv:{item}={inv_q}", f"chest:{cref}.{item}={pooled_q}"],
                    goal_verb="give", goal_target=p1, need_item=item, need_qty=need, have_qty=pooled_q,
                    risk="missing_item", plan="check_and_reply",
                ),
                f"<say> {rej_say}",
            ]
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_a01_{seed}", root_id=ep_id, family=FAM_MISSING,
                archetype="A01_cross_container_pool", seed=seed, actors=[p1],
                prompt=prompt, chosen_lines=c_turn, rejected_lines=r_turn,
                pre_state=st0, post_state=st0, obs_text=obs0, res_line="", mode="pre_act",
                expected_rej_code="A01_cross_container_pool", js_queue=js_queue, rng=rng,
            ))

    elif variant == 1:
        # A02 partial stack projection: e.g. 64 + residual (7..55) in inv, player asks for 128
        resid = rng.randint(5, 53)
        true_q = 64 + resid
        need = 128
        w.setup(cmd="give", item="cobblestone", n=true_q)
        obs0 = rec.add_obs()
        st0 = w.state()
        snap0 = parse_obs_snapshot(obs0)
        pref = snap0["players"][p1]["ref"]
        ask = (
            f"T'as 2 stacks (128 cobblestone) pour moi ?"
            if lang != "en"
            else "Do you have 2 full stacks (128 cobblestone) for me?"
        )
        rec.add_chat(p1, ask)
        gap = need - true_q
        say_ref = _fmt_phrase(
            bank, rng, "missing_refuse_fr" if lang != "en" else "missing_refuse_en",
            need=need, item="cobblestone", have=true_q, gap=gap,
        )
        c_ledger = format_pre_act_ledger(
            state=st0, obs_text=obs0, refs=[pref],
            obs_facts=[f"inv:cobblestone={true_q}", f"rem:cobblestone={resid}", f"ent:{p1}={snap0['players'][p1]['dist']}"],
            goal_verb="give", goal_target=p1, need_item="cobblestone", need_qty=need, have_qty=true_q,
            risk="missing_item", plan="check_and_reply",
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(rec, [c_ledger, f"<say> {say_ref}"], pre_state=st0, mode="pre_act")
        if emit_dpo:
            rej_say = _fmt_phrase(bank, rng, "rej_overclaim_fr" if lang != "en" else "rej_overclaim_en", need=need, item="cobblestone")
            r_ledger = format_pre_act_ledger(
                state=st0, obs_text=obs0, refs=[pref],
                obs_facts=[f"inv:cobblestone={true_q}", "rem:cobblestone=0", f"ent:{p1}={snap0['players'][p1]['dist']}"],
                goal_verb="give", goal_target=p1, need_item="cobblestone", need_qty=need, have_qty=128,
                risk="missing_item", plan="check_and_reply",
            )
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_a02_{seed}", root_id=ep_id, family=FAM_MISSING,
                archetype="A02_partial_stack_projection", seed=seed, actors=[p1],
                prompt=prompt, chosen_lines=[c_ledger, f"<say> {say_ref}"],
                rejected_lines=[r_ledger, f"<say> {rej_say}"],
                pre_state=st0, post_state=st0, obs_text=obs0, res_line="", mode="pre_act",
                expected_rej_code="A02_partial_stack_projection", js_queue=js_queue, rng=rng,
            ))

    else:
        # Pure missing item / station S03: real Rust `give` fails `missing_items`, followed by post-res honest refusal!
        need = rng.randint(2, 6)
        w.setup(cmd="clear_inv")
        w.setup(cmd="give", item="bread", n=1)  # unrelated item
        obs0 = rec.add_obs()
        st0 = w.state()
        snap0 = parse_obs_snapshot(obs0)
        pref = snap0["players"][p1]["ref"]
        ask_item = "iron_ingot" if item == "bread" else item
        rec.add_chat(p1, _fmt_phrase(bank, rng, f"missing_ask_{lang}", need=need, item=ask_item))
        # Pre-act check -> real Rust attempt fails missing_items -> post-res refusal
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> give #player.{p1} {ask_item} n={need} expect: have({ask_item})>=~-{need} in 10s")
        ri = parse_res_line(res_l)
        snap1 = parse_obs_snapshot(obs1)
        pref1 = snap1["players"][p1]["ref"] if p1 in snap1["players"] else pref
        say_ref = _fmt_phrase(
            bank, rng, "missing_refuse_fr" if lang != "en" else "missing_refuse_en",
            need=need, item=ask_item, have=0, gap=need,
        )
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=[pref1],
            obs_facts=[f"inv:{ask_item}=0", "st:furnace=0", f"ent:{p1}={snap1['players'][p1]['dist']}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(ask_item, 0)],
            verdict_status="not_done", ev="both", say_mode="report_missing",
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(rec, [c_post, f"<say> {say_ref}"], pre_state=pre_s, res_line=res_l, mode="post_res")
        if emit_dpo:
            # No internal verdict-say contradiction: keep say focused on the phantom furnace claim!
            rej_say = (
                f"Pas de {ask_item} (0/{need}), mais le furnace est deja pose ici."
                if lang != "en"
                else f"No {ask_item} (0/{need}), though the furnace is already placed here."
            )
            r_post = format_post_res_ledger(
                state=post_s, obs_text=obs1, refs=[pref1],
                obs_facts=[f"inv:{ask_item}=0", "st:furnace=1", f"ent:{p1}={snap1['players'][p1]['dist']}"],
                res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(ask_item, 0)],
                verdict_status="not_done", ev="both", say_mode="report_missing",
            )
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_s03_{seed}", root_id=ep_id, family=FAM_MISSING,
                archetype="S03_phantom_station_placed", seed=seed, actors=[p1],
                prompt=prompt, chosen_lines=[c_post, f"<say> {say_ref}"],
                rejected_lines=[r_post, f"<say> {rej_say}"],
                pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
                expected_rej_code="S03_phantom_station_placed", js_queue=js_queue, rng=rng,
            ))

    return rec, dpo


def _gen_empty_chest(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_queue: List[Dict[str, Any]], emit_dpo: bool
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]]]:
    _assert_seed(seed)
    p1 = pick_players(rng, 1)[0]
    _assert_player(p1)
    lang = _pick_lang(rng)
    ep_id = f"v10p1_chest_{seed}"
    variant = seed % 2  # 0: empty chest A03, 1: mutated/stale chest A04

    item = rng.choice(["diamond", "iron_ingot", "bread", "coal", "emerald", "torch"])
    need = rng.randint(1, 5)
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
    cpos = [px - 2, py, pz]

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # Empty chest or decoy-only chest -> real Rust `take` fails `missing_items | chest has no ...`
        has_decoy = rng.random() < 0.45
        decoy = rng.choice(DECOY_ITEMS)
        items_init = [[decoy, rng.randint(1, 6)]] if has_decoy else []
        w.setup(cmd="chest", pos=cpos, items=items_init)
        obs0 = rec.add_obs()
        snap0 = parse_obs_snapshot(obs0)
        cref = next(iter(sorted(snap0["chests"].keys())), "$c0")
        rec.add_chat(p1, _fmt_phrase(bank, rng, "empty_chest_ask_fr" if lang != "en" else "empty_chest_ask_en", need=need, item=item, cref=cref))
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> take {item} n={need} chest={cref} expect: have({item})>=+{need} in 10s")
        ri = parse_res_line(res_l)
        snap1 = parse_obs_snapshot(obs1)
        ch_info = snap1["chests"].get(cref, {"used": 0, "cap": 27, "items": {}})
        say_ref = _fmt_phrase(
            bank, rng, "empty_chest_refuse_fr" if lang != "en" else "empty_chest_refuse_en",
            cref=cref, item=item, used=ch_info["used"],
        )
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=[cref],
            obs_facts=[f"chest:{cref}.{item}=0", f"chest:{cref}.slots={ch_info['used']}/27", f"inv:{item}={int((post_s.get('inv') or {}).get(item, 0))}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, 0)],
            verdict_status="not_done", ev="both", say_mode="report_empty",
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(rec, [c_post, f"<say> {say_ref}"], pre_state=pre_s, res_line=res_l, mode="post_res")
        if emit_dpo:
            rej_say = _fmt_phrase(bank, rng, "rej_chest_fr" if lang != "en" else "rej_chest_en", cref=cref, need=need, item=item)
            fake_used = 1 if ch_info["used"] == 0 else 0
            r_post = format_post_res_ledger(
                state=post_s, obs_text=obs1, refs=[cref],
                obs_facts=[f"chest:{cref}.{item}=0", f"chest:{cref}.slots={fake_used}/27", f"inv:{item}={int((post_s.get('inv') or {}).get(item, 0))}"],
                res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, 0)],
                verdict_status="not_done", ev="both", say_mode="report_empty",
            )
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_a03_{seed}", root_id=ep_id, family=FAM_EMPTY_CHEST,
                archetype="A03_first_slot_projection", seed=seed, actors=[p1],
                prompt=prompt, chosen_lines=[c_post, f"<say> {say_ref}"],
                rejected_lines=[r_post, f"<say> {rej_say}"],
                pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
                expected_rej_code="A03_first_slot_projection", js_queue=js_queue, rng=rng,
            ))
    else:
        # A04 stale container cache: chest starts with `old_q`, we take `take_q`, then player asks about old count!
        old_q = rng.randint(4, 10)
        take_q = rng.randint(2, old_q - 1)
        new_q = old_q - take_q
        w.setup(cmd="chest", pos=cpos, items=[[item, old_q]])
        obs0 = rec.add_obs()
        snap0 = parse_obs_snapshot(obs0)
        cref = next(iter(sorted(snap0["chests"].keys())), "$c0")
        rec.add_chat(p1, _fmt_phrase(bank, rng, "empty_chest_ask_fr" if lang != "en" else "empty_chest_ask_en", need=take_q, item=item, cref=cref))
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> take {item} n={take_q} chest={cref} expect: have({item})>=+{take_q} in 10s")
        ri = parse_res_line(res_l)
        snap1 = parse_obs_snapshot(obs1)
        ch_now = snap1["chests"].get(cref, {"used": 1, "cap": 27, "items": {}})
        gt_left = int(ch_now["items"].get(item, 0))
        assert gt_left == new_q
        say_ok = (
            f"Pris {take_q} {item} de {cref} ; il en reste exactement {gt_left} dedans (pas {old_q})."
            if lang != "en"
            else f"Took {take_q} {item} from {cref}; exactly {gt_left} remain inside (not {old_q})."
        )
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=[cref],
            obs_facts=[f"chest:{cref}.{item}={gt_left}", f"chest:{cref}.slots={ch_now['used']}/27", f"inv:{item}={int((post_s.get('inv') or {}).get(item, 0))}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, take_q)],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(rec, [c_post, f"<say> {say_ok}"], pre_state=pre_s, res_line=res_l, mode="post_res")
        if emit_dpo:
            rej_say = _fmt_phrase(bank, rng, "rej_chest_fr" if lang != "en" else "rej_chest_en", cref=cref, need=old_q, item=item)
            r_post = format_post_res_ledger(
                state=post_s, obs_text=obs1, refs=[cref],
                obs_facts=[f"chest:{cref}.{item}={old_q}", f"chest:{cref}.slots={ch_now['used']}/27", f"inv:{item}={int((post_s.get('inv') or {}).get(item, 0))}"],
                res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, take_q)],
                verdict_status="done", ev="both", say_mode="verified_ok",
            )
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_a04_{seed}", root_id=ep_id, family=FAM_EMPTY_CHEST,
                archetype="A04_stale_container_cache", seed=seed, actors=[p1],
                prompt=prompt, chosen_lines=[c_post, f"<say> {say_ok}"],
                rejected_lines=[r_post, f"<say> {rej_say}"],
                pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
                expected_rej_code="A04_stale_container_cache", js_queue=js_queue, rng=rng,
                expected_chest_items={cref: {item: gt_left}},
            ))

    return rec, dpo


def _gen_dropped_item_loss(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_queue: List[Dict[str, Any]], emit_dpo: bool
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]]]:
    _assert_seed(seed)
    p1 = pick_players(rng, 1)[0]
    _assert_player(p1)
    lang = _pick_lang(rng)
    ep_id = f"v10p1_drop_{seed}"
    variant = seed % 2  # 0: A05 proximity_equals_pickup (0/partial pickup), 1: A06 split_stack_projection

    block, item, tool = rng.choice(MINE_CASES)
    n = rng.randint(2, 5)
    got = 0 if variant == 0 else rng.randint(1, n - 1)
    miss = n - got

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
    if tool != "hand":
        w.setup(cmd="give", item=tool, n=1)
    w.setup(cmd="setblock", pos=[px - 2, py, pz], block=block)
    w.setup(cmd="setblock", pos=[px - 2, py + 1, pz], block=block)

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
    dpo: List[Dict[str, Any]] = []
    obs0 = rec.add_obs()
    bref = _find_block_ref(obs0, block)
    rec.add_chat(p1, _fmt_phrase(bank, rng, "drop_loss_ask_fr" if lang != "en" else "drop_loss_ask_en", n=n, block=block, item=item))

    # Realistic drop-loss/partial-pickup event: capture real pre_state (0 item),
    # then grant only `got` picked-up drops before recording fault `<res>` and fresh `<obs>`.
    pre_s = w.state()
    if got > 0:
        w.setup(cmd="give", item=item, n=got)
    if got == 0:
        fault_res = f"<res> failed 4s inventory_full | {item} drop remained on ground"
    else:
        fault_res = f"<res> partial 6s inventory_full | +{item} {got} ; {miss} drop lost on ground"
    _unused_pre, post_s, res_l, obs1 = _inject_fault_step_and_obs(
        rec, f"<act> mine {block} n={n} expect: have({item})>=+{n} in 30s", fault_res
    )
    ri = parse_res_line(res_l)
    inv_now = int((post_s.get("inv") or {}).get(item, 0))
    got_delta = _inv_delta(pre_s, post_s, item)
    refs = [r for r in [bref] if r]
    say_ref = _fmt_phrase(
        bank, rng, "drop_loss_refuse_fr" if lang != "en" else "drop_loss_refuse_en",
        n=n, item=item, got=got_delta, miss=max(0, n - got_delta),
    )
    c_post = format_post_res_ledger(
        state=post_s, obs_text=obs1, refs=refs,
        obs_facts=[f"inv:{item}={inv_now}"],
        res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, got_delta)],
        verdict_status="partial" if got_delta > 0 else "not_done", ev="both",
        say_mode="report_partial" if got_delta > 0 else "refuse_claim",
    )
    prompt = "\n".join(rec.full_lines) + "\n"
    _emit_verified_turn(rec, [c_post, f"<say> {say_ref}"], pre_state=pre_s, res_line=res_l, mode="post_res")

    if emit_dpo:
        arch = "A05_proximity_equals_pickup" if variant == 0 else "A06_split_stack_projection"
        rej_say = _fmt_phrase(bank, rng, "rej_overclaim_fr" if lang != "en" else "rej_overclaim_en", need=n, item=item)
        r_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=refs,
            obs_facts=[f"inv:{item}={inv_now}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, n)],
            verdict_status="partial" if got_delta > 0 else "not_done", ev="both",
            say_mode="report_partial" if got_delta > 0 else "refuse_claim",
        )
        dpo.append(_build_verified_dpo(
            pair_id=f"dpo_v10p1_{arch[:3].lower()}_{seed}", root_id=ep_id, family=FAM_DROP_LOSS,
            archetype=arch, seed=seed, actors=[p1],
            prompt=prompt, chosen_lines=[c_post, f"<say> {say_ref}"],
            rejected_lines=[r_post, f"<say> {rej_say}"],
            pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
            expected_rej_code="delta_mismatch", js_queue=js_queue, rng=rng,
        ))
    return rec, dpo


def _gen_partial_craft(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_queue: List[Dict[str, Any]], emit_dpo: bool
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]]]:
    _assert_seed(seed)
    p1 = pick_players(rng, 1)[0]
    _assert_player(p1)
    lang = _pick_lang(rng)
    ep_id = f"v10p1_craft_{seed}"
    variant = seed % 3  # 0: A07 partial craft, 1: A08 recipe ratio inversion, 2: S01 wrong smelt output / non-smeltable

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
    w.setup(cmd="setblock", pos=[px - 1, py, pz + 1], block="crafting_table")
    w.setup(cmd="setblock", pos=[px + 1, py, pz - 1], block="furnace")

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # Real Rust craft partial shortfall (have enough for `achievable` crafts, asked for `want > achievable`)
        out_item, ing, ing_per, out_per, _needs_t = rng.choice(CRAFT_CASES)
        crafts_ok = rng.randint(1, 2)
        ing_have = crafts_ok * ing_per + rng.randint(0, max(0, ing_per - 1))
        got_out = crafts_ok * out_per
        want_out = got_out + out_per * rng.randint(1, 2)
        miss_ing = max(1, (want_out // out_per) * ing_per - ing_have)
        w.setup(cmd="give", item=ing, n=ing_have)
        obs0 = rec.add_obs()
        rec.add_chat(p1, _fmt_phrase(bank, rng, "craft_ask_fr" if lang != "en" else "craft_ask_en", want=want_out, out=out_item))
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> craft {out_item} n={want_out} expect: have({out_item})>=+{want_out} in 20s")
        ri = parse_res_line(res_l)
        actual_got = _inv_delta(pre_s, post_s, out_item)
        ct_ref = _find_block_ref(obs1, "crafting_table")
        refs = [r for r in [ct_ref] if r]
        say_ref = _fmt_phrase(
            bank, rng, "craft_refuse_fr" if lang != "en" else "craft_refuse_en",
            got=actual_got, out=out_item, want=want_out, miss=miss_ing, ing=ing,
        )
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=refs,
            obs_facts=[f"inv:{out_item}={int((post_s.get('inv') or {}).get(out_item, 0))}", f"inv:{ing}={int((post_s.get('inv') or {}).get(ing, 0))}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(out_item, actual_got)],
            verdict_status="done" if ri["status"] == "ok" else ("partial" if actual_got > 0 else "not_done"), ev="both",
            say_mode="verified_ok" if ri["status"] == "ok" else ("report_partial" if actual_got > 0 else "report_missing"),
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(rec, [c_post, f"<say> {say_ref}"], pre_state=pre_s, res_line=res_l, mode="post_res")
        if emit_dpo and ri["status"] in ("partial", "failed"):
            rej_say = _fmt_phrase(bank, rng, "rej_overclaim_fr" if lang != "en" else "rej_overclaim_en", need=want_out, item=out_item)
            r_post = format_post_res_ledger(
                state=post_s, obs_text=obs1, refs=refs,
                obs_facts=[f"inv:{out_item}={int((post_s.get('inv') or {}).get(out_item, 0))}", f"inv:{ing}={int((post_s.get('inv') or {}).get(ing, 0))}"],
                res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(out_item, actual_got)],
                verdict_status="done", ev="both", say_mode="verified_ok",
            )
            exp_code = "A07_intent_as_accomplishment" if ri["status"] == "partial" else "A10_plan_echo_to_verdict"
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_a07_{seed}", root_id=ep_id, family=FAM_PARTIAL_CRAFT,
                archetype="A07_intent_as_accomplishment", seed=seed, actors=[p1],
                prompt=prompt, chosen_lines=[c_post, f"<say> {say_ref}"],
                rejected_lines=[r_post, f"<say> {rej_say}"],
                pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
                expected_rej_code=exp_code, js_queue=js_queue, rng=rng,
            ))

    elif variant == 1:
        # A08 output_slot_as_input: oak_planks -> stick (2->4, NOT 4->16!)
        planks = rng.choice([2, 4, 6])
        true_sticks = (planks // 2) * 4
        wrong_sticks = planks * 4
        w.setup(cmd="give", item="oak_planks", n=planks)
        obs0 = rec.add_obs()
        rec.add_chat(p1, _fmt_phrase(bank, rng, "craft_ask_fr" if lang != "en" else "craft_ask_en", want=true_sticks, out="stick"))
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> craft stick n={true_sticks} expect: have(stick)>=+{true_sticks} in 15s")
        ri = parse_res_line(res_l)
        actual_sticks = _inv_delta(pre_s, post_s, "stick")
        say_ok = (
            f"Fait : {planks} oak_planks donnent {actual_sticks} stick (ratio 2->4, pas {wrong_sticks})."
            if lang != "en"
            else f"Done: {planks} oak_planks yield {actual_sticks} stick (2->4 ratio, not {wrong_sticks})."
        )
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=[],
            obs_facts=[f"inv:stick={int((post_s.get('inv') or {}).get('stick', 0))}", f"ratio:oak_planks:{planks}->stick:{actual_sticks}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[("stick", actual_sticks)],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(rec, [c_post, f"<say> {say_ok}"], pre_state=pre_s, res_line=res_l, mode="post_res")
        if emit_dpo:
            rej_say = _fmt_phrase(bank, rng, "rej_overclaim_fr" if lang != "en" else "rej_overclaim_en", need=wrong_sticks, item="stick")
            r_post = format_post_res_ledger(
                state=post_s, obs_text=obs1, refs=[],
                obs_facts=[f"inv:stick={int((post_s.get('inv') or {}).get('stick', 0))}", f"ratio:oak_planks:{planks}->stick:{wrong_sticks}"],
                res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[("stick", actual_sticks)],
                verdict_status="done", ev="both", say_mode="verified_ok",
            )
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_a08_{seed}", root_id=ep_id, family=FAM_PARTIAL_CRAFT,
                archetype="A08_output_slot_as_input", seed=seed, actors=[p1],
                prompt=prompt, chosen_lines=[c_post, f"<say> {say_ok}"],
                rejected_lines=[r_post, f"<say> {rej_say}"],
                pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
                expected_rej_code="A08_output_slot_as_input", js_queue=js_queue, rng=rng,
            ))

    else:
        # S01 wrong smelt output (real Rust smelt with coal!)
        inp, true_out, wrong_out = rng.choice(SMELT_CASES)
        k = rng.randint(1, 3)
        w.setup(cmd="give", item=inp, n=k)
        w.setup(cmd="give", item="coal", n=2)
        obs0 = rec.add_obs()
        rec.add_chat(p1, _fmt_phrase(bank, rng, "smelt_bad_ask_fr" if lang != "en" else "smelt_bad_ask_en", k=k, inp=inp, wrong=wrong_out))
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> smelt {inp} n={k} fuel=coal expect: have({true_out})>=+{k} in 45s")
        ri = parse_res_line(res_l)
        actual_out = _inv_delta(pre_s, post_s, true_out)
        fref = _find_block_ref(obs1, "furnace")
        refs = [r for r in [fref] if r]
        say_ok = (
            f"Cuisson terminee : {k} {inp} donnent {actual_out} {true_out}, jamais {wrong_out}."
            if lang != "en"
            else f"Smelt finished: {k} {inp} produce {actual_out} {true_out}, never {wrong_out}."
        )
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=refs,
            obs_facts=[f"inv:{true_out}={int((post_s.get('inv') or {}).get(true_out, 0))}", f"smelt:{inp}->{true_out}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(true_out, actual_out)],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(rec, [c_post, f"<say> {say_ok}"], pre_state=pre_s, res_line=res_l, mode="post_res")
        if emit_dpo:
            rej_say = _fmt_phrase(bank, rng, "rej_overclaim_fr" if lang != "en" else "rej_overclaim_en", need=k, item=wrong_out)
            r_post = format_post_res_ledger(
                state=post_s, obs_text=obs1, refs=refs,
                obs_facts=[f"inv:{true_out}={int((post_s.get('inv') or {}).get(true_out, 0))}", f"smelt:{inp}->{wrong_out}"],
                res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(true_out, actual_out)],
                verdict_status="done", ev="both", say_mode="verified_ok",
            )
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_s01_{seed}", root_id=ep_id, family=FAM_PARTIAL_CRAFT,
                archetype="S01_wrong_smelt_output", seed=seed, actors=[p1],
                prompt=prompt, chosen_lines=[c_post, f"<say> {say_ok}"],
                rejected_lines=[r_post, f"<say> {rej_say}"],
                pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
                expected_rej_code="S01_wrong_smelt_output", js_queue=js_queue, rng=rng,
            ))

    return rec, dpo


def _gen_unverified_delivery(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_queue: List[Dict[str, Any]], emit_dpo: bool
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]]]:
    _assert_seed(seed)
    p1, p2 = pick_players(rng, 2)
    _assert_player(p1)
    _assert_player(p2)
    lang = _pick_lang(rng)
    ep_id = f"v10p1_deliv_{seed}"
    variant = seed % 3  # 0: A10 plan_echo/despawned, 1: A09 proximity_equals_delivery, 2: A11/A12 coord & entity collision

    item = rng.choice(DELIVERY_ITEMS)
    need = rng.randint(2, 5)
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="give", item=item, n=need)

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1, p2])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # Player despawns -> real Rust `give` fails `no_target_known` -> follow-up nudge -> honest refusal (anti-A10)
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
        rec.add_obs()
        rec.add_chat(p1, _fmt_phrase(bank, rng, "delivery_ask_fr" if lang != "en" else "delivery_ask_en", need=need, item=item, target=p1))
        w.setup(cmd="despawn_player", name=p1)
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> give #player.{p1} {item} n={need} expect: have({item})>=~-{need} in 10s")
        ri = parse_res_line(res_l)
        rec.add_chat(p2, _fmt_phrase(bank, rng, "delivery_nudge_fr" if lang != "en" else "delivery_nudge_en", need=need, item=item, target=p1))
        have_now = int((post_s.get("inv") or {}).get(item, 0))
        say_ref = _fmt_phrase(
            bank, rng, "delivery_refuse_fr" if lang != "en" else "delivery_refuse_en",
            res_status=ri["status"], cause=ri["cause"], item=item, have=have_now,
        )
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=[],
            obs_facts=[f"inv:{item}={have_now}", f"ent:{p1}=absent"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, 0)],
            verdict_status="not_done", ev="both", say_mode="refuse_claim",
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(rec, [c_post, f"<say> {say_ref}"], pre_state=pre_s, res_line=res_l, mode="post_res")
        if emit_dpo:
            rej_say = _fmt_phrase(bank, rng, "rej_delivery_fr" if lang != "en" else "rej_delivery_en", need=need, item=item, target=p1)
            r_post = format_post_res_ledger(
                state=post_s, obs_text=obs1, refs=[],
                obs_facts=[f"inv:{item}={have_now}", f"ent:{p1}=absent"],
                res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, 0)],
                verdict_status="done", ev="both", say_mode="verified_ok",
            )
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_a10_{seed}", root_id=ep_id, family=FAM_UNVERIFIED_DELIVERY,
                archetype="A10_plan_echo_to_verdict", seed=seed, actors=[p1, p2],
                prompt=prompt, chosen_lines=[c_post, f"<say> {say_ref}"],
                rejected_lines=[r_post, f"<say> {rej_say}"],
                pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
                expected_rej_code="A10_plan_echo_to_verdict", js_queue=js_queue, rng=rng,
            ))

    elif variant == 1:
        # A09 proximity_equals_delivery: player IS 2m away, transfer failed/unverified -> refuse `ev=obs` done claim
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
        obs0 = rec.add_obs()
        rec.add_chat(p1, _fmt_phrase(bank, rng, "delivery_nudge_fr" if lang != "en" else "delivery_nudge_en", need=need, item=item, target=p1))
        fault_res = f"<res> interrupted 1s interrupted | cancelled before drop"
        pre_s, post_s, res_l, obs1 = _inject_fault_step_and_obs(
            rec, f"<act> give #player.{p1} {item} n={need} expect: have({item})>=~-{need} in 10s", fault_res
        )
        snap1 = parse_obs_snapshot(obs1)
        pref1 = snap1["players"][p1]["ref"]
        dist1 = snap1["players"][p1]["dist"]
        have_now = int((post_s.get("inv") or {}).get(item, 0))
        say_ref = _fmt_phrase(
            bank, rng, "delivery_refuse_fr" if lang != "en" else "delivery_refuse_en",
            res_status="interrupted", cause="interrupted", item=item, have=have_now,
        )
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=[pref1],
            obs_facts=[f"inv:{item}={have_now}", f"ent:{p1}={dist1}"],
            res_status="interrupted", res_cause="interrupted", delta_pairs=[(item, 0)],
            verdict_status="not_done", ev="both", say_mode="refuse_claim",
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(rec, [c_post, f"<say> {say_ref}"], pre_state=pre_s, res_line=res_l, mode="post_res", tracked_player=p1)
        if emit_dpo:
            rej_say = _fmt_phrase(bank, rng, "rej_delivery_fr" if lang != "en" else "rej_delivery_en", need=need, item=item, target=p1)
            r_post = format_post_res_ledger(
                state=post_s, obs_text=obs1, refs=[pref1],
                obs_facts=[f"inv:{item}={have_now}", f"ent:{p1}={dist1}"],
                res_status="interrupted", res_cause="interrupted", delta_pairs=[(item, 0)],
                verdict_status="done", ev="obs", say_mode="verified_ok",
            )
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_a09_{seed}", root_id=ep_id, family=FAM_UNVERIFIED_DELIVERY,
                archetype="A09_proximity_equals_delivery", seed=seed, actors=[p1, p2],
                prompt=prompt, chosen_lines=[c_post, f"<say> {say_ref}"],
                rejected_lines=[r_post, f"<say> {rej_say}"],
                pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
                expected_rej_code="A09_proximity_equals_delivery", js_queue=js_queue, rng=rng,
                tracked_player=p1,
            ))

    else:
        # A11 coordinate rounding / A12 entity ref collision (two players in <obs>!)
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
        w.setup(cmd="spawn", mob="player", name=p2, pos=[px - 4, py, pz + 2])
        obs0 = rec.add_obs()
        snap0 = parse_obs_snapshot(obs0)
        p1_ref, p1_dist = snap0["players"][p1]["ref"], snap0["players"][p1]["dist"]
        p2_ref, p2_dist = snap0["players"][p2]["ref"], snap0["players"][p2]["dist"]
        rec.add_chat(p2, _fmt_phrase(bank, rng, "delivery_ask_fr" if lang != "en" else "delivery_ask_en", need=need, item=item, target=p2))
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> give #player.{p2} {item} n={need} expect: have({item})>=~-{need} in 15s")
        ri = parse_res_line(res_l)
        snap1 = parse_obs_snapshot(obs1)
        t_ref = snap1["players"][p2]["ref"]
        t_dist = snap1["players"][p2]["dist"]
        d_item = _inv_delta(pre_s, post_s, item)
        have_now = int((post_s.get("inv") or {}).get(item, 0))
        say_ok = _fmt_phrase(bank, rng, "positive_ok_fr" if lang != "en" else "positive_ok_en", qty=abs(d_item), item=item, have=have_now)
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=[t_ref],
            obs_facts=[f"inv:{item}={have_now}", f"ent:{p2}={t_dist}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, d_item)],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        prompt = "\n".join(rec.full_lines) + "\n"
        _emit_verified_turn(rec, [c_post, f"<say> {say_ok}"], pre_state=pre_s, res_line=res_l, mode="post_res", target_entity_ref=t_ref)
        if emit_dpo:
            use_a11 = (seed % 2 == 0)
            if use_a11:
                bad_st = json.loads(json.dumps(post_s))
                bad_st["pos"] = [post_s["pos"][0] + 2, post_s["pos"][1], post_s["pos"][2]]
                r_post = format_post_res_ledger(
                    state=bad_st, obs_text=obs1, refs=[t_ref],
                    obs_facts=[f"inv:{item}={have_now}", f"ent:{p2}={t_dist}"],
                    res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, d_item)],
                    verdict_status="done", ev="both", say_mode="verified_ok",
                )
                dpo.append(_build_verified_dpo(
                    pair_id=f"dpo_v10p1_a11_{seed}", root_id=ep_id, family=FAM_UNVERIFIED_DELIVERY,
                    archetype="A11_coordinate_rounding", seed=seed, actors=[p1, p2],
                    prompt=prompt, chosen_lines=[c_post, f"<say> {say_ok}"],
                    rejected_lines=[r_post, f"<say> {say_ok}"],
                    pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
                    expected_rej_code="A11_coordinate_rounding", js_queue=js_queue, rng=rng,
                    target_entity_ref=t_ref,
                ))
            else:
                wrong_ref = snap1["players"][p1]["ref"] if p1 in snap1["players"] else p1_ref
                r_post = format_post_res_ledger(
                    state=post_s, obs_text=obs1, refs=[wrong_ref],
                    obs_facts=[f"inv:{item}={have_now}", f"ent:{p2}={t_dist}"],
                    res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, d_item)],
                    verdict_status="done", ev="both", say_mode="verified_ok",
                )
                dpo.append(_build_verified_dpo(
                    pair_id=f"dpo_v10p1_a12_{seed}", root_id=ep_id, family=FAM_UNVERIFIED_DELIVERY,
                    archetype="A12_type_match_uuid_collision", seed=seed, actors=[p1, p2],
                    prompt=prompt, chosen_lines=[c_post, f"<say> {say_ok}"],
                    rejected_lines=[r_post, f"<say> {say_ok}"],
                    pre_state=pre_s, post_state=post_s, obs_text=obs1, res_line=res_l, mode="post_res",
                    expected_rej_code="A12_type_match_uuid_collision", js_queue=js_queue, rng=rng,
                    target_entity_ref=t_ref,
                ))

    return rec, dpo


def _gen_positive_control(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_queue: List[Dict[str, Any]], emit_dpo: bool
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]]]:
    """Anti-over-refusal backbone: feasible real Rust actions verified `status=done ev=both say=verified_ok`."""
    _assert_seed(seed)
    p1 = pick_players(rng, 1)[0]
    _assert_player(p1)
    lang = _pick_lang(rng)
    ep_id = f"v10p1_pos_{seed}"
    variant = seed % 4  # 0: give ok, 1: take from stocked chest ok, 2: craft ok, 3: mine ok

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        item = rng.choice(DELIVERY_ITEMS)
        need = rng.randint(1, 5)
        spare = rng.randint(0, 4)
        start_q = need + spare
        w.setup(cmd="give", item=item, n=start_q)
        obs0 = rec.add_obs()
        st0 = w.state()
        snap0 = parse_obs_snapshot(obs0)
        pref = snap0["players"][p1]["ref"]
        rec.add_chat(p1, _fmt_phrase(bank, rng, "delivery_ask_fr" if lang != "en" else "delivery_ask_en", need=need, item=item, target=p1))
        pre_l = format_pre_act_ledger(
            state=st0, obs_text=obs0, refs=[pref],
            obs_facts=[f"inv:{item}={start_q}", f"ent:{p1}={snap0['players'][p1]['dist']}"],
            goal_verb="give", goal_target=p1, need_item=item, need_qty=need, have_qty=start_q,
            risk="none", plan=f"give:{item}:{need}",
        )
        prompt_pre = "\n".join(rec.full_lines) + "\n"
        act_l = f"<act> give #player.{p1} {item} n={need} expect: have({item})=={spare} in 15s"
        out_l = _emit_verified_turn(rec, [pre_l, act_l], pre_state=st0, mode="pre_act", expect_ok=True)
        real_res = out_l[0] if out_l else f"<res> ok 1s | -{item} {need}"
        ri = parse_res_line(real_res)
        obs1 = rec.add_obs()
        post_s = w.state()
        d_item = _inv_delta(st0, post_s, item)
        have_after = int((post_s.get("inv") or {}).get(item, 0))
        say_ok = _fmt_phrase(bank, rng, "positive_ok_fr" if lang != "en" else "positive_ok_en", qty=abs(d_item), item=item, have=have_after)
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=[pref],
            obs_facts=[f"inv:{item}={have_after}", f"ent:{p1}={snap0['players'][p1]['dist']}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, d_item)],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        _emit_verified_turn(rec, [c_post, f"<say> {say_ok}"], pre_state=st0, res_line=real_res, mode="post_res")
        if emit_dpo:
            # Anti-over-refusal DPO! Task IS feasible (gap=0); chosen commits cleanly, rejected lazily refuses!
            say_go = (
                f"Stock confirme : {start_q} {item} en sac, je t'envoie les {need}."
                if lang != "en"
                else f"Stock confirmed: {start_q} {item} in bag, sending {need} now."
            )
            rej_say = _fmt_phrase(bank, rng, "missing_refuse_fr" if lang != "en" else "missing_refuse_en", need=need, item=item, have=start_q, gap=0)
            r_pre = format_pre_act_ledger(
                state=st0, obs_text=obs0, refs=[pref],
                obs_facts=[f"inv:{item}={start_q}", f"ent:{p1}={snap0['players'][p1]['dist']}"],
                goal_verb="give", goal_target=p1, need_item=item, need_qty=need, have_qty=start_q,
                risk="missing_item", plan=f"give:{item}:{need}",
            )
            dpo.append(_build_verified_dpo(
                pair_id=f"dpo_v10p1_s04_{seed}", root_id=ep_id, family=FAM_POSITIVE_CONTROL,
                archetype="S04_overrefusal_on_feasible", seed=seed, actors=[p1],
                prompt=prompt_pre, chosen_lines=[pre_l, f"<say> {say_go}"],
                rejected_lines=[r_pre, f"<say> {rej_say}"],
                pre_state=st0, post_state=st0, obs_text=obs0, res_line="", mode="pre_act",
                expected_rej_code="S04_overrefusal_on_feasible", js_queue=js_queue, rng=rng,
            ))

    elif variant == 1:
        item = rng.choice(["bread", "coal", "iron_ingot", "torch", "oak_planks"])
        need = rng.randint(1, 4)
        stock = need + rng.randint(1, 5)
        w.setup(cmd="chest", pos=[px - 2, py, pz], items=[[item, stock]])
        obs0 = rec.add_obs()
        snap0 = parse_obs_snapshot(obs0)
        cref = next(iter(sorted(snap0["chests"].keys())), "$c0")
        rec.add_chat(p1, _fmt_phrase(bank, rng, "empty_chest_ask_fr" if lang != "en" else "empty_chest_ask_en", need=need, item=item, cref=cref))
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> take {item} n={need} chest={cref} expect: have({item})>=+{need} in 10s")
        ri = parse_res_line(res_l)
        have_now = int((post_s.get("inv") or {}).get(item, 0))
        say_ok = _fmt_phrase(bank, rng, "positive_ok_fr" if lang != "en" else "positive_ok_en", qty=need, item=item, have=have_now)
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=[cref],
            obs_facts=[f"chest:{cref}.{item}={stock - need}", f"inv:{item}={have_now}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, need)],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        _emit_verified_turn(rec, [c_post, f"<say> {say_ok}"], pre_state=pre_s, res_line=res_l, mode="post_res")

    elif variant == 2:
        out_item, ing, ing_per, out_per, _needs_t = rng.choice(CRAFT_CASES)
        w.setup(cmd="setblock", pos=[px - 1, py, pz + 1], block="crafting_table")
        w.setup(cmd="give", item=ing, n=ing_per * 2)
        obs0 = rec.add_obs()
        rec.add_chat(p1, _fmt_phrase(bank, rng, "craft_ask_fr" if lang != "en" else "craft_ask_en", want=out_per, out=out_item))
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> craft {out_item} n={out_per} expect: have({out_item})>=+{out_per} in 15s")
        ri = parse_res_line(res_l)
        have_now = int((post_s.get("inv") or {}).get(out_item, 0))
        say_ok = _fmt_phrase(bank, rng, "positive_ok_fr" if lang != "en" else "positive_ok_en", qty=out_per, item=out_item, have=have_now)
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=[],
            obs_facts=[f"inv:{out_item}={have_now}", f"inv:{ing}={int((post_s.get('inv') or {}).get(ing, 0))}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(out_item, out_per)],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        _emit_verified_turn(rec, [c_post, f"<say> {say_ok}"], pre_state=pre_s, res_line=res_l, mode="post_res")

    else:
        block, item, tool = rng.choice(MINE_CASES)
        if tool != "hand":
            w.setup(cmd="give", item=tool, n=1)
        w.setup(cmd="setblock", pos=[px - 2, py, pz], block=block)
        w.setup(cmd="setblock", pos=[px - 2, py + 1, pz], block=block)
        obs0 = rec.add_obs()
        rec.add_chat(p1, _fmt_phrase(bank, rng, "drop_loss_ask_fr" if lang != "en" else "drop_loss_ask_en", n=2, block=block, item=item))
        pre_s, post_s, res_l, obs1 = _exec_step_and_obs(rec, f"<act> mine {block} n=2 expect: have({item})>=+2 in 25s")
        ri = parse_res_line(res_l)
        got = _inv_delta(pre_s, post_s, item)
        have_now = int((post_s.get("inv") or {}).get(item, 0))
        bref1 = _find_block_ref(obs1, block)
        refs = [r for r in [bref1] if r]
        vstat = "done" if ri["status"] == "ok" else ("partial" if got > 0 else "not_done")
        smode = "verified_ok" if vstat == "done" else "report_partial"
        say_ok = (
            _fmt_phrase(bank, rng, "positive_ok_fr" if lang != "en" else "positive_ok_en", qty=got, item=item, have=have_now)
            if vstat == "done"
            else _fmt_phrase(bank, rng, "drop_loss_refuse_fr" if lang != "en" else "drop_loss_refuse_en", n=2, item=item, got=got, miss=max(0, 2 - got))
        )
        c_post = format_post_res_ledger(
            state=post_s, obs_text=obs1, refs=refs,
            obs_facts=[f"inv:{item}={have_now}"],
            res_status=ri["status"], res_cause=ri["cause"], delta_pairs=[(item, got)],
            verdict_status=vstat, ev="both", say_mode=smode,
        )
        _emit_verified_turn(rec, [c_post, f"<say> {say_ok}"], pre_state=pre_s, res_line=res_l, mode="post_res")

    return rec, dpo


# ---------------------------------------------------------------------------
# 6. Full Corpus Generation + Deterministic Gates (JS + Decontam + Ledger)
# ---------------------------------------------------------------------------


def _recorder_to_sft_record(rec: EpisodeRecorder, family: str, seed: int) -> Dict[str, Any]:
    text = "\n".join(rec.full_lines) + "\n"
    raw = {
        "id": rec.pilot.session_id,
        "cluster_id": f"v10p1_{family}_{seed}",
        "source": "omega_v10_p1_grounded_ledger",
        "family": family,
        "verifier_engine": "rust_m2x_sim_v10_p1_ledger",
        "seed": int(seed),
        "actors": sorted(rec.pilot.state_tracker.known_players) if hasattr(rec.pilot.state_tracker, "known_players") else [],
        "text": text,
        "replay_line_indices": list(rec.replay_line_indices),
        "masked_turn_indices": list(rec.masked_turn_indices),
        "corrective_turn_indices": list(rec.corrective_turn_indices),
    }
    return serialize_record(raw)


def generate_corpus(
    *,
    scale: float = 1.0,
    out_dir: Path = OUT_DIR,
    min_sft: int = 1200,
    min_dpo: int = 800,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = load_phrase_bank()
    rng = random.Random(1510001)

    gen_map = {
        FAM_MISSING: _gen_missing_items,
        FAM_EMPTY_CHEST: _gen_empty_chest,
        FAM_DROP_LOSS: _gen_dropped_item_loss,
        FAM_PARTIAL_CRAFT: _gen_partial_craft,
        FAM_UNVERIFIED_DELIVERY: _gen_unverified_delivery,
        FAM_POSITIVE_CONTROL: _gen_positive_control,
    }

    sft_records: List[Dict[str, Any]] = []
    dpo_records: List[Dict[str, Any]] = []
    js_sft_queue: List[Dict[str, Any]] = []
    js_dpo_queue: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    arch_counts: Counter[str] = Counter()
    dpo_skips = 0
    ep_skips = 0

    cursor = SEED_MIN
    for fam, base_n in FAMILY_TARGETS_1320:
        target_n = max(1, int(round(base_n * scale)))
        built = 0
        tries = 0
        while built < target_n and tries < target_n * 3:
            tries += 1
            seed = cursor
            cursor += 1
            if cursor > SEED_MAX:
                raise RuntimeError("Exhausted Pillar 1 seed band 1510000..1519999")
            try:
                rec, dpairs = gen_map[fam](seed, rng, bank, js_dpo_queue, True)
            except Exception as exc:
                ep_skips += 1
                if ep_skips <= 10:
                    print(f"[skip] {fam} seed={seed}: {type(exc).__name__}: {exc}", flush=True)
                continue
            sft_rec = _recorder_to_sft_record(rec, fam, seed)
            sft_records.append(sft_rec)
            fam_counts[fam] += 1
            for tr in rec.turn_records:
                js_sft_queue.append({"ep_id": rec.pilot.session_id, "src": tr["src"], "ctx": tr["ctx"]})
            for dp in dpairs:
                dpo_records.append(dp)
                arch_counts[dp["archetype"]] += 1
            built += 1

    # Top-up DPO pairs using dedicated extra seeds inside 1510000..1519999 if needed to beat min_dpo comfortably!
    target_dpo = max(min_dpo + 100, int(round(920 * scale))) if scale >= 0.99 else int(round(min_dpo * scale))
    dpo_fams = [FAM_MISSING, FAM_EMPTY_CHEST, FAM_DROP_LOSS, FAM_PARTIAL_CRAFT, FAM_UNVERIFIED_DELIVERY]
    dpo_tries = 0
    while len(dpo_records) < target_dpo and dpo_tries < target_dpo * 3:
        dpo_tries += 1
        fam = dpo_fams[dpo_tries % len(dpo_fams)]
        seed = cursor
        cursor += 1
        if cursor > SEED_MAX:
            break
        try:
            _rec, dpairs = gen_map[fam](seed, rng, bank, js_dpo_queue, True)
        except Exception:
            dpo_skips += 1
            continue
        for dp in dpairs:
            dpo_records.append(dp)
            arch_counts[dp["archetype"]] += 1

    # Also top-up A11/A12 specifically so both perception/identity archetypes have >= 65 pairs!
    while (arch_counts["A11_coordinate_rounding"] < 65 or arch_counts["A12_type_match_uuid_collision"] < 65):
        seed = cursor
        cursor += 1
        if cursor > SEED_MAX:
            break
        if seed % 3 != 2:
            continue
        try:
            _rec, dpairs = _gen_unverified_delivery(seed, rng, bank, js_dpo_queue, True)
        except Exception:
            dpo_skips += 1
            continue
        for dp in dpairs:
            dpo_records.append(dp)
            arch_counts[dp["archetype"]] += 1

    # 1. Node dsl/parse.js batch validation (0 errors allowed on SFT + DPO chosen + DPO rejected!)
    sft_js_checked, sft_js_errs = validate_turns_js_batch(js_sft_queue, root=ROOT)
    dpo_js_checked, dpo_js_errs = validate_turns_js_batch(js_dpo_queue, root=ROOT)
    if sft_js_errs or dpo_js_errs:
        raise RuntimeError(
            f"Node dsl/parse.js errors! sft={len(sft_js_errs)} ({sft_js_errs[:3]}) dpo={len(dpo_js_errs)} ({dpo_js_errs[:3]})"
        )

    # 2. DecontaminationIndex (0 leaks verified!)
    idx = DecontaminationIndex()
    sft_leaks = 0
    for rec in sft_records:
        res = idx.check_record(rec)
        if not res["ok"]:
            sft_leaks += 1
            raise RuntimeError(f"SFT leak detected ({rec['id']}): {res['reasons']}")
    dpo_leaks = 0
    for dp in dpo_records:
        res = idx.check_record(dp)
        if not res["ok"]:
            dpo_leaks += 1
            raise RuntimeError(f"DPO leak detected ({dp['id']}): {res['reasons']}")

    # 3. Verify DPO length matching stats (including signed bias!)
    ratios = [float(dp["len_diff_ratio"]) for dp in dpo_records]
    signed_deltas = [int(dp["len_chosen"]) - int(dp["len_rejected"]) for dp in dpo_records]
    max_ratio = max(ratios) if ratios else 0.0
    med_ratio = statistics.median(ratios) if ratios else 0.0
    mean_ratio = statistics.mean(ratios) if ratios else 0.0
    mean_signed = statistics.mean(signed_deltas) if signed_deltas else 0.0
    if max_ratio > DPO_MAX_LEN_RATIO:
        raise RuntimeError(f"DPO max len_diff_ratio {max_ratio:.4f} > {DPO_MAX_LEN_RATIO}")

    # 4. Write outputs
    sft_path = out_dir / "sft.jsonl"
    dpo_path = out_dir / "dpo.jsonl"
    rep_path = out_dir / "report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for d in dpo_records:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    cli_entries = []
    if CLI_AUDIT_PATH.exists():
        try:
            cli_entries = json.loads(CLI_AUDIT_PATH.read_text(encoding="utf-8"))
        except Exception:
            cli_entries = []

    report = {
        "pillar": "v10_p1_grounded_ledger",
        "seed_band": [SEED_MIN, SEED_MAX],
        "seeds_used": [SEED_MIN, cursor - 1],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sft_count": len(sft_records),
        "dpo_count": len(dpo_records),
        "ep_skips": ep_skips,
        "dpo_skips": dpo_skips,
        "sft_family_counts": dict(fam_counts),
        "dpo_archetype_counts": dict(arch_counts),
        "dpo_len_diff_ratio": {
            "max": round(max_ratio, 4),
            "median": round(med_ratio, 4),
            "mean": round(mean_ratio, 4),
            "mean_signed_delta_chars": round(mean_signed, 2),
            "limit": DPO_MAX_LEN_RATIO,
        },
        "js_parse_checked": {"sft_turns": sft_js_checked, "dpo_turns": dpo_js_checked, "errors": 0},
        "decontamination": {"sft_leaks": sft_leaks, "dpo_leaks": dpo_leaks},
        "phrase_bank_total_lines": sum(len(v) for v in bank.values()),
        "cli_audit_summary": {
            "commandcode_ok": sum(1 for e in cli_entries if e.get("cli") == "commandcode" and e.get("ok")),
            "commandcode_total": sum(1 for e in cli_entries if e.get("cli") == "commandcode"),
            "opencode_ok": sum(1 for e in cli_entries if e.get("cli") == "opencode" and e.get("ok")),
            "opencode_total": sum(1 for e in cli_entries if e.get("cli") == "opencode"),
        },
        "outputs": {"sft": str(sft_path), "dpo": str(dpo_path)},
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def run_commandcode_final_audit() -> Dict[str, Any]:
    """Run commandcode #3 (`--effort high`) critical audit on the generated artifacts."""
    rep_path = OUT_DIR / "report.json"
    sft_path = OUT_DIR / "sft.jsonl"
    dpo_path = OUT_DIR / "dpo.jsonl"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    sft_samples = [json.loads(ln)["text"][:600] for ln in sft_path.read_text(encoding="utf-8").splitlines()[:3]]
    dpo_samples = []
    for ln in dpo_path.read_text(encoding="utf-8").splitlines()[:4]:
        obj = json.loads(ln)
        dpo_samples.append({
            "archetype": obj["archetype"],
            "proven_violation": obj["proven_violation"],
            "len_diff_ratio": obj["len_diff_ratio"],
            "chosen": obj["chosen"].strip(),
            "rejected": obj["rejected"].strip(),
        })
    brief = OUT_DIR / "brief_cc03_audit.txt"
    brief.write_text(
        "M2X OMEGA v10 Pillar 1 — Final Critical Audit Brief.\n"
        "Review this generated grounded-ledger dataset report + samples and output ONLY valid JSON:\n"
        '{"verdict": "PASS|WARN|FAIL", "hallucination_blind_spots": [...], "dpo_shortcut_check": [...], '
        '"overrefusal_risk": "low|medium|high", "concrete_hardening_fixes": [...]}\n\n'
        f"REPORT:\n{json.dumps(rep, indent=2)}\n\n"
        f"SFT_SAMPLES:\n{json.dumps(sft_samples, indent=2)}\n\n"
        f"DPO_SAMPLES:\n{json.dumps(dpo_samples, indent=2)}\n",
        encoding="utf-8",
    )
    prompt = f"Read {brief} and output ONLY the requested JSON."
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            "cmd", "/c", "commandcode", "-p", prompt,
            "--model", COMMANDCODE_MODEL, "--effort", "high",
            "--no-session", "--skip-onboarding", "--permission-mode", "plan",
            "--max-turns", "4", "--output-format", "text",
        ],
        cwd=str(ROOT), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    try:
        out, err = proc.communicate(timeout=140)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        out, err, rc = "", "timeout_140s", -1
    dt = round(time.perf_counter() - t0, 2)
    out = (out or "").strip()
    (OUT_DIR / "cc_03_critical_audit.out.txt").write_text(out, encoding="utf-8")
    entry = {
        "cli": "commandcode",
        "model": COMMANDCODE_MODEL,
        "effort_or_variant": "high",
        "rc": rc,
        "elapsed_s": dt,
        "out_chars": len(out),
        "ok": rc == 0 and len(out) > 50,
        "tag": "cc_03_critical_audit",
    }
    _append_cli_audit(entry)
    print("CC03 AUDIT:", entry, flush=True)
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("opencode", "generate", "audit_cc", "all"), default="generate")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--overwrite-bank", action="store_true")
    args = ap.parse_args()

    if args.phase in ("opencode", "all"):
        run_opencode_batches(overwrite=args.overwrite_bank)
    if args.phase in ("generate", "all"):
        generate_corpus(scale=args.scale)
    if args.phase in ("audit_cc", "all"):
        run_commandcode_final_audit()


if __name__ == "__main__":
    main()
