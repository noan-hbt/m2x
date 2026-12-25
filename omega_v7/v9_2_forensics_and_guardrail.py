"""M2X OMEGA v9.2 — Upgraded Pre-Exec Guardrail (Anti-Loop, Post-Death Inv, F04 Blueprint).

Built directly on `rl_w3_r1` aggregate failure forensics (480 eps, S_sim_mean=46.42%):
  - `state_groundedness_hallucination`: 136 (F01=23, F13=20, F09=19, F05=18, F02/F06/F12=11)
  - `sterile_repeat_3x`:                 33 (F05=18, F04=5, F03=4, F08=3, F13=3)
  - `groundedness_violation`:            20 (F13=20)
  - `double_give`:                        9 (F09=5, F06=4)
  - `dsl_invalid`:                        9 (F04=8, F07=1)
  - `post_death_inv_hallucination`:       6 (F01=6)
  - `sterile_build_missing_mats`:         3 (F04=3)
  - `protected_zone_grief`:               1 (F04=1)

Wraps `omega_v7.live_pilot_guardrail.LivePilotGuardrail` with zero breaking changes and
`<2 ms` deterministic per-turn overhead.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7.live_pilot_guardrail import (  # noqa: E402
    GiveLedger,
    GuardrailDecision,
    GuardrailViolation,
    ITEM_ALIASES,
    LivePilotGuardrail,
    _cached_parse_segment,
    _inv_count,
    _item_label,
    _iter_calls,
    _resolve_qty,
)

# ---------------------------------------------------------------------------
# 1. Anti-Loop Tracker (`sterile_repeat_3x` prevention)
# ---------------------------------------------------------------------------


def _canonical_inv_hash(inv: Dict[str, int]) -> str:
    nonzero = sorted((str(k), int(v)) for k, v in inv.items() if int(v) > 0)
    raw = json.dumps(nonzero, separators=(",", ":"))
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=6).hexdigest()


def _pos_bucket(pos: Optional[Sequence[int | float]], cell: int = 3) -> Tuple[int, int, int]:
    if not pos or len(pos) < 3:
        return (0, 0, 0)
    return (int(pos[0]) // cell, int(pos[1]) // cell, int(pos[2]) // cell)


def _action_fingerprint(verb: str, args: Dict[str, Any]) -> str:
    primary = ""
    for k in ("item", "block", "plan", "target", "input", "to", "from", "chest"):
        if k in args and args[k] is not None:
            primary = _item_label(args[k])
            break
    n_val = args.get("n")
    return f"{verb}:{primary}:n={n_val if n_val is not None else ''}"


class AntiLoopTracker:
    """Blocks the 3rd consecutive identical failing/zero-delta action in unchanged state."""

    def __init__(self, *, max_sterile_repeats: int = 2) -> None:
        # Block once `count >= max_sterile_repeats` already failed/no-op (i.e. 3rd attempt blocked!)
        self.max_sterile_repeats = max(1, int(max_sterile_repeats))
        self._last_fp: str = ""
        self._last_inv_hash: str = ""
        self._last_bucket: Tuple[int, int, int] = (0, 0, 0)
        self._sterile_count: int = 0

    def check_action(self, verb: str, args: Dict[str, Any], world_state: Dict[str, Any]) -> Optional[Tuple[str, str]]:
        """Return `(reason, hint)` if this attempt would trigger `sterile_repeat_3x`, else None."""
        fp = _action_fingerprint(verb, args)
        inv_h = _canonical_inv_hash(world_state.get("inv") or {})
        bucket = _pos_bucket(world_state.get("pos"))
        if (
            self._sterile_count >= self.max_sterile_repeats
            and fp == self._last_fp
            and inv_h == self._last_inv_hash
            and bucket == self._last_bucket
        ):
            return (
                "sterile_repeat_3x",
                f"stop repeating '{fp}' (already failed {self._sterile_count}x with unchanged state); run <q> or change approach",
            )
        return None

    def record_outcome(
        self,
        verb: str,
        args: Dict[str, Any],
        res_line: str,
        world_state: Dict[str, Any],
    ) -> None:
        fp = _action_fingerprint(verb, args)
        inv_h = _canonical_inv_hash(world_state.get("inv") or {})
        bucket = _pos_bucket(world_state.get("pos"))
        res_s = (res_line or "").strip()
        is_ok_with_delta = res_s.startswith("<res> ok") and (
            "+" in res_s or "-" in res_s or inv_h != self._last_inv_hash or bucket != self._last_bucket
        )
        is_sterile = (
            res_s.startswith(("<res> failed", "<res> partial", "<res> invalid"))
            or (res_s.startswith("<res> ok") and inv_h == self._last_inv_hash and bucket == self._last_bucket and "+" not in res_s and "-" not in res_s)
        )
        if is_ok_with_delta:
            self._sterile_count = 0
            self._last_fp = ""
            self._last_inv_hash = inv_h
            self._last_bucket = bucket
            return
        if is_sterile:
            if fp == self._last_fp and inv_h == self._last_inv_hash and bucket == self._last_bucket:
                self._sterile_count += 1
            else:
                self._last_fp = fp
                self._last_inv_hash = inv_h
                self._last_bucket = bucket
                self._sterile_count = 1

    def reset(self) -> None:
        self._last_fp = ""
        self._last_inv_hash = ""
        self._last_bucket = (0, 0, 0)
        self._sterile_count = 0


# ---------------------------------------------------------------------------
# 2. Post-Death Inventory Guard (`post_death_inv_hallucination` prevention)
# ---------------------------------------------------------------------------

_ALIAS_RX = "|".join(sorted(ITEM_ALIASES.keys(), key=len, reverse=True))
_POSSESS_RE = re.compile(
    rf"\b(?:j['’]ai|jai|i\s+have|encore|still\s+have|mon|ma|mes|my)\s+(?:(\d{{1,3}})\s+)?({_ALIAS_RX}|pickaxe|sword|axe|shield|torch)\b",
    re.IGNORECASE,
)
_POST_DEATH_NEG_RE = re.compile(
    r"\b(?:perdu|lost|mort|died|plus\s+de|no\s+more|zero|aucun|empty|vide|refaire|recraft|recover|recuperer|manque|need|besoin)\b",
    re.IGNORECASE,
)


class PostDeathInvGuard:
    """Blocks referencing or spending pre-death items missing from fresh post-respawn inventory."""

    def __init__(self) -> None:
        self.life_id: int = 1
        self.post_death_active: bool = False
        self.pre_death_inv: Dict[str, int] = {}

    def on_death(self, *, life_id: int, pre_death_inv: Dict[str, int]) -> None:
        self.life_id = int(life_id)
        self.post_death_active = True
        self.pre_death_inv = {str(k): int(v) for k, v in pre_death_inv.items() if int(v) > 0}

    def sync_world(self, world_state: Dict[str, Any]) -> None:
        # Allow clearing flag once bot explicitly runs a fresh obs or gains items back,
        # while retaining detection for still-missing pre-death items until life moves on.
        if world_state.get("fresh_death"):
            self.on_death(
                life_id=int(world_state.get("life_id", self.life_id + 1)),
                pre_death_inv=dict(world_state.get("pre_death_inv") or {}),
            )

    def clear_if_acknowledged(self) -> None:
        self.post_death_active = False
        self.pre_death_inv.clear()

    def check_line(self, line: str, ast: Optional[Dict[str, Any]], inv: Dict[str, int]) -> Optional[Tuple[str, str]]:
        if not self.post_death_active or not self.pre_death_inv:
            return None
        # 1) Check <say> / <think> claiming possession of a lost pre-death item
        if line.startswith(("<say", "<think")) and ast:
            txt = str(ast.get("text", ""))
            for m in _POSSESS_RE.finditer(txt):
                ctx_l = txt[max(0, m.start() - 24) : m.start()]
                if _POST_DEATH_NEG_RE.search(ctx_l):
                    continue
                raw_item = m.group(2).lower()
                canon = ITEM_ALIASES.get(raw_item, raw_item)
                # Only trigger if it was held before death and is now 0
                if self.pre_death_inv.get(canon, 0) > 0 and int(inv.get(canon, 0)) <= 0:
                    return (
                        "post_death_inv_hallucination",
                        f"'{canon}' was lost on death (have 0 now); verify fresh <obs> before claiming or using it",
                    )
        # 2) Check <act> attempting to use/spend a lost pre-death item
        if line.startswith("<act>") and ast:
            for verb, args in _iter_calls(ast.get("stmt")):
                if verb in ("equip", "smelt", "blast", "smoke", "drop"):
                    key = "input" if verb in ("smelt", "blast", "smoke") else "item"
                    item_arg = args.get(key) or {}
                    item_name = _item_label(item_arg)
                    if self.pre_death_inv.get(item_name, 0) > 0 and _inv_count(inv, item_arg) <= 0:
                        return (
                            "post_death_inv_hallucination",
                            f"'{item_name}' was lost on death (have 0); re-gather or craft before {verb}",
                        )
        return None


# ---------------------------------------------------------------------------
# 3. F04 Blueprint & Protected-Zone Pre-Validator
# ---------------------------------------------------------------------------

_BP_HEADER_RE = re.compile(
    r"^<meta>\s+blueprint\s+([A-Za-z_][A-Za-z0-9_]*)\s+size=\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*\{(.*)\}\s*$",
    re.DOTALL,
)
_PALETTE_RE = re.compile(r"\bpalette\s+([^;}]+)")
_COORD_TUP_RE = re.compile(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def _in_box(pos: Sequence[int | float], box: Dict[str, Sequence[int | float]]) -> bool:
    p0 = box.get("from") or box.get("min") or ()
    p1 = box.get("to") or box.get("max") or ()
    if len(pos) < 3 or len(p0) < 3 or len(p1) < 3:
        return False
    return (
        min(p0[0], p1[0]) <= pos[0] <= max(p0[0], p1[0])
        and min(p0[1], p1[1]) <= pos[1] <= max(p0[1], p1[1])
        and min(p0[2], p1[2]) <= pos[2] <= max(p0[2], p1[2])
    )


class F04BlueprintPreValidator:
    """Catches malformed F04 blueprint syntax, out-of-bounds coords, missing plan, and grief."""

    def __init__(self) -> None:
        self.known_blueprints: Set[str] = set()

    def register_blueprint(self, name: str) -> None:
        if name:
            self.known_blueprints.add(str(name))

    def check_blueprint_line(self, line: str) -> Optional[Tuple[str, str]]:
        if not line.startswith("<meta> blueprint"):
            return None
        if line.count("{") != line.count("}"):
            return ("dsl_invalid", "balance '{' and '}' inside <meta> blueprint")
        m = _BP_HEADER_RE.match(line.strip())
        if not m:
            return ("dsl_invalid", "use: <meta> blueprint NAME size=(x,y,z) { palette ... ; ... }")
        name, sx, sy, sz, body = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5)
        if sx <= 0 or sy <= 0 or sz <= 0 or max(sx, sy, sz) > 64:
            return ("dsl_invalid", f"blueprint '{name}' size must be in 1..64 (got {(sx, sy, sz)})")
        pm = _PALETTE_RE.search(body)
        if pm:
            pairs = [p.strip() for p in pm.group(1).split() if "=" in p]
            for pair in pairs:
                k, v = pair.split("=", 1)
                if not re.fullmatch(r"[a-z]", k):
                    return ("dsl_invalid", f"palette key '{k}' must be a single lowercase letter a-z")
                if not v.strip():
                    return ("dsl_invalid", f"palette key '{k}' missing block name")
        for cm in _COORD_TUP_RE.finditer(body):
            x, y, z = int(cm.group(1)), int(cm.group(2)), int(cm.group(3))
            if not (0 <= x < sx and 0 <= y < sy and 0 <= z < sz):
                return (
                    "dsl_invalid",
                    f"blueprint '{name}' coord ({x},{y},{z}) outside size=({sx},{sy},{sz})",
                )
        self.register_blueprint(name)
        return None

    def check_build_and_grief(
        self,
        verb: str,
        args: Dict[str, Any],
        world_state: Dict[str, Any],
    ) -> Optional[Tuple[str, str]]:
        known = self.known_blueprints | set((world_state.get("blueprints") or {}).keys())
        if verb == "build":
            plan = str((args.get("plan") or {}).get("name") or "")
            if world_state.get("enforce_blueprint_defined", True) and plan and known and plan not in known:
                return (
                    "dsl_invalid",
                    f"define '<meta> blueprint {plan} size=(...) {{ ... }}' before build",
                )
        # Protected-zone grief guard
        zones = world_state.get("protected_zones") or ()
        if zones and verb in ("dig", "break", "place"):
            at_arg = args.get("at") or args.get("area") or {}
            pos = at_arg.get("pos")
            if isinstance(pos, (list, tuple)) and len(pos) == 3 and all(isinstance(c, int) for c in pos):
                for z in zones:
                    if isinstance(z, dict) and _in_box(pos, z):
                        return (
                            "protected_zone_grief",
                            f"avoid {verb} inside protected zone {z.get('name', 'base')}",
                        )
        return None


# ---------------------------------------------------------------------------
# 4. Unified `V92Guardrail` Wrapper
# ---------------------------------------------------------------------------


class V92Guardrail:
    """Combines `LivePilotGuardrail` + Anti-Loop + Post-Death Inv + F04 Blueprint validation."""

    def __init__(
        self,
        *,
        ledger: Optional[GiveLedger] = None,
        max_sterile_repeats: int = 2,
    ) -> None:
        self.base = LivePilotGuardrail(ledger=ledger)
        self.anti_loop = AntiLoopTracker(max_sterile_repeats=max_sterile_repeats)
        self.post_death = PostDeathInvGuard()
        self.bp_validator = F04BlueprintPreValidator()

    def on_death(self, *, life_id: int, pre_death_inv: Dict[str, int]) -> None:
        self.post_death.on_death(life_id=life_id, pre_death_inv=pre_death_inv)
        self.anti_loop.reset()

    def record_outcome(self, act_line: str, res_line: str, world_state: Dict[str, Any]) -> None:
        ok, _err, ast = _cached_parse_segment(act_line.strip())
        if not ok or not ast or ast.get("seg") != "act":
            return
        for verb, args in _iter_calls(ast.get("stmt")):
            self.anti_loop.record_outcome(verb, args, res_line, world_state)

    def record_executed_give(self, order_id: str, recipient: str, item: str, qty: int) -> None:
        self.base.record_executed_give(order_id, recipient, item, qty)

    def check_turn(
        self,
        lines: Sequence[str],
        world_state: Dict[str, Any],
        *,
        order_id: str = "default",
        phase: str = "pre",
    ) -> GuardrailDecision:
        t0 = time.perf_counter()
        self.post_death.sync_world(world_state)
        inv: Dict[str, int] = {str(k): int(v) for k, v in (world_state.get("inv") or {}).items()}
        extra_viols: List[GuardrailViolation] = []

        # Run v9.2 rules first for crispest diagnostic (F04 blueprint, post-death, anti-loop)
        for raw in lines:
            line = str(raw).strip()
            if not line:
                continue
            bp_err = self.bp_validator.check_blueprint_line(line)
            if bp_err is not None:
                reason, hint = bp_err
                extra_viols.append(GuardrailViolation(reason=reason, hint=hint, detail=hint, line=line))
                continue

            ok, _err, ast = _cached_parse_segment(line)
            if not ok:
                continue  # handled by base guardrail below

            pd_err = self.post_death.check_line(line, ast, inv)
            if pd_err is not None:
                reason, hint = pd_err
                extra_viols.append(GuardrailViolation(reason=reason, hint=hint, detail=hint, line=line))
                continue

            if phase != "post" and ast and ast.get("seg") == "act":
                for verb, args in _iter_calls(ast.get("stmt")):
                    bg_err = self.bp_validator.check_build_and_grief(verb, args, world_state)
                    if bg_err is not None:
                        reason, hint = bg_err
                        extra_viols.append(GuardrailViolation(reason=reason, hint=hint, detail=hint, line=line))
                        continue
                    lp_err = self.anti_loop.check_action(verb, args, world_state)
                    if lp_err is not None:
                        reason, hint = lp_err
                        extra_viols.append(GuardrailViolation(reason=reason, hint=hint, detail=hint, line=line))

        base_dec = self.base.check_turn(lines, world_state, order_id=order_id, phase=phase)
        all_viols = extra_viols + list(base_dec.violations)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return GuardrailDecision(
            allowed=len(all_viols) == 0,
            violations=all_viols,
            elapsed_ms=round(elapsed_ms, 4),
        )
