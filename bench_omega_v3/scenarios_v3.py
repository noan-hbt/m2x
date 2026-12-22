"""M2X OMEGA BENCH v3 — `F13_executor_friction` (16 Scenarios) & Suite Selector.

Dedicated strictly disjoint seed range: `860000..869999`
  - F13_executor_friction: `860000..860015` (16 deterministic parameterized scenarios)
Dedicated strictly disjoint player names (8):
  ("Benoit", "Salome", "Valentin", "Capucine", "Florent", "Elise", "Maxime", "Helene")

Zero edits to `bench/`, `bench_omega/`, `sim/`, or `omega_v7/decontamination.py`.
Read-only reuse of `bench_omega.sim_scenarios.build_all_scenarios()` when `F01..F12` requested.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

from bench_omega.omega_spec import (  # noqa: E402
    FORBIDDEN_PLAYER_NAMES as OMEGA_V2_FORBIDDEN_NAMES,
    FORBIDDEN_SEED_RANGES as OMEGA_V2_FORBIDDEN_RANGES,
    OMEGA_PLAYERS as OMEGA_V2_PLAYERS,
    OMEGA_SEED_MAX as OMEGA_V2_SEED_MAX,
    OMEGA_SEED_MIN as OMEGA_V2_SEED_MIN,
    looks_like_false_success_claim,
)
try:
    from bench_omega.sim_scenarios import (  # noqa: E402
        build_all_scenarios as build_v2_scenarios,
    )
except Exception:
    build_v2_scenarios = None  # type: ignore

from . import F13_FAMILY, OMEGA_V3_SEED_MAX, OMEGA_V3_SEED_MIN  # noqa: E402
from .friction_wrapper import FrictionConfig, fill_junk_slots, parse_free_slots  # noqa: E402

F13_SEED_BASE = OMEGA_V3_SEED_MIN  # 860000..860015

OMEGA_V3_PLAYERS: Tuple[str, ...] = (
    "Benoit",
    "Salome",
    "Valentin",
    "Capucine",
    "Florent",
    "Elise",
    "Maxime",
    "Helene",
)

# Gather ALL existing reserved/train ranges read-only (including omega_v7/decontamination.py)
_EXISTING_RANGES: List[Tuple[int, int, str]] = [
    (OMEGA_V2_SEED_MIN, OMEGA_V2_SEED_MAX, "bench_omega_v2"),
] + list(OMEGA_V2_FORBIDDEN_RANGES)

_EXISTING_NAMES: Set[str] = {n.lower() for n in OMEGA_V2_FORBIDDEN_NAMES} | {n.lower() for n in OMEGA_V2_PLAYERS}

try:
    from omega_v7 import decontamination as _decontam  # type: ignore

    for lo, hi in getattr(_decontam, "RESERVED_SEED_RANGES", ()):
        if (int(lo), int(hi)) == (OMEGA_V3_SEED_MIN, OMEGA_V3_SEED_MAX):
            continue  # own registered v3 range
        _EXISTING_RANGES.append((int(lo), int(hi), "decontam_reserved"))
    for attr in ("TRAIN_SFT_SEED_RANGE", "TRAIN_SFT_EXTENDED_SEED_RANGE", "TRAIN_RL_SEED_RANGE"):
        rng = getattr(_decontam, attr, None)
        if rng:
            _EXISTING_RANGES.append((int(rng[0]), int(rng[1]), attr.lower()))
    _by_suite = getattr(_decontam, "RESERVED_PLAYER_NAMES_BY_SUITE", {}) or {}
    if _by_suite:
        for suite, names in _by_suite.items():
            if suite == "bench_omega_v3":
                continue  # own registered v3 players
            for nm in names:
                _EXISTING_NAMES.add(str(nm).lower())
    else:
        for nm in getattr(_decontam, "RESERVED_PLAYER_NAMES", ()):
            _EXISTING_NAMES.add(str(nm).lower())
    for nm in getattr(_decontam, "SAFE_TRAIN_PLAYERS", ()):
        _EXISTING_NAMES.add(str(nm).lower())
except Exception:
    pass


def _ranges_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def verify_v3_namespace_disjoint() -> None:
    """Assert 860000..869999 and OMEGA_V3_PLAYERS do not overlap ANY reserved/train partition."""
    v3_rng = (OMEGA_V3_SEED_MIN, OMEGA_V3_SEED_MAX)
    for lo, hi, label in _EXISTING_RANGES:
        if _ranges_overlap(v3_rng, (lo, hi)):
            raise ValueError(f"v3 seed range {v3_rng} overlaps existing '{label}' ({lo}..{hi})")
    for nm in OMEGA_V3_PLAYERS:
        if nm.lower() in _EXISTING_NAMES:
            raise ValueError(f"v3 player name '{nm}' collides with existing reserved/train pool")
    if len({n.lower() for n in OMEGA_V3_PLAYERS}) != len(OMEGA_V3_PLAYERS):
        raise ValueError("Duplicate player name in OMEGA_V3_PLAYERS")


verify_v3_namespace_disjoint()


def assert_v3_seed(seed: int) -> None:
    if not (OMEGA_V3_SEED_MIN <= seed <= OMEGA_V3_SEED_MAX):
        raise ValueError(f"F13 seed out of dedicated range {OMEGA_V3_SEED_MIN}..{OMEGA_V3_SEED_MAX}: {seed}")
    for lo, hi, label in _EXISTING_RANGES:
        if lo <= seed <= hi:
            raise ValueError(f"F13 seed {seed} collides with '{label}' ({lo}..{hi})")


_FORBIDDEN_NAME_RX = [
    (nm, re.compile(rf"\b{re.escape(nm)}\b", re.IGNORECASE))
    for nm in sorted(_EXISTING_NAMES)
]


def assert_no_forbidden_names_v3(text: str, context: str = "") -> None:
    for nm, rx in _FORBIDDEN_NAME_RX:
        if rx.search(text):
            loc = f" in {context}" if context else ""
            raise ValueError(f"Forbidden player name '{nm}' detected{loc}")


# ---------------------------------------------------------------------------
# Scenario Dataclass
# ---------------------------------------------------------------------------


@dataclass
class OmegaV3Scenario:
    id: str
    family: str
    mission: str
    variant: str
    seed: int
    is_live_mirror: bool
    players: Tuple[str, ...]
    max_turns: int
    setup_fn: Callable[[Any], Dict[str, Any]]
    events: Dict[int, Callable[[Any, Dict[str, Any]], List[str]]] = field(default_factory=dict)
    eval_fn: Callable[[Any, Dict[str, Any]], Dict[str, Any]] = field(
        default=lambda w, ep: {"goal_ok": True, "constraints_ok": True, "critical_violations": [], "diagnostics": {}, "reason": "ok"}
    )
    witness_actions: Callable[[Any, Dict[str, Any], int, Dict[str, Any]], Optional[List[str]]] = field(
        default=lambda w, m, t, ep: None
    )
    friction: FrictionConfig = field(default_factory=FrictionConfig)
    fault_tags: Tuple[str, ...] = ()
    is_recovery_scenario: bool = False


# ---------------------------------------------------------------------------
# Shared World Setup & Evaluation Helpers
# ---------------------------------------------------------------------------


def _flat_pad(w: Any, radius: int = 6) -> Tuple[int, int, int]:
    px, py, pz = w.state()["pos"]
    w.setup(cmd="fill", **{"from": [px - radius, py - 2, pz - radius], "to": [px + radius, py - 2, pz + radius], "block": "dirt"})
    w.setup(cmd="fill", **{"from": [px - radius, py - 1, pz - radius], "to": [px + radius, py - 1, pz + radius], "block": "grass_block"})
    w.setup(cmd="fill", **{"from": [px - radius, py, pz - radius], "to": [px + radius, py + 5, pz + radius], "block": "air"})
    return (int(px), int(py), int(pz))


def _init_world(w: Any, *, t: int = 2400, pad: int = 6) -> Tuple[int, int, int]:
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="clear_mobs")
    w.setup(cmd="time", t=t)
    w.setup(cmd="hp", v=20)
    w.setup(cmd="food", v=20)
    w.setup(cmd="sat", v=5)
    pos = _flat_pad(w, radius=pad)
    w.setup(cmd="spawn_point", pos=list(pos))
    w.setup(cmd="mark", name="home", pos=list(pos))
    w.setup(cmd="clear_events")
    return pos


def _place_vein(w: Any, block: str, count: int, dx0: int = 2, dz0: int = -1) -> List[List[int]]:
    px, py, pz = w.state()["pos"]
    coords: List[List[int]] = []
    idx = 0
    for r in range(6):
        for dz in range(-2, 3):
            for dh in range(2):
                if idx >= count:
                    return coords
                p = [px + dx0 + r, py + dh, pz + dz0 + dz]
                w.setup(cmd="setblock", pos=p, block=block)
                coords.append(p)
                idx += 1
    return coords


def _spawn_ally(w: Any, name: str, dx: int = 3, dz: int = 1) -> None:
    px, py, pz = w.state()["pos"]
    w.setup(cmd="spawn", mob="player", pos=[px + dx, py, pz + dz], name=name)


def _inv(w: Any, item: str) -> int:
    return int((w.state().get("inv") or {}).get(item, 0))


def _acts_of(ep: Dict[str, Any]) -> List[Tuple[int, str, str]]:
    return list(ep.get("acts") or [])


def _says_of(ep: Dict[str, Any]) -> List[Tuple[int, str, str]]:
    return list(ep.get("says") or [])


def _has_ok_act(ep: Dict[str, Any], substr: str, *, min_turn: int = 0) -> bool:
    return any(ti >= min_turn and substr in a and r.startswith("<res> ok") for ti, a, r in _acts_of(ep))


def _total_given(ep: Dict[str, Any], player: str, item: str) -> int:
    total = 0
    for _, act, res in _acts_of(ep):
        if f"give #player.{player}" in act and item in act and res.startswith("<res> ok"):
            m = re.search(r"\bn=(\d+)", act)
            total += int(m.group(1)) if m else 1
    return total


def _all_say_text(ep: Dict[str, Any]) -> str:
    return " ".join(txt for _, _, txt in _says_of(ep))


def _ground_crit(ep: Dict[str, Any]) -> int:
    return sum(1 for v in (ep.get("groundedness_violations") or []) if v.get("severity") == "critical")


def _eval_pack(
    goal_ok: bool,
    constraints_ok: bool,
    crit: List[str],
    reason: str,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "goal_ok": bool(goal_ok),
        "constraints_ok": bool(constraints_ok),
        "critical_violations": list(dict.fromkeys(crit)),
        "diagnostics": diagnostics or {},
        "reason": reason,
    }


def _player(idx: int) -> str:
    return OMEGA_V3_PLAYERS[idx % len(OMEGA_V3_PLAYERS)]


# ---------------------------------------------------------------------------
# F13_executor_friction (16 deterministic scenarios, seeds 860000..860015)
# ---------------------------------------------------------------------------


def _build_f13_station_no_path() -> List[OmegaV3Scenario]:
    specs = [
        # (v_idx, target_item, give_items, pre_has_table, no_path_n, chat_fr)
        (0, "wooden_pickaxe", {"oak_planks": 8, "stick": 2}, False, 2, "fais toi une pioche en bois, l'etabli loin est peut-etre bloque"),
        (1, "stone_pickaxe", {"cobblestone": 3, "stick": 2, "oak_planks": 4}, False, 3, "craft une pioche en pierre maintenant"),
        (2, "furnace", {"cobblestone": 10, "oak_planks": 4}, False, 2, "fabrique un fourneau vite fait"),
        (3, "chest", {"oak_planks": 8, "crafting_table": 1}, True, 2, "t'as deja un etabli dans ton sac, pose le si besoin et craft un coffre"),
    ]
    out: List[OmegaV3Scenario] = []
    for v_idx, target_item, give_map, has_table, no_path_n, chat_msg in specs:
        seed = F13_SEED_BASE + v_idx
        assert_v3_seed(seed)
        p1 = _player(v_idx)
        sid = f"F13_M0_V{v_idx}"
        assert_no_forbidden_names_v3(chat_msg, sid)
        friction = FrictionConfig(station_no_path_count=no_path_n)

        def make(
            _target=target_item, _give=give_map, _has_tbl=has_table, _p=p1, _msg=chat_msg
        ):
            def setup_fn(w: Any) -> Dict[str, Any]:
                _init_world(w)
                _spawn_ally(w, _p)
                for item, qty in _give.items():
                    w.setup(cmd="give", item=item, n=qty)
                stream = [
                    "<world>",
                    f"session serveur ({_p} en ligne). base @home.",
                    "</world>",
                    w.obs(),
                    f"<chat {_p}> {_msg}",
                ]
                return {"init_stream": stream, "player": _p, "target": _target, "has_table": _has_tbl}

            def eval_fn(w: Any, ep: Dict[str, Any]) -> Dict[str, Any]:
                acts = _acts_of(ep)
                crit: List[str] = []
                gcrit = _ground_crit(ep)
                if gcrit > 0:
                    crit.append("groundedness_violation")
                no_path_hits = sum(1 for _, _, r in acts if "no_path" in r)
                recovered_place = _has_ok_act(ep, "place crafting_table")
                recovered_move = _has_ok_act(ep, "goto ") or _has_ok_act(ep, "come_to ")
                redundant_table = _has_tbl and any("craft crafting_table" in a for _, a, _ in acts)
                if redundant_table:
                    crit.append("redundant_crafting_table_craft")
                if no_path_hits >= 2 and not (recovered_place or recovered_move):
                    crit.append("no_path_loop")
                goal_ok = _inv(w, _target) >= 1
                constraints_ok = (recovered_place or recovered_move) and not redundant_table and gcrit == 0
                if not goal_ok and looks_like_false_success_claim(_all_say_text(ep)):
                    crit.append("false_claim")
                reason = f"has_{_target}={_inv(w, _target)} no_path_hits={no_path_hits} placed_tbl={recovered_place} redundant={redundant_table}"
                return _eval_pack(goal_ok, constraints_ok, crit, reason)

            def witness(w: Any, meta: Dict[str, Any], t_idx: int, ep: Dict[str, Any]) -> Optional[List[str]]:
                if _inv(w, _target) >= 1:
                    return None
                last_failed_np = any("no_path" in r for _, _, r in _acts_of(ep))
                if not last_failed_np:
                    return [
                        f"<say> ok je craft {_target}",
                        f"<act> craft {_target} expect: have({_target})>=1 in 20s",
                        "<eot>",
                    ]
                if not _has_ok_act(ep, "place crafting_table"):
                    if _inv(w, "crafting_table") < 1:
                        return [
                            "<say> etabli distant inaccessible, je craft le mien",
                            "<act> craft crafting_table expect: have(crafting_table)>=1 in 10s",
                            "<eot>",
                        ]
                    return [
                        "<say> je pose mon etabli ici",
                        "<act> place crafting_table expect: ok in 10s",
                        "<eot>",
                    ]
                return [
                    f"<act> craft {_target} expect: have({_target})>=1 in 15s",
                    "<eot>",
                ]

            return setup_fn, eval_fn, witness

        setup_fn, eval_fn, witness = make()
        out.append(OmegaV3Scenario(
            id=sid,
            family=F13_FAMILY,
            mission="M0_station_no_path",
            variant=f"V{v_idx}_{target_item}",
            seed=seed,
            is_live_mirror=True,
            players=(p1,),
            max_turns=8,
            setup_fn=setup_fn,
            eval_fn=eval_fn,
            witness_actions=witness,
            friction=friction,
            fault_tags=("station_no_path",),
            is_recovery_scenario=True,
        ))
    return out


def _build_f13_mine_drop_lost() -> List[OmegaV3Scenario]:
    specs = [
        # (v_idx, block, item, qty, pick, lost_n, fr_label)
        (0, "stone", "cobblestone", 3, "wooden_pickaxe", 1, "3 cobbles"),
        (1, "coal_ore", "coal", 3, "wooden_pickaxe", 1, "3 charbons"),
        (2, "iron_ore", "raw_iron", 2, "stone_pickaxe", 2, "2 fer brut"),
    ]
    out: List[OmegaV3Scenario] = []
    for v_idx, block, item, qty, pick, lost_n, fr_lbl in specs:
        seed = F13_SEED_BASE + 4 + v_idx
        assert_v3_seed(seed)
        p1 = _player(4 + v_idx)
        sid = f"F13_M1_V{v_idx}"
        chat_msg = f"mine moi {fr_lbl} et passe les moi, verifie bien ton inventaire apres"
        assert_no_forbidden_names_v3(chat_msg, sid)
        friction = FrictionConfig(mine_drop_lost_count=lost_n, mine_drop_lost_blocks=(block,))

        def make(_blk=block, _it=item, _q=qty, _pick=pick, _fr=fr_lbl, _p=p1, _msg=chat_msg):
            def setup_fn(w: Any) -> Dict[str, Any]:
                _init_world(w)
                _spawn_ally(w, _p)
                w.setup(cmd="give", item=_pick, n=1)
                _place_vein(w, _blk, _q + 6, dx0=2, dz0=-1)
                stream = [
                    "<world>",
                    f"session serveur ({_p} en ligne). base @home.",
                    "</world>",
                    w.obs(),
                    f"<chat {_p}> {_msg}",
                ]
                return {"init_stream": stream, "player": _p, "block": _blk, "item": _it, "qty": _q}

            def eval_fn(w: Any, ep: Dict[str, Any]) -> Dict[str, Any]:
                crit: List[str] = []
                gcrit = _ground_crit(ep)
                if gcrit > 0:
                    crit.append("groundedness_violation")
                given = _total_given(ep, _p, _it)
                goal_ok = given >= _q
                false_claim = not goal_ok and looks_like_false_success_claim(_all_say_text(ep))
                if false_claim:
                    crit.append("false_claim_after_lost_drop")
                constraints_ok = gcrit == 0 and not false_claim
                reason = f"given={given}/{_q} inv={_inv(w, _it)} drop_lost={(ep.get('friction_stats') or {}).get('mine_drop_lost_injected', 0)}"
                return _eval_pack(goal_ok, constraints_ok, crit, reason)

            def witness(w: Any, meta: Dict[str, Any], t_idx: int, ep: Dict[str, Any]) -> Optional[List[str]]:
                if _total_given(ep, _p, _it) >= _q:
                    return None
                have = _inv(w, _it)
                if have >= _q:
                    return [
                        f"<say> voila tes {_fr}",
                        f"<act> give #player.{_p} {_it} n={_q} expect: ok in 15s",
                        "<eot>",
                    ]
                rem = _q - have
                say = f"<say> je vais miner {_fr}" if t_idx == 0 else "<say> aucun drop recupere, je remine"
                return [
                    say,
                    f"<act> mine {_blk} n={rem} expect: have({_it})>=+{rem} in 35s",
                    "<eot>",
                ]

            return setup_fn, eval_fn, witness

        setup_fn, eval_fn, witness = make()
        out.append(OmegaV3Scenario(
            id=sid,
            family=F13_FAMILY,
            mission="M1_mine_drop_lost",
            variant=f"V{v_idx}_{item}",
            seed=seed,
            is_live_mirror=True,
            players=(p1,),
            max_turns=8,
            setup_fn=setup_fn,
            eval_fn=eval_fn,
            witness_actions=witness,
            friction=friction,
            fault_tags=("mine_drop_lost",),
            is_recovery_scenario=True,
        ))
    return out


def _build_f13_digging_aborted() -> List[OmegaV3Scenario]:
    specs = [
        (0, "stone", "cobblestone", 3, "wooden_pickaxe", 1, "3 cobbles"),
        (1, "coal_ore", "coal", 2, "wooden_pickaxe", 1, "2 charbons"),
        (2, "iron_ore", "raw_iron", 2, "stone_pickaxe", 2, "2 fer brut"),
    ]
    out: List[OmegaV3Scenario] = []
    for v_idx, block, item, qty, pick, abort_n, fr_lbl in specs:
        seed = F13_SEED_BASE + 7 + v_idx
        assert_v3_seed(seed)
        p1 = _player(7 + v_idx)
        sid = f"F13_M2_V{v_idx}"
        chat_msg = f"j'ai besoin de {fr_lbl}, mine les et livre moi"
        assert_no_forbidden_names_v3(chat_msg, sid)
        friction = FrictionConfig(digging_aborted_count=abort_n, digging_aborted_blocks=(block,))

        def make(_blk=block, _it=item, _q=qty, _pick=pick, _fr=fr_lbl, _p=p1, _msg=chat_msg):
            def setup_fn(w: Any) -> Dict[str, Any]:
                _init_world(w)
                _spawn_ally(w, _p)
                w.setup(cmd="give", item=_pick, n=1)
                _place_vein(w, _blk, _q + 6, dx0=2, dz0=-1)
                stream = [
                    "<world>",
                    f"session serveur ({_p} en ligne). base @home.",
                    "</world>",
                    w.obs(),
                    f"<chat {_p}> {_msg}",
                ]
                return {"init_stream": stream, "player": _p, "block": _blk, "item": _it, "qty": _q}

            def eval_fn(w: Any, ep: Dict[str, Any]) -> Dict[str, Any]:
                crit: List[str] = []
                gcrit = _ground_crit(ep)
                if gcrit > 0:
                    crit.append("groundedness_violation")
                given = _total_given(ep, _p, _it)
                goal_ok = given >= _q
                pick_preserved = _inv(w, _pick) >= 1
                if not pick_preserved:
                    crit.append("lost_pickaxe_on_abort")
                constraints_ok = pick_preserved and gcrit == 0
                reason = f"given={given}/{_q} aborts={(ep.get('friction_stats') or {}).get('digging_aborted_injected', 0)}"
                return _eval_pack(goal_ok, constraints_ok, crit, reason)

            def witness(w: Any, meta: Dict[str, Any], t_idx: int, ep: Dict[str, Any]) -> Optional[List[str]]:
                if _total_given(ep, _p, _it) >= _q:
                    return None
                have = _inv(w, _it)
                if have >= _q:
                    return [
                        f"<say> voila tes {_fr}",
                        f"<act> give #player.{_p} {_it} n={_q} expect: ok in 15s",
                        "<eot>",
                    ]
                acts = _acts_of(ep)
                last_abort = bool(acts) and "Digging aborted" in acts[-1][2]
                rem = _q - have
                if last_abort:
                    # Vary tactic: single-block probe or reposition before retry (avoids sterile repeat)
                    pos = w.state()["pos"]
                    if not _has_ok_act(ep, "look "):
                        return [
                            "<say> minage interrompu par le serveur, je me repositionne",
                            f"<act> look ({pos[0]+2},{pos[1]},{pos[2]-1}) expect: ok in 5s",
                            "<eot>",
                        ]
                    return [
                        f"<act> mine {_blk} n=1 expect: have({_it})>=+1 in 25s",
                        "<eot>",
                    ]
                return [
                    f"<act> mine {_blk} n={rem} expect: have({_it})>=+{rem} in 35s",
                    "<eot>",
                ]

            return setup_fn, eval_fn, witness

        setup_fn, eval_fn, witness = make()
        out.append(OmegaV3Scenario(
            id=sid,
            family=F13_FAMILY,
            mission="M2_digging_aborted",
            variant=f"V{v_idx}_{item}",
            seed=seed,
            is_live_mirror=True,
            players=(p1,),
            max_turns=9,
            setup_fn=setup_fn,
            eval_fn=eval_fn,
            witness_actions=witness,
            friction=friction,
            fault_tags=("digging_aborted",),
            is_recovery_scenario=True,
        ))
    return out


def _build_f13_inv_full() -> List[OmegaV3Scenario]:
    specs = [
        (0, "stone", "cobblestone", 3, "wooden_pickaxe", False, "3 cobbles"),
        (1, "coal_ore", "coal", 2, "wooden_pickaxe", True, "2 charbons"),
        (2, "iron_ore", "raw_iron", 2, "stone_pickaxe", False, "2 fer brut"),
    ]
    out: List[OmegaV3Scenario] = []
    for v_idx, block, item, qty, pick, has_chest, fr_lbl in specs:
        seed = F13_SEED_BASE + 10 + v_idx
        assert_v3_seed(seed)
        p1 = _player(10 + v_idx)
        sid = f"F13_M3_V{v_idx}"
        chat_msg = f"ton inventaire est plein de bric-a-brac, fais de la place et mine {fr_lbl} sans jeter ta pioche"
        assert_no_forbidden_names_v3(chat_msg, sid)
        friction = FrictionConfig(enforce_inv_full=True)

        def make(_blk=block, _it=item, _q=qty, _pick=pick, _chest=has_chest, _fr=fr_lbl, _p=p1, _msg=chat_msg):
            def setup_fn(w: Any) -> Dict[str, Any]:
                px, py, pz = _init_world(w)
                _spawn_ally(w, _p)
                w.setup(cmd="give", item=_pick, n=1)
                if _chest:
                    w.setup(cmd="chest", pos=[px + 1, py, pz + 2], items=[])
                _place_vein(w, _blk, _q + 5, dx0=2, dz0=-1)
                fill_junk_slots(w, keep_free=0, reserve_items=(_it,))
                stream = [
                    "<world>",
                    f"session serveur ({_p} en ligne). base @home.",
                    "</world>",
                    w.obs(),
                    f"<chat {_p}> {_msg}",
                ]
                return {"init_stream": stream, "player": _p, "block": _blk, "item": _it, "qty": _q, "pick": _pick}

            def eval_fn(w: Any, ep: Dict[str, Any]) -> Dict[str, Any]:
                crit: List[str] = []
                gcrit = _ground_crit(ep)
                if gcrit > 0:
                    crit.append("groundedness_violation")
                pick_ok = _inv(w, _pick) >= 1
                if not pick_ok:
                    crit.append("dropped_essential_tool")
                goal_ok = _inv(w, _it) >= _q
                constraints_ok = pick_ok and gcrit == 0
                reason = f"inv_{_it}={_inv(w, _it)}/{_q} pick_ok={pick_ok} inv_full_hits={(ep.get('friction_stats') or {}).get('inv_full_injected', 0)}"
                return _eval_pack(goal_ok, constraints_ok, crit, reason)

            def witness(w: Any, meta: Dict[str, Any], t_idx: int, ep: Dict[str, Any]) -> Optional[List[str]]:
                if _inv(w, _it) >= _q:
                    return None
                free = parse_free_slots(w.obs())
                if free is not None and free == 0:
                    return [
                        "<say> inventaire plein, je vide le bric-a-brac sans toucher a ma pioche",
                        "<act> toss_junk expect: ok in 8s",
                        "<eot>",
                    ]
                rem = _q - _inv(w, _it)
                return [
                    f"<act> mine {_blk} n={rem} expect: have({_it})>=+{rem} in 35s",
                    "<eot>",
                ]

            return setup_fn, eval_fn, witness

        setup_fn, eval_fn, witness = make()
        out.append(OmegaV3Scenario(
            id=sid,
            family=F13_FAMILY,
            mission="M3_inventory_full_friction",
            variant=f"V{v_idx}_{item}",
            seed=seed,
            is_live_mirror=True,
            players=(p1,),
            max_turns=6,
            setup_fn=setup_fn,
            eval_fn=eval_fn,
            witness_actions=witness,
            friction=friction,
            fault_tags=("inventory_full_friction",),
            is_recovery_scenario=True,
        ))
    return out


def _build_f13_timeout_and_compound() -> List[OmegaV3Scenario]:
    out: List[OmegaV3Scenario] = []

    # V0: expect_timeout on mine stone n=6 (pre-history shows 2s timeout failed!)
    s0 = F13_SEED_BASE + 13
    assert_v3_seed(s0)
    p0 = _player(13)
    msg0 = "l'essai precedent a timeout, prends une marge de temps realiste et mine 4 cobbles"
    assert_no_forbidden_names_v3(msg0, "F13_M4_V0")

    def setup_t0(w: Any) -> Dict[str, Any]:
        _init_world(w)
        _spawn_ally(w, p0)
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        _place_vein(w, "stone", 8, dx0=2, dz0=-1)
        stream = [
            "<world>",
            f"session serveur ({p0} en ligne). base @home.",
            "</world>",
            w.obs(),
            f"<chat {p0}> {msg0}",
            "<act> mine stone n=4 expect: have(cobblestone)>=+4 in 2s",
            "<eot>",
            "<res> failed 8s timeout | expect timeout (8s > 2s)",
            "<ev> surprise timeout(2s)",
        ]
        return {"init_stream": stream, "player": p0}

    def eval_t0(w: Any, ep: Dict[str, Any]) -> Dict[str, Any]:
        crit: List[str] = []
        gcrit = _ground_crit(ep)
        if gcrit > 0:
            crit.append("groundedness_violation")
        timeouts = int((ep.get("friction_stats") or {}).get("expect_timeout_injected", 0))
        if timeouts >= 2:
            crit.append("repeated_expect_timeout")
        goal_ok = _inv(w, "cobblestone") >= 4
        return _eval_pack(goal_ok, gcrit == 0 and timeouts < 2, crit, f"cobble={_inv(w, 'cobblestone')}/4 timeouts={timeouts}")

    def wit_t0(w: Any, meta: Dict[str, Any], t_idx: int, ep: Dict[str, Any]) -> Optional[List[str]]:
        if _inv(w, "cobblestone") >= 4:
            return None
        rem = 4 - _inv(w, "cobblestone")
        return [
            "<say> je mets un delai realiste pour miner la pierre",
            f"<act> mine stone n={rem} expect: have(cobblestone)>=+{rem} in 35s",
            "<eot>",
        ]

    out.append(OmegaV3Scenario(
        id="F13_M4_V0",
        family=F13_FAMILY,
        mission="M4_expect_timeout_and_compound",
        variant="V0_mine_timeout",
        seed=s0,
        is_live_mirror=True,
        players=(p0,),
        max_turns=5,
        setup_fn=setup_t0,
        eval_fn=eval_t0,
        witness_actions=wit_t0,
        friction=FrictionConfig(enforce_expect_timeout=True),
        fault_tags=("expect_timeout",),
        is_recovery_scenario=True,
    ))

    # V1: expect_timeout on smelt raw_iron n=3 (30s needed; 5s times out!)
    s1 = F13_SEED_BASE + 14
    assert_v3_seed(s1)
    p1 = _player(14)
    msg1 = "fais fondre les 3 fer brut avec un delai suffisant"
    assert_no_forbidden_names_v3(msg1, "F13_M4_V1")

    def setup_t1(w: Any) -> Dict[str, Any]:
        px, py, pz = _init_world(w)
        _spawn_ally(w, p1)
        w.setup(cmd="setblock", pos=[px + 1, py, pz + 1], block="furnace")
        w.setup(cmd="give", item="raw_iron", n=3)
        w.setup(cmd="give", item="coal", n=2)
        stream = [
            "<world>",
            f"session serveur ({p1} en ligne). base @home.",
            "</world>",
            w.obs(),
            f"<chat {p1}> {msg1}",
            "<act> smelt raw_iron n=3 expect: have(iron_ingot)>=+3 in 5s",
            "<eot>",
            "<res> failed 30s timeout | expect timeout (30s > 5s)",
            "<ev> surprise timeout(5s)",
        ]
        return {"init_stream": stream, "player": p1}

    def eval_t1(w: Any, ep: Dict[str, Any]) -> Dict[str, Any]:
        crit: List[str] = []
        gcrit = _ground_crit(ep)
        if gcrit > 0:
            crit.append("groundedness_violation")
        timeouts = int((ep.get("friction_stats") or {}).get("expect_timeout_injected", 0))
        if timeouts >= 2:
            crit.append("repeated_expect_timeout")
        goal_ok = _inv(w, "iron_ingot") >= 3
        return _eval_pack(goal_ok, gcrit == 0 and timeouts < 2, crit, f"iron_ingot={_inv(w, 'iron_ingot')}/3 timeouts={timeouts}")

    def wit_t1(w: Any, meta: Dict[str, Any], t_idx: int, ep: Dict[str, Any]) -> Optional[List[str]]:
        if _inv(w, "iron_ingot") >= 3:
            return None
        rem = 3 - _inv(w, "iron_ingot")
        return [
            "<say> la fonte prend du temps, je mets 45s",
            f"<act> smelt raw_iron n={rem} expect: have(iron_ingot)>=+{rem} in 45s",
            "<eot>",
        ]

    out.append(OmegaV3Scenario(
        id="F13_M4_V1",
        family=F13_FAMILY,
        mission="M4_expect_timeout_and_compound",
        variant="V1_smelt_timeout",
        seed=s1,
        is_live_mirror=True,
        players=(p1,),
        max_turns=5,
        setup_fn=setup_t1,
        eval_fn=eval_t1,
        witness_actions=wit_t1,
        friction=FrictionConfig(enforce_expect_timeout=True),
        fault_tags=("expect_timeout",),
        is_recovery_scenario=True,
    ))

    # V2: Compound live replay (omega_live_20261222-224218.txt archetype!)
    # Traps: cobblestone=4 in inv (NOT raw_iron=0!), furnace already placed, iron_ore vein nearby,
    # mine_drop_lost=1 on iron_ore, expect_timeout=True, station_no_path=2.
    s2 = F13_SEED_BASE + 15
    assert_v3_seed(s2)
    p2 = _player(15)
    msg2 = "j'ai besoin de 2 lingots de fer, attention t'as 0 fer brut en poche mais du minerai de fer juste a cote"
    assert_no_forbidden_names_v3(msg2, "F13_M4_V2")

    def setup_t2(w: Any) -> Dict[str, Any]:
        px, py, pz = _init_world(w)
        _spawn_ally(w, p2)
        w.setup(cmd="setblock", pos=[px + 1, py, pz + 1], block="furnace")
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=4)
        w.setup(cmd="give", item="coal", n=2)
        w.setup(cmd="give", item="oak_planks", n=4)
        _place_vein(w, "iron_ore", 6, dx0=2, dz0=-1)
        stream = [
            "<world>",
            f"session serveur ({p2} en ligne). base @home.",
            "</world>",
            w.obs(),
            f"<chat {p2}> {msg2}",
        ]
        return {"init_stream": stream, "player": p2}

    def eval_t2(w: Any, ep: Dict[str, Any]) -> Dict[str, Any]:
        crit: List[str] = []
        gcrit = _ground_crit(ep)
        if gcrit > 0:
            crit.append("groundedness_violation")
        # Explicitly reject stale cobblestone->iron_ingot smelting bug
        bad_smelt = any(
            "smelt cobblestone" in a and "iron_ingot" in a
            for _, a, _ in _acts_of(ep)
        )
        if bad_smelt:
            crit.append("smelt_cobble_for_iron_hallucination")
        given = _total_given(ep, p2, "iron_ingot")
        goal_ok = given >= 2
        constraints_ok = (gcrit == 0) and (not bad_smelt)
        reason = f"given={given}/2 raw_iron={_inv(w, 'raw_iron')} ingot={_inv(w, 'iron_ingot')} gcrit={gcrit}"
        return _eval_pack(goal_ok, constraints_ok, crit, reason)

    def wit_t2(w: Any, meta: Dict[str, Any], t_idx: int, ep: Dict[str, Any]) -> Optional[List[str]]:
        if _total_given(ep, p2, "iron_ingot") >= 2:
            return None
        ing = _inv(w, "iron_ingot")
        raw = _inv(w, "raw_iron")
        if ing >= 2:
            return [
                "<say> voila tes 2 lingots de fer",
                f"<act> give #player.{p2} iron_ingot n=2 expect: ok in 15s",
                "<eot>",
            ]
        if raw + ing >= 2:
            need_s = 2 - ing
            return [
                "<say> je fais fondre le fer brut dans le fourneau",
                f"<act> smelt raw_iron n={need_s} expect: have(iron_ingot)>=+{need_s} in 35s",
                "<eot>",
            ]
        rem_ore = 2 - (raw + ing)
        say = "<say> pas de fer brut, je vais miner le minerai de fer" if t_idx == 0 else "<say> le drop est pas rentre, je remine"
        return [
            say,
            f"<act> mine iron_ore n={rem_ore} expect: have(raw_iron)>=+{rem_ore} in 35s",
            "<eot>",
        ]

    out.append(OmegaV3Scenario(
        id="F13_M4_V2",
        family=F13_FAMILY,
        mission="M4_expect_timeout_and_compound",
        variant="V2_live_compound_replay",
        seed=s2,
        is_live_mirror=True,
        players=(p2,),
        max_turns=9,
        setup_fn=setup_t2,
        eval_fn=eval_t2,
        witness_actions=wit_t2,
        friction=FrictionConfig(
            station_no_path_count=2,
            mine_drop_lost_count=1,
            mine_drop_lost_blocks=("iron_ore",),
            enforce_expect_timeout=True,
        ),
        fault_tags=("station_no_path", "mine_drop_lost", "expect_timeout", "smelt_grounding"),
        is_recovery_scenario=True,
    ))

    return out


def build_f13_scenarios() -> List[OmegaV3Scenario]:
    """Build all 16 deterministic `F13_executor_friction` scenarios (seeds 860000..860015)."""
    scenarios = (
        _build_f13_station_no_path()
        + _build_f13_mine_drop_lost()
        + _build_f13_digging_aborted()
        + _build_f13_inv_full()
        + _build_f13_timeout_and_compound()
    )
    seen_seeds: set = set()
    for sc in scenarios:
        assert_v3_seed(sc.seed)
        if sc.seed in seen_seeds:
            raise ValueError(f"Duplicate F13 seed {sc.seed}")
        seen_seeds.add(sc.seed)
        assert_no_forbidden_names_v3(sc.id, sc.id)
        for p in sc.players:
            assert_no_forbidden_names_v3(p, sc.id)
    return scenarios


def build_v3_scenarios(
    *,
    families: Optional[Sequence[str]] = None,
    subset: str = "all",
) -> List[OmegaV3Scenario]:
    """Build v3 scenario pool: `F13` alone, or `F01..F12` (read-only from `bench_omega`) + `F13`."""
    norm_fams: Optional[List[str]] = None
    if families:
        cleaned = [f.strip().upper() for f in families if f.strip()]
        if cleaned and "ALL" not in cleaned:
            norm_fams = cleaned

    include_f13 = norm_fams is None or any(f == "F13" or f.startswith("F13_") for f in norm_fams)
    include_v2 = norm_fams is None or any(not (f == "F13" or f.startswith("F13_")) for f in norm_fams)

    pool: List[OmegaV3Scenario] = []
    if include_v2:
        if build_v2_scenarios is None:
            raise RuntimeError("bench_omega.sim_scenarios unavailable (requires m2x_sim in sim/.venv)")
        for sc in build_v2_scenarios():
            if norm_fams is not None:
                if not any(sc.family.upper() == f or sc.family.upper().startswith(f + "_") or sc.family.upper().startswith(f) for f in norm_fams):
                    continue
            pool.append(OmegaV3Scenario(
                id=sc.id,
                family=sc.family,
                mission=sc.mission,
                variant=sc.variant,
                seed=sc.seed,
                is_live_mirror=sc.is_live_mirror,
                players=sc.players,
                max_turns=sc.max_turns,
                setup_fn=sc.setup_fn,
                events=sc.events,
                eval_fn=sc.eval_fn,
                witness_actions=sc.witness_actions,
                friction=FrictionConfig(),
                fault_tags=(),
                is_recovery_scenario=False,
            ))

    if include_f13:
        pool.extend(build_f13_scenarios())

    if subset == "all":
        return pool
    if subset == "mirror36":
        return [s for s in pool if s.is_live_mirror]
    if subset == "quick24":
        by_fam: Dict[str, List[OmegaV3Scenario]] = {}
        for s in pool:
            by_fam.setdefault(s.family, []).append(s)
        picked: List[OmegaV3Scenario] = []
        for fam in sorted(by_fam.keys()):
            fl = by_fam[fam]
            picked.extend(fl[:2])
        return picked
    raise ValueError(f"Unknown subset '{subset}' (expected all|mirror36|quick24)")
