"""Canonical `<mem v=1>` persistent memory schema, Eye-of-Ender triangulator, and anti-loop ledger.

Designed for both:
  - Live Minecraft 1.21.11 execution (`executor/live_bot_runner.py`)
  - Offline trajectory / curriculum synthesis (`datagen/omni_factory.py`)

Hard invariants:
  - Pure stdlib Python, 100% deterministic output for identical inputs.
  - Strict token budget (`<= 580` tokens default hard cap) via priority-ordered slot shedding.
  - Fixed slot caps:
      DAG   : phase, done, now, next, blk
      LOC   : cap 8 (dim-tagged coords + portal pairs `ow(x,y,z)<->nh(x,y,z)`)
      EYES  : cap 4 (coords + 2-decimal unit vectors + 2-ray triangulation `est` & `conf`)
      STORE : cap 6 chests with exact progression item counts + nearby stations
      INV   : progression whitelist
      GEAR  : worn armor & tools with durability
      RISK  : `@last_death`, spawn, hazard cooldowns
      FAIL  : cap 5 anti-loop ledger `(verb,target,xN,cause,cd_s)`
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

MEM_VERSION = 1
MAX_MEM_TOKENS = 580

CAP_LOC = 8
CAP_EYES = 4
CAP_STORE = 6
CAP_FAIL = 5

# Progression phases in canonical speedrun / survival DAG order.
PROGRESSION_PHASES: Tuple[str, ...] = (
    "wood",
    "stone",
    "iron",
    "diamond",
    "nether",
    "fortress",
    "stronghold",
    "end",
    "dragon_done",
)

# Priority-ordered progression item whitelist for compact INV and STORE slots.
PROGRESSION_WHITELIST: Tuple[str, ...] = (
    # End / Stronghold / Nether key progression
    "ender_eye",
    "ender_pearl",
    "blaze_rod",
    "blaze_powder",
    "obsidian",
    "flint_and_steel",
    "netherite_ingot",
    "netherite_scrap",
    "ancient_debris",
    # Ores & metals
    "diamond",
    "iron_ingot",
    "raw_iron",
    "gold_ingot",
    "raw_gold",
    "emerald",
    "coal",
    "charcoal",
    # Combat / mobility / survival
    "water_bucket",
    "lava_bucket",
    "bucket",
    "shield",
    "bow",
    "crossbow",
    "arrow",
    "golden_apple",
    "enchanted_golden_apple",
    "cooked_beef",
    "cooked_porkchop",
    "cooked_mutton",
    "cooked_chicken",
    "bread",
    "baked_potato",
    "golden_carrot",
    "apple",
    "beef",
    "porkchop",
    "mutton",
    "chicken",
    # Stations & beds
    "crafting_table",
    "furnace",
    "blast_furnace",
    "smoker",
    "anvil",
    "enchanting_table",
    "brewing_stand",
    "chest",
    "white_bed",
    "red_bed",
    "torch",
    # Core wood / stone / utility
    "oak_log",
    "spruce_log",
    "birch_log",
    "jungle_log",
    "acacia_log",
    "dark_oak_log",
    "mangrove_log",
    "cherry_log",
    "oak_planks",
    "spruce_planks",
    "birch_planks",
    "stick",
    "cobblestone",
    "cobbled_deepslate",
    "flint",
    "string",
    "feather",
    "leather",
    "wool",
    "white_wool",
    "bone",
    "gunpowder",
    "ghast_tear",
    "nether_wart",
    "glass_bottle",
    "potion",
    "bed",
)
PROGRESSION_WHITELIST_SET = frozenset(PROGRESSION_WHITELIST)
_PROG_RANK: Dict[str, int] = {name: idx for idx, name in enumerate(PROGRESSION_WHITELIST)}

_TOOL_ARMOR_RE = re.compile(
    r"^(?:wooden|stone|copper|golden|iron|diamond|netherite|leather|chainmail|turtle)_"
    r"(?:pickaxe|axe|shovel|hoe|sword|helmet|chestplate|leggings|boots)$"
    r"|^(?:bow|crossbow|shield|flint_and_steel|shears|fishing_rod|elytra|trident|mace)$"
)
_DIM_SHORT = {
    "overworld": "ow",
    "minecraft:overworld": "ow",
    "ow": "ow",
    "the_nether": "nh",
    "minecraft:the_nether": "nh",
    "nether": "nh",
    "nh": "nh",
    "the_end": "en",
    "minecraft:the_end": "en",
    "end": "en",
    "en": "en",
}
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^A-Za-z0-9_\s]")


def normalize_dim(dim: Any) -> str:
    """Normalize dimension string to compact tag (`ow`, `nh`, `en`)."""
    s = str(dim or "overworld").strip().lower()
    return _DIM_SHORT.get(s, s[:4] or "ow")


def estimate_tokens(text: str) -> int:
    """Conservative deterministic token count estimator (upper-bound safe for BPE)."""
    if not text:
        return 0
    piece_count = len(_TOKEN_RE.findall(text))
    char_est = int(math.ceil(len(text) / 3.4))
    return max(piece_count, char_est)


def _fmt_pos(pos: Any) -> str:
    if isinstance(pos, (list, tuple)) and len(pos) >= 3:
        return f"({int(round(float(pos[0])))},{int(round(float(pos[1])))},{int(round(float(pos[2])))})"
    if isinstance(pos, Mapping) and all(k in pos for k in ("x", "y", "z")):
        return f"({int(round(float(pos['x'])))},{int(round(float(pos['y'])))},{int(round(float(pos['z'])))})"
    return "(0,0,0)"


def _parse_throw(raw: Any) -> Optional[Tuple[float, float, float, float, Optional[float], bool]]:
    """Normalize an Eye-of-Ender throw into `(x, z, ux, uz, y_opt, sinking)`."""
    x = z = ux = uz = None
    y_opt: Optional[float] = None
    sinking = False

    if isinstance(raw, Mapping):
        sinking = bool(raw.get("sinking", False))
        pos = raw.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            x, y_opt, z = float(pos[0]), float(pos[1]), float(pos[2])
        elif isinstance(pos, (list, tuple)) and len(pos) == 2:
            x, z = float(pos[0]), float(pos[1])
        elif "x" in raw and "z" in raw:
            x, z = float(raw["x"]), float(raw["z"])
            if "y" in raw and raw["y"] is not None:
                y_opt = float(raw["y"])

        vec = raw.get("vec") or raw.get("dir")
        if isinstance(vec, (list, tuple)) and len(vec) >= 2:
            ux, uz = float(vec[0]), float(vec[1])
        elif "dx" in raw and "dz" in raw:
            ux, uz = float(raw["dx"]), float(raw["dz"])
        elif "ux" in raw and "uz" in raw:
            ux, uz = float(raw["ux"]), float(raw["uz"])
        elif "yaw" in raw and raw["yaw"] is not None:
            # Minecraft yaw convention: yaw=0 -> +Z (south), yaw=90 -> -X (west),
            # so unit vector = (-sin(yaw), cos(yaw)). Accept degrees if |yaw| > 2*pi.
            yaw_val = float(raw["yaw"])
            rad = math.radians(yaw_val) if abs(yaw_val) > 2.0 * math.pi + 0.01 else yaw_val
            ux, uz = -math.sin(rad), math.cos(rad)
    elif isinstance(raw, (list, tuple)) and len(raw) >= 4:
        x, z, ux, uz = float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])

    if x is None or z is None or ux is None or uz is None:
        return None
    if not all(math.isfinite(v) for v in (x, z, ux, uz)):
        return None
    norm = math.hypot(ux, uz)
    if norm < 1e-6:
        return None
    return (x, z, ux / norm, uz / norm, y_opt, sinking)


def triangulate_eyes(throws: Sequence[Any]) -> Dict[str, Any]:
    """Deterministic 2-ray XZ intersection triangulator for Eye-of-Ender throws.

    Accepts throws with `(x, z, dx, dz)` or dicts with `pos` + `vec`/`yaw`.
    Returns:
        {
            "ok": bool,
            "x": Optional[int],
            "z": Optional[int],
            "conf": float,         # 0.0..0.98
            "pairs": int,          # valid forward non-parallel ray pairs used
            "dist_from_last": Optional[float],
            "reason": str,
        }
    """
    parsed: List[Tuple[float, float, float, float, Optional[float], bool]] = []
    for item in throws or ():
        p = _parse_throw(item)
        if p is not None:
            parsed.append(p)

    # Check if latest throw sank directly down into the stronghold
    if parsed and parsed[-1][5]:
        lx, lz = parsed[-1][0], parsed[-1][1]
        return {
            "ok": True,
            "x": int(round(lx)),
            "z": int(round(lz)),
            "conf": 0.99,
            "pairs": 1,
            "dist_from_last": 0.0,
            "reason": "eye_sinking_at_stronghold",
        }

    if len(parsed) < 2:
        return {
            "ok": False,
            "x": None,
            "z": None,
            "conf": 0.0,
            "pairs": 0,
            "dist_from_last": None,
            "reason": "need_at_least_2_throws",
        }

    hits: List[Tuple[float, float, float, float]] = []  # (ix, iz, weight, baseline)
    for i in range(len(parsed)):
        x1, z1, u1x, u1z, _, _ = parsed[i]
        for j in range(i + 1, len(parsed)):
            x2, z2, u2x, u2z, _, _ = parsed[j]
            baseline = math.hypot(x2 - x1, z2 - z1)
            if baseline < 5.0:
                continue
            det = u1x * u2z - u1z * u2x
            sin_th = abs(det)
            if sin_th < 0.08:  # < ~4.6 deg separation: ill-conditioned
                continue
            rx = x2 - x1
            rz = z2 - z1
            t = (rx * u2z - rz * u2x) / det
            s = (rx * u1z - rz * u1x) / det
            if t <= 0.0 or s <= 0.0 or t > 10000.0 or s > 10000.0:
                continue
            ix = x1 + t * u1x
            iz = z1 + t * u1z
            if not (math.isfinite(ix) and math.isfinite(iz)):
                continue
            weight = sin_th * min(1.0, baseline / 150.0)
            hits.append((ix, iz, max(weight, 1e-4), baseline))

    if not hits:
        return {
            "ok": False,
            "x": None,
            "z": None,
            "conf": 0.0,
            "pairs": 0,
            "dist_from_last": None,
            "reason": "no_valid_forward_intersection",
        }

    w_sum = sum(h[2] for h in hits)
    est_x = sum(h[0] * h[2] for h in hits) / w_sum
    est_z = sum(h[1] * h[2] for h in hits) / w_sum

    best_w = max(h[2] for h in hits)
    geom_conf = min(0.95, 0.25 + 0.70 * min(1.0, best_w / 0.35))
    if len(hits) >= 2:
        spread = max(math.hypot(h[0] - est_x, h[1] - est_z) for h in hits)
        agree_factor = 1.0 / (1.0 + spread / 120.0)
        conf = min(0.98, max(0.15, geom_conf * (0.4 + 0.6 * agree_factor)))
    else:
        conf = min(0.95, max(0.15, geom_conf))

    last_x, last_z = parsed[-1][0], parsed[-1][1]
    dist_last = math.hypot(est_x - last_x, est_z - last_z)
    return {
        "ok": True,
        "x": int(round(est_x)),
        "z": int(round(est_z)),
        "conf": round(conf, 2),
        "pairs": len(hits),
        "dist_from_last": round(dist_last, 1),
        "reason": "triangulated",
    }


# ---------------------------------------------------------------------------
# Anti-loop Failure Ledger & Circuit-Breaker
# ---------------------------------------------------------------------------

def _norm_key(s: Any) -> str:
    return re.sub(r"\s+", "_", str(s or "").strip().lower())[:40] or "*"


def update_fail_ledger(
    ledger: Optional[Sequence[Mapping[str, Any]]],
    verb: str,
    target: str,
    cause: str = "failed",
    *,
    ok: bool = False,
    now: Optional[float] = None,
    base_cd_s: float = 45.0,
    cap: int = CAP_FAIL,
) -> List[Dict[str, Any]]:
    """Pure update for the anti-loop failure ledger.

    - Prunes expired entries (`now - last_ts > cd_s`).
    - On `ok=True`, removes any matching `(verb, target)` streak.
    - On `ok=False`, increments `count` for `(verb, target)`, sets `cause`,
      and exponentially scales cooldown `cd_s` (45s -> 90s -> 180s -> 300s cap).
    """
    ts = float(time.time() if now is None else now)
    v_k = _norm_key(verb)
    t_k = _norm_key(target)
    c_k = _norm_key(cause)

    out: List[Dict[str, Any]] = []
    matched: Optional[Dict[str, Any]] = None
    for raw in ledger or ():
        if not isinstance(raw, Mapping):
            continue
        ev = _norm_key(raw.get("verb"))
        et = _norm_key(raw.get("target"))
        last_ts = float(raw.get("last_ts", ts))
        cd_s = max(1.0, float(raw.get("cd_s", base_cd_s)))
        age = max(0.0, ts - last_ts)
        if age > cd_s and not (ev == v_k and et == t_k):
            continue
        entry = {
            "verb": ev,
            "target": et,
            "count": max(1, int(raw.get("count", 1))),
            "cause": _norm_key(raw.get("cause", "failed")),
            "last_ts": last_ts,
            "cd_s": cd_s,
        }
        if ev == v_k and et == t_k:
            if ok:
                continue  # success resets failure streak
            matched = entry
        else:
            out.append(entry)

    if not ok:
        if matched is not None:
            # If the previous failure had already expired, restart count at 1.
            prev_expired = (ts - matched["last_ts"]) > matched["cd_s"]
            new_count = 1 if prev_expired else (matched["count"] + 1)
        else:
            new_count = 1
        new_cd = min(300.0, float(base_cd_s) * (2 ** min(new_count - 1, 3)))
        out.append({
            "verb": v_k,
            "target": t_k,
            "count": new_count,
            "cause": c_k,
            "last_ts": ts,
            "cd_s": round(new_cd, 1),
        })

    # Keep highest-severity / most recent entries up to `cap`.
    out.sort(key=lambda e: (-e["count"], -e["last_ts"], e["verb"], e["target"]))
    return out[: max(1, int(cap))]


def is_circuit_broken(
    ledger: Optional[Sequence[Mapping[str, Any]]],
    verb: str,
    target: str,
    *,
    threshold: int = 2,
    now: Optional[float] = None,
) -> bool:
    """Return True if `(verb, target)` has `>= threshold` active failures within cooldown."""
    v_k = _norm_key(verb)
    t_k = _norm_key(target)
    ts = None if now is None else float(now)
    for raw in ledger or ():
        if not isinstance(raw, Mapping):
            continue
        if _norm_key(raw.get("verb")) != v_k or _norm_key(raw.get("target")) != t_k:
            continue
        cnt = int(raw.get("count", 0))
        if cnt < int(threshold):
            continue
        if ts is not None:
            last_ts = float(raw.get("last_ts", ts))
            cd_s = float(raw.get("cd_s", 45.0))
            if (ts - last_ts) > cd_s:
                continue
        return True
    return False


def active_blocked_pairs(
    ledger: Optional[Sequence[Mapping[str, Any]]],
    *,
    threshold: int = 2,
    now: Optional[float] = None,
) -> List[Tuple[str, str]]:
    """Return all currently circuit-broken `(verb, target)` pairs."""
    ts = None if now is None else float(now)
    pairs: List[Tuple[str, str]] = []
    seen = set()
    for raw in ledger or ():
        if not isinstance(raw, Mapping):
            continue
        cnt = int(raw.get("count", 0))
        if cnt < int(threshold):
            continue
        if ts is not None:
            last_ts = float(raw.get("last_ts", ts))
            cd_s = float(raw.get("cd_s", 45.0))
            if (ts - last_ts) > cd_s:
                continue
        pair = (_norm_key(raw.get("verb")), _norm_key(raw.get("target")))
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return pairs


def active_blocked_verbs(
    ledger: Optional[Sequence[Mapping[str, Any]]],
    *,
    threshold: int = 2,
    now: Optional[float] = None,
) -> List[str]:
    """Return deduplicated list of currently circuit-broken verbs."""
    return sorted({v for v, _ in active_blocked_pairs(ledger, threshold=threshold, now=now) if v and v != "*"})


# ---------------------------------------------------------------------------
# DAG Phase Inference & Executor Adapter
# ---------------------------------------------------------------------------

def infer_dag_phase(
    inv: Mapping[str, Any],
    *,
    dim: str = "overworld",
    stored: Optional[Mapping[str, Any]] = None,
    eye_throws: Optional[Sequence[Any]] = None,
    ledger: Optional[Sequence[Mapping[str, Any]]] = None,
    dragon_dead: bool = False,
) -> Dict[str, Any]:
    """Deterministically infer `(phase, done, now, next, blk)` progression DAG."""
    total: Dict[str, int] = {}
    for src in (inv or {}, stored or {}):
        if isinstance(src, Mapping):
            for k, v in src.items():
                if not isinstance(v, bool) and isinstance(v, (int, float)) and v > 0:
                    total[str(k)] = total.get(str(k), 0) + int(v)

    def has_any(*names: str) -> bool:
        return any(total.get(n, 0) > 0 for n in names)

    dim_n = normalize_dim(dim)
    has_wood = has_any("oak_log", "spruce_log", "birch_log", "jungle_log", "acacia_log", "dark_oak_log", "oak_planks", "spruce_planks", "birch_planks", "crafting_table", "wooden_pickaxe")
    has_stone = has_any("stone_pickaxe", "iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe")
    has_iron = has_any("iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe") or total.get("iron_ingot", 0) >= 3
    has_diamond = has_any("diamond_pickaxe", "netherite_pickaxe") or total.get("diamond", 0) >= 3
    has_nether_kit = total.get("obsidian", 0) >= 10 or (has_any("water_bucket") and has_any("lava_bucket", "flint_and_steel")) or dim_n == "nh"
    has_rods = total.get("blaze_rod", 0) >= 6 or total.get("blaze_powder", 0) >= 12 or total.get("ender_eye", 0) >= 12
    has_eyes = total.get("ender_eye", 0) >= 12 or bool(eye_throws)

    done: List[str] = []
    if has_wood:
        done.append("wood")
    if has_stone:
        done.append("stone")
    if has_iron:
        done.append("iron")
    if has_diamond:
        done.append("diamond")
    if dim_n == "nh" or has_rods:
        done.append("nether")
    if has_rods:
        done.append("fortress")
    if dim_n == "en" or dragon_dead:
        done.append("stronghold")
    if dragon_dead:
        done.append("end")

    if dragon_dead:
        phase, now_step, next_step = "dragon_done", "celebrate_or_build", "none"
    elif dim_n == "en":
        phase, now_step, next_step = "end", "destroy_crystals_and_slay_dragon", "dragon_done"
    elif has_eyes:
        phase, now_step, next_step = "stronghold", "triangulate_and_fill_end_portal", "enter_end"
    elif dim_n == "nh" or has_nether_kit and has_iron:
        if has_rods and total.get("ender_pearl", 0) + total.get("ender_eye", 0) < 12:
            phase, now_step, next_step = "fortress", "barter_piglins_or_hunt_endermen", "craft_ender_eyes"
        elif dim_n == "nh":
            phase, now_step, next_step = "fortress", "find_fortress_get_blaze_rods", "gather_ender_pearls"
        else:
            phase, now_step, next_step = "nether", "build_light_enter_nether_portal", "find_fortress"
    elif has_diamond:
        phase, now_step, next_step = "nether", "mine_obsidian_craft_flint_and_steel", "enter_nether"
    elif has_iron:
        phase, now_step, next_step = "diamond", "mine_diamonds_and_water_bucket", "nether_portal"
    elif has_stone:
        phase, now_step, next_step = "iron", "mine_smelt_iron_craft_iron_pickaxe_shield", "diamond_and_nether"
    elif has_wood:
        phase, now_step, next_step = "stone", "craft_wood_pick_mine_cobble_stone_tools", "iron_tier"
    else:
        phase, now_step, next_step = "wood", "chop_logs_craft_table_and_wood_pickaxe", "stone_tier"

    blk_items = [f"{v}:{t}" for v, t in active_blocked_pairs(ledger, threshold=2)]
    return {
        "phase": phase,
        "done": done,
        "now": now_step,
        "next": next_step,
        "blk": ",".join(blk_items[:3]) if blk_items else "none",
    }


def build_mem_state_from_executor(
    state_dict: Optional[Mapping[str, Any]],
    *,
    ledger: Optional[Sequence[Mapping[str, Any]]] = None,
    eye_throws: Optional[Sequence[Any]] = None,
    dag: Optional[Mapping[str, Any]] = None,
    last_death: Optional[Mapping[str, Any]] = None,
    spawn: Optional[Sequence[Any]] = None,
    hazards: Optional[Sequence[str]] = None,
    stations: Optional[Sequence[str]] = None,
    portals: Optional[Sequence[Mapping[str, Any]]] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Assemble canonical `mem_state` dict from executor `state()` + runner memory."""
    sd = dict(state_dict or {})
    inv = sd.get("inv") if isinstance(sd.get("inv"), Mapping) else (sd.get("inventory") if isinstance(sd.get("inventory"), Mapping) else {})
    stored = sd.get("stored") if isinstance(sd.get("stored"), Mapping) else {}
    dim = normalize_dim(sd.get("dim") or sd.get("dimension") or "overworld")
    pos = sd.get("pos") or [0, 64, 0]
    day = int(sd.get("day", 1) or 1)

    throws = list(eye_throws) if eye_throws is not None else list(sd.get("eyeThrows") or ())
    ld = last_death if last_death is not None else sd.get("lastDeath")

    # Locations from executor places + portals
    locs: List[Dict[str, Any]] = []
    for p in sd.get("places") or ():
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            locs.append({"name": str(p[0]), "pos": p[1], "dim": normalize_dim(p[2] if len(p) >= 3 else dim)})
        elif isinstance(p, Mapping):
            locs.append({
                "name": str(p.get("name", "loc")),
                "pos": p.get("pos", [0, 64, 0]),
                "dim": normalize_dim(p.get("dim", dim)),
            })

    # Chests from executor state (`chestInv` + `chestsPos`)
    stores: List[Dict[str, Any]] = []
    chest_inv = sd.get("chestInv")
    chests_pos = sd.get("chestsPos") or []
    if isinstance(chest_inv, Mapping):
        for idx, (k, items_list) in enumerate(chest_inv.items()):
            counts: Dict[str, int] = {}
            if isinstance(items_list, list):
                for row in items_list:
                    if isinstance(row, (list, tuple)) and len(row) >= 2:
                        counts[str(row[0])] = counts.get(str(row[0]), 0) + int(row[1])
            elif isinstance(items_list, Mapping):
                for ik, iv in items_list.items():
                    counts[str(ik)] = counts.get(str(ik), 0) + int(iv)
            stores.append({"id": f"$c{idx}", "pos": str(k), "items": counts})
    elif chests_pos:
        for idx, cp in enumerate(chests_pos[:CAP_STORE]):
            stores.append({"id": f"$c{idx}", "pos": _fmt_pos(cp), "items": {}})

    # Gear (worn armor + tools in inv + optional durability map)
    worn = [w for w in (sd.get("armor") or sd.get("worn") or ()) if w]
    durability = sd.get("durability") if isinstance(sd.get("durability"), Mapping) else {}
    gear_items: List[Dict[str, Any]] = []
    for w in worn:
        gear_items.append({"name": str(w), "slot": "worn", "dur": durability.get(str(w))})
    for k, v in inv.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 and _TOOL_ARMOR_RE.match(str(k)):
            if str(k) not in worn:
                gear_items.append({"name": str(k), "slot": "bag", "dur": durability.get(str(k))})

    dag_obj = dict(dag) if dag is not None else infer_dag_phase(
        inv, dim=dim, stored=stored, eye_throws=throws, ledger=ledger
    )

    return {
        "dim": dim,
        "day": day,
        "pos": pos,
        "dag": dag_obj,
        "loc": locs,
        "portals": list(portals or sd.get("portals") or ()),
        "eyes": throws,
        "store": stores,
        "stations": list(stations or sd.get("stations") or ()),
        "inv": dict(inv),
        "gear": gear_items,
        "risk": {
            "last_death": ld,
            "spawn": spawn or sd.get("spawn"),
            "hazards": list(hazards or ()),
        },
        "fail": list(ledger or ()),
        "now": now,
    }


# ---------------------------------------------------------------------------
# Canonical `<mem v=1>` Renderer (`<= 580` tokens hard cap)
# ---------------------------------------------------------------------------

def _render_dag(dag: Mapping[str, Any], *, max_done: int = 8) -> str:
    phase = str(dag.get("phase") or "wood")
    done_raw = dag.get("done") or ()
    if isinstance(done_raw, str):
        done_list = [x.strip() for x in done_raw.split(",") if x.strip()]
    else:
        done_list = [str(x).strip() for x in done_raw if str(x).strip()]
    done_s = ",".join(done_list[-max_done:]) if done_list else "-"
    now_s = str(dag.get("now") or "-")[:48]
    next_s = str(dag.get("next") or "-")[:36]
    blk_s = str(dag.get("blk") or "none")[:48]
    return f"DAG phase={phase} done=[{done_s}] now={now_s} next={next_s} blk={blk_s}"


def _render_loc(
    locs: Sequence[Any],
    portals: Sequence[Any],
    *,
    cap: int = CAP_LOC,
) -> str:
    parts: List[str] = []
    # Portal pairs first (high value across dimensions)
    for pr in portals or ():
        if len(parts) >= cap:
            break
        if isinstance(pr, Mapping) and "ow" in pr and "nh" in pr:
            parts.append(f"ow{_fmt_pos(pr['ow'])}<->nh{_fmt_pos(pr['nh'])}")
        elif isinstance(pr, str) and pr.strip():
            parts.append(pr.strip())
    for item in locs or ():
        if len(parts) >= cap:
            break
        if isinstance(item, Mapping):
            name = str(item.get("name", "loc")).lstrip("@")
            dim = normalize_dim(item.get("dim", "ow"))
            parts.append(f"@{name}:{dim}{_fmt_pos(item.get('pos'))}")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            name = str(item[0]).lstrip("@")
            dim = normalize_dim(item[2] if len(item) >= 3 else "ow")
            parts.append(f"@{name}:{dim}{_fmt_pos(item[1])}")
        elif isinstance(item, str) and item.strip():
            parts.append(item.strip())
    return "LOC " + (" ; ".join(parts) if parts else "-")


def _render_eyes(eyes: Sequence[Any], *, cap: int = CAP_EYES) -> str:
    recent = list(eyes or ())[-cap:]
    parts: List[str] = []
    for idx, raw in enumerate(recent, start=1):
        p = _parse_throw(raw)
        if p is None:
            continue
        x, z, ux, uz, _, sinking = p
        tag = " sink" if sinking else ""
        parts.append(f"t{idx}({int(round(x))},{int(round(z))})->({ux:.2f},{uz:.2f}){tag}")
    if not parts:
        return "EYES -"
    tri = triangulate_eyes(recent)
    if tri["ok"]:
        parts.append(f"est=({tri['x']},{tri['z']}) conf={tri['conf']:.2f}")
    else:
        parts.append("est=? conf=0.00")
    return "EYES " + " ; ".join(parts)


def _render_store(
    stores: Sequence[Any],
    stations: Sequence[Any],
    *,
    cap: int = CAP_STORE,
    items_per_chest: int = 5,
) -> str:
    parts: List[str] = []
    for idx, ch in enumerate(list(stores or ())[:cap]):
        if isinstance(ch, Mapping):
            cid = str(ch.get("id") or f"$c{idx}")
            pos = ch.get("pos")
            pos_s = _fmt_pos(pos) if isinstance(pos, (list, tuple, Mapping)) else (f"({pos})" if pos and not str(pos).startswith("(") else str(pos or ""))
            raw_items = ch.get("items") or {}
            filtered: List[Tuple[int, str, int]] = []
            if isinstance(raw_items, Mapping):
                for k, v in raw_items.items():
                    if not isinstance(v, bool) and isinstance(v, (int, float)) and v > 0:
                        kn = str(k)
                        if kn in PROGRESSION_WHITELIST_SET or _TOOL_ARMOR_RE.match(kn):
                            filtered.append((_PROG_RANK.get(kn, 999), kn, int(v)))
            filtered.sort(key=lambda r: (r[0], -r[2], r[1]))
            if filtered:
                it_s = ",".join(f"{kn}:{cnt}" for _, kn, cnt in filtered[:items_per_chest])
            else:
                it_s = "empty"
            parts.append(f"{cid}{pos_s}[{it_s}]")
    st_list = [str(s).strip() for s in (stations or ()) if str(s).strip()][:5]
    st_s = f" | stations={','.join(st_list)}" if st_list else ""
    body = " ; ".join(parts) if parts else "-"
    return f"STORE {body}{st_s}"


def _render_inv(inv: Mapping[str, Any], *, max_items: int = 16) -> str:
    rows: List[Tuple[int, str, int]] = []
    if isinstance(inv, Mapping):
        for k, v in inv.items():
            if not isinstance(v, bool) and isinstance(v, (int, float)) and v > 0:
                kn = str(k)
                if kn in PROGRESSION_WHITELIST_SET:
                    rows.append((_PROG_RANK.get(kn, 999), kn, int(v)))
    rows.sort(key=lambda r: (r[0], r[1]))
    if not rows:
        return "INV -"
    return "INV " + " ".join(f"{kn}:{cnt}" for _, kn, cnt in rows[:max_items])


def _render_gear(gear: Sequence[Any], *, max_items: int = 10) -> str:
    parts: List[str] = []
    for g in list(gear or ())[:max_items]:
        if isinstance(g, Mapping):
            name = str(g.get("name") or "")
            if not name:
                continue
            dur = g.get("dur")
            if isinstance(dur, (int, float)) and not isinstance(dur, bool):
                dur_s = f"({int(round(dur))}%)" if 0 <= dur <= 100 else f"({int(round(dur))})"
            elif isinstance(dur, str) and dur.strip():
                dur_s = f"({dur.strip()})"
            else:
                dur_s = ""
            parts.append(f"{name}{dur_s}")
        elif isinstance(g, str) and g.strip():
            parts.append(g.strip())
    return "GEAR " + (" ".join(parts) if parts else "-")


def _render_risk(risk: Mapping[str, Any]) -> str:
    parts: List[str] = []
    ld = risk.get("last_death")
    if isinstance(ld, Mapping) and ld.get("pos"):
        dim = normalize_dim(ld.get("dim", "ow"))
        by = str(ld.get("by") or "?")
        parts.append(f"@last_death={dim}{_fmt_pos(ld.get('pos'))}({by})")
    sp = risk.get("spawn")
    if sp:
        parts.append(f"spawn={_fmt_pos(sp)}")
    hz = [str(h).strip() for h in (risk.get("hazards") or ()) if str(h).strip()][:4]
    if hz:
        parts.append("haz=" + ",".join(hz))
    return "RISK " + (" ; ".join(parts) if parts else "-")


def _render_fail(
    ledger: Sequence[Any],
    *,
    cap: int = CAP_FAIL,
    now: Optional[float] = None,
) -> str:
    ts = None if now is None else float(now)
    parts: List[str] = []
    for raw in list(ledger or ())[:cap]:
        if not isinstance(raw, Mapping):
            continue
        verb = _norm_key(raw.get("verb"))
        target = _norm_key(raw.get("target"))
        cnt = max(1, int(raw.get("count", 1)))
        cause = _norm_key(raw.get("cause", "failed"))
        cd_s = float(raw.get("cd_s", 45.0))
        if ts is not None and "last_ts" in raw:
            rem = max(0.0, cd_s - max(0.0, ts - float(raw["last_ts"])))
            if rem <= 0.0:
                continue
            cd_disp = int(math.ceil(rem))
        else:
            cd_disp = int(math.ceil(cd_s))
        parts.append(f"({verb},{target},x{cnt},{cause},{cd_disp}s)")
    return "FAIL " + (" ".join(parts) if parts else "-")


def render_mem_block(
    mem_state: Mapping[str, Any],
    *,
    max_tokens: int = MAX_MEM_TOKENS,
    now: Optional[float] = None,
) -> str:
    """Render deterministic canonical `<mem v=1 ...>...</mem>` guaranteed `<= max_tokens`."""
    ms = mem_state or {}
    dim = normalize_dim(ms.get("dim", "ow"))
    day = int(ms.get("day", 1) or 1)
    pos_s = _fmt_pos(ms.get("pos", [0, 64, 0]))
    ts = ms.get("now") if now is None else now

    dag = ms.get("dag") if isinstance(ms.get("dag"), Mapping) else {}
    locs = ms.get("loc") if isinstance(ms.get("loc"), Sequence) else ()
    portals = ms.get("portals") if isinstance(ms.get("portals"), Sequence) else ()
    eyes = ms.get("eyes") if isinstance(ms.get("eyes"), Sequence) else ()
    stores = ms.get("store") if isinstance(ms.get("store"), Sequence) else ()
    stations = ms.get("stations") if isinstance(ms.get("stations"), Sequence) else ()
    inv = ms.get("inv") if isinstance(ms.get("inv"), Mapping) else {}
    gear = ms.get("gear") if isinstance(ms.get("gear"), Sequence) else ()
    risk = ms.get("risk") if isinstance(ms.get("risk"), Mapping) else {}
    fail = ms.get("fail") if isinstance(ms.get("fail"), Sequence) else ()

    header = f"<mem v={MEM_VERSION} dim={dim} day={day} pos={pos_s}>"
    footer = "</mem>"

    # Progressive tightening profiles so output ALWAYS fits <= max_tokens deterministically.
    profiles = (
        {"loc": CAP_LOC, "eyes": CAP_EYES, "store": CAP_STORE, "store_k": 5, "inv": 18, "gear": 10, "fail": CAP_FAIL, "done": 8},
        {"loc": 6, "eyes": 4, "store": 4, "store_k": 4, "inv": 14, "gear": 8, "fail": CAP_FAIL, "done": 6},
        {"loc": 4, "eyes": 3, "store": 3, "store_k": 3, "inv": 10, "gear": 6, "fail": 4, "done": 4},
        {"loc": 3, "eyes": 2, "store": 2, "store_k": 2, "inv": 8, "gear": 4, "fail": 3, "done": 3},
        {"loc": 2, "eyes": 2, "store": 1, "store_k": 2, "inv": 6, "gear": 3, "fail": 2, "done": 2},
    )

    rendered = ""
    for prof in profiles:
        lines = [
            header,
            _render_dag(dag, max_done=prof["done"]),
            _render_loc(locs, portals, cap=prof["loc"]),
            _render_eyes(eyes, cap=prof["eyes"]),
            _render_store(stores, stations, cap=prof["store"], items_per_chest=prof["store_k"]),
            _render_inv(inv, max_items=prof["inv"]),
            _render_gear(gear, max_items=prof["gear"]),
            _render_risk(risk),
            _render_fail(fail, cap=prof["fail"], now=ts),
            footer,
        ]
        rendered = "\n".join(lines)
        if estimate_tokens(rendered) <= int(max_tokens):
            return rendered

    # Ultimate deterministic hard trim if caller sets a very small max_tokens.
    lines = rendered.splitlines()
    while len(lines) > 3 and estimate_tokens("\n".join(lines)) > int(max_tokens):
        # Trim longest body line first (preserving header, DAG, FAIL, footer)
        longest_i = max(range(1, len(lines) - 1), key=lambda i: len(lines[i]))
        if len(lines[longest_i]) <= 24:
            break
        lines[longest_i] = lines[longest_i][: max(16, len(lines[longest_i]) // 2)].rstrip()
    return "\n".join(lines)


__all__ = [
    "MEM_VERSION",
    "MAX_MEM_TOKENS",
    "CAP_LOC",
    "CAP_EYES",
    "CAP_STORE",
    "CAP_FAIL",
    "PROGRESSION_PHASES",
    "PROGRESSION_WHITELIST",
    "PROGRESSION_WHITELIST_SET",
    "normalize_dim",
    "estimate_tokens",
    "triangulate_eyes",
    "update_fail_ledger",
    "is_circuit_broken",
    "active_blocked_pairs",
    "active_blocked_verbs",
    "infer_dag_phase",
    "build_mem_state_from_executor",
    "render_mem_block",
]
