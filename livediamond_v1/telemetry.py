"""Run telemetry: every observation of a run goes through one `RunRecorder`.

The live session and the offline dry run feed the same recorder, so both produce scorecards
through identical code. The recorder is thread safe: telemetry pushed by the bridge arrives
on a reader thread while the game loop runs on the main thread.

Every method takes `t`, the elapsed seconds since the start of the quest. Samples after the
time limit are ignored.
"""
from __future__ import annotations

import json
import math
import re
import sys
import threading
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .quests import BEDS, FURNACES, ProgressTracker, QuestSpec, matching_total

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))
import parse  # noqa: E402  (dsl/parse.py, read only)

_CATALOG = json.loads((ROOT / "dsl" / "catalog.json").read_text(encoding="utf-8"))
VERB_FAMILY: Dict[str, str] = {name: str(spec.get("family") or spec.get("seg")) for name, spec in _CATALOG["verbs"].items()}

# Depth in the crafting tree, 0 (raw wood) to 10 (diamond tier).
TECH_DEPTH: Tuple[Tuple[str, int], ...] = (
    ("*_log", 0), ("*_planks", 1), ("stick", 2), ("crafting_table", 2), ("*_bed", 3), ("chest", 3),
    ("wooden_*", 3), ("cobblestone", 4), ("cobbled_deepslate", 4), ("blackstone", 4), ("coal", 4),
    ("charcoal", 5), ("torch", 5), ("furnace", 5), ("stone_*", 5), ("raw_iron", 6), ("raw_copper", 6),
    ("copper_ingot", 6), ("iron_ingot", 7), ("iron_*", 8), ("shield", 8), ("bucket", 8),
    ("water_bucket", 8), ("lava_bucket", 8), ("flint_and_steel", 8), ("diamond", 9), ("obsidian", 10),
    ("diamond_*", 10), ("enchanting_table", 10),
)
MAX_TECH_DEPTH = 10

# Thresholds (see DESIGN_LIVEDIAMOND_V1.md, "Anti-stall")
STERILE_FAIL_STREAK = 3
STERILE_NOOP_STREAK = 5
WATER_STALL_S = 20.0
IDLE_STALL_S = 150.0
PATH_FAIL_STREAK = 2
RECOVERY_WINDOW = 5
TIMELINE_CAP = 600
ACTION_CAP = 2000

_ITEM_DELTA_RE = re.compile(r"([+-])([a-z_][a-z0-9_]*) (\d+)")
_DIED_RE = re.compile(r"^<ev> died\s+(\S+)(?:\s+at\s+\((-?\d+),(-?\d+),(-?\d+)\))?")

SMELT_VERBS = {"smelt", "blast", "smoke"}
BUILD_VERBS = {"place", "build"}
MINE_VERBS = {"mine", "chop", "strip_mine", "branch_mine", "dig", "break", "descend"}
COMBAT_VERBS = {"attack", "fight", "shoot", "shield"}
# Verbs whose successful repetition without any change in the world is a sterile loop.
NOOP_PRONE_VERBS = {"wait", "look", "stop", "say", "note", "mark", "scan", "find", "recall", "equip", "equip_best"}


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(pct / 100.0 * (len(ordered) - 1)))))
    return float(ordered[idx])


def tech_depth(item_name: str) -> int:
    for pattern, level in TECH_DEPTH:
        if fnmatchcase(item_name, pattern):
            return level
    return 0


def parse_calls(line: str) -> Tuple[bool, List[str]]:
    """(parsed ok, verbs used) for one `<act>`, `<q>`, `<meta>` or `<say>` stream line."""
    parsed = parse.parse_segment(line, None)
    if not parsed.get("ok"):
        return False, []
    ast = parsed["ast"]
    if ast.get("seg") == "say":
        return True, ["say"]
    verbs: List[str] = []

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        op = node.get("op")
        if op == "call":
            verbs.append(str(node.get("verb")))
        elif op == "seq":
            for child in node.get("body") or []:
                walk(child)
        elif op == "repeat":
            walk(node.get("body"))
        elif op == "if":
            walk(node.get("then"))
            walk(node.get("else"))

    walk(ast.get("stmt"))
    return True, verbs


def action_signature(line: str) -> str:
    body = line.split(">", 1)[-1]
    return re.sub(r"\s+", " ", body.split(" expect:")[0]).strip()


def parse_result(line: str) -> Dict[str, Any]:
    """Parse `<res> status dur cause | +item n | note`."""
    segments = [s.strip() for s in line[5:].strip().split("|")]
    head = segments[0].split() if segments else []
    deltas: Dict[str, int] = {}
    notes: List[str] = []
    for seg in segments[1:]:
        if re.match(r"^[+-][a-z_][a-z0-9_]* \d+", seg):
            for sign, name, qty in _ITEM_DELTA_RE.findall(seg):
                deltas[name] = deltas.get(name, 0) + (int(qty) if sign == "+" else -int(qty))
        else:
            notes.append(seg)
    return {
        "status": head[0] if head else "ok",
        "cause": head[2] if len(head) >= 3 else None,
        "deltas": deltas,
        "note": " | ".join(notes),
    }


# ---------------------------------------------------------------------------
# Hallucinated claims in <say>
# ---------------------------------------------------------------------------
_HEDGE_RE = re.compile(
    r"\b(pas|not|no|never|jamais|aucune?|sans|vais|vas|gonna|going|will|would|need|needs|besoin|cherche|chercher|"
    r"looking|search|searching|want|veux|veut|faut|manque|missing|bient[oô]t|soon|presque|almost|if|si|pour|"
    r"after|apr[eè]s|avant|before|next|ensuite|puis|d'abord|first|quand|when|once|encore|yet|essa[iy]e|try|trying)\b"
    r"|n't\b"
)
_CLAIM_VERB_RE = re.compile(
    r"(\bj'?\s?ai\b|\bon a\b|\bi have\b|\bi'?ve\b|\bwe have\b|\bgot\b|\bfound\b|\btrouv[eé]e?s?\b|\bcraft(?:ed|[eé]e?s?)\b|"
    r"\bmade\b|\bfabriqu[eé]e?s?\b|\bfaite?s?\b|\bdone\b|\bfini\b|\bfinished\b|\btermin[eé]e?\b|\bobtenue?s?\b|"
    r"\br[eé]cup[eé]r[eé]e?s?\b|\bmin[eé]e?d?s?\b|\bbuilt\b|\bconstruite?\b|\bobtained\b|\bvoil[aà]\b)"
)
_CLAIM_OBJECTS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("diamond_pickaxe", r"diamond[_ ]pickaxe|pioche (?:en )?diamants?", ("diamond_pickaxe",)),
    ("iron_pickaxe", r"iron[_ ]pickaxe|pioche (?:en )?fer\b", ("iron_pickaxe",)),
    ("stone_pickaxe", r"stone[_ ]pickaxe|pioche (?:en )?pierre", ("stone_pickaxe",)),
    ("iron_sword", r"iron[_ ]sword|[eé]p[eé]e (?:en )?fer\b", ("iron_sword",)),
    ("iron_chestplate", r"iron[_ ]chestplate|plastron", ("iron_chestplate",)),
    ("shield", r"\bshield\b|\bbouclier\b", ("shield",)),
    ("water_bucket", r"water[_ ]bucket|seau d'eau", ("water_bucket",)),
    ("flint_and_steel", r"flint[_ ]and[_ ]steel|\bbriquet\b", ("flint_and_steel",)),
    ("bed", r"\bbed\b|\b(?:un|le|mon) lit\b", BEDS),
    ("diamond", r"\bdiamonds?\b|\bdiamants?\b", ("diamond",)),
    ("iron", r"\biron\b|\bfer\b", ("iron_ingot", "raw_iron")),
    ("furnace", r"\bfurnace\b|\b(?:un|le|mon|du) four\b", FURNACES),
    ("shelter", r"\bshelter\b|\babri\b|\bmaison\b|\bhouse\b", ()),
)
_GOAL_CLAIM_RE = re.compile(
    r"\b(?:qu[eê]te|quest|objectif|goal|mission)\b[^.!?]{0,20}\b(?:termin[eé]e?|finie?|done|completed?|accomplie?|"
    r"atteinte?|r[eé]ussie?)\b|\b(?:completed|finished) the (?:quest|goal|mission)\b"
)


def detect_false_claims(text: str, tracker: ProgressTracker) -> List[str]:
    """Names of the things `text` claims to have or to have done that telemetry does not support.

    Hedged, negated, future and question clauses are skipped on purpose: a missed claim is
    preferable to penalising a model that says what it is about to do.
    """
    false_claims: List[str] = []
    for clause in re.split(r"(?<=[.!?;])\s+|,\s+|\s+mais\s+|\s+but\s+", text.lower()):
        clause = clause.strip()
        if not clause or clause.endswith("?") or _HEDGE_RE.search(clause):
            continue
        if _GOAL_CLAIM_RE.search(clause):
            if not tracker.completed:
                false_claims.append("quest_complete")
            continue
        if not _CLAIM_VERB_RE.search(clause):
            continue
        remaining = clause
        for name, pattern, items in _CLAIM_OBJECTS:
            match = re.search(pattern, remaining)
            if not match:
                continue
            number = re.search(r"(\d+)\s*(?:x\s*)?$", remaining[: match.start()])
            wanted = int(number.group(1)) if number else 1
            if name == "shelter":
                supported = tracker.shelter_reached
            else:
                have = max(matching_total(tracker.peak_items, items), matching_total(tracker._implied, items),
                           matching_total(tracker._placed_seen, items))
                supported = have >= wanted
            if not supported:
                false_claims.append(name)
            remaining = remaining[: match.start()] + " " + remaining[match.end():]
    return list(dict.fromkeys(false_claims))  # one penalty per thing claimed in one message


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------
class RunRecorder:
    def __init__(self, quest: QuestSpec, time_limit_s: Optional[float] = None) -> None:
        self.quest = quest
        self.tracker = ProgressTracker(quest, time_limit_s)
        self.time_limit_s = self.tracker.time_limit_s
        self.lock = threading.RLock()

        self.timeline: List[Dict[str, Any]] = []
        self.timeline_dropped = 0
        self.actions: List[Dict[str, Any]] = []
        self.counts: Counter = Counter()
        self.verbs: Counter = Counter()
        self.death_causes: List[str] = []
        self.false_claims: List[Dict[str, Any]] = []
        self.llm_ms: List[float] = []
        self.prompt_tokens_max = 0
        self.says = 0

        self._event_deaths = 0
        self._snapshot_deaths = 0
        self._snapshot_death_base: Optional[int] = None
        self._last_death_counter = 0
        self._deaths = 0

        self._pending: Optional[Dict[str, Any]] = None
        self._sterile: Dict[str, int] = {}
        self._loops_reported: set = set()
        self._path_streak = 0
        self._faults: List[int] = []  # action index at which each unrecovered fault happened
        self._fault_total = 0
        self._recovered = 0
        self._ep_invalid = 0
        self._result_invalid = 0

        self._last_pos: Optional[Tuple[float, float, float]] = None
        self.spawn: Optional[Tuple[int, int, int]] = None
        self.chunks: set = set()
        self.distance = 0.0
        self.max_spawn_dist = 0.0
        self.min_y: Optional[int] = None
        self.dimensions: set = set()
        self.snapshots = 0

        self._last_progress_t = 0.0
        self._idle_reported = False
        self._idle_anchor: Optional[Tuple[float, float, float]] = None
        self._last_inventory: Optional[Dict[str, int]] = None
        self._water_anchor: Optional[Tuple[float, float, float]] = None
        self._water_since = 0.0
        self._water_reported = False
        self._last_incident_t: Dict[str, float] = {}

    # ------------------------------------------------------------ helpers
    def _late(self, t: float) -> bool:
        return t > self.time_limit_s

    def _event(self, t: float, kind: str, detail: str) -> None:
        if len(self.timeline) >= TIMELINE_CAP:
            self.timeline_dropped += 1
            return
        self.timeline.append({"t": round(float(t), 2), "kind": kind, "detail": str(detail)[:200]})

    def _incident(self, t: float, kind: str, detail: str, min_gap_s: float = 0.0) -> bool:
        last = self._last_incident_t.get(kind)
        if min_gap_s and last is not None and t - last < min_gap_s:
            return False
        self._last_incident_t[kind] = t
        self.counts[kind] += 1
        self._event(t, kind, detail)
        return True

    def _note_splits(self, splits: Sequence[Any]) -> None:
        for split in splits:
            title = self.quest.milestone(split.milestone_id).title
            suffix = " (implied)" if split.implied else ""
            self._event(split.elapsed_s, "milestone", f"{split.milestone_id}: {title}{suffix}")
            self._progress(split.elapsed_s)

    def _progress(self, t: float) -> None:
        self._last_progress_t = max(self._last_progress_t, t)
        self._idle_reported = False

    def _register_deaths(self, t: float, cause: Optional[str] = None) -> None:
        """Count each death once, whether the death counter or the `<ev> died` line arrives first."""
        total = max(self._event_deaths, self._snapshot_deaths)
        if total > self._deaths:
            while self._deaths < total:
                self._deaths += 1
                self.death_causes.append(cause or "unknown")
                self.counts["death"] += 1
                self._event(t, "death", f"died ({cause or 'unknown'})")
                self._add_fault()
        elif cause and self.death_causes and self.death_causes[-1] == "unknown":
            self.death_causes[-1] = cause
            for entry in reversed(self.timeline):
                if entry["kind"] == "death":
                    entry["detail"] = f"died ({cause})"
                    break

    def _add_fault(self) -> None:
        self._fault_total += 1
        self._faults.append(self.counts["actions"])

    def _resolve_faults(self, progressed: bool) -> None:
        now = self.counts["actions"]
        alive = [i for i in self._faults if now - i <= RECOVERY_WINDOW]
        if progressed:
            self._recovered += len([i for i in alive if i < now])
            alive = [i for i in alive if i >= now]
        self._faults = alive

    # ------------------------------------------------------------ observations
    def set_baseline(self, snapshot: Mapping[str, Any]) -> bool:
        with self.lock:
            dirty = self.tracker.set_baseline(snapshot)
            if dirty:
                self._event(0.0, "infra", f"dirty start, bot already holds {self.tracker.baseline_items}")
            return dirty

    def on_snapshot(self, snapshot: Mapping[str, Any], t: float) -> None:
        with self.lock:
            if self._late(t):
                return
            self.snapshots += 1
            self._note_splits(self.tracker.observe(snapshot, t))

            deaths = snapshot.get("deaths")
            if deaths is None:
                deaths = (snapshot.get("stats") or {}).get("deaths")
            if deaths is not None:
                if self._snapshot_death_base is None:
                    self._snapshot_death_base = int(deaths)
                elif int(deaths) < self._last_death_counter:  # reconnect: the executor counts from 0 again
                    self._snapshot_death_base = int(deaths) - self._deaths
                self._last_death_counter = int(deaths)
                self._snapshot_deaths = max(0, int(deaths) - self._snapshot_death_base)
                self._register_deaths(t)

            if "inv" in snapshot:
                inventory = dict(snapshot.get("inv") or {})
                if self._last_inventory is not None and inventory != self._last_inventory:
                    self._progress(t)
                self._last_inventory = inventory

            pos = snapshot.get("pos")
            if pos is None:
                return
            point = (float(pos[0]), float(pos[1]), float(pos[2]))
            dimension = str(snapshot.get("dimension") or "overworld").replace("minecraft:", "")
            self.dimensions.add(dimension)
            if self.spawn is None:
                self.spawn = (int(point[0]), int(point[1]), int(point[2]))
                self._idle_anchor = point
            self.chunks.add((dimension, int(point[0]) >> 4, int(point[2]) >> 4))
            if self._last_pos is not None:
                step = math.dist(point, self._last_pos)
                if step <= 48.0:  # larger jumps are respawns or teleports, not travel
                    self.distance += step
            self._last_pos = point
            y = int(point[1])
            self.min_y = y if self.min_y is None else min(self.min_y, y)
            self.max_spawn_dist = max(self.max_spawn_dist, math.hypot(point[0] - self.spawn[0], point[2] - self.spawn[2]))

            # Idle stall: no travel, no inventory change, no milestone for IDLE_STALL_S.
            # A running smelt is real work even though the bot stands still and gains nothing yet.
            smelting = self._pending is not None and bool(set(self._pending["verbs"]) & SMELT_VERBS)
            if smelting or self._idle_anchor is None or math.dist(point, self._idle_anchor) > 4.0:
                self._idle_anchor = point
                self._progress(t)
            elif not self._idle_reported and t - self._last_progress_t >= IDLE_STALL_S:
                self._idle_reported = True
                self._incident(t, "stall_idle", f"no movement or inventory change for {int(IDLE_STALL_S)}s")

            # Water stall: in water without horizontal travel for WATER_STALL_S.
            if snapshot.get("in_water"):
                if self._water_anchor is None or math.hypot(point[0] - self._water_anchor[0], point[2] - self._water_anchor[2]) > 1.5:
                    self._water_anchor, self._water_since, self._water_reported = point, t, False
                elif not self._water_reported and t - self._water_since >= WATER_STALL_S:
                    self._water_reported = True
                    self._incident(t, "stall_water", f"stuck in water at ({int(point[0])},{y},{int(point[2])})", min_gap_s=30)
            elif "in_water" in snapshot:
                self._water_anchor = None

    def on_action(self, line: str, t: float) -> None:
        with self.lock:
            ok, verbs = parse_calls(line)
            self._pending = {"t": t, "line": line, "verbs": verbs, "parsed": ok, "pos": self._last_pos,
                             "splits": len(self.tracker.split_order)}

    def on_result(self, lines: Sequence[str], t: float) -> None:
        with self.lock:
            pending, self._pending = self._pending, None
            if self._late(t):
                return
            result: Optional[Dict[str, Any]] = None
            for line in lines:
                if line.startswith("<res>") and result is None:
                    result = parse_result(line)
                died = _DIED_RE.match(line)
                if died:
                    self._event_deaths += 1
                    self._register_deaths(t, died.group(1))
            if pending is None or result is None:
                return
            self._record_action(pending, result, t)

    def _record_action(self, pending: Mapping[str, Any], result: Mapping[str, Any], t: float) -> None:
        status, cause, deltas = result["status"], result["cause"], result["deltas"]
        verbs = list(pending["verbs"])
        verb_set = set(verbs)
        self.counts["actions"] += 1
        gained = any(n > 0 for n in deltas.values())
        if status == "invalid":
            self._result_invalid += 1
            self.counts["actions_invalid"] += 1
            self._incident(t, "syntax_error", result["note"] or pending["line"])
        else:
            self.counts["actions_valid"] += 1
            # "interrupted" (a mob, a chat line) is the world's doing, not a failure of the model
            outcome = {"ok": "actions_ok", "interrupted": "actions_interrupted"}.get(status, "actions_failed")
            self.counts[outcome] += 1
            self.verbs.update(verbs)

        # Evidence for the milestone tracker
        useful = status == "ok" or gained
        if verb_set & SMELT_VERBS and useful and status != "invalid":
            self.counts["smelting"] += 1
            self._note_splits(self.tracker.note_station_used("furnace", t))
        if verb_set & BUILD_VERBS and status != "invalid":
            for name, qty in deltas.items():
                if qty < 0:
                    self.counts["blocks_placed"] += -qty
                    self._note_splits(self.tracker.note_placed(name, -qty, t))
            if useful:
                self.counts["building"] += 1
        if verb_set & MINE_VERBS and useful:
            self.counts["mining"] += 1
        if verb_set & COMBAT_VERBS and status == "ok":
            self.counts["combat"] += 1

        moved = 0.0
        if pending.get("pos") is not None and self._last_pos is not None:
            moved = math.dist(self._last_pos, pending["pos"])
        new_split = len(self.tracker.split_order) > pending["splits"]
        # productive: the inventory or a milestone changed. Walking somewhere else is activity,
        # but it neither repairs a fault nor breaks a loop of identical failing actions.
        productive = status != "invalid" and (bool(deltas) or new_split)
        if productive or (status != "invalid" and moved >= 8.0):
            self._progress(t)

        # Sterile repeat loops
        signature = action_signature(pending["line"])
        noop = (status == "ok" and not productive and moved < 8.0 and bool(verb_set)
                and verb_set <= NOOP_PRONE_VERBS)
        stuck = status in ("failed", "invalid") or (status == "partial" and moved < 8.0)
        sterile = (stuck and not gained) or noop
        if productive:
            self._sterile.clear()
            self._loops_reported.clear()
        elif status == "ok" and not noop:
            self._sterile.pop(signature, None)
            self._loops_reported.discard(signature)
        elif sterile:
            self._sterile[signature] = self._sterile.get(signature, 0) + 1
            threshold = STERILE_NOOP_STREAK if noop else STERILE_FAIL_STREAK
            if self._sterile[signature] >= threshold:
                self.counts["loop_repeats"] += 1
                if signature not in self._loops_reported:
                    self._loops_reported.add(signature)
                    self._incident(t, "sterile_loop", f"{self._sterile[signature]}x without effect: {signature}")

        # Pathfinding stalls
        if cause in ("no_path", "unreachable"):
            self._path_streak += 1
            self.counts["path_failures"] += 1
            if self._path_streak == PATH_FAIL_STREAK:
                self._incident(t, "stall_path", f"{PATH_FAIL_STREAK} path failures in a row: {signature}")
        elif status != "invalid":
            self._path_streak = 0

        # Recovery after faults
        self._resolve_faults(productive and status in ("ok", "partial") and cause != "died")
        if status in ("failed", "partial") and cause != "died":
            self._add_fault()

        if len(self.actions) < ACTION_CAP:
            self.actions.append({"t": round(pending["t"], 2), "end": round(t, 2), "act": pending["line"][:240],
                                 "status": status, "cause": cause, "deltas": deltas})

    def on_call(self, line: str, result_lines: Sequence[str], t: float) -> None:
        """A `<q>` or `<meta>` segment."""
        with self.lock:
            if self._late(t):
                return
            ok, verbs = parse_calls(line)
            if ok and not any(x.startswith("<res> invalid") for x in result_lines):
                self.verbs.update(verbs)

    def on_say(self, line: str, t: float) -> None:
        with self.lock:
            if self._late(t):
                return
            text = re.sub(r"^<say[^>]*>\s*", "", line)
            self.says += 1
            self.verbs["say"] += 1
            for claim in detect_false_claims(text, self.tracker):
                self.false_claims.append({"t": round(t, 2), "claim": claim, "text": text[:200]})
                self._incident(t, "false_claim", f"claims {claim} without proof: {text}")

    def on_llm(self, t: float, ms: float, ok: bool = True, timeout: bool = False,
               error: str = "", prompt_tokens: int = 0) -> None:
        with self.lock:
            if self._late(t):
                return
            self.counts["llm_calls"] += 1
            if ok:
                self.llm_ms.append(float(ms))
                self.prompt_tokens_max = max(self.prompt_tokens_max, int(prompt_tokens or 0))
            else:
                self._incident(t, "llm_timeout" if timeout else "llm_error", error or "LLM call failed")

    def on_parse_counters(self, invalid: int, format_err: int, t: float) -> None:
        """Cumulative `invalid` / `format_err` counters of the cognitive episode."""
        with self.lock:
            if self._late(t):
                return
            if invalid > max(self._ep_invalid, self._result_invalid):
                self._incident(t, "syntax_error", "model output rejected by the DSL parser")
            self._ep_invalid = max(self._ep_invalid, int(invalid))
            if format_err > self.counts["format_errors"]:
                self._incident(t, "format_error", "model emitted untagged lines")
                self.counts["format_errors"] = int(format_err)

    def on_bridge_log(self, entry: Mapping[str, Any], t: float) -> None:
        """Structured stderr entry of the executor bridge (JS errors, water escapes, kicks)."""
        with self.lock:
            if self._late(t):
                return
            error = str(entry.get("err") or "")
            if "water_escape" in entry:
                self.counts["water_escapes"] += 1
            elif "goto_fail" in entry:
                # An ordinary path failure is not a JS error: it is already in the action result.
                if "stuck_in_water" in error:
                    self._incident(t, "stall_water", "pathfinder gave up: stuck in water", min_gap_s=30)
            elif error.startswith("telemetry:"):  # a fault of the bridge, not of the model
                self._incident(t, "infra", error, min_gap_s=60)
            elif error:
                self._incident(t, "js_error", error.splitlines()[0])
            elif "error" in entry or "kicked" in entry or "end" in entry:
                self._incident(t, "infra", f"bot connection problem: {entry}", min_gap_s=5)

    def on_nudge(self, t: float, reason: str = "idle") -> None:
        with self.lock:
            if not self._late(t):
                self._incident(t, "nudge", f"model stopped acting ({reason}); quest reminder sent")

    def on_infra(self, t: float, detail: str) -> None:
        with self.lock:
            self._incident(min(t, self.time_limit_s), "infra", detail)

    # ------------------------------------------------------------ summary
    def summary(self) -> Dict[str, Any]:
        with self.lock:
            families = Counter()
            for verb, n in self.verbs.items():
                families[VERB_FAMILY.get(verb, "other")] += n
            depth = max((tech_depth(name) for name in self.tracker.peak_items), default=0)
            spawn_y = self.spawn[1] if self.spawn else None
            faults = self._fault_total
            return {
                "actions": {
                    "total": self.counts["actions"],
                    "valid": self.counts["actions_valid"],
                    "ok": self.counts["actions_ok"],
                    "failed": self.counts["actions_failed"],
                    "interrupted": self.counts["actions_interrupted"],
                    "invalid": self.counts["actions_invalid"],
                },
                "verbs": dict(sorted(self.verbs.items())),
                "unique_verbs": len(self.verbs),
                "families": dict(sorted(families.items())),
                "crafting_depth": depth,
                "items_peak": dict(sorted(self.tracker.peak_items.items())),
                "breadth": {k: self.counts[k] for k in ("smelting", "building", "mining", "combat")},
                "blocks_placed": self.counts["blocks_placed"],
                "exploration": {
                    "chunks": len(self.chunks),
                    "distance_blocks": round(self.distance, 1),
                    "max_distance_from_spawn": round(self.max_spawn_dist, 1),
                    "spawn": list(self.spawn) if self.spawn else None,
                    "spawn_y": spawn_y,
                    "min_y": self.min_y,
                    "dimensions": sorted(self.dimensions),
                },
                "deaths": self._deaths,
                "death_causes": list(self.death_causes),
                "sterile_loops": self.counts["sterile_loop"],
                "loop_repeats": self.counts["loop_repeats"],
                "stalls": {k: self.counts[f"stall_{k}"] for k in ("water", "path", "idle")},
                "water_escapes": self.counts["water_escapes"],
                "false_claims": len(self.false_claims),
                "false_claim_list": list(self.false_claims[:50]),
                "says": self.says,
                "errors": {
                    "dsl_invalid": max(self._ep_invalid, self._result_invalid),
                    "format": self.counts["format_errors"],
                    "js": self.counts["js_error"],
                },
                "llm": {
                    "calls": self.counts["llm_calls"],
                    "timeouts": self.counts["llm_timeout"],
                    "errors": self.counts["llm_error"],
                    "p50_ms": round(percentile(self.llm_ms, 50), 1),
                    "p95_ms": round(percentile(self.llm_ms, 95), 1),
                    "prompt_tokens_max": self.prompt_tokens_max,
                },
                "nudges": self.counts["nudge"],
                "recovery": {
                    "faults": faults,
                    "recovered": self._recovered,
                    "rate": round(self._recovered / faults, 4) if faults else None,
                },
                "snapshots": self.snapshots,
                "timeline": sorted(self.timeline, key=lambda e: e["t"]),
                "timeline_dropped": self.timeline_dropped,
            }
