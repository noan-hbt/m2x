"""M2X OMEGA v7 — 3-Operation Cognitive Pilot & Reconstructed Compaction Engine.

Implements the OMEGA v7 cognitive architecture outside frozen `bench/`:
1. Establish facts:
   - Append-only `EventJournal` with strict event_id tracking & death deduplication.
   - `CertainState` tracker (exact life_id, verified <obs> + ordered <res> deltas,
     empty `inv -` == 0, dynamic `online_players`, rupture invalidation).
2. Arbitrate:
   - `CommitmentStack` (<= 3 projected into <world>, cancellation/replacement,
     player order vs bot proposal distinction, proof-based completion).
   - `LoopDetector` keyed on `(goal, target_effect, missing_prereq, zone, relevant_state)`
     extracting terminal effects of `seq[...]` via `dsl/parse.py`.
   - `estimate_upgrade_gain(...)` tool upgrade cost-benefit estimator.
3. Decide & verify:
   - `PersonaProfile`, `MoodTracker` (`<mood E I>`), bounded `CuriosityTracker` (<= 10% free time).
   - `CognitiveEpisode`: drop-in companion to `bench/episode.py::Episode` with 75% / rupture
     reconstructed compaction, verbatim active `<chat>` preservation before `<obs>`,
     and `export_training_record()` with `loss_weight = 0` on all replayed lines.

100% compatible with `sim/m2x.py::World`, `executor/client.py::Real`, `dsl/parse.py`, `dsl/parse.js`.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))

import parse  # noqa: E402

TAGS = ("<think>", "<act>", "<q>", "<meta>", "<say", "<eot>")
TICKS = 20
TURN_MAX_TOKENS = 1024

MOOD_EMOTIONS = (
    "neutral",
    "surprised",
    "happy",
    "hyped",
    "proud",
    "annoyed",
    "frustrated",
    "disgusted",
    "worried",
    "bored",
    "amused",
)

# ---------------------------------------------------------------------------
# Helpers: tokenization estimate, stream parsing, sheet context
# ---------------------------------------------------------------------------


def estimate_tokens(text_or_lines: Any, tokenizer: Optional[Callable[[str], Sequence[int]]] = None) -> int:
    """Estimate token count for compaction budget (uses real tokenizer if supplied, else ~4 chars/tok)."""
    if isinstance(text_or_lines, str):
        text = text_or_lines
    else:
        text = "\n".join(str(x) for x in text_or_lines)
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer(text))
    return max(1, (len(text) + 3) // 4)


def split_turn(text: str) -> Tuple[List[str], List[str]]:
    """Model text -> (segment lines, format errors). Tolerant: strips fences/bullets, keeps tagged lines."""
    segs: List[str] = []
    bad: List[str] = []
    for raw in text.replace("\r", "").split("\n"):
        l = raw.strip().strip("`").strip()
        l = re.sub(r"^[-*]\s+", "", l)
        if not l:
            continue
        if l.startswith(TAGS):
            segs.append(l)
        else:
            bad.append(l)
    return segs, bad


def sheet_ctx(stream: Sequence[str], state: Optional[Dict[str, Any]] = None,
              known: Optional[Dict[str, Set[str]]] = None,
              extra_players: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Validation context from the last <obs> + subsequent <d>, players, places, routines, blueprints."""
    lines = [l for chunk in stream for l in chunk.split("\n")]
    start = max((i for i, l in enumerate(lines) if l.startswith("<obs>")), default=0)
    refs = {"b": 0, "e": 0, "c": 0}
    players: Set[str] = set(extra_players or ())
    for l in lines[start:]:
        m = re.match(r"\$([bec])(\d+) (\S+)(?: (\S+))?", l)
        if m:
            refs[m[1]] = max(refs[m[1]], int(m[2]) + 1)
            if m[3] == "player" and m[4]:
                players.add(m[4])
        if l.startswith("<d>"):
            for k, n in re.findall(r"\+\$([bec])(\d+)", l):
                refs[k] = max(refs[k], int(n) + 1)
            players.update(re.findall(r"\+\$e\d+ player (\w+)", l))
        m = re.match(r"<chat (\w+)>", l)
        if m:
            players.add(m[1])
    # Also scan pre-obs lines in current stream for preserved <chat NAME> orders
    for l in lines[:start]:
        m = re.match(r"<chat (\w+)>", l)
        if m:
            players.add(m[1])
    ctx: Dict[str, Any] = {"refs": refs, "players": sorted(players)}
    places: Set[str] = set((known or {}).get("places", ()))
    if state is not None:
        for p in state.get("places", []):
            if isinstance(p, (list, tuple)) and p:
                places.add(str(p[0]))
            elif isinstance(p, str):
                places.add(p)
    ctx["places"] = sorted(places)
    if known is not None:
        for k in ("routines", "blueprints"):
            ctx[k] = sorted(known.get(k, ()))
    else:
        ctx["routines"] = []
        ctx["blueprints"] = []
    return ctx


def _classify_line(line: str) -> Tuple[str, str]:
    """Return (kind, default_actor) for a DSL stream line/chunk."""
    s = line.lstrip()
    if s.startswith("<world>"):
        return "world", "pilot"
    if s.startswith("<obs>"):
        return "obs", "world"
    if s.startswith("<d>"):
        return "delta", "world"
    if s.startswith("<chat "):
        m = re.match(r"<chat\s+([^>]+)>", s)
        return "chat", (m.group(1).strip() if m else "player")
    if s.startswith("<think>"):
        return "think", "bot"
    if s.startswith("<say"):
        return "say", "bot"
    if s.startswith("<meta>"):
        return "meta", "bot"
    if s.startswith("<act>"):
        return "act", "bot"
    if s.startswith("<q>"):
        return "q", "bot"
    if s.startswith("<res q>"):
        return "res_q", "world"
    if s.startswith("<res>"):
        return "res", "world"
    if s.startswith("<ev>"):
        return "ev", "world"
    if s.startswith("<mood "):
        return "mood", "pilot"
    if s.startswith("<eot>"):
        return "eot", "bot"
    return "raw", "system"


# ---------------------------------------------------------------------------
# 1. Append-only Event Journal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JournalEvent:
    session: str
    event_id: int
    tick: int
    wall_ms: int
    life_id: int
    obs_id: int
    action_id: int
    actor: str
    kind: str
    payload: str
    source: str
    start_revision: Optional[int] = None
    dedup_key: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EventJournal:
    """Append-only session event journal with strict event_id & death deduplication."""

    def __init__(self, session: str = "session-1"):
        self.session = session
        self._events: List[JournalEvent] = []
        self._by_id: Dict[int, JournalEvent] = {}
        self._next_id: int = 1
        self._seen_dedup: Set[str] = set()
        self._replayed_ids: Set[int] = set()
        self._death_event_ids: List[int] = []

    @property
    def events(self) -> List[JournalEvent]:
        return list(self._events)

    @property
    def revision(self) -> int:
        return self._next_id - 1

    @property
    def replayed_ids(self) -> Set[int]:
        return set(self._replayed_ids)

    @property
    def death_event_ids(self) -> List[int]:
        return list(self._death_event_ids)

    def append(
        self,
        *,
        tick: int,
        life_id: int,
        obs_id: int,
        action_id: int,
        actor: str,
        kind: str,
        payload: str,
        source: str,
        wall_ms: Optional[int] = None,
        start_revision: Optional[int] = None,
        dedup_key: Optional[str] = None,
    ) -> Optional[JournalEvent]:
        """Append an event unless `dedup_key` (or automatic death dedup) was already recorded."""
        eff_dedup = dedup_key
        is_death = kind == "ev" and payload.strip().startswith("<ev> died")
        if is_death and eff_dedup is None:
            eff_dedup = f"death:obs={obs_id}:{payload.strip()}"
        if eff_dedup is not None:
            if eff_dedup in self._seen_dedup:
                return None
            self._seen_dedup.add(eff_dedup)

        ev = JournalEvent(
            session=self.session,
            event_id=self._next_id,
            tick=int(tick),
            wall_ms=int(wall_ms if wall_ms is not None else time.time() * 1000),
            life_id=int(life_id),
            obs_id=int(obs_id),
            action_id=int(action_id),
            actor=str(actor),
            kind=str(kind),
            payload=str(payload),
            source=str(source),
            start_revision=start_revision,
            dedup_key=eff_dedup,
        )
        self._next_id += 1
        self._events.append(ev)
        self._by_id[ev.event_id] = ev
        if is_death:
            self._death_event_ids.append(ev.event_id)
        return ev

    def mark_replayed(self, event_id: int) -> None:
        if event_id in self._by_id:
            self._replayed_ids.add(event_id)

    def get(self, event_id: int) -> Optional[JournalEvent]:
        return self._by_id.get(event_id)

    def events_since(self, event_id: int) -> List[JournalEvent]:
        return [e for e in self._events if e.event_id > event_id]

    def export_records(self) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in self._events]

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(e.to_dict(), ensure_ascii=False) for e in self._events)


# ---------------------------------------------------------------------------
# 2. Certain State Tracker
# ---------------------------------------------------------------------------


class CertainState:
    """Verified ground-truth state built ONLY from <obs>, ordered <res> deltas, <d>, and <ev>.

    Invariants:
    - Model text (<think>, <say>) NEVER modifies CertainState.
    - Full <obs> with `inv -` sets `inv = {}` so `count(x) == 0` (exact zero, never hallucinated).
    - After rupture (death/respawn/ambiguous partial), `inv = None` (unknown) and stale `$b/$e/$c`
      refs are cleared until a fresh `<obs>` arrives.
    - `online_players` is updated dynamically from world/obs/delta/chat, never frozen at startup.
    """

    def __init__(self) -> None:
        self.life_id: int = 1
        self.obs_id: int = 0
        self.tick: int = 0
        self.pos: Optional[Tuple[int, int, int]] = None
        self.biome: Optional[str] = None
        self.sky: Optional[bool] = None
        self.night: bool = False
        self.light: Optional[int] = None
        self.hp: Optional[int] = None
        self.food: Optional[int] = None
        self.sat: Optional[int] = None
        self.armor: Optional[int] = None
        self.held: Optional[str] = None
        self.worn: Tuple[Optional[str], Optional[str], Optional[str], Optional[str]] = (None, None, None, None)
        self.inv: Optional[Dict[str, int]] = None
        self.free_slots: Optional[int] = None
        self.refs: Dict[str, int] = {"b": 0, "e": 0, "c": 0}
        self.blocks: Dict[str, str] = {}
        self.block_positions: Dict[str, Tuple[int, int, int]] = {}
        self.last_obs_gained: List[str] = []
        self.online_players: List[str] = []
        self.death_history: List[Dict[str, Any]] = []
        self.needs_fresh_obs: bool = False
        self.rupture_reason: Optional[str] = None
        self.last_failure_summary: Optional[str] = None
        self.build_status: Dict[str, Dict[str, Any]] = {}
        self.last_death_event_id: Optional[int] = None

    @property
    def inv_certain(self) -> bool:
        return self.inv is not None

    def count(self, item: str) -> Optional[int]:
        """Exact item count if inventory is certain (empty `inv -` -> 0); None if uncertain."""
        if self.inv is None:
            return None
        return self.inv.get(item, 0)

    def zone(self) -> Tuple[int, int, int]:
        if self.pos is None:
            return (0, 0, 0)
        return (self.pos[0] // 16, self.pos[1] // 8, self.pos[2] // 16)

    def nearby_stations(self, max_dy: int = 5, max_dist: float = 6.0) -> List[str]:
        """Return station block names seen in the last `<obs>` within `|dy| <= max_dy` and 3D `dist <= max_dist`."""
        stations = {"crafting_table", "furnace", "blast_furnace", "smoker", "anvil", "smithing_table"}
        out: List[str] = []
        for ref, bname in self.blocks.items():
            if bname not in stations:
                continue
            bpos = self.block_positions.get(ref)
            if bpos is not None and self.pos is not None:
                dx = bpos[0] - self.pos[0]
                dy = bpos[1] - self.pos[1]
                dz = bpos[2] - self.pos[2]
                if abs(dy) > max_dy or (dx * dx + dy * dy + dz * dz) > (max_dist * max_dist):
                    continue
            if bname not in out:
                out.append(bname)
        return out

    def update_online_players(self, players: Iterable[str]) -> None:
        cleaned = sorted({str(p).strip() for p in players if str(p).strip()})
        self.online_players = cleaned

    def observe_player_name(self, name: str) -> None:
        clean = str(name).strip()
        if clean and clean not in self.online_players:
            self.online_players = sorted(set(self.online_players) | {clean})

    def apply_obs(self, obs_text: str, tick: Optional[int] = None) -> None:
        """Parse a full `<obs>...</obs>` sheet and refresh all certain fields & refs."""
        self.obs_id += 1
        if tick is not None:
            self.tick = int(tick)
        refs = {"b": 0, "e": 0, "c": 0}
        blocks_map: Dict[str, str] = {}
        bpos_map: Dict[str, Tuple[int, int, int]] = {}
        seen_inv_line = False
        inv_map: Dict[str, int] = {}

        for raw in obs_text.splitlines():
            line = raw.strip()
            if not line or line in ("<obs>", "</obs>", "blocks", "entities", "chests"):
                continue
            if line.startswith("t "):
                self.night = " night" in f" {line} " or line.endswith(" night")
                m_pos = re.search(r"pos \((-?\d+),(-?\d+),(-?\d+)\)(?:\s+(\S+))?(?:\s+(sky|no-sky))?", line)
                if m_pos:
                    self.pos = (int(m_pos.group(1)), int(m_pos.group(2)), int(m_pos.group(3)))
                    if m_pos.group(4):
                        self.biome = m_pos.group(4)
                    if m_pos.group(5):
                        self.sky = m_pos.group(5) == "sky"
                m_light = re.search(r"light (\d+)", line)
                if m_light:
                    self.light = int(m_light.group(1))
            elif line.startswith("body "):
                m_hp = re.search(r"hp (\d+)/(\d+)", line)
                if m_hp:
                    self.hp = int(m_hp.group(1))
                m_food = re.search(r"food (\d+)/(\d+)", line)
                if m_food:
                    self.food = int(m_food.group(1))
                m_sat = re.search(r"sat (\d+)", line)
                if m_sat:
                    self.sat = int(m_sat.group(1))
                m_armor = re.search(r"armor (\d+)", line)
                if m_armor:
                    self.armor = int(m_armor.group(1))
                m_held = re.search(r"held (\S+)", line)
                if m_held:
                    self.held = None if m_held.group(1) == "-" else m_held.group(1)
                m_worn = re.search(r"worn (\S+)", line)
                if m_worn:
                    parts = m_worn.group(1).split("/")
                    if len(parts) == 4:
                        self.worn = tuple(None if p == "-" else p for p in parts)  # type: ignore[assignment]
            elif line.startswith("inv "):
                seen_inv_line = True
                left = line[4:].split(";", 1)[0].strip()
                if left and left not in ("-", "empty"):
                    for part in left.split(","):
                        toks = part.strip().split()
                        if len(toks) == 2 and toks[1].isdigit():
                            inv_map[toks[0]] = inv_map.get(toks[0], 0) + int(toks[1])
                m_free = re.search(r"free (\d+)/(\d+)", line)
                if m_free:
                    self.free_slots = int(m_free.group(1))
            else:
                m_ref = re.match(r"\$([bec])(\d+) (\S+)(?: (\S+))?", line)
                if m_ref:
                    rkind = m_ref.group(1)
                    rnum = int(m_ref.group(2))
                    rname = m_ref.group(3)
                    refs[rkind] = max(refs[rkind], rnum + 1)
                    if rkind == "b":
                        bkey = f"$b{rnum}"
                        blocks_map[bkey] = rname
                        m_bpos = re.search(r"\((-?\d+),(-?\d+),(-?\d+)\)", line)
                        if m_bpos:
                            bpos_map[bkey] = (int(m_bpos.group(1)), int(m_bpos.group(2)), int(m_bpos.group(3)))
                    elif rname == "player" and m_ref.group(4):
                        self.observe_player_name(m_ref.group(4))

        if seen_inv_line:
            prev_inv = self.inv
            if prev_inv is not None:
                self.last_obs_gained = sorted(
                    k for k, v in inv_map.items() if int(v) > int(prev_inv.get(k, 0))
                )
            else:
                self.last_obs_gained = []
            self.inv = inv_map  # {} when `inv -` -> certain zero!
        else:
            self.last_obs_gained = []
        self.refs = refs
        self.blocks = blocks_map
        self.block_positions = bpos_map
        self.needs_fresh_obs = False
        self.rupture_reason = None

    def apply_delta(self, delta_line: str) -> None:
        """Apply verified `<d> ...` changes."""
        if not delta_line.startswith("<d>"):
            return
        body = delta_line[3:].strip()
        for k, n in re.findall(r"\+\$([bec])(\d+)", body):
            self.refs[k] = max(self.refs[k], int(n) + 1)
        for pname in re.findall(r"\+\$e\d+ player (\w+)", body):
            self.observe_player_name(pname)
        parts = [p.strip() for p in body.split(";")]
        for part in parts:
            if part == "night":
                self.night = True
            elif part == "day":
                self.night = False
            elif part.startswith("hp "):
                m = re.match(r"hp (\d+)", part)
                if m:
                    self.hp = int(m.group(1))

    def apply_res(self, res_line: str, act_line: str = "") -> Dict[str, Any]:
        """Apply confirmed ordered item & hp deltas from `<res> ...`; flag ambiguous ruptures."""
        info: Dict[str, Any] = {
            "status": "ok",
            "cause": None,
            "items_delta": {},
            "hp_delta": 0,
            "note": "",
            "rupture": False,
        }
        if not res_line.startswith("<res>") or res_line.startswith("<res q>"):
            return info

        segments = [s.strip() for s in res_line[5:].strip().split("|")]
        head_toks = segments[0].split() if segments else []
        status = head_toks[0] if head_toks else "ok"
        cause = head_toks[2] if len(head_toks) >= 3 else None
        info["status"] = status
        info["cause"] = cause

        notes: List[str] = []
        for seg in segments[1:]:
            if re.match(r"^[+-][a-z_][a-z0-9_]* \d+", seg):
                for sign, name, qty_s in re.findall(r"([+-])([a-z_][a-z0-9_]*) (\d+)", seg):
                    delta = int(qty_s) if sign == "+" else -int(qty_s)
                    info["items_delta"][name] = info["items_delta"].get(name, 0) + delta
                    if self.inv is not None:
                        nxt = max(0, self.inv.get(name, 0) + delta)
                        if nxt == 0:
                            self.inv.pop(name, None)
                        else:
                            self.inv[name] = nxt
            elif re.match(r"^hp [+-]?\d+$", seg):
                dhp = int(seg.split()[1])
                info["hp_delta"] = dhp
                if self.hp is not None:
                    self.hp = max(0, min(20, self.hp + dhp))
            else:
                notes.append(seg)

        note = " | ".join(notes)
        info["note"] = note

        # Track verified build breakdown (`placed X/Y, blocked Z, missing ...`)
        m_placed = re.search(r"placed (\d+)/(\d+)", note)
        if m_placed:
            placed_n, total_n = int(m_placed.group(1)), int(m_placed.group(2))
            m_blk = re.search(r"blocked (\d+)", note)
            blocked_n = int(m_blk.group(1)) if m_blk else 0
            plan_m = re.search(r"\bbuild\s+([a-z0-9_]+)", act_line)
            plan_name = plan_m.group(1) if plan_m else "chantier"
            self.build_status[plan_name] = {
                "placed": placed_n,
                "total": total_n,
                "blocked": blocked_n,
                "note": note,
            }

        if status == "ok":
            self.last_failure_summary = None
        elif status in ("failed", "partial", "interrupted", "invalid"):
            summary_bits = [status]
            if cause:
                summary_bits.append(cause)
            if note:
                summary_bits.append(note[:120])
            self.last_failure_summary = " : ".join(summary_bits)

        # Rupture triggers: death or ambiguous partial/interrupted give/build/store/take
        if cause == "died":
            info["rupture"] = True
            self.needs_fresh_obs = True
            self.rupture_reason = "died"
        elif status == "partial" and cause in ("server_refused", "timeout", "interrupted"):
            info["rupture"] = True
            self.needs_fresh_obs = True
            self.rupture_reason = f"ambiguous_partial:{cause}"
        elif status == "interrupted" and re.search(r"\b(give|store|take)\b", act_line):
            info["rupture"] = True
            self.needs_fresh_obs = True
            self.rupture_reason = "interrupted_transfer"

        return info

    def apply_event(self, ev_line: str, tick: Optional[int] = None, event_id: Optional[int] = None) -> bool:
        """Process `<ev> ...`. Returns True if a rupture (death/respawn) occurred."""
        if not ev_line.startswith("<ev>"):
            return False
        body = ev_line[4:].strip()
        if tick is not None:
            self.tick = int(tick)
        if body.startswith("died"):
            m = re.match(r"died\s+(\S+)(?:\s+at\s+\((-?\d+),(-?\d+),(-?\d+)\))?", body)
            cause = m.group(1) if m else "unknown"
            dpos = (int(m.group(2)), int(m.group(3)), int(m.group(4))) if (m and m.group(2) is not None) else self.pos
            self.death_history.append({
                "life_id": self.life_id,
                "cause": cause,
                "pos": dpos,
                "tick": self.tick,
                "event_id": event_id,
            })
            self.life_id += 1
            # Expire stale refs, equipment & inventory certainty until fresh post-respawn <obs>
            self.refs = {"b": 0, "e": 0, "c": 0}
            self.inv = None
            self.held = None
            self.worn = (None, None, None, None)
            self.needs_fresh_obs = True
            self.rupture_reason = "died"
            self.last_death_event_id = event_id
            return True
        if body.startswith("respawn"):
            self.refs = {"b": 0, "e": 0, "c": 0}
            self.inv = None
            self.needs_fresh_obs = True
            self.rupture_reason = "respawn"
            return True
        return False


# ---------------------------------------------------------------------------
# 3. Commitment Stack
# ---------------------------------------------------------------------------


@dataclass
class Commitment:
    commitment_id: int
    actor: str
    kind: str  # "player_order" | "bot_proposal"
    summary: str
    verbatim_quote: str
    source_event_id: int
    constraint: str = ""
    status: str = "active"  # "active" | "suspended" | "done" | "cancelled"
    priority: int = 2
    last_progress: str = ""
    resume_condition: str = ""
    evidence: str = ""
    created_tick: int = 0
    updated_tick: int = 0


_CANCEL_RE = re.compile(
    r"\b(annule|laisse tomber|oublie|arrete|arrête|stop|cancel|nevermind|forget it|finalement non|plus besoin)\b",
    re.IGNORECASE,
)
_OVERRIDE_RE = re.compile(
    r"\b(d'abord|d abord|plutot|plutôt|finalement|avant|instead|first|change|priorite|priorité)\b",
    re.IGNORECASE,
)
_ORDER_RE = re.compile(
    r"\b(va|fais|fais-moi|donne|apporte|passe|ramene|ramène|construis|finis|finir|mine|coupe|craft|fabrique|"
    r"viens|suis|protege|protège|aide|cherche|trouve|pose|range|stocke|livre|livrer|avance|avancer|creuse|"
    r"build|mine|chop|craft|give|bring|come|follow|help|finish|get|make|place|store|deliver|protect|dig|roof|toit)\b",
    re.IGNORECASE,
)


class CommitmentStack:
    """Typed commitment stack projecting <= 3 engagements into `<world>`.

    - Strictly distinguishes `player_order` vs `bot_proposal`.
    - Supports cancellation, priority replacement/suspension, and proof-based completion.
    - Preserves original `source_event_id` and verbatim `<chat NAME> ...` quote for compaction.
    """

    def __init__(self) -> None:
        self._next_id: int = 1
        self._items: Dict[int, Commitment] = {}
        self._order: List[int] = []
        self._recent_cancellations: List[Tuple[int, str]] = []

    def add_player_order(
        self,
        actor: str,
        text: str,
        event_id: int,
        *,
        summary: Optional[str] = None,
        constraint: str = "",
        priority: int = 2,
        tick: int = 0,
    ) -> Commitment:
        cid = self._next_id
        self._next_id += 1
        clean = " ".join(text.strip().split())
        verbatim = f"<chat {actor}> {clean}" if not clean.startswith("<chat ") else clean
        short_summary = summary or (clean if len(clean) <= 96 else clean[:93] + "...")
        c = Commitment(
            commitment_id=cid,
            actor=actor,
            kind="player_order",
            summary=short_summary,
            verbatim_quote=verbatim,
            source_event_id=int(event_id),
            constraint=constraint,
            status="active",
            priority=int(priority),
            created_tick=int(tick),
            updated_tick=int(tick),
        )
        self._items[cid] = c
        self._order.append(cid)
        return c

    def add_bot_proposal(
        self,
        summary: str,
        event_id: int,
        *,
        constraint: str = "",
        priority: int = 4,
        tick: int = 0,
    ) -> Commitment:
        cid = self._next_id
        self._next_id += 1
        c = Commitment(
            commitment_id=cid,
            actor="bot",
            kind="bot_proposal",
            summary=summary.strip()[:96],
            verbatim_quote="",
            source_event_id=int(event_id),
            constraint=constraint,
            status="active",
            priority=int(priority),
            created_tick=int(tick),
            updated_tick=int(tick),
        )
        self._items[cid] = c
        self._order.append(cid)
        return c

    def get(self, commitment_id: int) -> Optional[Commitment]:
        return self._items.get(commitment_id)

    def active(self, include_proposals: bool = True) -> List[Commitment]:
        res = [
            self._items[i]
            for i in self._order
            if self._items[i].status == "active"
            and (include_proposals or self._items[i].kind == "player_order")
        ]
        res.sort(key=lambda c: (c.priority, -c.updated_tick, c.commitment_id))
        return res

    def suspended(self) -> List[Commitment]:
        res = [self._items[i] for i in self._order if self._items[i].status == "suspended"]
        res.sort(key=lambda c: (c.priority, -c.updated_tick, c.commitment_id))
        return res

    def has_active_player_order(self) -> bool:
        return any(c.status == "active" and c.kind == "player_order" for c in self._items.values())

    def suspend(self, commitment_id: int, resume_condition: str = "", tick: int = 0) -> bool:
        c = self._items.get(commitment_id)
        if not c or c.status != "active":
            return False
        c.status = "suspended"
        if resume_condition:
            c.resume_condition = resume_condition
        c.updated_tick = int(tick)
        return True

    def resume(self, commitment_id: int, tick: int = 0) -> bool:
        c = self._items.get(commitment_id)
        if not c or c.status != "suspended":
            return False
        c.status = "active"
        c.updated_tick = int(tick)
        return True

    def cancel(self, commitment_id: int, reason: str = "", tick: int = 0) -> bool:
        c = self._items.get(commitment_id)
        if not c or c.status in ("done", "cancelled"):
            return False
        c.status = "cancelled"
        c.evidence = reason or "cancelled"
        c.updated_tick = int(tick)
        return True

    def mark_done(self, commitment_id: int, evidence: str, tick: int = 0) -> bool:
        """Settle a commitment ONLY on explicit verified evidence."""
        if not evidence or not str(evidence).strip():
            raise ValueError("Cannot settle a commitment without verified evidence")
        c = self._items.get(commitment_id)
        if not c or c.status in ("done", "cancelled"):
            return False
        c.status = "done"
        c.evidence = str(evidence).strip()
        c.updated_tick = int(tick)
        return True

    def record_progress(self, commitment_id: int, progress: str, tick: int = 0) -> None:
        c = self._items.get(commitment_id)
        if c and c.status in ("active", "suspended"):
            c.last_progress = progress.strip()[:80]
            c.updated_tick = int(tick)

    def on_player_chat(self, actor: str, text: str, event_id: int, tick: int = 0) -> Optional[Commitment]:
        """Parse an incoming `<chat ACTOR> text` for cancellation, override/replacement, or new order."""
        msg = " ".join(text.strip().split())
        if not msg:
            return None
        verbatim = f"<chat {actor}> {msg}"

        # 1. Explicit cancellation
        if _CANCEL_RE.search(msg):
            cancelled_any = False
            own_orders = [c for c in self.active(include_proposals=False) if c.actor == actor]
            if own_orders:
                self.cancel(own_orders[0].commitment_id, reason=f"cancelled by {actor}", tick=tick)
                cancelled_any = True
            if not cancelled_any:
                other_orders = self.active(include_proposals=False)
                if other_orders:
                    self.cancel(other_orders[0].commitment_id, reason=f"cancelled by {actor}", tick=tick)
                    cancelled_any = True
            if not cancelled_any:
                proposals = [c for c in self.active(include_proposals=True) if c.kind == "bot_proposal"]
                if proposals:
                    self.cancel(proposals[0].commitment_id, reason=f"cancelled by {actor}", tick=tick)
            self._recent_cancellations.append((int(event_id), verbatim))
            self._recent_cancellations = self._recent_cancellations[-2:]
            # Fall through ONLY if the message also specifies a concrete replacement order ("annule, fais plutot ...")
            stripped = re.sub(r"\bfinalement\s+non\b", "", msg, flags=re.IGNORECASE)
            if not (_OVERRIDE_RE.search(stripped) and _ORDER_RE.search(stripped)):
                return None

        # 2. Priority override / replacement
        if _OVERRIDE_RE.search(msg):
            for c in self.active(include_proposals=True):
                if c.actor == actor or c.kind == "bot_proposal":
                    self.suspend(c.commitment_id, resume_condition="apres ordre prioritaire", tick=tick)
            return self.add_player_order(actor, msg, event_id, priority=1, tick=tick)

        # 3. Regular player order / actionable request
        if _ORDER_RE.search(msg) or "?" in msg:
            # Bot proposals yield to player orders
            for c in self.active(include_proposals=True):
                if c.kind == "bot_proposal":
                    self.suspend(c.commitment_id, resume_condition="apres demande joueur", tick=tick)
            return self.add_player_order(actor, msg, event_id, priority=2, tick=tick)

        return None

    def project_world_lines(self, max_items: int = 3) -> List[str]:
        """Project at most `max_items` (<= 3) active/suspended commitments into `<world>`."""
        lines: List[str] = []
        cap = max(0, min(3, int(max_items)))
        if cap == 0:
            return lines

        active_orders = [c for c in self.active(include_proposals=False)]
        suspended_orders = [c for c in self.suspended() if c.kind == "player_order"]
        active_proposals = [c for c in self.active(include_proposals=True) if c.kind == "bot_proposal"]

        selected: List[Commitment] = []
        for pool in (active_orders, suspended_orders, active_proposals):
            for c in pool:
                if len(selected) >= cap:
                    break
                selected.append(c)

        for c in selected:
            suffix = ""
            if c.constraint:
                suffix += f" ({c.constraint})"
            if c.last_progress:
                suffix += f" [{c.last_progress}]"
            if c.status == "active":
                if c.kind == "player_order":
                    lines.append(f"engagement {c.commitment_id} {c.actor}: {c.summary}{suffix}")
                else:
                    lines.append(f"proposition {c.commitment_id} bot: {c.summary}{suffix}")
            elif c.status == "suspended":
                cond = f" ({c.resume_condition})" if c.resume_condition else ""
                lines.append(f"suspendu {c.commitment_id}: {c.summary}{cond}")
        return lines

    def active_chat_events(self, max_quotes: int = 3) -> List[Tuple[int, str]]:
        """Return `(original_event_id, verbatim <chat ...>)` for active player orders & recent cancellations."""
        seen: Set[int] = set()
        out: List[Tuple[int, str]] = []
        for c in self.active(include_proposals=False):
            if c.verbatim_quote and c.source_event_id not in seen:
                seen.add(c.source_event_id)
                out.append((c.source_event_id, c.verbatim_quote))
                if len(out) >= max_quotes:
                    return out
        for eid, quote in self._recent_cancellations:
            if eid not in seen and len(out) < max_quotes:
                seen.add(eid)
                out.append((eid, quote))
        out.sort(key=lambda x: x[0])
        return out


# ---------------------------------------------------------------------------
# 4. Semantic Loop Detector
# ---------------------------------------------------------------------------


def _ast_arg_label(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, dict):
        if "name" in v:
            return str(v["name"])
        if "tag" in v:
            return f"tag:{v['tag']}"
        if "place" in v:
            return f"@{v['place']}"
        if "ref" in v and "i" in v:
            return f"${v['ref']}{v['i']}"
        if "entity" in v:
            return f"#{v['entity']}" + (f".{v['ref']}" if v.get("ref") else "")
        if "pos" in v:
            return f"({','.join(str(x) for x in v['pos'])})"
        if "text" in v:
            return str(v["text"])
        if "list" in v:
            return "[" + ",".join(_ast_arg_label(x) for x in v["list"]) + "]"
    return str(v)


def extract_terminal_effect(act_line: str) -> Tuple[str, str]:
    """Parse an `<act>` line with `dsl/parse.py` and extract its terminal `(verb, target_effect)`.

    For `seq[craft birch_planks; craft stone_pickaxe]` -> `("craft", "craft:stone_pickaxe")`.
    For `seq[craft oak_planks; craft stone_pickaxe]`   -> `("craft", "craft:stone_pickaxe")`.
    """
    p = parse.parse_segment(act_line, None)
    if not p.get("ok"):
        cleaned = re.sub(r"\s+", " ", act_line.replace("<act>", "").split("expect:")[0].strip())
        return "raw", cleaned[:64]

    stmt = p["ast"].get("stmt")

    def _terminal_stmt(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        op = node.get("op")
        if op == "seq":
            body = node.get("body") or []
            if not body:
                return node
            # Skip trailing pure-social `say`/`whisper` to keep the real world effect
            for sub in reversed(body):
                term = _terminal_stmt(sub)
                if isinstance(term, dict) and term.get("verb") not in ("say", "whisper"):
                    return term
            return _terminal_stmt(body[-1])
        if op == "repeat":
            return _terminal_stmt(node.get("body"))
        if op == "if":
            return _terminal_stmt(node.get("then"))
        return node

    term = _terminal_stmt(stmt)
    if not isinstance(term, dict):
        return "unknown", "unknown"
    if term.get("op") == "routine":
        return "routine", f"routine:{term.get('name', '')}"

    verb = str(term.get("verb", "unknown"))
    args = term.get("args") or {}
    primary = ""
    for k in ("item", "block", "plan", "target", "input", "species", "to", "from", "food", "at", "chest"):
        if k in args and args[k] is not None:
            primary = _ast_arg_label(args[k])
            break
    effect = f"{verb}:{primary}" if primary else verb
    return verb, effect


def normalize_missing_prereq(res_line: str) -> Tuple[str, List[str]]:
    """Extract normalized `(missing_prereq, relevant_items)` from a `<res>` failure line."""
    parts = [s.strip() for s in res_line[5:].strip().split("|")] if res_line.startswith("<res>") else [res_line]
    head = parts[0].split() if parts else []
    cause = head[2] if len(head) >= 3 else (head[0] if head else "failed")
    note_parts = [
        p for p in parts[1:]
        if not re.match(r"^[+-][a-z_][a-z0-9_]* \d+", p) and not re.match(r"^hp [+-]?\d+$", p)
    ]
    note = " ".join(note_parts).strip().lower()
    relevant_items: List[str] = []

    m_need = re.search(r"(?:need|missing|needs)\s+(.+)", note)
    if m_need:
        tail = m_need.group(1).strip()
        # Normalize `3 cobblestone, 2 stick` or `cobblestone`
        items = re.findall(r"(?:\d+\s+)?([a-z_][a-z0-9_]*)", tail)
        for it in items:
            if it not in ("a", "an", "to", "for", "nearby", "within", "block", "blocks", "placed", "blocked"):
                relevant_items.append(it)
        prereq = f"{cause}:need {tail}"
    elif note:
        prereq = f"{cause}:{note[:160]}"
    else:
        prereq = cause
    return prereq, sorted(set(relevant_items))


@dataclass(frozen=True)
class LoopKey:
    goal: str
    target_effect: str
    missing_prereq: str
    zone: Tuple[int, int, int]
    relevant_state: Tuple[Tuple[str, Optional[int]], ...]


@dataclass
class LoopStatus:
    key: LoopKey
    count: int
    level: str  # "ok" | "first_failure" | "blocked"
    cause: str
    last_obs_summary: str = ""
    hint: str = ""


class LoopDetector:
    """Semantic loop detector keyed on `(goal, target_effect, missing_prereq, zone, relevant_state)`.

    - Extracts terminal effect of `seq[...]` so changing plank species or preamble does not hide a loop.
    - Ignores time counters, phrasing, and irrelevant inventory changes.
    - Resets ONLY on real causal progress (missing resource gained, new build cells placed,
      new zone, or target effect succeeded).
    """

    def __init__(self, *, ttl_turns: int = 5, ttl_sec: float = 60.0) -> None:
        self._counts: Dict[LoopKey, int] = {}
        self._blocked: Dict[LoopKey, LoopStatus] = {}
        self._blocked_at: Dict[LoopKey, Tuple[int, float]] = {}
        self._turn_idx: int = 0
        self.ttl_turns: int = max(1, int(ttl_turns))
        self.ttl_sec: float = max(1.0, float(ttl_sec))
        self._last_build_placed: Dict[str, int] = {}

    def advance_turn(self) -> int:
        self._turn_idx += 1
        self._prune_expired()
        return self._turn_idx

    def _prune_expired(self) -> None:
        now = time.monotonic()
        for key in list(self._blocked.keys()):
            born_turn, born_ts = self._blocked_at.get(key, (self._turn_idx, now))
            if (self._turn_idx - born_turn) >= self.ttl_turns or (now - born_ts) >= self.ttl_sec:
                self._blocked.pop(key, None)
                self._blocked_at.pop(key, None)
                self._counts.pop(key, None)

    def record(
        self,
        act_line: str,
        res_line: str,
        state: CertainState,
        goal: str = "default",
        last_obs_summary: str = "",
        blocks: Optional[Dict[str, str]] = None,
    ) -> Optional[LoopStatus]:
        self._prune_expired()
        verb, target_effect = extract_terminal_effect(act_line)
        bmap = blocks if blocks is not None else getattr(state, "blocks", None)
        if bmap and ":" in target_effect:
            eff_verb, eff_tgt = target_effect.split(":", 1)
            if eff_tgt.startswith("$b") and eff_tgt in bmap:
                target_effect = f"{eff_verb}:{bmap[eff_tgt]}"
        res_info = self._parse_res_head(res_line)
        status = res_info["status"]
        cause = res_info.get("cause") or ""

        # Never feed synthetic `loop_blocked` rejections back into LoopDetector (Catch-22 guard).
        if cause == "loop_blocked":
            return None

        # Check for causal progress that unlocks previously blocked methods
        self._apply_progress_resets(target_effect, status, res_line, state)

        if status == "ok":
            return None
        # ALL interrupts (including transient hostile `danger`) are NOT method failures!
        if status == "interrupted":
            return None

        missing_prereq, rel_items = normalize_missing_prereq(res_line)
        # Build relevant_state ONLY from items relevant to the missing prereq (not unrelated planks/logs/time!)
        if rel_items:
            rel_state = tuple((it, state.count(it)) for it in rel_items)
        else:
            # Fallback to relevant tool/block count for the target_effect itself
            target_item = target_effect.split(":", 1)[1] if ":" in target_effect else ""
            rel_state = ((target_item, state.count(target_item)),) if target_item else ()

        key = LoopKey(
            goal=str(goal or "default"),
            target_effect=target_effect,
            missing_prereq=missing_prereq,
            zone=state.zone(),
            relevant_state=rel_state,
        )
        cnt = self._counts.get(key, 0) + 1
        self._counts[key] = cnt

        if cnt == 1:
            return LoopStatus(
                key=key,
                count=1,
                level="first_failure",
                cause=missing_prereq,
                last_obs_summary=last_obs_summary,
                hint=missing_prereq,
            )

        st = LoopStatus(
            key=key,
            count=cnt,
            level="blocked",
            cause=missing_prereq,
            last_obs_summary=last_obs_summary,
            hint=missing_prereq,
        )
        self._blocked[key] = st
        self._blocked_at[key] = (self._turn_idx, time.monotonic())
        return st

    def on_resource_progress(self, gained_items: Iterable[str]) -> int:
        """Reset any tracked loop keys whose missing prerequisite includes a newly gained item."""
        gained = {str(x) for x in gained_items}
        if not gained:
            return 0
        removed = 0
        for key in list(self._counts.keys()):
            rel_names = {k for k, _ in key.relevant_state}
            if rel_names & gained or any(it in key.missing_prereq for it in gained):
                self._counts.pop(key, None)
                self._blocked.pop(key, None)
                self._blocked_at.pop(key, None)
                removed += 1
        return removed

    def on_zone_changed(self, new_zone: Tuple[int, int, int]) -> int:
        """Reset path/target-not-found loops from previous zones."""
        removed = 0
        for key in list(self._counts.keys()):
            if key.zone != new_zone and any(c in key.missing_prereq for c in ("no_target_known", "no_path", "unreachable")):
                self._counts.pop(key, None)
                self._blocked.pop(key, None)
                self._blocked_at.pop(key, None)
                removed += 1
        return removed

    def _apply_progress_resets(self, target_effect: str, status: str, res_line: str, state: CertainState) -> None:
        if status == "ok":
            for key in list(self._counts.keys()):
                if key.target_effect == target_effect:
                    self._counts.pop(key, None)
                    self._blocked.pop(key, None)
                    self._blocked_at.pop(key, None)
        # Positive item deltas reset loops waiting on those exact resources
        gained = [name for name, qty in re.findall(r"\+([a-z_][a-z0-9_]*) (\d+)", res_line) if int(qty) > 0]
        if gained:
            self.on_resource_progress(gained)
        # Build progress (more cells placed) resets build loops
        for plan, binfo in state.build_status.items():
            prev = self._last_build_placed.get(plan, 0)
            cur = int(binfo.get("placed", 0))
            if cur > prev:
                self._last_build_placed[plan] = cur
                for key in list(self._counts.keys()):
                    if key.target_effect == f"build:{plan}":
                        self._counts.pop(key, None)
                        self._blocked.pop(key, None)
                        self._blocked_at.pop(key, None)

    def blocked_methods(self, zone: Optional[Tuple[int, int, int]] = None) -> List[LoopStatus]:
        self._prune_expired()
        if zone is None:
            return list(self._blocked.values())
        return [st for st in self._blocked.values() if st.key.zone == zone]

    def blocked_summary(self) -> Optional[str]:
        self._prune_expired()
        if not self._blocked:
            return None
        latest = list(self._blocked.values())[-1]
        return latest.hint

    def reset(self) -> None:
        self._counts.clear()
        self._blocked.clear()
        self._blocked_at.clear()
        self._last_build_placed.clear()

    @staticmethod
    def _parse_res_head(res_line: str) -> Dict[str, Optional[str]]:
        if not res_line.startswith("<res>"):
            return {"status": "ok", "cause": None}
        head = res_line[5:].strip().split("|", 1)[0].strip().split()
        return {
            "status": head[0] if head else "ok",
            "cause": head[2] if len(head) >= 3 else None,
        }


# ---------------------------------------------------------------------------
# 5. Tool Upgrade Cost-Benefit Estimator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UpgradeEvaluation:
    net_gain_s: float
    should_upgrade: bool
    break_even_blocks: Optional[float]
    time_saved_per_block_s: float
    total_overhead_s: float


def estimate_upgrade_gain(
    remaining_blocks: int,
    s_old: float,
    s_new: float,
    detour_s: float,
    craft_s: float,
    refill_s: float,
    avoided_replacements_s: float = 0.0,
) -> float:
    """Estimate net time gain in seconds of upgrading tool before finishing `remaining_blocks`.

    Formula (OMEGA v7 Plan §1):
        gain = N * (s_old - s_new) + avoided_replacements_s - detour_s - craft_s - refill_s
    where:
        remaining_blocks (N)    : blocks still to mine
        s_old                   : seconds/block with current tool
        s_new                   : seconds/block with candidate upgraded tool
        detour_s                : seconds to reach crafting station and return
        craft_s                 : seconds to craft the tool
        refill_s                : seconds to replenish consumed/reserved materials
        avoided_replacements_s  : seconds saved by avoiding extra tool craft/replacements
    Positive return value => upgrading saves time; <= 0 => keep current tool.
    """
    n = max(0, int(remaining_blocks))
    return round(
        n * (float(s_old) - float(s_new))
        + float(avoided_replacements_s)
        - float(detour_s)
        - float(craft_s)
        - float(refill_s),
        4,
    )


def evaluate_tool_upgrade(
    remaining_blocks: int,
    s_old: float,
    s_new: float,
    detour_s: float,
    craft_s: float,
    refill_s: float,
    avoided_replacements_s: float = 0.0,
) -> UpgradeEvaluation:
    """Detailed diagnostic wrapper around `estimate_upgrade_gain`."""
    gain = estimate_upgrade_gain(
        remaining_blocks=remaining_blocks,
        s_old=s_old,
        s_new=s_new,
        detour_s=detour_s,
        craft_s=craft_s,
        refill_s=refill_s,
        avoided_replacements_s=avoided_replacements_s,
    )
    delta = float(s_old) - float(s_new)
    overhead = float(detour_s) + float(craft_s) + float(refill_s) - float(avoided_replacements_s)
    break_even = (overhead / delta) if delta > 1e-9 else None
    return UpgradeEvaluation(
        net_gain_s=gain,
        should_upgrade=gain > 0.0,
        break_even_blocks=round(break_even, 2) if break_even is not None else None,
        time_saved_per_block_s=round(delta, 4),
        total_overhead_s=round(overhead, 4),
    )


# ---------------------------------------------------------------------------
# 6. Persistent Persona, Mood (`<mood E I>`), Bounded Curiosity
# ---------------------------------------------------------------------------


@dataclass
class PersonaProfile:
    """Persistent agent identity (2 tastes + 1 style + per-player preferences with provenance)."""

    name: str = "Maax"
    tastes: Tuple[str, str] = (
        "palette coherente 3-5 blocs (chene/sapin sombre/cobble/lanternes)",
        "toits a pente et facades avec relief",
    )
    style: str = "pote de serveur concis FR/EN, zero blabla corporate"
    player_preferences: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)

    @classmethod
    def from_persona_md(cls, path: Optional[Path] = None) -> "PersonaProfile":
        p = path or (ROOT / "PERSONA.md")
        prof = cls()
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"\*\*Pseudo en jeu\*\*\s*:\s*`([^`]+)`", txt)
            if m:
                prof.name = m.group(1).strip()
        return prof

    def record_player_preference(self, player: str, preference: str, provenance: str, tick: int = 0) -> None:
        prefs = self.player_preferences.setdefault(player, [])
        prefs.append({"pref": preference.strip(), "provenance": provenance.strip(), "tick": int(tick)})
        if len(prefs) > 12:
            del prefs[:-12]


class MoodTracker:
    """Tracks `<mood E I>` (DSL SPEC §1.4) with exponential decay toward neutral.

    Emits `<mood E I>` ONLY when emotion changes or `|I - last_emitted_I| >= 0.3`.
    """

    def __init__(self, half_life_s: float = 180.0, now_fn: Optional[Callable[[], float]] = None):
        self.half_life_s = max(10.0, float(half_life_s))
        self._now = now_fn or time.monotonic
        self.emotion: str = "neutral"
        self.intensity: float = 0.0
        self._last_update_s: float = self._now()
        self._emitted_emotion: str = "neutral"
        self._emitted_intensity: float = 0.0

    def decay(self, now_s: Optional[float] = None) -> None:
        now = self._now() if now_s is None else float(now_s)
        dt = max(0.0, now - self._last_update_s)
        if dt > 0 and self.intensity > 0:
            factor = 0.5 ** (dt / self.half_life_s)
            self.intensity = round(self.intensity * factor, 3)
            if self.intensity < 0.15:
                self.emotion = "neutral"
                self.intensity = 0.0
        self._last_update_s = now

    def update(self, emotion: str, intensity: float, now_s: Optional[float] = None) -> Optional[str]:
        if emotion not in MOOD_EMOTIONS:
            raise ValueError(f"Unsupported mood emotion: {emotion}")
        self.decay(now_s=now_s)
        self.emotion = emotion
        self.intensity = max(0.0, min(1.0, float(intensity)))
        if self.intensity < 0.15:
            self.emotion = "neutral"
            self.intensity = 0.0
        return self.maybe_emit(now_s=now_s)

    def on_event(self, kind: str, payload: str, now_s: Optional[float] = None) -> Optional[str]:
        low = payload.lower()
        if kind == "ev" and low.startswith("<ev> died"):
            return self.update("disgusted", 0.8, now_s=now_s)
        if kind == "ev" and low.startswith("<ev> hurt"):
            return self.update("worried", 0.7, now_s=now_s)
        if kind == "res" and low.startswith("<res> ok"):
            if "diamond" in low:
                return self.update("hyped", 0.8, now_s=now_s)
            if any(k in low for k in ("pickaxe", "sword", "chestplate")):
                return self.update("proud", 0.5, now_s=now_s)
        if kind == "loop_blocked":
            return self.update("frustrated", 0.6, now_s=now_s)
        self.decay(now_s=now_s)
        return self.maybe_emit(now_s=now_s)

    def maybe_emit(self, now_s: Optional[float] = None) -> Optional[str]:
        self.decay(now_s=now_s)
        cur_i = round(self.intensity, 1)
        if self.emotion != self._emitted_emotion or abs(cur_i - self._emitted_intensity) >= 0.3:
            self._emitted_emotion = self.emotion
            self._emitted_intensity = cur_i
            return f"<mood {self.emotion} {cur_i:.1f}>"
        return None


@dataclass
class CuriosityLead:
    topic: str
    question: str
    started_s: float
    prediction_error_before: float = 0.5
    prediction_error_after: Optional[float] = None
    reused: bool = False
    halted_reason: Optional[str] = None


class CuriosityTracker:
    """Bounded autonomous curiosity (<= 10% free time outside commitments, 1 lead at a time).

    Instantly halts active curiosity lead whenever a player message arrives.
    """

    def __init__(self, max_ratio: float = 0.10, now_fn: Optional[Callable[[], float]] = None):
        self.max_ratio = max(0.0, min(0.10, float(max_ratio)))
        self._now = now_fn or time.monotonic
        self.free_time_s: float = 0.0
        self.curiosity_time_s: float = 0.0
        self.active_lead: Optional[CuriosityLead] = None
        self.history: List[CuriosityLead] = []
        self._player_interrupt_flag: bool = False

    def record_free_time(self, seconds: float) -> None:
        self.free_time_s += max(0.0, float(seconds))

    def ratio(self) -> float:
        if self.free_time_s <= 0.0:
            return 1.0 if self.curiosity_time_s > 0.0 else 0.0
        return self.curiosity_time_s / self.free_time_s

    def remaining_budget_s(self) -> float:
        return max(0.0, self.max_ratio * self.free_time_s - self.curiosity_time_s)

    def can_start(self, has_active_commitment: bool, estimated_cost_s: float = 1.0) -> bool:
        if has_active_commitment or self._player_interrupt_flag or self.active_lead is not None:
            return False
        if self.free_time_s <= 0.0:
            return False
        return (self.curiosity_time_s + max(0.0, estimated_cost_s)) <= (self.max_ratio * self.free_time_s + 1e-9)

    def start_lead(self, topic: str, question: str, has_active_commitment: bool,
                   estimated_cost_s: float = 1.0, now_s: Optional[float] = None) -> Optional[CuriosityLead]:
        if not self.can_start(has_active_commitment, estimated_cost_s=estimated_cost_s):
            return None
        t = self._now() if now_s is None else float(now_s)
        self.active_lead = CuriosityLead(topic=topic, question=question, started_s=t)
        return self.active_lead

    def finish_lead(self, prediction_error_after: float = 0.1, reused: bool = False,
                    now_s: Optional[float] = None) -> Optional[CuriosityLead]:
        if self.active_lead is None:
            return None
        t = self._now() if now_s is None else float(now_s)
        dt = max(0.0, t - self.active_lead.started_s)
        self.curiosity_time_s += dt
        self.active_lead.prediction_error_after = float(prediction_error_after)
        self.active_lead.reused = bool(reused)
        done = self.active_lead
        self.history.append(done)
        self.active_lead = None
        return done

    def on_player_message(self, now_s: Optional[float] = None) -> bool:
        """Instantly halt any active curiosity lead on incoming player chat."""
        self._player_interrupt_flag = True
        if self.active_lead is None:
            return False
        t = self._now() if now_s is None else float(now_s)
        dt = max(0.0, t - self.active_lead.started_s)
        self.curiosity_time_s += dt
        self.active_lead.halted_reason = "player_message"
        self.history.append(self.active_lead)
        self.active_lead = None
        return True

    def clear_player_interrupt(self) -> None:
        self._player_interrupt_flag = False


# ---------------------------------------------------------------------------
# 7. Reconstructed Compaction Engine (`CognitiveEpisode`)
# ---------------------------------------------------------------------------


@dataclass
class _StreamSlot:
    event_id: int
    text: str
    kind: str
    is_model: bool
    replayed: bool = False


class CognitiveEpisode:
    """Drop-in OMEGA v7 cognitive runner matching `bench/episode.py::Episode`.

    Key guarantees:
    - Compacts at 75% of token/char budget OR on rupture (`died`, `respawn`, ambiguous partial).
    - Reconstructs `<world>` cleanly: current `life_id`, live `online_players`, <=3 commitments,
      last failure / build remainder summary (ZERO stale prose inventory, ZERO stale `$b/$e/$c`).
    - Preserves active `<chat>` orders verbatim with their ORIGINAL `event_id` BEFORE the fresh `<obs>`.
    - Never replays a death `<ev> died` twice across compaction.
    - Exposes `export_training_record()` with exact `event_ids`, `replay_event_ids`, and
      `loss_weight = 0.0` on all replayed/non-target lines.
    """

    def __init__(
        self,
        world: Any,
        brain: Any,
        sc: Optional[Dict[str, Any]] = None,
        header: Optional[Sequence[str]] = None,
        max_chars: int = 24000,
        max_tokens: int = 4096,
        compact_ratio: float = 0.75,
        log: Any = None,
        session_id: str = "session-1",
        persona: Optional[PersonaProfile] = None,
        enable_mood: bool = False,
        curiosity_budget: float = 0.10,
        home_marked: bool = False,
        tokenizer: Optional[Callable[[str], Sequence[int]]] = None,
    ) -> None:
        self.w = world
        self.brain = brain
        self.sc = sc or {}
        self.header = list(header) if header else []
        self.max_chars = int(max_chars)
        self.max_tokens = int(max_tokens)
        self.compact_ratio = float(compact_ratio)
        self.log = log
        self.session_id = str(session_id)
        self.home_marked = bool(home_marked)
        self.enable_mood = bool(enable_mood)
        self.tokenizer = tokenizer

        self.debt: float = 0.0
        self.stream: List[str] = []
        self._slots: List[_StreamSlot] = []
        self.known: Dict[str, Set[str]] = {"places": set(), "routines": set(), "blueprints": set()}
        if self.home_marked:
            self.known["places"].add("home")

        # Cognitive components
        self.journal = EventJournal(session=self.session_id)
        self.state_tracker = CertainState()
        self.commitments = CommitmentStack()
        self.loop_detector = LoopDetector()
        self.persona = persona or PersonaProfile.from_persona_md()
        self.mood = MoodTracker()
        self.curiosity = CuriosityTracker(max_ratio=curiosity_budget)

        self._action_id: int = 0
        self._last_act_line: str = ""
        self._last_ptok_chars: int = 0
        self._seen_by_model_ids: Set[int] = set()
        self._replayed_death_ids: Set[int] = set()
        self._source_tag: str = "sim" if hasattr(world, "sim") else "live"

        # Metrics dict identical to bench/episode.py::Episode.m (+ OMEGA v7 diagnostics)
        self.m: Dict[str, Any] = {
            "turns": 0,
            "calls": 0,
            "segs": 0,
            "invalid": 0,
            "format_err": 0,
            "acts": 0,
            "qs": 0,
            "says": [],
            "ms": [],
            "tokens": [],
            "prompt_tokens": [],
            "act_ok": 0,
            "no_eot": 0,
            "idle_turns": 0,
            "surprises": 0,
            "compactions": 0,
            "loop_blocks": 0,
            "in_flight_cancels": 0,
            "trace": [],
        }

        # Initialize online_players if world supports `.players()`
        self.refresh_online_players()

    # Convenience properties matching prompt / bench API
    @property
    def turns(self) -> int:
        return int(self.m["turns"])

    @property
    def acts(self) -> int:
        return int(self.m["acts"])

    @property
    def act_ok(self) -> int:
        return int(self.m["act_ok"])

    @property
    def invalid(self) -> int:
        return int(self.m["invalid"])

    @property
    def says(self) -> List[str]:
        return self.m["says"]

    # ----------------------------------------------------------------- world helpers
    def state(self) -> Dict[str, Any]:
        return self.w.state()

    def _current_tick(self) -> int:
        try:
            return int(self.w.state().get("t", 0))
        except Exception:
            return self.state_tracker.tick

    def refresh_online_players(self) -> List[str]:
        """Refresh live online player list from world (never frozen at startup)."""
        if hasattr(self.w, "players") and callable(self.w.players):
            try:
                pl = list(self.w.players())
                self.state_tracker.update_online_players(pl)
            except Exception:
                pass
        return list(self.state_tracker.online_players)

    def ctx(self) -> Dict[str, Any]:
        st = None
        try:
            st = self.state()
        except Exception:
            st = None
        c = sheet_ctx(self.stream, st, self.known, extra_players=self.state_tracker.online_players)
        # Merge known metadata from world.ctx() if available (e.g. Real.ctx())
        if hasattr(self.w, "ctx") and callable(self.w.ctx):
            try:
                wctx = self.w.ctx()
                if isinstance(wctx, dict):
                    for k in ("places", "routines", "blueprints", "players"):
                        c[k] = sorted(set(c.get(k, [])) | set(wctx.get(k, [])))
            except Exception:
                pass
        return c

    # ----------------------------------------------------------------- stream ingestion
    def _append_slot(self, slot: _StreamSlot, write_log: bool = True) -> None:
        self.stream.append(slot.text)
        self._slots.append(slot)
        if write_log and self.log:
            self.log.write(slot.text + "\n")

    def add(
        self,
        *lines: str,
        source: Optional[str] = None,
        start_revision: Optional[int] = None,
        skip_loop_record: bool = False,
    ) -> List[int]:
        """Append lines to the live stream & append-only EventJournal, updating CertainState."""
        added_ids: List[int] = []
        tick = self._current_tick()
        for raw in lines:
            if raw is None or raw == "":
                continue
            text = str(raw)
            kind, default_actor = _classify_line(text)
            is_model = kind in ("think", "say", "meta", "act", "q", "eot")
            eff_source = source or ("model" if is_model else ("player" if kind == "chat" else self._source_tag))

            # Pre-dedup death check against CertainState/EventJournal
            ev = self.journal.append(
                tick=tick,
                life_id=self.state_tracker.life_id,
                obs_id=self.state_tracker.obs_id,
                action_id=self._action_id,
                actor=default_actor,
                kind=kind,
                payload=text,
                source=eff_source,
                start_revision=start_revision,
            )
            if ev is None:
                # Duplicate deduplicated event (e.g. repeated `<ev> died ...`) -> never add twice!
                continue

            self._append_slot(_StreamSlot(
                event_id=ev.event_id,
                text=text,
                kind=kind,
                is_model=is_model,
                replayed=False,
            ))
            added_ids.append(ev.event_id)

            # Update CertainState & Commitments ONLY from non-model ground truth
            if kind == "obs":
                prev_zone = self.state_tracker.zone()
                self.state_tracker.apply_obs(text, tick=tick)
                if self.state_tracker.last_obs_gained:
                    self.loop_detector.on_resource_progress(self.state_tracker.last_obs_gained)
                if self.state_tracker.zone() != prev_zone:
                    self.loop_detector.on_zone_changed(self.state_tracker.zone())
            elif kind == "delta":
                self.state_tracker.apply_delta(text)
            elif kind == "res":
                res_info = self.state_tracker.apply_res(text, act_line=self._last_act_line)
                if self._last_act_line and not skip_loop_record:
                    active_orders = self.commitments.active(include_proposals=False)
                    goal_label = str(active_orders[0].commitment_id) if active_orders else "default"
                    lstat = self.loop_detector.record(
                        self._last_act_line,
                        text,
                        self.state_tracker,
                        goal=goal_label,
                        blocks=self.state_tracker.blocks,
                    )
                    if lstat is not None and lstat.level == "blocked":
                        self.m["loop_blocks"] += 1
                        self.state_tracker.last_failure_summary = lstat.hint
                        if self.enable_mood:
                            m_line = self.mood.on_event("loop_blocked", lstat.hint)
                            if m_line:
                                self._emit_mood(m_line, tick)
                if self.enable_mood and res_info.get("status") == "ok":
                    m_line = self.mood.on_event("res", text)
                    if m_line:
                        self._emit_mood(m_line, tick)
            elif kind == "ev":
                rupture = self.state_tracker.apply_event(text, tick=tick, event_id=ev.event_id)
                if text.startswith("<ev> died"):
                    self.loop_detector.reset()
                    self.state_tracker.last_failure_summary = None
                if self.enable_mood:
                    m_line = self.mood.on_event("ev", text)
                    if m_line:
                        self._emit_mood(m_line, tick)
                if rupture:
                    # Mark rupture so next turn (or explicit compact) rebuilds cleanly
                    self.state_tracker.needs_fresh_obs = True
            elif kind == "chat":
                m_chat = re.match(r"<chat\s+([^>]+)>\s*(.+)", text.strip())
                if m_chat:
                    speaker, msg = m_chat.group(1).strip(), m_chat.group(2).strip()
                    self.state_tracker.observe_player_name(speaker)
                    self.curiosity.on_player_message()
                    self.commitments.on_player_chat(speaker, msg, event_id=ev.event_id, tick=tick)
            elif kind == "act":
                self._last_act_line = text

        return added_ids

    def _emit_mood(self, mood_line: str, tick: int) -> None:
        ev = self.journal.append(
            tick=tick,
            life_id=self.state_tracker.life_id,
            obs_id=self.state_tracker.obs_id,
            action_id=self._action_id,
            actor="pilot",
            kind="mood",
            payload=mood_line,
            source="pilot",
        )
        if ev is not None:
            self._append_slot(_StreamSlot(event_id=ev.event_id, text=mood_line, kind="mood", is_model=False))

    def add_incoming_chat(self, chat_lines: Sequence[str], with_fresh_obs: bool = True) -> None:
        """Live helper: ensure fresh `<obs>` comes BEFORE new pending `<chat>` (never burying the order)."""
        chats = [l for l in chat_lines if l and l.startswith("<chat ")]
        others = [l for l in chat_lines if l and not l.startswith("<chat ")]
        if others:
            self.add(*others)
        if chats:
            if with_fresh_obs:
                self.add(self.w.obs())
            self.add(*chats)

    # ----------------------------------------------------------------- reconstructed compaction
    def build_world_header(self) -> str:
        """Build clean reconstructed `<world>...</world>` header (no stale inventory, live players, <=3 engagements)."""
        players = self.refresh_online_players()
        player_part = f"joueurs en ligne: {', '.join(players)}" if players else "seul en ligne"
        meta_bits = [f"session {self.session_id}", f"vie {self.state_tracker.life_id}", player_part]
        if self.home_marked or "home" in self.known["places"]:
            meta_bits.append("base @home")

        active_orders = self.commitments.active(include_proposals=False)
        if active_orders:
            meta_bits.append(f"ordre {active_orders[0].commitment_id} actif")

        lines = ["<world>", " ; ".join(meta_bits)]

        # Preserve any non-stale custom header context lines (excluding old <world>, </world>, startup player strings)
        for h in self.header:
            for sub in str(h).splitlines():
                s = sub.strip()
                if not s or s in ("<world>", "</world>"):
                    continue
                if "personne de connecte" in s.lower() or "en ligne" in s.lower():
                    continue
                if re.search(r"\$[bec]\d+", s):
                    continue
                if s not in lines:
                    lines.append(s)

        # Up to 3 projected commitments
        for cline in self.commitments.project_world_lines(max_items=3):
            lines.append(cline)

        # Last failure / blocked loop / build remainder (verified facts only, NO prose inventory!)
        if self.state_tracker.death_history and self.state_tracker.rupture_reason == "died":
            last_d = self.state_tracker.death_history[-1]
            if last_d.get("pos"):
                px, py, pz = last_d["pos"]
                lines.append(f"dernier deces : {last_d['cause']} a ({px},{py},{pz})")
        if self.state_tracker.last_failure_summary:
            raw_sum = str(self.state_tracker.last_failure_summary)
            # Never echo self-referential `methode bloquee` / `loop_blocked` pink-elephant prompts into <world>.
            if not any(tok in raw_sum.lower() for tok in ("methode bloquee", "loop_blocked", "already failed repeatedly")):
                lines.append(f"dernier essai : {raw_sum}")
            # Clear after projecting once so stale deficits do not poison future compactions.
            self.state_tracker.last_failure_summary = None

        lines.append("</world>")
        return "\n".join(lines)

    def should_compact(self) -> Optional[str]:
        """Check if compaction should trigger (rupture OR >= 75% of token/char budget)."""
        if self.state_tracker.needs_fresh_obs:
            return f"rupture:{self.state_tracker.rupture_reason or 'state'}"
        cur_chars = sum(len(c) for c in self.stream)
        if cur_chars >= int(self.max_chars * self.compact_ratio):
            return "char_budget"
        if self.tokenizer is not None:
            cur_tokens = estimate_tokens(self.stream, tokenizer=self.tokenizer)
        else:
            est_dsl = max(estimate_tokens(self.stream), (cur_chars + 1) // 2)
            ptoks = self.m.get("prompt_tokens") or []
            if ptoks and ptoks[-1] and self._last_ptok_chars > 0:
                delta_chars = max(0, cur_chars - self._last_ptok_chars)
                cur_tokens = max(int(ptoks[-1]) + delta_chars // 2, estimate_tokens(self.stream))
            else:
                cur_tokens = est_dsl
        if cur_tokens >= int(self.max_tokens * self.compact_ratio):
            return "token_budget"
        return None

    def compact(self, reason: str = "budget") -> None:
        """Rebuild the context cleanly (OMEGA v7 Plan §4):
        1. Reconstructed `<world>...</world>` (current life_id, live online_players, <=3 engagements, last failure).
        2. Preserved active `<chat>` orders verbatim WITH their original `event_id` (loss_weight=0) BEFORE `<obs>`.
        3. Optional unseen death `<ev> died ...` AT MOST ONCE (original `event_id`, never duplicated across compactions).
        4. Fresh `<obs>...</obs>` from `self.w.obs()` (renumbering all `$b/$e/$c`, exact fresh inventory).
        """
        tick = self._current_tick()
        is_death_rupture = (
            reason.startswith("rupture:died")
            or self.state_tracker.rupture_reason == "died"
        )

        # Collect active verbatim <chat> orders BEFORE resetting stream
        preserved_chats = self.commitments.active_chat_events(max_quotes=3)

        # Check if there is an unseen death event to surface ONCE (never twice!)
        unseen_death_ev: Optional[JournalEvent] = None
        if is_death_rupture and self.state_tracker.last_death_event_id is not None:
            deid = self.state_tracker.last_death_event_id
            if deid not in self._seen_by_model_ids and deid not in self._replayed_death_ids:
                unseen_death_ev = self.journal.get(deid)

        # Record compaction marker in journal (not in prompt text)
        self.journal.append(
            tick=tick,
            life_id=self.state_tracker.life_id,
            obs_id=self.state_tracker.obs_id,
            action_id=self._action_id,
            actor="pilot",
            kind="compaction",
            payload=f"reason={reason}",
            source="pilot",
        )

        world_block = self.build_world_header()
        fresh_obs = self.w.obs()

        # Reset active prompt window
        self.stream = []
        self._slots = []

        # 1. Reconstructed <world>
        w_ev = self.journal.append(
            tick=tick,
            life_id=self.state_tracker.life_id,
            obs_id=self.state_tracker.obs_id,
            action_id=self._action_id,
            actor="pilot",
            kind="world",
            payload=world_block,
            source="pilot",
        )
        if w_ev is not None:
            self._append_slot(_StreamSlot(event_id=w_ev.event_id, text=world_block, kind="world", is_model=False))

        # 2. Preserved active <chat> orders verbatim with ORIGINAL event_id BEFORE <obs>
        for orig_eid, quote in preserved_chats:
            self.journal.mark_replayed(orig_eid)
            self._append_slot(
                _StreamSlot(event_id=orig_eid, text=quote, kind="chat", is_model=False, replayed=True)
            )

        # 3. Unseen death event ONCE before fresh respawn <obs> (never replayed a second time!)
        if unseen_death_ev is not None:
            self._replayed_death_ids.add(unseen_death_ev.event_id)
            self.journal.mark_replayed(unseen_death_ev.event_id)
            self._append_slot(
                _StreamSlot(
                    event_id=unseen_death_ev.event_id,
                    text=unseen_death_ev.payload,
                    kind="ev",
                    is_model=False,
                    replayed=True,
                )
            )

        # 4. Fresh <obs> (renumbers all refs & verifies exact inventory, e.g. `inv -` == 0)
        obs_ev = self.journal.append(
            tick=tick,
            life_id=self.state_tracker.life_id,
            obs_id=self.state_tracker.obs_id + 1,
            action_id=self._action_id,
            actor="world",
            kind="obs",
            payload=fresh_obs,
            source=self._source_tag,
        )
        self.state_tracker.apply_obs(fresh_obs, tick=tick)
        if obs_ev is not None:
            self._append_slot(_StreamSlot(event_id=obs_ev.event_id, text=fresh_obs, kind="obs", is_model=False))

        self.m["compactions"] += 1

    # ----------------------------------------------------------------- segment execution
    def run_seg(self, line: str, ctx: Dict[str, Any], start_revision: Optional[int] = None) -> Optional[Dict[str, Any]]:
        self.m["segs"] += 1
        kind = line.split(">", 1)[0] + ">"
        if kind in ("<think>", "<eot>"):
            self.add(line, source="model", start_revision=start_revision)
            return None

        p = parse.parse_segment(line, ctx)
        self.add(line, source="model", start_revision=start_revision)
        if kind in ("<act>", "<q>"):
            self.add("<eot>", source="model", start_revision=start_revision)
        if not p["ok"]:
            self.m["invalid"] += 1
            self.add(f"<res> invalid 0s | {p['error']}", source="pilot")
            return p

        ast = p["ast"]
        st = ast.get("stmt") or {}
        if ast["seg"] == "meta":
            if st.get("verb") == "mark":
                name_v = st["args"].get("name")
                pname = name_v["name"] if isinstance(name_v, dict) else str(name_v)
                self.known["places"].add(pname)
                if pname == "home":
                    self.home_marked = True
            elif st.get("verb") == "save_routine":
                name_v = st["args"].get("name")
                self.known["routines"].add(str(name_v.get("name") if isinstance(name_v, dict) else name_v))
            elif st.get("op") == "blueprint":
                self.known["blueprints"].add(st["name"])
            elif st.get("verb") == "forget":
                key_v = st["args"].get("key")
                kname = key_v["name"] if isinstance(key_v, dict) else str(key_v)
                for bucket in self.known.values():
                    bucket.discard(kname)
        elif ast["seg"] == "say":
            self.m["says"].append(ast["text"])
        elif ast["seg"] == "act":
            self._action_id += 1
            self._last_act_line = line

        out = self.w.do(line)
        self.add(*out, source=self._source_tag)

        if ast["seg"] == "act":
            self.m["acts"] += 1
            if out and out[0].startswith("<res> ok"):
                self.m["act_ok"] += 1
                guardrail = getattr(self, "guardrail", None)
                if guardrail is not None and hasattr(guardrail, "record_executed_give") and st.get("op") == "call" and st.get("verb") == "give":
                    gargs = st.get("args") or {}
                    it_a = gargs.get("item") or {}
                    to_a = gargs.get("to") or {}
                    item_lbl = str(it_a.get("name") or "")
                    rec_lbl = str(to_a.get("ref") or to_a.get("entity") or to_a.get("name") or "player")
                    qty_val = int(gargs.get("n")) if isinstance(gargs.get("n"), (int, float)) else 1
                    active_orders = self.commitments.active(include_proposals=False)
                    oid = str(active_orders[0].commitment_id) if active_orders else "default"
                    if item_lbl:
                        guardrail.record_executed_give(oid, rec_lbl, item_lbl, qty_val)
            if any(l.startswith("<res> invalid") for l in out):
                self.m["invalid"] += 1
            self.m["surprises"] += sum(l.startswith("<ev> surprise") for l in out)
        elif ast["seg"] == "q":
            self.m["qs"] += 1
        return p

    def think_time(self, ms: float) -> None:
        """Advance simulated world time during model thinking (no-op on live server)."""
        if not hasattr(self.w, "sim"):
            return
        self.debt += ms / 1000.0
        if self.debt < 1.0:
            return
        n = int(self.debt)
        self.debt -= n
        out = self.w.do(f"<act> wait {n}s expect: ok in {n}s")
        self.add(*[l for l in out if not l.startswith(("<res>", "<ev> surprise"))], source=self._source_tag)

    def _check_in_flight_stale(self, start_rev: int) -> Optional[str]:
        """Cancel stale model proposal if death/cancellation/immediate threat occurred during decoding."""
        for ev in self.journal.events_since(start_rev):
            if ev.kind == "ev" and ev.payload.startswith("<ev> died"):
                return "died_in_flight"
            if ev.kind == "chat" and _CANCEL_RE.search(ev.payload):
                return "cancelled_in_flight"
            if ev.kind == "ev" and ev.payload.startswith("<ev> hurt"):
                return "hurt_in_flight"
        return None

    @staticmethod
    def _enforce_say_before_act(segs: List[str]) -> List[str]:
        """Ensure `<say>` lines always precede `<act>` (DSL v3 canonical turn order)."""
        act_idx = next((i for i, s in enumerate(segs) if s.startswith("<act>")), None)
        if act_idx is None:
            return segs
        before = segs[:act_idx]
        act_seg = segs[act_idx]
        after = segs[act_idx + 1:]
        trailing_says = [s for s in after if s.startswith("<say")]
        rest = [s for s in after if not s.startswith("<say")]
        if not trailing_says:
            return segs
        return before + trailing_says + [act_seg] + rest

    def _drain_world_events(self) -> None:
        if hasattr(self.w, "events") and callable(self.w.events):
            try:
                evs = list(self.w.events() or [])
            except Exception:
                evs = []
            if evs:
                self.add(*evs, source=self._source_tag)

    def _build_guardrail_state(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "inv": dict(self.state_tracker.inv) if self.state_tracker.inv is not None else {},
            "blocks": dict(self.state_tracker.blocks),
            "food": self.state_tracker.food,
            "hp": self.state_tracker.hp,
            "places": list(ctx.get("places") or []),
            "nearby_stations": (
                self.state_tracker.nearby_stations(max_dy=5, max_dist=6.0)
                if self.state_tracker.obs_id > 0
                else None
            ),
            "blocked_effects": sorted(
                {b.key.target_effect for b in self.loop_detector.blocked_methods(zone=self.state_tracker.zone())}
            ),
        }

    # ----------------------------------------------------------------- one turn
    def turn(self, mode: str = "any", max_q: int = 3) -> str:
        """One wake-up: brain call(s) until `<act>`, yield, or `max_q` queries. Returns 'act' | 'idle'."""
        self.m["turns"] += 1
        self.loop_detector.advance_turn()
        for _ in range(max_q + 1):
            self._drain_world_events()
            compact_reason = self.should_compact()
            if compact_reason is not None:
                self.compact(reason=compact_reason)

            # Mark all currently visible stream event_ids as seen by the model
            for slot in self._slots:
                self._seen_by_model_ids.add(slot.event_id)

            ctx = self.ctx()
            start_rev = self.journal.revision
            t = self.brain.turn(self.stream, ctx, mode=mode, scenario=self.sc)
            self.m["calls"] += 1
            self.m["ms"].append(t.ms)
            self.m["tokens"].append(t.tokens)
            self.m["prompt_tokens"].append(t.prompt_tokens)
            self._last_ptok_chars = sum(len(c) for c in self.stream)
            self.think_time(t.ms)

            # In-flight staleness guard (Plan §1)
            stale_reason = self._check_in_flight_stale(start_rev)
            if stale_reason is not None:
                self.m["in_flight_cancels"] += 1
                self.journal.append(
                    tick=self._current_tick(),
                    life_id=self.state_tracker.life_id,
                    obs_id=self.state_tracker.obs_id,
                    action_id=self._action_id,
                    actor="pilot",
                    kind="cancel",
                    payload=f"{stale_reason}: {t.text[:120]}",
                    source="pilot",
                    start_revision=start_rev,
                )
                self.state_tracker.needs_fresh_obs = True
                self.compact(reason=f"rupture:{stale_reason}")
                continue

            segs, bad = split_turn(t.text)
            segs = self._enforce_say_before_act(segs)
            self.m["format_err"] += len(bad)
            if not any(s.startswith("<eot>") for s in segs):
                self.m["no_eot"] += 1
            self.m["trace"].append({
                "t": self._current_tick(),
                "text": t.text,
                "ms": round(t.ms),
                "tok": t.tokens,
                "start_revision": start_rev,
            })

            requery = False
            guardrail = getattr(self, "guardrail", None)
            guardrail_tel = getattr(self, "guardrail_telemetry", None)
            solo_say_cd = float(getattr(self, "solo_say_cooldown", 0.0) or 0.0)
            last_solo_say_ts = float(getattr(self, "_last_solo_say_ts", 0.0) or 0.0)
            for s in segs:
                if s.startswith("<eot>"):
                    self.add("<eot>", source="model", start_revision=start_rev)
                    break
                if s.startswith("<say") and not self.state_tracker.online_players and solo_say_cd > 0.0:
                    now_ts = time.monotonic()
                    if last_solo_say_ts > 0.0 and (now_ts - last_solo_say_ts) < solo_say_cd:
                        continue
                    setattr(self, "_last_solo_say_ts", now_ts)
                if s.startswith("<say") and guardrail is not None:
                    ws = self._build_guardrail_state(ctx)
                    s_dec = guardrail.check_turn([s], ws)
                    if not s_dec.allowed:
                        if guardrail_tel is not None and hasattr(guardrail_tel, "record"):
                            guardrail_tel.record(s_dec)
                        continue
                if s.startswith("<act>") and guardrail is not None:
                    active_orders = self.commitments.active(include_proposals=False)
                    order_id = str(active_orders[0].commitment_id) if active_orders else "default"
                    ws = self._build_guardrail_state(ctx)
                    decision = guardrail.check_turn([s], ws, order_id=order_id)
                    if guardrail_tel is not None and hasattr(guardrail_tel, "record"):
                        guardrail_tel.record(decision)
                    if not decision.allowed:
                        self.add(s, source="model", start_revision=start_rev)
                        self.add("<eot>", source="model", start_revision=start_rev)
                        self._action_id += 1
                        self._last_act_line = s
                        self.m["acts"] += 1
                        fb = str(decision.feedback or "<res> failed 0s guardrail | hint: ajuste l'action")
                        is_loop_blk = decision.primary_reason == "loop_blocked"
                        if is_loop_blk:
                            self.m["loop_blocks"] += 1
                        self.add(fb, source="pilot", skip_loop_record=is_loop_blk)
                        self._drain_world_events()
                        return "act"
                self.run_seg(s, ctx, start_revision=start_rev)
                if s.startswith("<meta>"):
                    ctx = self.ctx()
                if s.startswith("<act>"):
                    return "act"
                if s.startswith("<q>"):
                    requery = True
                    break
            if not requery:
                self.m["idle_turns"] += 1
                return "idle"
        return "idle"

    # ----------------------------------------------------------------- summary & export
    def summary(self) -> Dict[str, Any]:
        m = dict(self.m)
        ms = m.pop("ms")
        tok = m.pop("tokens")
        ptok = m.pop("prompt_tokens")
        m["ms_med"] = round(statistics.median(ms)) if ms else 0
        m["ms_p90"] = round(sorted(ms)[int(0.9 * (len(ms) - 1))]) if ms else 0
        m["ms_first"] = round(ms[0]) if ms else 0
        m["tok_mean"] = round(statistics.mean(tok), 1) if tok else 0
        m["ptok_max"] = max(ptok) if ptok else 0
        m["life_id"] = self.state_tracker.life_id
        m["obs_id"] = self.state_tracker.obs_id
        return m

    def export_training_record(self, extra_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Export ordered training/audit record with exact `event_ids` & `replay_event_ids` (`loss_weight=0`)."""
        replay_ids = self.journal.replayed_ids
        stream_entries = []
        for slot in self._slots:
            is_replayed = slot.replayed or (slot.event_id in replay_ids)
            loss_weight = 0.0 if (is_replayed or not slot.is_model) else 1.0
            stream_entries.append({
                "event_id": slot.event_id,
                "kind": slot.kind,
                "replayed": is_replayed,
                "loss_weight": loss_weight,
                "text": slot.text,
            })

        rec: Dict[str, Any] = {
            "session": self.session_id,
            "life_id": self.state_tracker.life_id,
            "obs_id": self.state_tracker.obs_id,
            "action_id": self._action_id,
            "event_ids": [e.event_id for e in self.journal.events],
            "replay_event_ids": sorted(replay_ids),
            "stream_entries": stream_entries,
            "text": "\n".join(self.stream),
            "journal": self.journal.export_records(),
            "online_players": list(self.state_tracker.online_players),
            "compactions": self.m["compactions"],
            "summary": self.summary(),
        }
        if extra_meta:
            rec.update(extra_meta)
        return rec
