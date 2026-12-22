"""M2X OMEGA v7.1 — Pro-Human Cognitive Enricher powered by Gemini Helium (`agy` CLI).

Reads Rust-verified M2X DSL v3 episodes harvested from real human Minecraft gameplay
(`data/omega_v7/pro_human*/pro_human_m2x_episodes.jsonl`) and uses ONLY the local `agy` CLI
with `gemini-helium-medium` (STRICTLY `--model` before `-p`, ZERO Claude, ZERO OpenRouter,
parallel workers, checkpointed `--resume`) to enrich generic/repetitive cognitive annotations
on key human strategic pivots:
  - Wood -> stone pickaxe upgrade at 3 cobble
  - Torching dark caves / night safety
  - Smelting raw iron / food preparation
  - House/shelter building palette & layout choices
  - Combat preparation & post-fight reactions
  - Post-death empty-inventory recovery

IRONCLAD GROUNDING RULE:
  NEVER alters a single `<world>`, `<obs>`, `<d>`, `<act>`, `<res>`, `<res q>`, `<ev>`,
  `<meta>`, `<q>`, or `<eot>` line! Only enriches/refines `<think>`, `<say>`, `<mood E I>`,
  and optional `<chat NAME>` phrasing (preserving exact player `NAME` and position) while
  keeping every single `<act>` + `<res>` 100% byte-for-byte identical to the Rust-verified trace.

Validation Gates (100% enforced per episode + corpus-wide):
  1. Ironclad grounding skeleton equality (`verify_ironclad_grounding`).
  2. Authentic Maax persona & anti-corporate rules (`PERSONA.md` + `chat_corpus_fr.txt`).
  3. Causal `<think>` length 6-16 tokens, omitted on 55-70% of routine steps, normalized
     `<think>` cliché cap <= 0.5% (`ClicheTracker`).
  4. `<say>` ALWAYS strictly before `<act>`; `<mood E I>` strictly outside model turns.
  5. Dual Python (`dsl/parse.py`) + Node.js (`dsl/parse.js`) validation on EVERY turn and
     EVERY segment with live `sheet_ctx`.
  6. Zero-leak decontamination (`omega_v7/decontamination.py`).

CLI example:
    sim/.venv/Scripts/python.exe omega_v7/enrich_pro_human_with_helium.py \\
        --model gemini-helium-medium --workers 6 --limit 10 \\
        --out-dir data/omega_v7/pro_human_enriched --resume
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import datetime as dt
import glob
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))

import parse as dsl_parse  # noqa: E402
from omega_v7.cognitive_pilot import (  # noqa: E402
    MOOD_EMOTIONS,
    estimate_tokens,
    sheet_ctx,
)
from omega_v7.datagen_helium_living_mind import (  # noqa: E402
    ALLOWED_CODEX_MODELS,
    ALLOWED_COMMANDCODE_MODELS,
    ALLOWED_HELIUM_MODELS,
    ALLOWED_OPENCODE_MODELS,
    AgyHeliumClient,
    BANNED_SAY_SUBSTRINGS,
    BANNED_THINK_EXACT,
    ClicheTracker,
    CodexCliClient,
    CommandCodeCliClient,
    DualDslValidator,
    MAX_SAFE_WORKERS,
    OpenCodeCliClient,
    build_agy_command,
    load_chat_corpus_samples,
    normalize_maax_casual_fr,
    normalize_think_phrase,
    validate_codex_model,
    validate_commandcode_model,
    validate_helium_model,
    validate_maax_say,
    validate_opencode_model,
    validate_player_chat,
)
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    canonical_trajectory_fingerprint,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    normalize_text,
)

# ---------------------------------------------------------------------------
# 1. CONSTANTS & REGEXES
# ---------------------------------------------------------------------------

ENRICHMENT_VERSION = "omega_v7_1_helium_pro_human_v1"
DEFAULT_INPUT_GLOB = "data/omega_v7/pro_human*/pro_human_m2x_episodes.jsonl"

THINK_MIN_TOKENS = 6
THINK_MAX_TOKENS = 16
THINK_MIN_WORDS = 4
THINK_MAX_WORDS = 15

TARGET_OMIT_MIN = 0.55
TARGET_OMIT_MAX = 0.70

_CHAT_RE = re.compile(r"^<chat\s+([A-Za-z0-9_]{1,16})>\s*(.*)$")
_SAY_RE = re.compile(r"^<say(?:\s+@([A-Za-z0-9_]{1,16}))?>\s*(.*)$")
_MOOD_RE = re.compile(r"^<mood\s+([a-z_]+)\s+([0-9]+(?:\.[0-9]+)?)>$")
_META_BP_RE = re.compile(r"^<meta>\s+blueprint\s+([a-z0-9_]+)")
_META_MK_RE = re.compile(r"^<meta>\s+mark\s+([a-z0-9_]+)")
_META_RT_RE = re.compile(r"^<meta>\s+save_routine\s+([a-z0-9_]+)")

HOSTILE_MOBS: frozenset[str] = frozenset({
    "zombie", "skeleton", "creeper", "spider", "cave_spider", "enderman",
    "witch", "drowned", "husk", "stray", "pillager", "slime", "phantom",
    "blaze", "ghast", "vindicator", "evoker", "ravager", "breeze", "bogged",
})
PASSIVE_MOBS: frozenset[str] = frozenset({
    "cow", "pig", "sheep", "chicken", "rabbit", "horse", "donkey",
})
VALID_MILESTONE_MOODS: frozenset[str] = frozenset(m for m in MOOD_EMOTIONS if m != "neutral")


def approx_tokens(text: str) -> int:
    return max(1, int(round(len(text) / 3.6)))


def think_token_count(text: str) -> int:
    """Estimate BPE token count for a concise `<think>` line (aligned with Ministral/SentencePiece)."""
    clean = " ".join(text.split()).strip()
    if not clean:
        return 0
    words_est = len(clean.split()) * 1.25
    chars_est = len(clean) / 3.8
    return max(1, int(round((words_est + chars_est) / 2.0)))


def _canonical_lang(lang: str) -> str:
    low = str(lang or "fr").strip().lower()
    if low in ("en", "english"):
        return "en"
    if low in ("mix", "fr_en", "fr-en", "code_switch"):
        return "fr_en"
    return "fr"


# ---------------------------------------------------------------------------
# 2. STRUCTURED EPISODE STREAM PARSER & IRONCLAD GROUNDING VERIFIER
# ---------------------------------------------------------------------------


@dataclass
class ChatItem:
    chat_idx: int
    player: str
    text: str


@dataclass
class ImmutableItem:
    kind: str  # "world" | "obs" | "res" | "res_q" | "ev" | "d" | "other"
    raw: str


@dataclass
class TurnItem:
    turn_idx: int
    thinks: List[str] = field(default_factory=list)
    says: List[Tuple[Optional[str], str]] = field(default_factory=list)  # (target_or_none, text)
    metas: List[str] = field(default_factory=list)
    act_or_q: str = ""
    eot: str = "<eot>"
    after_world: List[ImmutableItem] = field(default_factory=list)
    mood: Optional[str] = None


@dataclass
class ParsedEpisode:
    """Lossless structured representation of an M2X DSL v3 episode stream."""

    items: List[Any] = field(default_factory=list)  # ImmutableItem | ChatItem | TurnItem

    @property
    def turns(self) -> List[TurnItem]:
        return [it for it in self.items if isinstance(it, TurnItem)]

    @property
    def chats(self) -> List[ChatItem]:
        return [it for it in self.items if isinstance(it, ChatItem)]

    @property
    def world_blocks(self) -> List[str]:
        return [it.raw for it in self.items if isinstance(it, ImmutableItem) and it.kind == "world"]

    @property
    def obs_blocks(self) -> List[str]:
        return [it.raw for it in self.items if isinstance(it, ImmutableItem) and it.kind == "obs"]


def _flatten_to_lines(stream_or_text: Any) -> List[str]:
    if isinstance(stream_or_text, str):
        raw_lines = stream_or_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    elif isinstance(stream_or_text, (list, tuple)):
        raw_lines = []
        for chunk in stream_or_text:
            raw_lines.extend(str(chunk).replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    else:
        raise TypeError(f"Unsupported stream type: {type(stream_or_text)}")
    return [ln for ln in raw_lines if ln.strip() != ""]


def parse_episode_stream(stream_or_text: Any) -> ParsedEpisode:
    """Parse an M2X DSL v3 stream or text into a lossless `ParsedEpisode`."""
    lines = _flatten_to_lines(stream_or_text)
    ep = ParsedEpisode()
    i = 0
    n = len(lines)
    turn_idx = 0
    chat_idx = 0

    while i < n:
        ln = lines[i].strip()

        # Multi-line <world>...</world> block (immutable)
        if ln == "<world>" or ln.startswith("<world>"):
            buf = [lines[i]]
            if not ln.endswith("</world>"):
                i += 1
                while i < n:
                    buf.append(lines[i])
                    if lines[i].strip() == "</world>":
                        break
                    i += 1
            ep.items.append(ImmutableItem(kind="world", raw="\n".join(buf)))
            i += 1
            continue

        # Multi-line <obs>...</obs> block (immutable)
        if ln == "<obs>" or ln.startswith("<obs>"):
            buf = [lines[i]]
            if not ln.endswith("</obs>"):
                i += 1
                while i < n:
                    buf.append(lines[i])
                    if lines[i].strip() == "</obs>":
                        break
                    i += 1
            ep.items.append(ImmutableItem(kind="obs", raw="\n".join(buf)))
            i += 1
            continue

        # Player <chat NAME> line
        m_chat = _CHAT_RE.match(ln)
        if m_chat:
            ep.items.append(ChatItem(chat_idx=chat_idx, player=m_chat.group(1), text=m_chat.group(2).strip()))
            chat_idx += 1
            i += 1
            continue

        # Model turn: starts with <think>, <say, <meta>, <act>, <q>, or <eot>
        if ln.startswith(("<think>", "<say", "<meta>", "<act>", "<q>", "<eot>")):
            turn = TurnItem(turn_idx=turn_idx)
            turn_idx += 1
            while i < n:
                tln = lines[i].strip()
                if tln.startswith("<think>"):
                    turn.thinks.append(tln[len("<think>"):].strip())
                    i += 1
                elif tln.startswith("<say"):
                    ms = _SAY_RE.match(tln)
                    if ms:
                        turn.says.append((ms.group(1), ms.group(2).strip()))
                    i += 1
                elif tln.startswith("<meta>"):
                    turn.metas.append(tln)
                    i += 1
                elif tln.startswith(("<act>", "<q>")):
                    turn.act_or_q = tln
                    i += 1
                elif tln == "<eot>":
                    turn.eot = "<eot>"
                    i += 1
                    break
                else:
                    break

            # Collect immediately following world-response lines (<res>, <res q>, <ev>, <d>) & optional <mood>
            while i < n:
                wln = lines[i].strip()
                if wln.startswith("<res q>"):
                    turn.after_world.append(ImmutableItem(kind="res_q", raw=wln))
                    i += 1
                elif wln.startswith("<res>"):
                    turn.after_world.append(ImmutableItem(kind="res", raw=wln))
                    i += 1
                elif wln.startswith("<ev>"):
                    turn.after_world.append(ImmutableItem(kind="ev", raw=wln))
                    i += 1
                elif wln.startswith("<d>"):
                    turn.after_world.append(ImmutableItem(kind="d", raw=wln))
                    i += 1
                elif wln.startswith("<mood "):
                    turn.mood = wln
                    i += 1
                    break
                else:
                    break

            ep.items.append(turn)
            continue

        # Standalone world lines (rare, preserve verbatim)
        kind = "other"
        if ln.startswith("<res q>"):
            kind = "res_q"
        elif ln.startswith("<res>"):
            kind = "res"
        elif ln.startswith("<ev>"):
            kind = "ev"
        elif ln.startswith("<d>"):
            kind = "d"
        ep.items.append(ImmutableItem(kind=kind, raw=lines[i]))
        i += 1

    return ep


def render_turn_text(turn: TurnItem) -> str:
    """Render a canonical DSL v3 model turn: `<think>* <say>* <meta>* <act|q> <eot>`."""
    lines: List[str] = []
    for th in turn.thinks:
        lines.append(f"<think> {th}")
    # Strictly place <say> BEFORE <meta> and ALWAYS BEFORE <act>/<q>
    for who, txt in turn.says:
        if who:
            lines.append(f"<say @{who}> {txt}")
        else:
            lines.append(f"<say> {txt}")
    for m in turn.metas:
        lines.append(m)
    if turn.act_or_q:
        lines.append(turn.act_or_q)
    lines.append(turn.eot)
    return "\n".join(lines)


def render_episode_stream(parsed: ParsedEpisode) -> List[str]:
    """Render a `ParsedEpisode` into canonical M2X `stream` chunks."""
    stream: List[str] = []
    for item in parsed.items:
        if isinstance(item, ImmutableItem):
            stream.append(item.raw)
        elif isinstance(item, ChatItem):
            stream.append(f"<chat {item.player}> {item.text}")
        elif isinstance(item, TurnItem):
            stream.append(render_turn_text(item))
            for w_item in item.after_world:
                stream.append(w_item.raw)
            if item.mood:
                stream.append(item.mood)
    return stream


def extract_immutable_skeleton(stream_or_text: Any) -> List[str]:
    """Extract the immutable grounding skeleton of an episode stream.

    Keeps EVERY line inside `<world>...</world>` and `<obs>...</obs>` verbatim,
    keeps EVERY `<act>`, `<q>`, `<meta>`, `<eot>`, `<res>`, `<res q>`, `<ev>`, `<d>` verbatim,
    replaces `<chat NAME> ...` with `<chat NAME>` (preserving exact player name & position),
    and drops ONLY `<think>`, `<say`, and `<mood `.
    """
    lines = _flatten_to_lines(stream_or_text)
    skeleton: List[str] = []
    in_world = False
    in_obs = False

    for raw in lines:
        s = raw.strip()
        if s == "<world>":
            in_world = True
            skeleton.append(raw)
            continue
        if s == "</world>":
            in_world = False
            skeleton.append(raw)
            continue
        if s == "<obs>":
            in_obs = True
            skeleton.append(raw)
            continue
        if s == "</obs>":
            in_obs = False
            skeleton.append(raw)
            continue
        if in_world or in_obs:
            skeleton.append(raw)
            continue

        if s.startswith(("<think>", "<say", "<mood ")):
            continue
        mc = _CHAT_RE.match(s)
        if mc:
            skeleton.append(f"<chat {mc.group(1)}>")
            continue
        skeleton.append(s)

    return skeleton


def verify_ironclad_grounding(orig_stream_or_text: Any, enriched_stream_or_text: Any) -> Tuple[bool, str]:
    """Verify the IRONCLAD GROUNDING RULE between original and enriched episodes.

    Checks:
      1. Byte-for-byte identical immutable skeleton (`<world>`, `<obs>`, `<d>`, `<ev>`,
         `<res>`, `<res q>`, `<act>`, `<meta>`, `<q>`, `<eot>`, and `<chat NAME>` slots).
      2. `<mood E I>` NEVER appears inside a model turn (only outside `<eot>`).
      3. `<say>` ALWAYS precedes `<act>`/`<q>` inside every model turn.
      4. Every `<mood E I>` has valid emotion in `MOOD_EMOTIONS` and intensity in `[0.1, 1.0]`.
    """
    orig_skel = extract_immutable_skeleton(orig_stream_or_text)
    enr_skel = extract_immutable_skeleton(enriched_stream_or_text)
    if orig_skel != enr_skel:
        # Locate first diff for diagnostics
        for idx, (a, b) in enumerate(zip(orig_skel, enr_skel)):
            if a != b:
                return False, f"immutable_skeleton_mismatch at idx={idx}: orig={a!r} vs enr={b!r}"
        return False, f"immutable_skeleton_length_mismatch: orig={len(orig_skel)} vs enr={len(enr_skel)}"

    # Structural check on enriched lines: <mood> never inside turn, <say> always before <act>
    lines = _flatten_to_lines(enriched_stream_or_text)
    in_block = False
    in_turn = False
    seen_act_in_turn = False
    for li, raw in enumerate(lines):
        s = raw.strip()
        if s in ("<world>", "<obs>"):
            in_block = True
            continue
        if s in ("</world>", "</obs>"):
            in_block = False
            continue
        if in_block:
            continue

        if s.startswith(("<think>", "<say", "<meta>", "<act>", "<q>")):
            if not in_turn:
                in_turn = True
                seen_act_in_turn = False
            if s.startswith("<say") and seen_act_in_turn:
                return False, f"say_after_act at line {li}: {s!r}"
            if s.startswith(("<act>", "<q>")):
                seen_act_in_turn = True
        elif s == "<eot>":
            if not in_turn:
                return False, f"stray_eot at line {li}"
            in_turn = False
            seen_act_in_turn = False
        elif s.startswith("<mood "):
            if in_turn:
                return False, f"mood_inside_model_turn at line {li}: {s!r}"
            mm = _MOOD_RE.match(s)
            if not mm:
                return False, f"invalid_mood_syntax at line {li}: {s!r}"
            emo, val_s = mm.group(1), mm.group(2)
            if emo not in MOOD_EMOTIONS:
                return False, f"invalid_mood_emotion:{emo}"
            val = float(val_s)
            if not (0.1 <= val <= 1.0):
                return False, f"invalid_mood_intensity:{val}"

    if in_turn:
        return False, "unterminated_model_turn_missing_eot"
    return True, "ok"


# ---------------------------------------------------------------------------
# 3. STRATEGIC PIVOT DETECTION & ENRICHMENT PLANNER (55-70% THINK OMISSION)
# ---------------------------------------------------------------------------


@dataclass
class TurnPlan:
    turn_idx: int
    pivot_type: str
    priority: int
    need_think: bool = False
    need_say: bool = False
    combat_active: bool = False
    need_mood: bool = False
    mood_hint: str = ""


@dataclass
class EpisodeEnrichmentPlan:
    turns: List[TurnPlan]
    chat_indices_to_rewrite: List[int]
    target_think_count: int
    expected_omission_rate: float


def classify_turn_pivot(
    turn: TurnItem,
    *,
    category: str,
    prev_pivot: Optional[str] = None,
) -> Tuple[str, int, bool]:
    """Classify a turn into `(pivot_type, priority, combat_active)` from its verified `<act>`."""
    act = turn.act_or_q.strip()
    low = act.lower()

    if category == "death_recovery" and turn.turn_idx == 0:
        return "post_death_recovery", 97, False

    if re.search(r"<act>\s+craft\s+stone_pickaxe\b", low):
        return "stone_upgrade", 100, False
    if re.search(r"<act>\s+craft\s+(?:iron_pickaxe|iron_sword|shield|diamond_pickaxe)\b", low):
        return "iron_upgrade", 100, False
    if re.search(r"<act>\s+mine\s+(?:deepslate_)?diamond_ore\b", low):
        return "diamond_mine", 99, False
    if re.search(r"<act>\s+build\s+", low):
        return "build_plan", 98, False

    m_fight = re.search(r"<act>\s+fight\s+#?([a-z0-9_]+)", low)
    if m_fight:
        mob = m_fight.group(1)
        if mob in HOSTILE_MOBS:
            return "combat_engage", 96, True
        return "hunt_food", 74, False

    if re.search(r"<act>\s+eat\b", low):
        return "combat_eat", 92, (category == "combat_survival")

    if re.search(r"<act>\s+smelt\s+raw_iron\b", low):
        return "smelt_iron", 90, False
    if re.search(r"<act>\s+smelt\s+(?:beef|porkchop|mutton|chicken|cod|salmon|potato)\b", low):
        return "smelt_food", 84, False

    if re.search(r"<act>\s+place\s+torch\b", low):
        if prev_pivot == "combat_engage":
            return "post_combat_torch", 85, False
        if prev_pivot in ("build_plan", "post_build_table"):
            return "post_build_torch", 78, False
        return "torch_cave", 83, False

    if re.search(r"<act>\s+mine\s+(?:deepslate_)?iron_ore\b", low):
        return "ore_vein", 79, False

    if re.search(r"<act>\s+craft\s+furnace\b", low):
        return "furnace_craft", 64, False

    if re.search(r"<act>\s+place\s+crafting_table\b", low):
        if prev_pivot == "build_plan":
            return "post_build_table", 52, False
        return "station_setup", 58, False

    if re.search(r"<act>\s+mine\s+tag:logs\b", low) and turn.turn_idx == 0:
        return "first_logs", 56, False

    if re.search(r"<act>\s+mine\s+(?:deepslate_)?coal_ore\b", low):
        return "coal_mine", 42, False

    if re.search(r"<act>\s+mine\s+stone\b", low):
        return "stone_mine", 36, False

    if re.search(r"<act>\s+craft\s+(?:stone_axe|stone_sword|stone_shovel)\b", low):
        return "secondary_stone_tool", 46, False

    return "routine", 10, False


def compute_target_think_count(num_turns: int, rng: random.Random) -> int:
    """Compute target `<think>` count so omission rate lands cleanly inside 55-70%."""
    if num_turns <= 1:
        return 1 if num_turns == 1 else 0
    if num_turns == 2:
        return 1
    if num_turns == 3:
        return 1
    if num_turns == 4:
        return 1 if rng.random() < 0.55 else 2  # avg 63.75% omitted
    # For T >= 5, pick k strictly inside [ceil(0.30*T), floor(0.45*T)] -> omission in [0.55, 0.70]!
    k_lo = max(1, math.ceil(num_turns * (1.0 - TARGET_OMIT_MAX) - 1e-9))
    k_hi = max(k_lo, math.floor(num_turns * (1.0 - TARGET_OMIT_MIN) + 1e-9))
    ideal = int(round(num_turns * 0.36))
    return max(k_lo, min(k_hi, ideal))


def plan_episode_enrichment(
    parsed: ParsedEpisode,
    record: Dict[str, Any],
    rng: random.Random,
) -> EpisodeEnrichmentPlan:
    """Select strategic pivot turns for `<think>`, `<say>`, and `<mood E I>`."""
    category = str(record.get("category") or "early_progression")
    turns = parsed.turns
    has_chat = len(parsed.chats) > 0
    plans: List[TurnPlan] = []

    prev_piv: Optional[str] = None
    for t in turns:
        piv, prio, combat_active = classify_turn_pivot(t, category=category, prev_pivot=prev_piv)
        plans.append(
            TurnPlan(
                turn_idx=t.turn_idx,
                pivot_type=piv,
                priority=prio,
                combat_active=combat_active,
            )
        )
        prev_piv = piv

    num_turns = len(plans)
    k_thinks = compute_target_think_count(num_turns, rng)

    # Pick top-k strategic pivots for <think> (break ties deterministically with small jitter)
    scored = sorted(
        plans,
        key=lambda p: (p.priority, -p.turn_idx if p.turn_idx == 0 else p.turn_idx),
        reverse=True,
    )
    chosen_think_ids = {p.turn_idx for p in scored[:k_thinks]}
    for p in plans:
        p.need_think = p.turn_idx in chosen_think_ids

    # Pick natural Maax <say> turns (1-2 per episode, up to 3 on long iron+diamond with player chat)
    say_ids: Set[int] = set()
    if has_chat and plans:
        # Respond naturally to player chat on turn 0 (unless active fight -> keep brief or defer)
        if plans[0].pivot_type != "combat_engage":
            say_ids.add(0)

    # Major milestone reactions
    milestone_say_priority = (
        "diamond_mine",
        "iron_upgrade",
        "post_build_torch",
        "post_combat_torch",
        "smelt_food",
        "stone_upgrade",
    )
    max_says = 3 if (has_chat and num_turns >= 10) else (2 if num_turns >= 5 else 1)
    for target_piv in milestone_say_priority:
        if len(say_ids) >= max_says:
            break
        for p in plans:
            if p.pivot_type == target_piv and p.turn_idx not in say_ids:
                # For early_progression with chat, only add second say on stone_upgrade ~60% of time
                if target_piv == "stone_upgrade" and category == "early_progression" and say_ids:
                    if rng.random() > 0.65:
                        continue
                say_ids.add(p.turn_idx)
                break

    # Autonomous episode with 0 says so far -> give 1 natural comment on top milestone/finishing step
    if not say_ids and plans:
        preferred = next(
            (p.turn_idx for p in plans if p.pivot_type in ("build_plan", "post_build_torch", "iron_upgrade", "diamond_mine", "stone_upgrade", "post_combat_torch")),
            plans[-1].turn_idx,
        )
        # Never force verbose say on active fight turn
        if plans[preferred].pivot_type == "combat_engage" and preferred + 1 < num_turns:
            preferred = preferred + 1
        say_ids.add(preferred)

    for p in plans:
        p.need_say = p.turn_idx in say_ids

    # Pick natural <mood E I> on major human milestones (placed strictly AFTER <res>/<ev>/<d>)
    for t, p in zip(turns, plans):
        res_blob = " ".join(w.raw for w in t.after_world)
        if p.pivot_type == "diamond_mine":
            p.need_mood = True
            p.mood_hint = "hyped (0.7-0.9): mined diamonds!"
        elif p.pivot_type == "iron_upgrade":
            p.need_mood = True
            p.mood_hint = "proud (0.6-0.8): upgraded to iron gear"
        elif p.pivot_type == "build_plan":
            p.need_mood = True
            p.mood_hint = "proud (0.6-0.8): finished building shelter"
        elif p.pivot_type == "combat_engage":
            p.need_mood = True
            m_hp = re.search(r"\bhp\s+(\d+)\b", res_blob)
            hp_after = int(m_hp.group(1)) if m_hp else 14
            if hp_after <= 8:
                p.mood_hint = f"worried or relieved/happy (0.5-0.7): survived fight at {hp_after} hp"
            else:
                p.mood_hint = f"happy, proud, or amused (0.5-0.7): won combat cleanly (hp={hp_after})"
        elif p.pivot_type == "stone_upgrade" and category in ("death_recovery", "early_progression"):
            p.need_mood = True
            if category == "death_recovery":
                p.mood_hint = "happy or proud (0.5-0.6): rebuilt back to stone tools after death"
            else:
                p.mood_hint = "happy or proud (0.4-0.6): fast wood->stone pickaxe upgrade"
        elif p.pivot_type == "smelt_food":
            p.need_mood = True
            p.mood_hint = "happy (0.4-0.6): cooked fresh meat for the next trip"

    # Keep at most 2 moods per episode (keep highest-impact milestones)
    mood_plans = [p for p in plans if p.need_mood]
    if len(mood_plans) > 2:
        keep_ids = {p.turn_idx for p in sorted(mood_plans, key=lambda x: x.priority, reverse=True)[:2]}
        for p in plans:
            if p.turn_idx not in keep_ids:
                p.need_mood = False
                p.mood_hint = ""

    omit_rate = round(1.0 - (len(chosen_think_ids) / max(1, num_turns)), 3)
    return EpisodeEnrichmentPlan(
        turns=plans,
        chat_indices_to_rewrite=[c.chat_idx for c in parsed.chats],
        target_think_count=len(chosen_think_ids),
        expected_omission_rate=omit_rate,
    )


# ---------------------------------------------------------------------------
# 4. HELIUM PROMPT BUILDER
# ---------------------------------------------------------------------------


def _summarize_obs_for_prompt(obs_blocks: Sequence[str]) -> str:
    if not obs_blocks:
        return "(no obs)"
    lines = obs_blocks[0].splitlines()
    kept: List[str] = []
    for ln in lines:
        s = ln.strip()
        if s in ("<obs>", "</obs>", "chests"):
            continue
        kept.append(s)
        if len(kept) >= 22:
            break
    return "\n".join(kept)


def build_enrichment_prompt(
    parsed: ParsedEpisode,
    record: Dict[str, Any],
    plan: EpisodeEnrichmentPlan,
    chat_corpus: Sequence[str],
    recent_thinks: Sequence[str],
    rng: random.Random,
    retry_feedback: str = "",
) -> str:
    """Build a single-call JSON prompt for Gemini Helium (`agy`) to enrich one pro-human episode."""
    raw_lang = str(record.get("lang") or "fr")
    canon_lang = _canonical_lang(raw_lang)
    category = str(record.get("category") or "early_progression")
    actors = record.get("actors") or ["Maax"]
    world_txt = "\n".join(parsed.world_blocks) if parsed.world_blocks else "(none)"
    obs_summary = _summarize_obs_for_prompt(parsed.obs_blocks)

    # Language & Persona instructions grounded in PERSONA.md
    if canon_lang == "fr":
        corpus_samples = rng.sample(list(chat_corpus), k=min(4, len(chat_corpus))) if chat_corpus else []
        samples_txt = "\n".join(f"  - {s}" for s in corpus_samples)
        lang_rules = (
            "LANGUAGE: Authentic casual French Minecraft teammate (`Maax` from PERSONA.md).\n"
            "- ALL lowercase (except rare hype caps like DIAMANTS / LET'S GO).\n"
            "- NO apostrophes in <say> (use 'jai', 'jsuis', 'jvais', 'c est', 't es', 'l etabli', 'd abord').\n"
            "- NO polite trailing period '.', ZERO emoji, ZERO corporate LLM phrases ('bien sur', 'n hesite pas', 'je vais maintenant', 'avec plaisir', 'ok jgere').\n"
            "- Dry humor, authentic Minecraft instincts, concrete building taste (palettes, lighting, cozy/clean shelter), ~6-15 words per <say>.\n"
            f"Style reference lines from real FR Minecraft chat:\n{samples_txt}"
        )
    elif canon_lang == "en":
        lang_rules = (
            "LANGUAGE: Authentic casual English Minecraft teammate (`Maax` from PERSONA.md).\n"
            "- Casual lowercase (except genuine hype caps like DIAMONDS / LET'S GO).\n"
            "- NO trailing formal period '.', ZERO emoji, ZERO corporate AI phrases ('certainly!', 'of course!', 'happy to help', 'feel free').\n"
            "- Dry wit, concise teammate energy, concrete taste on builds/loot, ~5-15 words per <say>."
        )
    else:
        corpus_samples = rng.sample(list(chat_corpus), k=min(3, len(chat_corpus))) if chat_corpus else []
        samples_txt = "\n".join(f"  - {s}" for s in corpus_samples)
        lang_rules = (
            "LANGUAGE: Authentic French+English gamer code-switch (`Maax` from PERSONA.md).\n"
            "- Casual FR base naturally mixed with gaming EN terms (nice, clean, clutch, upgrade, safe, gg, let's go, stuff).\n"
            "- Lowercase, NO apostrophes in FR parts ('jai', 'c est', 'jsuis'), NO trailing '.', ZERO emoji, ZERO corporate phrases.\n"
            f"FR gamer tone reference:\n{samples_txt}"
        )

    # Build compact episode timeline with exact actions and Rust results
    timeline_lines: List[str] = []
    for c in parsed.chats:
        timeline_lines.append(f"CHAT[{c.chat_idx}] <chat {c.player}> {c.text}")

    for t, tp in zip(parsed.turns, plan.turns):
        res_str = " ; ".join(w.raw for w in t.after_world)
        meta_str = f" | meta={t.metas[0]}" if t.metas else ""
        old_th = f" | old_think={t.thinks[0]!r}" if t.thinks else ""
        old_sy = f" | old_say={t.says[0][1]!r}" if t.says else ""
        req_flags: List[str] = []
        if tp.need_think:
            req_flags.append("NEED_THINK")
        if tp.need_say:
            req_flags.append("NEED_SAY_COMBAT_SHORT" if tp.combat_active else "NEED_SAY")
        if tp.need_mood:
            req_flags.append(f"NEED_MOOD({tp.mood_hint})")
        req_str = ", ".join(req_flags) if req_flags else "OMIT_ALL(routine step)"
        timeline_lines.append(
            f"TURN {t.turn_idx} [{tp.pivot_type}] => {req_str}\n"
            f"  act: {t.act_or_q}{meta_str}\n"
            f"  rust_result: {res_str}{old_th}{old_sy}"
        )

    timeline_txt = "\n".join(timeline_lines)

    # Show recent normalized thinks to guarantee zero-cliché freshness
    avoid_sample = list(recent_thinks)[-18:]
    avoid_txt = "\n".join(f"  - {x}" for x in avoid_sample) if avoid_sample else "  (none yet)"

    # Forbidden names warning (compact subset + strict rule)
    forbidden_names_txt = ", ".join(RESERVED_PLAYER_NAMES[:13])

    chat_spec = ""
    if plan.chat_indices_to_rewrite:
        chat_spec = (
            "- `chat_rewrites`: object mapping chat index string (e.g. \"0\") to a fresh, natural, casual "
            f"player message in `{canon_lang}` matching the same intent as CHAT[i] (keep it grounded, 5-16 words, "
            "no emoji, no DSL tags, never copy old generic phrasing).\n"
        )
    else:
        chat_spec = "- `chat_rewrites`: {} (no player chat in this autonomous episode).\n"

    fb_block = ""
    if retry_feedback:
        fb_block = (
            "\nPREVIOUS ATTEMPT WAS REJECTED FOR THIS EXACT REASON — FIX IT NOW:\n"
            f"  {retry_feedback}\n"
        )

    prompt = (
        "You are enriching cognitive annotations (`<think>`, `<say>`, `<mood>`, and `<chat>` phrasing) "
        "on a REAL Rust-verified human Minecraft 1.21.11 gameplay episode for Maax (M2X OMEGA v7.1).\n"
        "You MUST NOT invent new actions, blocks, items, coords, or results. Ground EVERY phrase strictly "
        "in the actual <obs>, <act>, and rust_result below.\n\n"
        f"{lang_rules}\n\n"
        "STRICT RULES:\n"
        f"1. `<think>` (ONLY on turns marked NEED_THINK; omit on all other turns!):\n"
        f"   - Causal, specific to THIS biome/inventory/hp/light/material/mob — NEVER generic or templated.\n"
        f"   - STRICT length: 6 to 16 tokens (~5 to 12 words, 24 to 56 characters). Single line, no tags, no emoji.\n"
        f"   - MUST differ meaningfully from any `old_think` and MUST NOT repeat any phrase in AVOID_CLICHES.\n"
        f"2. `<say>` (ONLY on turns marked NEED_SAY / NEED_SAY_COMBAT_SHORT):\n"
        f"   - Spoken BEFORE the turn's <act> (so for mining/crafting/building/placing, frame it naturally as what Maax is doing or just saw/finished from PRIOR turns!).\n"
        f"   - NEVER claim an action's future result before it happened unless referring to a PREVIOUS turn's completed result.\n"
        f"   - On NEED_SAY_COMBAT_SHORT: max 4 words! On normal NEED_SAY: 5-18 words, authentic Maax voice.\n"
        f"3. `<mood>` (ONLY on turns marked NEED_MOOD):\n"
        f"   - Object `{{\"emotion\": E, \"intensity\": I}}` where E is in {list(sorted(VALID_MILESTONE_MOODS))} and I in 0.4..0.9 (1 decimal).\n"
        f"4. ZERO BENCH LEAKAGE:\n"
        f"   - NEVER mention any of these names: {forbidden_names_txt} (or any player not in {actors}).\n"
        f"   - NEVER write any 6-digit number.\n"
        f"   - NEVER include `<think>`, `<say>`, `<act>`, `<mood>`, or any XML/DSL tags inside JSON string values.\n\n"
        f"EPISODE CONTEXT:\n"
        f"- category: {category} | lang: {raw_lang} ({canon_lang}) | actors: {actors}\n"
        f"- <world>:\n{world_txt}\n"
        f"- <obs> summary:\n{obs_summary}\n\n"
        f"EPISODE TIMELINE (immutable Rust-verified actions & results):\n{timeline_txt}\n\n"
        f"AVOID_CLICHES (do NOT reuse these normalized patterns):\n{avoid_txt}\n"
        f"{fb_block}\n"
        "OUTPUT FORMAT: Return ONLY one valid JSON object (no markdown prose outside JSON) with keys:\n"
        f"{chat_spec}"
        "- `turns`: object mapping ONLY turn indices that need at least one annotation (e.g. \"0\", \"2\") to:\n"
        "  {\"think\": \"...\" (if NEED_THINK), \"say\": \"...\" (if NEED_SAY), \"mood_after\": {\"emotion\": \"...\", \"intensity\": 0.7} (if NEED_MOOD)}\n"
    )
    return prompt


# ---------------------------------------------------------------------------
# 5. DUAL PYTHON + JS EPISODE VALIDATOR
# ---------------------------------------------------------------------------


def validate_episode_dual_dsl(
    stream: Sequence[str],
    validator: DualDslValidator,
) -> Tuple[bool, str, int]:
    """Validate EVERY turn and EVERY segment line of an episode through BOTH `dsl/parse.py` AND `dsl/parse.js`.

    Reconstructs live `sheet_ctx` + `known` (blueprints/places/routines) identically to `collect_pro_human_minecraft.py`.
    Returns `(ok, error_or_ok, turns_checked)`.
    """
    prefix_stream: List[str] = []
    known: Dict[str, Set[str]] = {"places": set(), "routines": set(), "blueprints": set()}
    turns_checked = 0

    for chunk in stream:
        s = chunk.strip()
        # Identify model turn chunks (contain <eot> and start with a model segment tag)
        if s.startswith(("<think>", "<say", "<meta>", "<act>", "<q>", "<eot>")) and "<eot>" in s:
            ctx = sheet_ctx(prefix_stream, state=None, known=known)
            turn_res = validator.validate_turn(chunk, ctx)
            if not turn_res.get("ok"):
                return False, f"turn_{turns_checked}_invalid: {turn_res.get('error')}", turns_checked

            # Also validate EVERY segment individually with dynamic apply_meta (checks <say> before <act> too!)
            seg_ctx = json.loads(json.dumps(ctx))
            seen_act = False
            for raw_ln in chunk.splitlines():
                ln = raw_ln.strip()
                if not ln:
                    continue
                if ln.startswith("<say") and seen_act:
                    return False, f"turn_{turns_checked}_say_after_act", turns_checked
                if ln.startswith(("<act>", "<q>")):
                    seen_act = True
                seg_res = validator.validate_segment(ln, seg_ctx)
                if not seg_res.get("ok"):
                    return False, f"turn_{turns_checked}_segment_invalid: {seg_res.get('error')} | {ln!r}", turns_checked
                if ln.startswith("<meta>"):
                    ast_node = seg_res.get("ast", {}).get("stmt")
                    if isinstance(ast_node, dict):
                        dsl_parse.apply_meta(seg_ctx, ast_node)
                    m_bp = _META_BP_RE.match(ln)
                    if m_bp:
                        known["blueprints"].add(m_bp.group(1))
                    m_mk = _META_MK_RE.match(ln)
                    if m_mk:
                        known["places"].add(m_mk.group(1))
                    m_rt = _META_RT_RE.match(ln)
                    if m_rt:
                        known["routines"].add(m_rt.group(1))

            turns_checked += 1
        prefix_stream.append(chunk)

    return True, "ok", turns_checked


# ---------------------------------------------------------------------------
# 6. SINGLE-EPISODE ENRICHMENT & MULTI-GATE VERIFICATION
# ---------------------------------------------------------------------------


def _normalize_think_for_check(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()


def apply_helium_annotations(
    parsed: ParsedEpisode,
    plan: EpisodeEnrichmentPlan,
    resp: Dict[str, Any],
    *,
    canon_lang: str,
    cliche_tracker: ClicheTracker,
) -> Tuple[bool, Optional[ParsedEpisode], List[str], Dict[str, Any], str]:
    """Validate Helium's JSON response and apply it to a cloned `ParsedEpisode`.

    Returns `(ok, new_parsed, new_thinks, meta_stats, reason)`.
    """
    if not isinstance(resp, dict):
        return False, None, [], {}, "response_not_dict"

    turns_map = resp.get("turns")
    if not isinstance(turns_map, dict):
        return False, None, [], {}, "missing_turns_dict"

    chat_rewrites = resp.get("chat_rewrites")
    if chat_rewrites is None:
        chat_rewrites = {}
    if not isinstance(chat_rewrites, dict):
        return False, None, [], {}, "chat_rewrites_not_dict"

    # Deep copy parsed episode so original stays untouched
    new_items: List[Any] = []
    for it in parsed.items:
        if isinstance(it, ImmutableItem):
            new_items.append(ImmutableItem(kind=it.kind, raw=it.raw))
        elif isinstance(it, ChatItem):
            new_items.append(ChatItem(chat_idx=it.chat_idx, player=it.player, text=it.text))
        elif isinstance(it, TurnItem):
            new_items.append(
                TurnItem(
                    turn_idx=it.turn_idx,
                    thinks=list(it.thinks),
                    says=list(it.says),
                    metas=list(it.metas),
                    act_or_q=it.act_or_q,
                    eot=it.eot,
                    after_world=[ImmutableItem(kind=w.kind, raw=w.raw) for w in it.after_world],
                    mood=it.mood,
                )
            )
    new_ep = ParsedEpisode(items=new_items)

    # Collect original normalized thinks to ensure we don't parrot back generic templates
    orig_think_norms = {
        normalize_think_phrase(th)
        for t in parsed.turns
        for th in t.thinks
        if th.strip()
    }

    # 1. Apply optional chat rewrites (preserving exact player name!)
    chats_rewritten = 0
    for c in new_ep.chats:
        raw_new = chat_rewrites.get(str(c.chat_idx))
        if raw_new is None:
            raw_new = chat_rewrites.get(c.chat_idx)  # type: ignore[arg-type]
        if raw_new is not None and str(raw_new).strip():
            ok_c, clean_c, err_c = validate_player_chat(str(raw_new))
            if not ok_c:
                return False, None, [], {}, f"chat_{c.chat_idx}_invalid:{err_c}"
            if canon_lang in ("fr", "fr_en"):
                clean_c = normalize_maax_casual_fr(clean_c)
            if not clean_c:
                return False, None, [], {}, f"chat_{c.chat_idx}_empty_after_norm"
            c.text = clean_c
            chats_rewritten += 1

    # 2. Apply turn annotations strictly following the plan
    new_thinks: List[str] = []
    ep_think_norms: Set[str] = set()
    think_tok_counts: List[int] = []
    says_count = 0
    moods_count = 0
    pivots_enriched: List[str] = []

    for t, tp in zip(new_ep.turns, plan.turns):
        t_obj = turns_map.get(str(t.turn_idx))
        if t_obj is None:
            t_obj = turns_map.get(t.turn_idx)  # type: ignore[arg-type]
        if t_obj is None:
            t_obj = {}
        if not isinstance(t_obj, dict):
            return False, None, [], {}, f"turn_{t.turn_idx}_entry_not_dict"

        # Reset enrichable annotations; immutable metas, act_or_q, eot, after_world are untouched!
        t.thinks = []
        t.says = []
        t.mood = None

        # --- <think> ---
        if tp.need_think:
            raw_th = t_obj.get("think")
            if not isinstance(raw_th, str) or not raw_th.strip():
                return False, None, [], {}, f"turn_{t.turn_idx}_missing_required_think ({tp.pivot_type})"
            clean_th = _normalize_think_for_check(raw_th)
            # Strip trailing period if any
            if clean_th.endswith(".") and not clean_th.endswith("..."):
                clean_th = clean_th[:-1].rstrip()
            ok_th, clean_th, err_th = cliche_tracker.check_and_validate(clean_th)
            if not ok_th:
                return False, None, [], {}, f"turn_{t.turn_idx}_think_rejected:{err_th}"
            tok_n = think_token_count(clean_th)
            word_n = len(clean_th.split())
            if not (THINK_MIN_TOKENS <= tok_n <= THINK_MAX_TOKENS):
                return (
                    False,
                    None,
                    [],
                    {},
                    f"turn_{t.turn_idx}_think_tokens_out_of_range:{tok_n} (must be {THINK_MIN_TOKENS}..{THINK_MAX_TOKENS}, got {clean_th!r})",
                )
            if not (THINK_MIN_WORDS <= word_n <= THINK_MAX_WORDS):
                return (
                    False,
                    None,
                    [],
                    {},
                    f"turn_{t.turn_idx}_think_words_out_of_range:{word_n} (must be {THINK_MIN_WORDS}..{THINK_MAX_WORDS}, got {clean_th!r})",
                )
            norm_th = normalize_think_phrase(clean_th)
            if norm_th in ep_think_norms:
                return False, None, [], {}, f"turn_{t.turn_idx}_intra_episode_duplicate_think:{norm_th}"
            if norm_th in orig_think_norms:
                return False, None, [], {}, f"turn_{t.turn_idx}_think_copied_generic_original:{norm_th}"
            ep_think_norms.add(norm_th)
            new_thinks.append(clean_th)
            think_tok_counts.append(tok_n)
            t.thinks = [clean_th]
            pivots_enriched.append(tp.pivot_type)

        # --- <say> ---
        if tp.need_say:
            raw_sy = t_obj.get("say")
            if not isinstance(raw_sy, str) or not raw_sy.strip():
                return False, None, [], {}, f"turn_{t.turn_idx}_missing_required_say ({tp.pivot_type})"
            ok_sy, clean_sy, err_sy = validate_maax_say(
                raw_sy,
                canon_lang,
                combat_active=tp.combat_active,
            )
            if not ok_sy:
                return False, None, [], {}, f"turn_{t.turn_idx}_say_rejected:{err_sy} ({raw_sy!r})"
            t.says = [(None, clean_sy)]
            says_count += 1

        # --- <mood E I> ---
        if tp.need_mood:
            raw_md = t_obj.get("mood_after")
            if not isinstance(raw_md, dict):
                return False, None, [], {}, f"turn_{t.turn_idx}_missing_required_mood_after ({tp.pivot_type})"
            emo = str(raw_md.get("emotion") or "").strip().lower()
            if emo not in VALID_MILESTONE_MOODS:
                return False, None, [], {}, f"turn_{t.turn_idx}_invalid_mood_emotion:{emo}"
            try:
                inten = float(raw_md.get("intensity", 0.6))
            except (TypeError, ValueError):
                return False, None, [], {}, f"turn_{t.turn_idx}_invalid_mood_intensity"
            inten = round(max(0.3, min(0.9, inten)), 1)
            t.mood = f"<mood {emo} {inten:.1f}>"
            moods_count += 1

    meta_stats = {
        "pivots_enriched": pivots_enriched,
        "thinks_count": len(new_thinks),
        "says_count": says_count,
        "moods_count": moods_count,
        "chats_rewritten": chats_rewritten,
        "think_tokens_min": min(think_tok_counts) if think_tok_counts else 0,
        "think_tokens_max": max(think_tok_counts) if think_tok_counts else 0,
        "think_tokens_avg": round(sum(think_tok_counts) / max(1, len(think_tok_counts)), 2),
    }
    return True, new_ep, new_thinks, meta_stats, "ok"


def enrich_single_episode(
    record: Dict[str, Any],
    client: Any,
    validator: DualDslValidator,
    decontam: DecontaminationIndex,
    cliche_tracker: ClicheTracker,
    chat_corpus: Sequence[str],
    *,
    rng_seed: int,
    max_retries: int = 3,
    recent_thinks_provider: Optional[Any] = None,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Enrich one pro-human M2X episode via Helium and pass all 6 validation gates."""
    ep_id = str(record.get("id") or "unknown")
    orig_stream = record.get("stream")
    if not orig_stream:
        orig_text = str(record.get("text") or "")
        if not orig_text.strip():
            return False, None, "empty_episode"
        orig_stream = _flatten_to_lines(orig_text)

    parsed = parse_episode_stream(orig_stream)
    if not parsed.turns:
        return False, None, "no_turns_in_episode"

    rng = random.Random(rng_seed)
    plan = plan_episode_enrichment(parsed, record, rng)
    canon_lang = _canonical_lang(str(record.get("lang") or "fr"))

    retry_fb = ""
    for attempt in range(max_retries + 1):
        recent_thinks: List[str] = recent_thinks_provider() if callable(recent_thinks_provider) else []
        prompt = build_enrichment_prompt(
            parsed,
            record,
            plan,
            chat_corpus,
            recent_thinks,
            rng,
            retry_feedback=retry_fb,
        )
        try:
            resp = client.generate_json(prompt)
        except Exception as exc:
            retry_fb = f"Helium CLI/JSON error: {exc}"
            continue

        ok_a, new_ep, new_thinks, meta_stats, err_a = apply_helium_annotations(
            parsed,
            plan,
            resp,
            canon_lang=canon_lang,
            cliche_tracker=cliche_tracker,
        )
        if not ok_a or new_ep is None:
            retry_fb = err_a
            continue

        enriched_stream = render_episode_stream(new_ep)
        enriched_text = "\n".join(enriched_stream)

        # Gate 1: Ironclad grounding rule
        ok_g, err_g = verify_ironclad_grounding(orig_stream, enriched_stream)
        if not ok_g:
            retry_fb = f"ironclad_grounding_failed:{err_g}"
            continue

        # Gate 2: Dual Python + JS parser validation on EVERY turn & EVERY segment
        ok_p, err_p, turns_checked = validate_episode_dual_dsl(enriched_stream, validator)
        if not ok_p:
            retry_fb = f"dual_dsl_failed:{err_p}"
            continue

        # Build enriched record preserving all provenance
        enriched_rec = dict(record)
        enriched_rec["text"] = enriched_text
        enriched_rec["stream"] = enriched_stream
        enriched_rec["turns_count"] = len(new_ep.turns)
        enriched_rec["think_count"] = meta_stats["thinks_count"]
        enriched_rec["think_omission_rate"] = round(
            1.0 - (meta_stats["thinks_count"] / max(1, len(new_ep.turns))), 3
        )
        enriched_rec["tokens_est"] = approx_tokens(enriched_text)
        enriched_rec["enriched_by"] = getattr(client, "model", "gemini-helium-medium")
        enriched_rec["enrichment_version"] = ENRICHMENT_VERSION
        enriched_rec["enrichment_meta"] = {
            **meta_stats,
            "turns_dual_verified": turns_checked,
            "ironclad_grounding_verified": True,
            "attempts_used": attempt + 1,
        }

        # Gate 3: Zero-leak decontamination
        dec = decontam.check_record(enriched_rec)
        if not dec["ok"]:
            retry_fb = f"decontamination_rejected:{dec['reasons'][:3]}"
            continue

        # Final atomic anti-cliché re-check + commit
        commit_ok = True
        for th in new_thinks:
            ok_c2, _, err_c2 = cliche_tracker.check_and_validate(th)
            if not ok_c2:
                retry_fb = f"concurrent_cliche_collision:{err_c2}"
                commit_ok = False
                break
        if not commit_ok:
            continue

        cliche_tracker.commit(new_thinks)
        return True, enriched_rec, "ok"

    return False, None, f"failed_after_{max_retries + 1}_attempts:{retry_fb}"


# ---------------------------------------------------------------------------
# 7. INPUT DISCOVERY, STRATIFIED SAMPLING & PARALLEL CHECKPOINTED RUNNER
# ---------------------------------------------------------------------------


def discover_input_files(explicit_inputs: Optional[Sequence[Path]] = None, root: Path = ROOT) -> List[Path]:
    """Discover `pro_human_m2x_episodes.jsonl` files from explicit paths/globs or default glob."""
    paths: List[Path] = []
    if explicit_inputs:
        for raw in explicit_inputs:
            s = str(raw)
            if any(ch in s for ch in "*?["):
                for match in sorted(glob.glob(s if Path(s).is_absolute() else str(root / s))):
                    p = Path(match)
                    if p.is_file():
                        paths.append(p)
            else:
                p = Path(s) if Path(s).is_absolute() else (root / s)
                if p.is_file():
                    paths.append(p)
                else:
                    raise FileNotFoundError(f"Input JSONL not found: {p}")
    else:
        for match in sorted(glob.glob(str(root / DEFAULT_INPUT_GLOB))):
            p = Path(match)
            if p.is_file():
                paths.append(p)
    # Deduplicate preserving order
    seen: Set[Path] = set()
    unique: List[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def load_jsonl_records(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                rid = str(obj.get("id") or "")
                if rid and rid in seen_ids:
                    continue
                if rid:
                    seen_ids.add(rid)
                rows.append(obj)
    return rows


def select_episodes_to_enrich(
    records: Sequence[Dict[str, Any]],
    *,
    limit: Optional[int] = None,
    sample_mode: str = "stratified",
    rng_seed: int = 20261220,
) -> List[Dict[str, Any]]:
    """Select episodes sequentially or stratified across `(category, lang)`."""
    if limit is None or limit <= 0 or limit >= len(records):
        return list(records)
    if sample_mode == "sequential":
        return list(records[:limit])

    # Stratified round-robin across categories (ensuring every category & language gets coverage!)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[str(r.get("category") or "unknown")].append(r)

    rng = random.Random(rng_seed)
    # Within each category, diversify by language and has_chat
    for cat in sorted(by_cat.keys()):
        bucket = by_cat[cat]
        rng.shuffle(bucket)
        # Interleave fr / en / mix inside each category
        by_lang: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in bucket:
            by_lang[str(rec.get("lang") or "fr")].append(rec)
        interleaved: List[Dict[str, Any]] = []
        lang_order = ["fr", "en", "mix"] + [k for k in sorted(by_lang) if k not in ("fr", "en", "mix")]
        while any(by_lang.values()):
            for lg in lang_order:
                if by_lang.get(lg):
                    interleaved.append(by_lang[lg].pop(0))
        by_cat[cat] = interleaved

    # Preferred category order so small limits (e.g. 10) hit all 6 human pivot families!
    cat_order = [
        "caving_iron_diamond",
        "early_progression",
        "house_building",
        "combat_survival",
        "death_recovery",
        "farming_ranching",
    ]
    cat_order.extend(c for c in sorted(by_cat.keys()) if c not in cat_order)

    selected: List[Dict[str, Any]] = []
    while len(selected) < limit and any(by_cat.values()):
        for cat in cat_order:
            if len(selected) >= limit:
                break
            if by_cat.get(cat):
                selected.append(by_cat[cat].pop(0))
    return selected


def run_enrichment(
    *,
    input_paths: Sequence[Path],
    out_dir: Path,
    model: str = "gemini-helium-medium",
    workers: int = 6,
    limit: Optional[int] = None,
    sample_mode: str = "stratified",
    resume: bool = True,
    max_retries: int = 3,
    timeout_s: float = 90.0,
    rng_seed: int = 20261220,
    backend: Optional[Any] = None,
    use_js_parser: bool = True,
) -> Dict[str, Any]:
    """Run parallel Helium cognitive enrichment with checkpointed resume and full audit."""
    if workers < 1 or workers > MAX_SAFE_WORKERS:
        raise ValueError(f"--workers must be in 1..{MAX_SAFE_WORKERS} (got {workers})")
    if backend is None:
        validate_helium_model(model)
    elif isinstance(backend, CommandCodeCliClient):
        validate_commandcode_model(model)
    elif isinstance(backend, OpenCodeCliClient):
        validate_opencode_model(model)
    elif isinstance(backend, CodexCliClient):
        validate_codex_model(model)
    else:
        validate_helium_model(model)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "pro_human_enriched_episodes.jsonl"
    ckpt_path = out_dir / "checkpoint.json"
    report_path = out_dir / "enrichment_report.json"

    t_start = time.monotonic()
    all_inputs = load_jsonl_records(input_paths)
    if not all_inputs:
        raise RuntimeError(f"No episodes found in inputs: {[str(p) for p in input_paths]}")

    orig_by_id: Dict[str, Dict[str, Any]] = {str(r["id"]): r for r in all_inputs if r.get("id")}
    selected = select_episodes_to_enrich(
        all_inputs, limit=limit, sample_mode=sample_mode, rng_seed=rng_seed
    )

    chat_corpus = load_chat_corpus_samples(ROOT)
    decontam = DecontaminationIndex(ROOT)
    validator = DualDslValidator(use_js=use_js_parser, root=ROOT)
    client = backend if backend is not None else AgyHeliumClient(model=model, timeout_s=timeout_s)

    expected_thinks = max(1, len(selected) * 4)
    cliche_tracker = ClicheTracker(expected_total_thinks=expected_thinks, max_share=0.005)

    existing_rows: List[Dict[str, Any]] = []
    done_ids: Set[str] = set()
    recent_thinks_lock = threading.Lock()
    recent_thinks_ring: List[str] = []

    if resume and out_jsonl.exists():
        existing_rows = load_jsonl_records([out_jsonl])
        for rec in existing_rows:
            rid = str(rec.get("id") or "")
            if rid:
                done_ids.add(rid)
            thinks = [
                ln[len("<think>"):].strip()
                for ln in str(rec.get("text") or "").splitlines()
                if ln.startswith("<think>")
            ]
            if thinks:
                cliche_tracker.commit(thinks)
                recent_thinks_ring.extend(normalize_think_phrase(t) for t in thinks)
    elif not resume:
        for p in (out_jsonl, ckpt_path):
            if p.exists():
                p.unlink()

    pending = [r for r in selected if str(r.get("id") or "") not in done_ids]

    def _get_recent_thinks() -> List[str]:
        with recent_thinks_lock:
            return list(recent_thinks_ring[-24:])

    io_lock = threading.Lock()
    accepted_count = len(existing_rows)
    newly_enriched = 0
    failed_count = 0
    reject_reasons: Counter[str] = Counter()

    def _save_checkpoint() -> None:
        ckpt = {
            "enrichment_version": ENRICHMENT_VERSION,
            "model": model,
            "input_files": [str(p) for p in input_paths],
            "target_episodes": len(selected),
            "completed_episodes": accepted_count,
            "newly_enriched": newly_enriched,
            "failed_episodes": failed_count,
            "reject_reasons": dict(reject_reasons.most_common()),
            "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        ckpt_path.write_text(json.dumps(ckpt, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        if pending:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {}
                for idx, rec in enumerate(pending):
                    ep_seed = rng_seed + int(
                        hashlib.blake2b(str(rec.get("id", idx)).encode("utf-8"), digest_size=4).hexdigest(),
                        16,
                    )
                    fut = pool.submit(
                        enrich_single_episode,
                        rec,
                        client,
                        validator,
                        decontam,
                        cliche_tracker,
                        chat_corpus,
                        rng_seed=ep_seed,
                        max_retries=max_retries,
                        recent_thinks_provider=_get_recent_thinks,
                    )
                    futs[fut] = rec

                for fut in as_completed(futs):
                    rec = futs[fut]
                    rid = str(rec.get("id") or "?")
                    try:
                        ok, enr_rec, reason = fut.result()
                    except Exception as exc:
                        ok, enr_rec, reason = False, None, f"worker_exception:{exc}"

                    if not ok or enr_rec is None:
                        with io_lock:
                            failed_count += 1
                            reject_reasons[reason.split(":", 1)[0]] += 1
                            _save_checkpoint()
                        print(f"[WARN] Failed {rid}: {reason}", flush=True)
                        continue

                    new_ths = [
                        normalize_think_phrase(ln[len("<think>"):].strip())
                        for ln in enr_rec["text"].splitlines()
                        if ln.startswith("<think>")
                    ]
                    with recent_thinks_lock:
                        recent_thinks_ring.extend(new_ths)

                    with io_lock:
                        with out_jsonl.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(enr_rec, ensure_ascii=False) + "\n")
                            fh.flush()
                        accepted_count += 1
                        newly_enriched += 1
                        _save_checkpoint()
                        dt_s = time.monotonic() - t_start
                        print(
                            f"[ENRICH] {accepted_count}/{len(selected)} done "
                            f"(id={rid}, cat={enr_rec['category']}, lang={enr_rec['lang']}, "
                            f"omit={enr_rec['think_omission_rate']:.2f}, {dt_s:.1f}s)",
                            flush=True,
                        )

        # ---------------- INDEPENDENT FINAL CORPUS AUDIT ----------------
        final_rows = load_jsonl_records([out_jsonl]) if out_jsonl.exists() else []
        grounding_failures = 0
        dsl_failures = 0
        bench_leaks = 0
        total_turns_audited = 0
        all_think_norms: Counter[str] = Counter()
        all_think_toks: List[int] = []
        say_before_act_violations = 0
        omit_rates: List[float] = []
        cat_counts: Counter[str] = Counter()
        lang_counts: Counter[str] = Counter()

        for rec in final_rows:
            rid = str(rec.get("id") or "")
            cat_counts[str(rec.get("category") or "unknown")] += 1
            lang_counts[str(rec.get("lang") or "unknown")] += 1
            omit_rates.append(float(rec.get("think_omission_rate", 0.0)))

            # 1. Ironclad grounding audit against original record
            orig = orig_by_id.get(rid)
            if orig is not None:
                ok_g, err_g = verify_ironclad_grounding(orig.get("stream") or orig.get("text"), rec["stream"])
                if not ok_g:
                    grounding_failures += 1
                    if "say_after_act" in err_g:
                        say_before_act_violations += 1

            # 2. Dual Python+JS DSL audit
            ok_p, _, t_cnt = validate_episode_dual_dsl(rec["stream"], validator)
            total_turns_audited += t_cnt
            if not ok_p:
                dsl_failures += 1

            # 3. Decontamination audit
            if not decontam.check_record(rec)["ok"]:
                bench_leaks += 1

            # 4. Think cliché & length audit
            for ln in str(rec.get("text") or "").splitlines():
                if ln.startswith("<think>"):
                    th_body = ln[len("<think>"):].strip()
                    all_think_norms[normalize_think_phrase(th_body)] += 1
                    all_think_toks.append(think_token_count(th_body))
    finally:
        validator.close()

    total_thinks = sum(all_think_norms.values())
    max_think_cnt = all_think_norms.most_common(1)[0][1] if all_think_norms else 0
    unique_thinks = len(all_think_norms)
    effective_cap = max(1, int(math.floor(total_thinks * 0.005)))
    cliche_cap_ok = max_think_cnt <= effective_cap
    max_share_pct = round(100.0 * max_think_cnt / max(1, total_thinks), 3) if total_thinks else 0.0
    unique_pct = round(100.0 * unique_thinks / max(1, total_thinks), 2) if total_thinks else 100.0

    elapsed_wall = time.monotonic() - t_start
    client_stats = client.stats(elapsed_wall) if hasattr(client, "stats") else {}

    report: Dict[str, Any] = {
        "pipeline": "omega_v7_1_pro_human_helium_enricher",
        "enrichment_version": ENRICHMENT_VERSION,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": model,
        "workers": workers,
        "elapsed_wall_s": round(elapsed_wall, 2),
        "input_files": [str(p) for p in input_paths],
        "episodes": {
            "total_available": len(all_inputs),
            "target_selected": len(selected),
            "final_enriched_count": len(final_rows),
            "newly_enriched_this_run": newly_enriched,
            "failed_this_run": failed_count,
            "reject_reasons": dict(reject_reasons.most_common()),
            "by_category": dict(cat_counts),
            "by_lang": dict(lang_counts),
        },
        "grounding_audit": {
            "ironclad_grounding_failures": grounding_failures,
            "say_before_act_violations": say_before_act_violations,
            "ironclad_grounding_pass_pct": round(
                100.0 * (len(final_rows) - grounding_failures) / max(1, len(final_rows)), 2
            ),
        },
        "parser_audit": {
            "turns_audited": total_turns_audited,
            "dsl_episode_failures": dsl_failures,
            "py_js_checks_total": validator.checks_total,
            "py_js_parity_mismatches": validator.parity_mismatches,
            "js_enabled": validator.use_js,
        },
        "decontamination_audit": {
            "bench_leaks": bench_leaks,
            "zero_leak_verified": bench_leaks == 0,
        },
        "cognitive_quality": {
            "avg_think_omission_rate": round(sum(omit_rates) / max(1, len(omit_rates)), 3),
            "min_think_omission_rate": round(min(omit_rates), 3) if omit_rates else 0.0,
            "max_think_omission_rate": round(max(omit_rates), 3) if omit_rates else 0.0,
            "total_thinks": total_thinks,
            "unique_normalized_thinks": unique_thinks,
            "unique_think_pct": unique_pct,
            "max_think_phrase_count": max_think_cnt,
            "max_think_phrase_share_pct": max_share_pct,
            "cliche_cap_limit": effective_cap,
            "cliche_cap_ok": cliche_cap_ok,
            "think_tokens_min": min(all_think_toks) if all_think_toks else 0,
            "think_tokens_max": max(all_think_toks) if all_think_toks else 0,
            "think_tokens_avg": round(sum(all_think_toks) / max(1, len(all_think_toks)), 2) if all_think_toks else 0.0,
            "top_think_phrases": [
                {"phrase": p, "count": c} for p, c in all_think_norms.most_common(5)
            ],
        },
        "agy_cli_stats": client_stats,
        "outputs": {
            "enriched_jsonl": str(out_jsonl),
            "checkpoint": str(ckpt_path),
            "report": str(report_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_checkpoint()
    return report


# ---------------------------------------------------------------------------
# 8. CLI ENTRYPOINT
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="M2X OMEGA v7.1 — Pro-Human Cognitive Enricher via Gemini Helium (agy CLI)"
    )
    ap.add_argument(
        "--input",
        nargs="+",
        type=Path,
        default=None,
        help=f"Input JSONL path(s) or glob(s) (default: {DEFAULT_INPUT_GLOB})",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "omega_v7" / "pro_human_enriched",
        help="Output directory for enriched JSONL, checkpoint, and report",
    )
    ap.add_argument(
        "--cli-backend",
        default="agy",
        choices=["agy", "commandcode", "codex", "opencode"],
        help="CLI backend: agy, commandcode, codex, or opencode (OpenCode Go w/ zero-tool agent & --session cache)",
    )
    ap.add_argument(
        "--model",
        default="gemini-helium-medium",
        help="Teacher model slug (validated per backend; NO OpenRouter)",
    )
    ap.add_argument(
        "--max-session-turns",
        type=int,
        default=18,
        help="For commandcode/opencode backends: reuse session up to N calls for high cache hit",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=6,
        help=f"Parallel agy workers (1..{MAX_SAFE_WORKERS}, default 6)",
    )
    ap.add_argument("--limit", type=int, default=None, help="Max episodes to enrich (e.g. 10 for smoke run)")
    ap.add_argument(
        "--sample-mode",
        choices=("stratified", "sequential"),
        default="stratified",
        help="How to sample when --limit is set (default: stratified across categories & languages)",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from existing enriched JSONL & checkpoint")
    ap.add_argument("--max-retries", type=int, default=3, help="Max Helium retry attempts per episode")
    ap.add_argument("--timeout", type=float, default=90.0, help="Per-call agy CLI timeout in seconds")
    ap.add_argument("--seed", type=int, default=20261220, help="Deterministic RNG seed")
    ap.add_argument("--no-js-parser", action="store_true", help="Disable Node parse.js cross-check")
    args = ap.parse_args(argv)

    input_files = discover_input_files(args.input, root=ROOT)
    if not input_files:
        print(f"[ERROR] No input files matched ({args.input or DEFAULT_INPUT_GLOB})", file=sys.stderr)
        return 1

    cli_backend = None
    if args.cli_backend == "commandcode":
        cli_backend = CommandCodeCliClient(
            model=args.model,
            max_session_turns=args.max_session_turns,
            timeout_s=args.timeout,
        )
    elif args.cli_backend == "opencode":
        cli_backend = OpenCodeCliClient(
            model=args.model,
            max_session_turns=args.max_session_turns,
            timeout_s=args.timeout,
        )
    elif args.cli_backend == "codex":
        cli_backend = CodexCliClient(model=args.model, timeout_s=args.timeout)

    try:
        report = run_enrichment(
            input_paths=input_files,
            out_dir=args.out_dir,
            model=args.model,
            workers=args.workers,
            limit=args.limit,
            sample_mode=args.sample_mode,
            resume=args.resume,
            max_retries=args.max_retries,
            timeout_s=args.timeout,
            rng_seed=args.seed,
            backend=cli_backend,
            use_js_parser=not args.no_js_parser,
        )
    finally:
        if cli_backend is not None and hasattr(cli_backend, "close"):
            cli_backend.close()
    print(json.dumps(report, indent=2, ensure_ascii=False))

    ok_all = (
        report["grounding_audit"]["ironclad_grounding_failures"] == 0
        and report["parser_audit"]["dsl_episode_failures"] == 0
        and report["parser_audit"]["py_js_parity_mismatches"] == 0
        and report["decontamination_audit"]["zero_leak_verified"]
        and report["cognitive_quality"]["cliche_cap_ok"]
    )
    if not ok_all:
        print("[ERROR] Final enrichment audit failed!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
