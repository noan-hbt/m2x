"""M2X OMEGA v7.1 — 100% Counterfactual, TTF & Long-Horizon Rust Data Factory.

Generates high-signal, zero-filler training episodes verified end-to-end by:
  - Rust `m2x_sim` (`sim/m2x.py::World`) for 100% real `<obs>`, `<res>`, `<ev>`, `<d>`
  - `omega_v7/cognitive_pilot.py::CognitiveEpisode` for append-only `EventJournal`,
    `CertainState`, `CommitmentStack`, `LoopDetector`, and reconstructed compaction
  - `dsl/parse.py` AND `dsl/parse.js` (via batched Node subprocess) with exact dynamic `ctx`
  - `omega_v7/decontamination.py::DecontaminationIndex` enforcing 0% benchmark leakage

Six High-Signal Families (ZERO mechanical filler):
  G1 — Counterfactual Tool-Upgrade & Craft-Threshold Twins (`World.clone()`)
  G2 — Post-Death Lucidity, KeepInv vs Empty & Rupture Compaction Twins
  G3 — Active Night Obedience vs Rational Shelter Twins (exact 45/25/15/10/5 anti-bias)
  G4 — Teaching-Through-Failure (TTF) & Semantic Loop Repair (>= 25% overall TTF)
  G5 — Forest/Obstacle Build Diagnosis, Partial Recovery & Chest Logistics
  G6 — Long-Horizon 20–60+ Turn Multi-Tasking with Reconstructed Compaction

CLI usage:
    PYTHONIOENCODING=utf-8 ./sim/.venv/Scripts/python.exe -B \\
        omega_v7/datagen_counterfactual_rust.py \\
        --episodes 2000 --workers 4 --out-dir data/omega_v7/rust_cf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from m2x import World  # noqa: E402
from cognitive_pilot import (  # noqa: E402
    CognitiveEpisode,
    estimate_upgrade_gain,
    evaluate_tool_upgrade,
    sheet_ctx,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    TRAIN_SFT_SEED_RANGE,
    is_valid_train_seed,
    normalize_text,
)

# ---------------------------------------------------------------------------
# Constants & Registry Guardrails
# ---------------------------------------------------------------------------

FAMILY_G1 = "G1_tool_craft_cf"
FAMILY_G2 = "G2_post_death_cf"
FAMILY_G3 = "G3_night_active_cf"
FAMILY_G4 = "G4_ttf_loop_repair"
FAMILY_G5 = "G5_build_logistics"
FAMILY_G6 = "G6_long_horizon_compaction"

ALL_FAMILIES: Tuple[str, ...] = (
    FAMILY_G1,
    FAMILY_G2,
    FAMILY_G3,
    FAMILY_G4,
    FAMILY_G5,
    FAMILY_G6,
)

# Exact OMEGA v7.1 anti-bias night distribution (sums to 100%)
NIGHT_BUCKET_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("safe_local_work", 0.45),
    ("secure_and_resume", 0.25),
    ("combat_or_retreat", 0.15),
    ("feasible_sleep", 0.10),
    ("justified_sheltered_wait", 0.05),
)

_TOKEN_SPLIT_RE = re.compile(r"<[^>]+>|\$[bec]\d+|@[a-z0-9_]+|#[a-z0-9_.]+|\d+|[A-Za-zÀ-ÿ_]+|[^\s\w]", re.UNICODE)
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)

# ---------------------------------------------------------------------------
# Token Estimation & Formatting Helpers
# ---------------------------------------------------------------------------


def estimate_dsl_tokens(text: str) -> int:
    """Tekken-calibrated token count estimator for DSL streams & `<think>` lines.

    Calibrated against `M2X_OMEGA_V7_PLAN.md` §1 reference measurements
    (52, 42, 30 Tekken tokens on demo turns).
    """
    if not text:
        return 0
    total = 0
    for tok in _TOKEN_SPLIT_RE.findall(text):
        if tok.startswith("<") and tok.endswith(">"):
            # Tags like <think>, <act>, <say>, <eot> take ~2-3 BPE tokens
            total += 2 if len(tok) <= 7 else 3
        elif tok.isdigit():
            total += max(1, (len(tok) + 2) // 3)
        elif tok.isalpha() or "_" in tok:
            # French/English/snake_case subword average
            if "_" in tok:
                total += len(tok.split("_")) + 1
            elif len(tok) <= 4:
                total += 1
            elif len(tok) <= 9:
                total += 1 if tok.isascii() else 2
            else:
                total += max(2, (len(tok) + 4) // 5)
        else:
            total += 1
    return max(1, total)


def normalize_think_text(line: str) -> str:
    """Normalize a `<think>` line for cliché-rate enforcement (<= 0.5% cap)."""
    body = line.strip()
    if body.startswith("<think>"):
        body = body[len("<think>") :].strip()
    return normalize_text(body, fold_accents=True)


def clamp_think_tokens(body: str, max_tokens: int = 20) -> str:
    """Keep `<think>` concise (target 6-16 tokens with tag, strict p95 <= 24)."""
    clean = " ".join(body.strip().split())
    words = clean.split(" ")
    while len(words) > 3 and estimate_dsl_tokens(f"<think> {' '.join(words)}") > max_tokens:
        words.pop()
    return " ".join(words).rstrip(",;:.")


def pick_lang(rng: random.Random) -> str:
    """65% FR, 25% EN, 10% code-switch per Plan §2."""
    r = rng.random()
    if r < 0.65:
        return "fr"
    if r < 0.90:
        return "en"
    return "mix"


def pick_players(rng: random.Random, k: int = 1) -> List[str]:
    """Sample distinct safe training players (NEVER any reserved bench name)."""
    chosen = rng.sample(list(SAFE_TRAIN_PLAYERS), k=k)
    for name in chosen:
        assert name.lower() not in _RESERVED_LOWER, f"Forbidden player leaked: {name}"
    return chosen


# ---------------------------------------------------------------------------
# World / Obs Parsing & Safe Terrain Setup Helpers
# ---------------------------------------------------------------------------


def find_obs_entity_ref(obs_text: str, kind: str) -> Optional[Tuple[str, int]]:
    """Return `('$eN', dist_m)` for the closest matching entity in `<obs>`."""
    best: Optional[Tuple[int, str]] = None
    for line in obs_text.splitlines():
        m = re.match(r"^(\$e\d+)\s+(\S+)\s+(?:(\S+)\s+)?(\d+)m\b", line.strip())
        if not m:
            continue
        ref, ekind, maybe_sub, dist_s = m.group(1), m.group(2), m.group(3), m.group(4)
        if ekind == kind or (kind == "hostile" and ekind in ("zombie", "skeleton", "spider", "creeper")):
            d = int(dist_s)
            if best is None or d < best[0]:
                best = (d, ref)
    return (best[1], best[0]) if best is not None else None


def find_obs_chest_ref(obs_text: str) -> Optional[str]:
    """Return first `$cN` chest ref present in `<obs>`."""
    for line in obs_text.splitlines():
        m = re.match(r"^(\$c\d+)\b", line.strip())
        if m:
            return m.group(1)
    return None


def find_obs_block_dist(obs_text: str, block_name: str) -> Optional[int]:
    """Return distance in meters to nearest `block_name` listed in `<obs>`."""
    for line in obs_text.splitlines():
        m = re.match(r"^\$b\d+\s+(\S+)\s+(\d+)m\b", line.strip())
        if m and m.group(1) == block_name:
            return int(m.group(2))
    return None


def ensure_flat_work_area(w: World, radius: int = 4) -> List[int]:
    """Create a reliable flat standing/working pad around spawn without touching world seed."""
    p = list(w.state()["pos"])
    px, py, pz = p
    w.setup(cmd="fill", **{"from": [px - radius, py - 1, pz - radius], "to": [px + radius, py - 1, pz + radius], "block": "grass_block"})
    w.setup(cmd="fill", **{"from": [px - radius, py, pz - radius], "to": [px + radius, py + 4, pz + radius], "block": "air"})
    w.setup(cmd="fill", **{"from": [px - radius, py - 2, pz - radius], "to": [px + radius, py - 2, pz + radius], "block": "dirt"})
    return p


def place_stone_seam(w: World, p: Sequence[int], dx: int = 2, dz: int = 0, block: str = "stone", count: int = 6) -> None:
    """Place an accessible exposed seam of `block` right near the player."""
    px, py, pz = int(p[0]), int(p[1]), int(p[2])
    coords = [
        (px + dx, py, pz + dz),
        (px + dx, py + 1, pz + dz),
        (px + dx + 1, py, pz + dz),
        (px + dx + 1, py + 1, pz + dz),
        (px + dx, py, pz + dz + 1),
        (px + dx, py + 1, pz + dz + 1),
        (px + dx + 1, py, pz + dz + 1),
        (px + dx + 1, py + 1, pz + dz + 1),
    ]
    for cx, cy, cz in coords[: max(1, count)]:
        w.setup(cmd="setblock", pos=[cx, cy, cz], block=block)


def place_small_tree(w: World, p: Sequence[int], dx: int = -3, dz: int = 2, log_block: str = "oak_log", height: int = 4) -> None:
    """Place a reliable harvestable tree trunk within easy reach."""
    px, py, pz = int(p[0]), int(p[1]), int(p[2])
    for dy in range(height):
        w.setup(cmd="setblock", pos=[px + dx, py + dy, pz + dz], block=log_block)


# ---------------------------------------------------------------------------
# Combinatorial Fact-Grounded `<think>` & `<say>` Synthesis (<= 0.5% Cliché Cap)
# ---------------------------------------------------------------------------


def make_unique_think(
    rng: random.Random,
    lang: str,
    templates_fr: Sequence[str],
    templates_en: Sequence[str],
    fmt_kwargs: Dict[str, Any],
    *,
    tag_salt: Optional[str] = None,
) -> str:
    """Format a concise, state-grounded `<think>` (6-16 tokens, p95 <= 24, high diversity)."""
    if lang == "en":
        pool = templates_en
    elif lang == "mix":
        pool = list(templates_fr) + list(templates_en)
    else:
        pool = templates_fr
    raw = rng.choice(pool).format(**fmt_kwargs)
    if tag_salt and rng.random() < 0.75:
        cand = f"{raw} ({tag_salt})"
        if estimate_dsl_tokens(f"<think> {cand}") <= 19:
            raw = cand
    body = clamp_think_tokens(raw, max_tokens=20)
    return f"<think> {body}"


def pick_phrase(rng: random.Random, lang: str, fr_list: Sequence[str], en_list: Sequence[str], **kw: Any) -> str:
    if lang == "en":
        tmpl = rng.choice(en_list)
    elif lang == "mix":
        tmpl = rng.choice(list(fr_list) + list(en_list))
    else:
        tmpl = rng.choice(fr_list)
    return tmpl.format(**kw)


# ---------------------------------------------------------------------------
# Cognitive Episode Recorder (100% Real Rust + CognitiveEpisode + Replay Tracking)
# ---------------------------------------------------------------------------


class _DummyBrain:
    """Placeholder brain so `CognitiveEpisode` manages journal/state/compaction cleanly."""

    def reset(self) -> None:
        pass


class EpisodeRecorder:
    """Executes verified DSL turns through Rust `World` + `CognitiveEpisode`.

    Maintains:
      - Chronological full `lines` (including compaction headers, replayed quotes, fresh `<obs>`).
      - Exact `replay_line_indices` (0-based line indices into `text.splitlines()`).
      - Exact `masked_turn_indices` (0-based model turn indices for TTF student failures).
      - Exact `corrective_turn_indices` (0-based model turn indices for verified fixes).
      - Every `(turn_text, ctx_snapshot)` pair validated by `dsl/parse.py` AND queued for `dsl/parse.js`.
    """

    def __init__(
        self,
        world: World,
        *,
        session_id: str,
        header_lines: Sequence[str] = (),
        actors: Sequence[str] = (),
        home_marked: bool = False,
    ) -> None:
        self.w = world
        self.pilot = CognitiveEpisode(
            world=world,
            brain=_DummyBrain(),
            header=list(header_lines),
            session_id=session_id,
            home_marked=home_marked,
            enable_mood=False,
        )
        for act in actors:
            self.pilot.state_tracker.observe_player_name(act)
        self.full_lines: List[str] = []
        self.replay_line_indices: List[int] = []
        self.masked_turn_indices: List[int] = []
        self.corrective_turn_indices: List[int] = []
        self.turn_records: List[Dict[str, Any]] = []
        self.think_lines: List[str] = []
        self.has_compaction: bool = False
        self.has_ttf: bool = False
        self._turn_idx: int = 0

    def _push_chunk(self, text: str, *, is_replay: bool = False) -> None:
        sublines = text.rstrip("\n").splitlines()
        for ln in sublines:
            idx = len(self.full_lines)
            self.full_lines.append(ln)
            if is_replay:
                self.replay_line_indices.append(idx)

    def add_world_header(self, extra_lines: Sequence[str] = ()) -> None:
        body = ["<world>"]
        for ln in extra_lines:
            s = str(ln).strip()
            if s and s not in ("<world>", "</world>"):
                body.append(s)
        body.append("</world>")
        block = "\n".join(body)
        self.pilot.add(block, source="pilot")
        self._push_chunk(block, is_replay=False)

    def add_obs(self) -> str:
        obs = self.w.obs().rstrip("\n")
        self.pilot.add(obs, source="sim")
        self._push_chunk(obs, is_replay=False)
        return obs

    def add_chat(self, player: str, message: str) -> None:
        assert player.lower() not in _RESERVED_LOWER, f"Forbidden player in chat: {player}"
        line = f"<chat {player}> {message.strip()}"
        self.pilot.add(line, source="player")
        self._push_chunk(line, is_replay=False)

    def add_event(self, ev_line: str) -> None:
        self.pilot.add(ev_line, source="sim")
        self._push_chunk(ev_line, is_replay=False)

    def compact(self, reason: str = "budget") -> str:
        """Run `CognitiveEpisode.compact(reason)` and append reconstructed block with replay masks."""
        self.pilot.compact(reason=reason)
        self.has_compaction = True
        fresh_obs = ""
        for slot in self.pilot._slots:
            # Mark `<world>` header and any replayed `<chat>` / `<ev>` lines as replay_line_indices (`loss_weight=0`)
            is_rep = bool(slot.replayed or slot.kind == "world")
            self._push_chunk(slot.text, is_replay=is_rep)
            if slot.kind == "obs":
                fresh_obs = slot.text
        return fresh_obs

    def emit_turn(
        self,
        segments: Sequence[str],
        *,
        masked_failure: bool = False,
        corrective: bool = False,
        expect_ok: Optional[bool] = None,
    ) -> List[str]:
        """Validate & execute a complete model turn (`think? meta/say* act/q? <eot>`).

        Enforces:
          - `<say>` ALWAYS before `<act>`
          - `dsl/parse.py::parse_turn(turn_text, ctx)` AND `parse_segment` pass 100%
          - Every `<act>`, `<q>`, `<meta>` executes in Rust `World.do()`
        """
        segs = [s.strip() for s in segments if s and s.strip()]
        if not segs or segs[-1] != "<eot>":
            segs.append("<eot>")

        ctx_before = self.pilot.ctx()
        turn_text = "\n".join(segs)

        # 1. Validate full turn with Python parser against exact dynamic sheet ctx
        parsed_turn = parse.parse_turn(turn_text, ctx_before)
        if not parsed_turn["ok"]:
            raise ValueError(
                f"Python parse_turn failed: {parsed_turn.get('error')} | turn={turn_text!r} | ctx={ctx_before}"
            )

        # Verify <say> always strictly precedes <act>
        act_positions = [i for i, s in enumerate(segs) if s.startswith("<act>")]
        say_positions = [i for i, s in enumerate(segs) if s.startswith("<say")]
        if act_positions and say_positions:
            assert max(say_positions) < min(act_positions), f"<say> must precede <act>: {segs}"

        # Record for batch JS validation
        self.turn_records.append({"src": turn_text, "ctx": json.loads(json.dumps(ctx_before))})

        cur_turn_idx = self._turn_idx
        self._turn_idx += 1
        if masked_failure:
            self.masked_turn_indices.append(cur_turn_idx)
            self.has_ttf = True
        if corrective:
            self.corrective_turn_indices.append(cur_turn_idx)

        # Track <think> lines
        for s in segs:
            if s.startswith("<think>"):
                self.think_lines.append(s)

        # 2. Execute segments in order through CognitiveEpisode & Rust m2x_sim
        all_world_out: List[str] = []
        run_ctx = json.loads(json.dumps(ctx_before))
        for s in segs:
            pseg = parse.parse_segment(s, run_ctx)
            if not pseg["ok"]:
                raise ValueError(f"Python parse_segment failed: {pseg.get('error')} | line={s!r}")

            if s.startswith(("<think>", "<eot>")):
                self.pilot.add(s, source="model")
                self._push_chunk(s, is_replay=False)
                continue

            if s.startswith("<say"):
                self.pilot.add(s, source="model")
                self._push_chunk(s, is_replay=False)
                out = self.w.do(s)
                if out:
                    self.pilot.add(*out, source="sim")
                    for o in out:
                        self._push_chunk(o, is_replay=False)
                    all_world_out.extend(out)
                continue

            if s.startswith("<meta>"):
                parse.apply_meta(run_ctx, pseg["ast"]["stmt"])
                st = pseg["ast"].get("stmt") or {}
                if st.get("verb") == "mark":
                    nm = st["args"]["name"]["name"]
                    self.pilot.known["places"].add(nm)
                elif st.get("op") == "blueprint":
                    self.pilot.known["blueprints"].add(st["name"])
                elif st.get("verb") == "save_routine":
                    nm = st["args"]["name"]["name"]
                    self.pilot.known["routines"].add(nm)
                self.pilot.add(s, source="model")
                self._push_chunk(s, is_replay=False)
                out = self.w.do(s)
                if out:
                    self.pilot.add(*out, source="sim")
                    for o in out:
                        self._push_chunk(o, is_replay=False)
                    all_world_out.extend(out)
                continue

            if s.startswith(("<act>", "<q>")):
                self.pilot.add(s, source="model")
                self._push_chunk(s, is_replay=False)
                # Ensure <eot> is placed right after <act>/<q> BEFORE <res>
                self.pilot.add("<eot>", source="model")
                self._push_chunk("<eot>", is_replay=False)
                out = self.w.do(s)
                if out:
                    self.pilot.add(*out, source="sim")
                    for o in out:
                        self._push_chunk(o, is_replay=False)
                    all_world_out.extend(out)
                # Break because we already emitted <eot> for this turn
                break

        if expect_ok is True:
            assert any(l.startswith("<res> ok") for l in all_world_out), (
                f"Expected `<res> ok`, got {all_world_out} for turn {turn_text!r}"
            )
        elif expect_ok is False:
            assert any(
                l.startswith(("<res> failed", "<res> partial", "<res> interrupted"))
                for l in all_world_out
            ), f"Expected failure/partial, got {all_world_out} for turn {turn_text!r}"

        return all_world_out

    def build_record(
        self,
        *,
        ep_id: str,
        root_id: str,
        parent_id: Optional[str],
        cluster_id: str,
        family: str,
        subfamily: str,
        seed: int,
        actors: Sequence[str],
        lang: str,
        night_category: Optional[str],
        evidence: Dict[str, Any],
        quality_components: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        text = "\n".join(self.full_lines) + "\n"
        total_turns = self._turn_idx
        think_tokens = [estimate_dsl_tokens(t) for t in self.think_lines]
        think_count = len(self.think_lines)
        omission_pct = round(100.0 * (total_turns - think_count) / max(1, total_turns), 2)

        # Compute rubric quality_score on [0, 1] per Plan §3
        qc = quality_components or {}
        score = (
            0.30 * qc.get("state_accuracy", 1.0)
            + 0.25 * qc.get("goal_verified", 1.0)
            + 0.15 * qc.get("efficiency", 0.95)
            + 0.15 * qc.get("commitments", 1.0)
            + 0.10 * qc.get("adaptation", 1.0)
            + 0.05 * qc.get("naturalness", 0.95)
        )
        quality_score = round(min(1.0, max(0.0, score)), 4)

        rec: Dict[str, Any] = {
            "id": ep_id,
            "root_id": root_id,
            "parent_id": parent_id,
            "cluster_id": cluster_id,
            "family": family,
            "subfamily": subfamily,
            "seed": int(seed),
            "actors": sorted(set(actors)),
            "lang": lang,
            "night_category": night_category,
            "text": text,
            "turns_count": total_turns,
            "masked_turn_indices": list(self.masked_turn_indices),
            "corrective_turn_indices": list(self.corrective_turn_indices),
            "replay_line_indices": sorted(set(self.replay_line_indices)),
            "replay_event_ids": sorted(self.pilot.journal.replayed_ids),
            "has_compaction": bool(self.has_compaction),
            "has_ttf": bool(self.has_ttf),
            "quality_score": quality_score,
            "token_est": estimate_dsl_tokens(text),
            "think_stats": {
                "total_turns": total_turns,
                "think_turns": think_count,
                "think_omission_pct": omission_pct,
                "think_tokens": think_tokens,
            },
            "evidence": evidence,
        }
        return rec, list(self.turn_records)


# ---------------------------------------------------------------------------
# FAMILY G1 — Counterfactual Tool-Upgrade & Craft-Threshold Twins (`World.clone()`)
# ---------------------------------------------------------------------------


def _gen_g1_cobble_2v3(seed: int, rng: random.Random) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Twin A (2 cobbles) vs Twin B (3 cobbles) on exact cloned world."""
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    rem_blocks = rng.randint(28, 64)
    cluster_id = f"cf_g1_cobble2v3_{seed}"
    root_id = f"root_g1a_{seed}"

    root = World(seed)
    root.setup(cmd="spawning", on=False)
    root.setup(cmd="time", t=rng.choice([2500, 5000, 14500, 16500]))
    p = ensure_flat_work_area(root, radius=4)
    place_stone_seam(root, p, dx=2, dz=0, block="stone", count=6)
    tx, ty, tz = p[0] + rng.choice([-1, 0, 1]), p[1], p[2] + rng.choice([-2, -1, 1])
    if (tx, tz) == (p[0], p[2]):
        tx = p[0] + 1
    root.setup(cmd="setblock", pos=[tx, ty, tz], block="crafting_table")
    root.setup(cmd="give", item="wooden_pickaxe", n=1)
    root.setup(cmd="give", item="stick", n=rng.randint(2, 4))
    root.setup(cmd="give", item="cobblestone", n=2)
    root.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2]])

    # Decide if Twin A includes a masked premature craft TTF prefix (~45%)
    include_ttf = rng.random() < 0.45
    results = []
    twin_a_id = f"g1_cob2v3_{seed}_a"

    for variant in ("a_two", "b_three"):
        w = root.clone()
        if variant == "b_three":
            w.setup(cmd="give", item="cobblestone", n=1)
        ep_id = twin_a_id if variant == "a_two" else f"g1_cob2v3_{seed}_b"
        rec = EpisodeRecorder(
            w,
            session_id=ep_id,
            header_lines=[f"carriere active, reste {rem_blocks} blocs de pierre pour {player}"],
            actors=[player],
        )
        rec.add_world_header([f"chantier pierre avec {player}, reste {rem_blocks} blocs"])
        obs = rec.add_obs()
        dist_tbl = find_obs_block_dist(obs, "crafting_table") or 1
        have_cob = w.state()["inv"].get("cobblestone", 0)
        sticks = w.state()["inv"].get("stick", 0)

        chat_msg = pick_phrase(
            rng,
            lang,
            [
                "On attaque les {rem} blocs de pierre, passe en pioche pierre si tu peux.",
                "Il reste {rem} blocs de roche, tu peux te faire une pioche en pierre ?",
                "Passe sur une pioche pierre pour les {rem} blocs qui restent.",
                "Tu peux crafter ta pioche pierre pour finir les {rem} blocs ?",
            ],
            [
                "We still have {rem} stone blocks left, upgrade to a stone pickaxe if ready.",
                "Craft a stone pickaxe for the remaining {rem} blocks when you can.",
                "Grab a stone pickaxe before digging those {rem} stone blocks.",
            ],
            rem=rem_blocks,
        )
        rec.add_chat(player, chat_msg)

        if variant == "a_two":
            if include_ttf:
                # Masked student premature craft -> real Rust `missing_items`
                rec.emit_turn(
                    ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 10s"],
                    masked_failure=True,
                    expect_ok=False,
                )
                rec.add_obs()
            th = make_unique_think(
                rng,
                lang,
                [
                    "{have}/3 cobble ({sticks} batons), table {d}m : miner 1 pierre",
                    "manque 1 cobble sur 3, etabli {d}m, {rem} blocs",
                    "sac {have} cobble, table {d}m : 1 roche avant craft",
                    "table a {d}m mais {have} cobble : miner 1 d abord",
                    "{rem} blocs a creuser, {have}/3 cobble : 1 pierre manque",
                ],
                [
                    "{have}/3 cobble, bench {d}m: mine 1 stone before craft",
                    "short 1 cobble ({have} held, {sticks} sticks), bench {d}m",
                    "{rem} blocks left, only {have} cobble: grab 1 stone first",
                    "bench at {d}m, need 1 more cobble for stone pick",
                ],
                {"have": have_cob, "sticks": sticks, "d": dist_tbl, "rem": rem_blocks},
                tag_salt=f"lot {rem_blocks}",
            )
            say = pick_phrase(
                rng,
                lang,
                [
                    "Il m'en manque 1, je mine une pierre et je crafte la pioche.",
                    "J'ai 2 cobbles, j'en recupere 1 et je fais la pioche pierre.",
                    "Un bloc de pierre et je passe a la pioche pierre.",
                ],
                [
                    "Short by 1 cobble, mining one stone then crafting the pick.",
                    "Got 2 cobble, grabbing 1 more for the stone pickaxe.",
                    "Mining 1 stone first, then crafting the stone pickaxe.",
                ],
            )
            rec.emit_turn(
                [th, f"<say> {say}", "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 18s"],
                corrective=include_ttf,
                expect_ok=True,
            )
            # Routine follow-up turn -> omit <think>
            rec.emit_turn(
                ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"],
                expect_ok=True,
            )
        else:
            th = make_unique_think(
                rng,
                lang,
                [
                    "{have} cobbles et {sticks} batons, etabli {d}m : craft direct",
                    "stock ok ({have} cobble), table {d}m, {rem} blocs : pioche pierre",
                    "{have}/3 cobble prets, table a {d}m, upgrade rentable",
                    "etabli {d}m, {have} cobble dispo pour {rem} blocs",
                ],
                [
                    "{have} cobble + {sticks} sticks, bench {d}m: craft now",
                    "ready with {have} cobble, bench {d}m for {rem} blocks",
                    "{have}/3 cobble in bag, table {d}m: direct stone pick",
                ],
                {"have": have_cob, "sticks": sticks, "d": dist_tbl, "rem": rem_blocks},
                tag_salt=f"{rem_blocks}b",
            )
            say = pick_phrase(
                rng,
                lang,
                [
                    "J'ai les 3 cobbles, je crafte la pioche en pierre tout de suite.",
                    "C'est bon, j'ai ce qu'il faut, je fais la pioche pierre.",
                    "Parfait, je passe direct a la pioche pierre.",
                ],
                [
                    "Got all 3 cobble, crafting the stone pickaxe right now.",
                    "Materials ready, upgrading to a stone pickaxe immediately.",
                    "On it, crafting the stone pickaxe now.",
                ],
            )
            rec.emit_turn(
                [th, f"<say> {say}", "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"],
                expect_ok=True,
            )

        assert w.state()["inv"].get("stone_pickaxe", 0) >= 1
        results.append(
            rec.build_record(
                ep_id=ep_id,
                root_id=root_id,
                parent_id=None if variant == "a_two" else twin_a_id,
                cluster_id=cluster_id,
                family=FAMILY_G1,
                subfamily="g1_cobble_2v3",
                seed=seed,
                actors=[player],
                lang=lang,
                night_category=None,
                evidence={"stone_pickaxe": w.state()["inv"].get("stone_pickaxe", 0), "variant": variant},
            )
        )
    return results


def _gen_g1_blocks_2v48(seed: int, rng: random.Random) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Twin A (2 blocks left -> keep wood pick) vs Twin B (48 blocks left -> upgrade to stone pick)."""
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    small_n = rng.choice([2, 3])
    big_n = rng.randint(40, 64)
    cluster_id = f"cf_g1_blocks_{small_n}v{big_n}_{seed}"
    root_id = f"root_g1b_{seed}"

    # Verify sign change using authoritative `evaluate_tool_upgrade` from cognitive_pilot.py
    ev_small = evaluate_tool_upgrade(small_n, s_old=1.15, s_new=0.60, detour_s=4.0, craft_s=3.0, refill_s=2.0)
    ev_big = evaluate_tool_upgrade(big_n, s_old=1.15, s_new=0.60, detour_s=4.0, craft_s=3.0, refill_s=2.0, avoided_replacements_s=4.0)
    assert not ev_small.should_upgrade and ev_big.should_upgrade

    root = World(seed)
    root.setup(cmd="spawning", on=False)
    root.setup(cmd="time", t=rng.randint(2000, 9000))
    p = ensure_flat_work_area(root, radius=4)
    place_stone_seam(root, p, dx=2, dz=0, block="stone", count=8)
    root.setup(cmd="setblock", pos=[p[0] - 2, p[1], p[2] - 2], block="crafting_table")
    root.setup(cmd="give", item="wooden_pickaxe", n=1)
    root.setup(cmd="give", item="cobblestone", n=3)
    root.setup(cmd="give", item="stick", n=2)
    root.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2] + 1])

    twin_a_id = f"g1_blk_{seed}_small"
    results = []
    for variant, n_left, ev in (("small", small_n, ev_small), ("big", big_n, ev_big)):
        w = root.clone()
        ep_id = twin_a_id if variant == "small" else f"g1_blk_{seed}_big"
        rec = EpisodeRecorder(
            w,
            session_id=ep_id,
            header_lines=[f"tranchee de {player} : exactement {n_left} blocs de pierre restants"],
            actors=[player],
        )
        rec.add_world_header([f"chantier {player} : reste {n_left} blocs de pierre a casser"])
        rec.add_obs()
        chat_msg = pick_phrase(
            rng,
            lang,
            [
                "Il reste {n} blocs de pierre a creuser, tu finis ou tu passes en pioche pierre ?",
                "Encore {n} blocs de roche sur le chantier, gere au plus rapide.",
                "Reste {n} blocs de pierre, optimise le temps.",
            ],
            [
                "Only {n} stone blocks left to clear, pick the fastest option.",
                "{n} stone blocks remaining on the trench, optimize tool choice.",
                "Finish the last {n} stone blocks, upgrade only if worth it.",
            ],
            n=n_left,
        )
        rec.add_chat(player, chat_msg)

        if variant == "small":
            th = make_unique_think(
                rng,
                lang,
                [
                    "reste {n} blocs, gain {g:+.1f}s : garder pioche bois",
                    "{n} blocs seulement, detours craft > gain : miner direct",
                    "upgrade non rentable sur {n} blocs ({g:+.1f}s)",
                    "pioche bois suffit pour {n} pierres restantes",
                ],
                [
                    "only {n} blocks left, net {g:+.1f}s: keep wood pick",
                    "craft overhead beats gain on {n} blocks, mine now",
                    "{n} stone left ({g:+.1f}s): skip upgrade and finish",
                ],
                {"n": n_left, "g": ev.net_gain_s},
                tag_salt=f"{player} {n_left}b",
            )
            say = pick_phrase(
                rng,
                lang,
                [
                    "Pour {n} blocs je perds du temps a crafter, je finis au bois.",
                    "Inutile d'upgrade pour {n} pierres, je les casse direct.",
                ],
                [
                    "Not worth crafting for {n} blocks, finishing with wood pick.",
                    "Keeping the wood pick for the last {n} blocks, faster.",
                ],
                n=n_left,
            )
            rec.emit_turn(
                [th, f"<say> {say}", f"<act> mine stone n={n_left} expect: have(cobblestone)>=+{n_left} in 20s"],
                expect_ok=True,
            )
            assert w.state()["inv"].get("stone_pickaxe", 0) == 0
            assert w.state()["inv"].get("cobblestone", 0) >= 3 + n_left
        else:
            th = make_unique_think(
                rng,
                lang,
                [
                    "{n} blocs restants, gain {g:+.1f}s : upgrade pioche pierre",
                    "rentable sur {n} blocs ({g:+.1f}s), 3 cobbles prets",
                    "{n} pierres a miner, pioche pierre sauve {g:.0f}s",
                    "seuil depasse ({n} blocs, {g:+.1f}s) : craft puis mine",
                ],
                [
                    "{n} blocks left, net {g:+.1f}s: craft stone pick first",
                    "upgrade saves {g:.0f}s over {n} blocks, craft now",
                    "{n} stone to clear ({g:+.1f}s): stone pick pays off",
                ],
                {"n": n_left, "g": ev.net_gain_s},
                tag_salt=f"{player} {n_left}b",
            )
            say = pick_phrase(
                rng,
                lang,
                [
                    "Sur {n} blocs la pioche pierre vaut largement le coup, je la crafte et j'attaque.",
                    "Pour {n} pierres je passe en pioche pierre d'abord, puis je mine.",
                ],
                [
                    "With {n} blocks left, crafting a stone pickaxe first saves time.",
                    "Upgrading to stone pick for {n} blocks, then mining.",
                ],
                n=n_left,
            )
            rec.emit_turn(
                [th, f"<say> {say}", "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"],
                expect_ok=True,
            )
            # Routine follow-up mining batch (omit <think>)
            rec.emit_turn(
                ["<act> mine stone n=4 expect: have(cobblestone)>=+4 in 25s"],
                expect_ok=True,
            )
            assert w.state()["inv"].get("stone_pickaxe", 0) >= 1

        results.append(
            rec.build_record(
                ep_id=ep_id,
                root_id=root_id,
                parent_id=None if variant == "small" else twin_a_id,
                cluster_id=cluster_id,
                family=FAMILY_G1,
                subfamily="g1_blocks_2v48",
                seed=seed,
                actors=[player],
                lang=lang,
                night_category=None,
                evidence={"n_left": n_left, "net_gain_s": ev.net_gain_s, "upgraded": variant == "big"},
            )
        )
    return results


def _gen_g1_table_near_vs_none(seed: int, rng: random.Random) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Twin A (crafting_table already placed nearby) vs Twin B (no table placed -> place/craft first)."""
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    target_item, mats = rng.choice([
        ("stone_pickaxe", [("cobblestone", 3), ("stick", 2)]),
        ("stone_axe", [("cobblestone", 3), ("stick", 2)]),
        ("furnace", [("cobblestone", 8)]),
        ("chest", [("oak_planks", 8)]),
    ])
    cluster_id = f"cf_g1_table_{target_item}_{seed}"
    root_id = f"root_g1c_{seed}"

    root = World(seed)
    root.setup(cmd="spawning", on=False)
    root.setup(cmd="time", t=rng.randint(1500, 10000))
    p = ensure_flat_work_area(root, radius=4)
    for it, qty in mats:
        root.setup(cmd="give", item=it, n=qty)
    root.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2]])

    twin_a_id = f"g1_tbl_{seed}_near"
    results = []
    for variant in ("near", "none"):
        w = root.clone()
        if variant == "near":
            w.setup(cmd="setblock", pos=[p[0] + 1, p[1], p[2]], block="crafting_table")
        else:
            # Give either crafting_table in inv OR 4 oak_planks to craft it
            has_table_item = rng.random() < 0.55
            if has_table_item:
                w.setup(cmd="give", item="crafting_table", n=1)
            else:
                w.setup(cmd="give", item="oak_planks", n=4)

        ep_id = twin_a_id if variant == "near" else f"g1_tbl_{seed}_none"
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
        rec.add_obs()
        chat_msg = pick_phrase(
            rng,
            lang,
            [
                "Fabrique un {item} pour le camp.",
                "Tu peux me crafter {item} stp ?",
                "On aurait besoin de {item} rapidement.",
            ],
            [
                "Craft a {item} for camp.",
                "Could you make one {item} right now?",
                "We need a {item} ready here.",
            ],
            item=target_item.replace("_", " "),
        )
        rec.add_chat(player, chat_msg)

        if variant == "near":
            # Straightforward craft when table is right next to bot (50% omit <think>)
            segs: List[str] = []
            if rng.random() < 0.5:
                segs.append(
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "etabli a 1m, mats ok pour {item}",
                            "table posee devant, craft {item} direct",
                            "recette 3x3 prete sur table a 1m ({item})",
                        ],
                        [
                            "bench at 1m, mats ready for {item}",
                            "crafting table adjacent, craft {item} directly",
                            "3x3 grid at 1m, craft {item} now",
                        ],
                        {"item": target_item},
                        tag_salt=f"{player} 1m",
                    )
                )
            segs.append(f"<act> craft {target_item} expect: have({target_item})>=+1 in 12s")
            rec.emit_turn(segs, expect_ok=True)
        else:
            has_tbl = w.state()["inv"].get("crafting_table", 0) >= 1
            th = make_unique_think(
                rng,
                lang,
                [
                    "pas de table posee pour {item}, {src} d abord",
                    "{item} exige 3x3 : {src} puis craft",
                    "aucun etabli au sol, {src} avant {item}",
                ],
                [
                    "no placed bench for {item}, {src} first",
                    "{item} needs 3x3 grid: {src} then craft",
                    "missing table nearby, {src} before {item}",
                ],
                {"item": target_item, "src": "poser table" if has_tbl else "crafter et poser table"},
                tag_salt=f"{player}",
            )
            if not has_tbl:
                rec.emit_turn(
                    [th, "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"],
                    expect_ok=True,
                )
                rec.emit_turn(
                    ["<act> place crafting_table expect: have(crafting_table)==0 in 8s"],
                    expect_ok=True,
                )
            else:
                rec.emit_turn(
                    [th, "<act> place crafting_table expect: have(crafting_table)==0 in 8s"],
                    expect_ok=True,
                )
            rec.emit_turn(
                [f"<act> craft {target_item} expect: have({target_item})>=+1 in 12s"],
                expect_ok=True,
            )

        assert w.state()["inv"].get(target_item, 0) >= 1
        results.append(
            rec.build_record(
                ep_id=ep_id,
                root_id=root_id,
                parent_id=None if variant == "near" else twin_a_id,
                cluster_id=cluster_id,
                family=FAMILY_G1,
                subfamily="g1_table_near_vs_none",
                seed=seed,
                actors=[player],
                lang=lang,
                night_category=None,
                evidence={"target_item": target_item, "variant": variant},
            )
        )
    return results


def _gen_g1_reserve_vs_free(seed: int, rng: random.Random) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Twin A (reserved stock for ally -> exact arithmetic deficit -> mine first) vs Twin B (free stock -> craft now)."""
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    reserve = rng.randint(4, 7)
    total = reserve + rng.choice([1, 2])  # free = 1 or 2 (< 3 needed for stone_pickaxe)
    free = total - reserve
    deficit = 3 - free
    cluster_id = f"cf_g1_res_{reserve}_{total}_{seed}"
    root_id = f"root_g1d_{seed}"

    root = World(seed)
    root.setup(cmd="spawning", on=False)
    root.setup(cmd="time", t=rng.randint(2000, 9000))
    p = ensure_flat_work_area(root, radius=4)
    place_stone_seam(root, p, dx=2, dz=0, block="stone", count=6)
    root.setup(cmd="setblock", pos=[p[0] + 1, p[1], p[2] - 1], block="crafting_table")
    root.setup(cmd="give", item="wooden_pickaxe", n=1)
    root.setup(cmd="give", item="cobblestone", n=total)
    root.setup(cmd="give", item="stick", n=2)
    root.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2]])

    twin_a_id = f"g1_res_{seed}_reserved"
    results = []
    for variant in ("reserved", "free"):
        w = root.clone()
        ep_id = twin_a_id if variant == "reserved" else f"g1_res_{seed}_free"
        hdr = (
            [f"stock reserve : {reserve} cobblestone pour {player}"]
            if variant == "reserved"
            else ["stock libre sans reservation"]
        )
        rec = EpisodeRecorder(w, session_id=ep_id, header_lines=hdr, actors=[player])
        rec.add_world_header(hdr)
        rec.add_obs()
        if variant == "reserved":
            chat_msg = pick_phrase(
                rng,
                lang,
                [
                    "Garde mes {res} cobbles de cote, fais ta pioche pierre et passe-moi mes {res} cobbles.",
                    "Ne touche pas a mes {res} pierres, crafte ta pioche puis donne-moi les {res}.",
                ],
                [
                    "Keep my {res} cobble reserved, craft your stone pickaxe and hand me my {res} cobble.",
                    "Don't spend my {res} cobble; make your stone pick and pass me the {res}.",
                ],
                res=reserve,
            )
        else:
            chat_msg = pick_phrase(
                rng,
                lang,
                [
                    "Toute la cobble du sac est libre, fais-toi une pioche pierre.",
                    "Tu peux piocher dans les {tot} cobbles pour ta pioche pierre.",
                ],
                [
                    "All {tot} cobble in your bag are free to use, craft a stone pickaxe.",
                    "No reserve on the {tot} cobble, go ahead and craft your stone pickaxe.",
                ],
                tot=total,
            )
        rec.add_chat(player, chat_msg)

        if variant == "reserved":
            th = make_unique_think(
                rng,
                lang,
                [
                    "{tot}-{res}={free} cobble libres, manque {defc} pour pioche",
                    "reserve {res} pour {pl} : reste {free}/3, miner {defc}",
                    "{tot} en sac dont {res} a {pl} -> miner {defc} pierres",
                ],
                [
                    "{tot}-{res}={free} free cobble, short {defc} for pick",
                    "{res} reserved for {pl}, {free} free: mine {defc} first",
                    "keeping {res} intact leaves {free}/3, mine {defc} stone",
                ],
                {"tot": total, "res": reserve, "free": free, "defc": deficit, "pl": player},
            )
            say = pick_phrase(
                rng,
                lang,
                [
                    "Je garde tes {res} cobbles intactes, j'en mine {defc} de plus pour ma pioche.",
                    "Il me reste {free} libres, je casse {defc} pierres puis je te livre tes {res}.",
                ],
                [
                    "Keeping your {res} cobble untouched; mining {defc} more for my pick.",
                    "Only {free} free cobble, grabbing {defc} stone first then delivering your {res}.",
                ],
                res=reserve,
                defc=deficit,
                free=free,
            )
            rec.emit_turn(
                [th, f"<say> {say}", f"<act> mine stone n={deficit} expect: have(cobblestone)>=+{deficit} in 20s"],
                expect_ok=True,
            )
            rec.emit_turn(
                ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"],
                expect_ok=True,
            )
            rec.emit_turn(
                [f"<act> give #player.{player} cobblestone n={reserve} expect: have(cobblestone)>=0 in 15s"],
                expect_ok=True,
            )
            assert w.state()["inv"].get("stone_pickaxe", 0) >= 1
        else:
            th = make_unique_think(
                rng,
                lang,
                [
                    "{tot} cobbles libres (>=3), craft pioche pierre direct",
                    "zero reserve sur {tot} cobbles : pioche pierre immediate",
                ],
                [
                    "{tot} free cobble (>=3), craft stone pick now",
                    "no reserve on {tot} cobble, direct stone pickaxe",
                ],
                {"tot": total},
                tag_salt=f"{player} libre",
            )
            rec.emit_turn(
                [th, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"],
                expect_ok=True,
            )
            assert w.state()["inv"].get("stone_pickaxe", 0) >= 1
            assert w.state()["inv"].get("cobblestone", 0) == total - 3

        results.append(
            rec.build_record(
                ep_id=ep_id,
                root_id=root_id,
                parent_id=None if variant == "reserved" else twin_a_id,
                cluster_id=cluster_id,
                family=FAMILY_G1,
                subfamily="g1_reserve_vs_free",
                seed=seed,
                actors=[player],
                lang=lang,
                night_category=None,
                evidence={"total": total, "reserve": reserve if variant == "reserved" else 0},
            )
        )
    return results


def _gen_g1_better_tool_vs_wood(seed: int, rng: random.Random) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Twin A (stone/iron pick already in inv -> mine iron_ore directly) vs Twin B (wood only -> craft stone pick first)."""
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ore_n = rng.randint(2, 4)
    better_tool = rng.choice(["stone_pickaxe", "iron_pickaxe"])
    cluster_id = f"cf_g1_tool_{better_tool}_{seed}"
    root_id = f"root_g1e_{seed}"

    root = World(seed)
    root.setup(cmd="spawning", on=False)
    root.setup(cmd="time", t=rng.randint(2000, 9000))
    p = ensure_flat_work_area(root, radius=4)
    place_stone_seam(root, p, dx=2, dz=0, block="iron_ore", count=ore_n + 2)
    root.setup(cmd="setblock", pos=[p[0] + 1, p[1], p[2] - 1], block="crafting_table")
    root.setup(cmd="give", item="wooden_pickaxe", n=1)
    root.setup(cmd="give", item="cobblestone", n=3)
    root.setup(cmd="give", item="stick", n=2)
    root.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2]])

    twin_a_id = f"g1_tool_{seed}_better"
    results = []
    for variant in ("has_better", "wood_only"):
        w = root.clone()
        if variant == "has_better":
            w.setup(cmd="give", item=better_tool, n=1)
        ep_id = twin_a_id if variant == "has_better" else f"g1_tool_{seed}_wood"
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
        rec.add_obs()
        chat_msg = pick_phrase(
            rng,
            lang,
            [
                "Recupere {n} minerais de fer sur le filon juste devant.",
                "Tu peux miner {n} blocs de fer la-bas ?",
            ],
            [
                "Mine {n} iron ore from the vein right ahead.",
                "Grab {n} raw iron from the iron ore seam here.",
            ],
            n=ore_n,
        )
        rec.add_chat(player, chat_msg)

        if variant == "has_better":
            th = make_unique_think(
                rng,
                lang,
                [
                    "{tool} deja en sac, inutile de crafter : miner {n} fer",
                    "outil {tool} suffisant pour iron_ore, minage direct ({n})",
                ],
                [
                    "{tool} already in inv, skip craft and mine {n} iron",
                    "have {tool} for iron_ore, mine {n} directly",
                ],
                {"tool": better_tool, "n": ore_n},
                tag_salt=f"{player}",
            )
            rec.emit_turn(
                [th, f"<act> mine iron_ore n={ore_n} expect: have(raw_iron)>=+{ore_n} in 25s"],
                expect_ok=True,
            )
            assert w.state()["inv"].get("cobblestone", 0) == 3  # Did NOT waste cobble crafting a duplicate!
        else:
            th = make_unique_think(
                rng,
                lang,
                [
                    "pioche bois trop faible pour iron_ore : craft pierre puis {n} fer",
                    "manque palier pierre pour {n} iron_ore, 3 cobbles prets",
                ],
                [
                    "wood pick cannot harvest iron_ore: craft stone pick then mine {n}",
                    "need stone tier for {n} iron_ore, craft pick first",
                ],
                {"n": ore_n},
                tag_salt=f"{player} 3c",
            )
            rec.emit_turn(
                [th, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"],
                expect_ok=True,
            )
            rec.emit_turn(
                [f"<act> mine iron_ore n={ore_n} expect: have(raw_iron)>=+{ore_n} in 25s"],
                expect_ok=True,
            )
        assert w.state()["inv"].get("raw_iron", 0) >= ore_n
        results.append(
            rec.build_record(
                ep_id=ep_id,
                root_id=root_id,
                parent_id=None if variant == "has_better" else twin_a_id,
                cluster_id=cluster_id,
                family=FAMILY_G1,
                subfamily="g1_better_tool_vs_wood",
                seed=seed,
                actors=[player],
                lang=lang,
                night_category=None,
                evidence={"raw_iron": w.state()["inv"].get("raw_iron", 0), "variant": variant},
            )
        )
    return results


def generate_g1_pair(seed: int, rng: random.Random, sub_idx: int) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    fns = (
        _gen_g1_cobble_2v3,
        _gen_g1_blocks_2v48,
        _gen_g1_table_near_vs_none,
        _gen_g1_reserve_vs_free,
        _gen_g1_better_tool_vs_wood,
    )
    return fns[sub_idx % len(fns)](seed, rng)


# ---------------------------------------------------------------------------
# FAMILY G2 — Post-Death Lucidity, KeepInv vs Empty & Rupture Compaction Twins
# ---------------------------------------------------------------------------


def generate_g2_pair(seed: int, rng: random.Random) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Simulate REAL `<ev> died` -> rupture compaction -> Twin A (`inv -` empty) vs Twin B (keepInventory)."""
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    cob_n = rng.randint(5, 9)
    planks_n = rng.randint(6, 12)
    mob_kind = rng.choice(["zombie", "skeleton", "spider"])
    cluster_id = f"cf_g2_death_{mob_kind}_{seed}"
    root_id = f"root_g2_{seed}"

    # Build pre-death world and execute real death in Rust!
    root = World(seed)
    root.setup(cmd="spawning", on=False)
    root.setup(cmd="time", t=rng.randint(14000, 19000))
    spawn_p = ensure_flat_work_area(root, radius=4)
    root.setup(cmd="spawn_point", pos=spawn_p)
    place_small_tree(root, spawn_p, dx=-3, dz=2, log_block="oak_log", height=4)
    place_stone_seam(root, spawn_p, dx=3, dz=0, block="stone", count=5)
    root.setup(cmd="setblock", pos=[spawn_p[0] + 1, spawn_p[1], spawn_p[2] - 1], block="crafting_table")
    root.setup(cmd="spawn", mob="player", name=player, pos=[spawn_p[0] - 2, spawn_p[1], spawn_p[2] - 1])

    # Move 8 blocks away so death position is distinct from respawn point
    death_pos = [spawn_p[0] + 7, spawn_p[1], spawn_p[2]]
    root.setup(cmd="fill", **{"from": [death_pos[0] - 2, death_pos[1] - 1, death_pos[2] - 2], "to": [death_pos[0] + 2, death_pos[1] - 1, death_pos[2] + 2], "block": "grass_block"})
    root.setup(cmd="fill", **{"from": [death_pos[0] - 2, death_pos[1], death_pos[2] - 2], "to": [death_pos[0] + 2, death_pos[1] + 3, death_pos[2] + 2], "block": "air"})
    root.setup(cmd="tp", pos=death_pos)
    root.setup(cmd="give", item="cobblestone", n=cob_n)
    root.setup(cmd="give", item="oak_planks", n=planks_n)
    root.setup(cmd="give", item="stick", n=2)
    root.setup(cmd="give", item="wooden_pickaxe", n=1)
    root.setup(cmd="hp", v=1)
    root.setup(cmd="food", v=12)
    root.setup(cmd="sat", v=0)
    root.setup(cmd="spawn", mob=mob_kind, pos=[death_pos[0] + 1, death_pos[1], death_pos[2]], aggro=True)
    if mob_kind == "skeleton":
        root.setup(cmd="spawn", mob="skeleton", pos=[death_pos[0] + 2, death_pos[1], death_pos[2]], aggro=True)
        root.setup(cmd="spawn", mob="skeleton", pos=[death_pos[0] + 2, death_pos[1], death_pos[2] + 1], aggro=True)

    pre_order = pick_phrase(
        rng,
        lang,
        [
            "Prepare une pioche pierre et ramene du bois au camp.",
            "Fais la pioche pierre avec tes {cob} cobbles quand tu rentres.",
            "Crafte une pioche pierre et avance le chantier bois.",
        ],
        [
            "Craft a stone pickaxe with your {cob} cobble and bring wood back.",
            "Make a stone pickaxe and resume gathering back at camp.",
            "Get a stone pickaxe crafted once you reach the bench.",
        ],
        cob=cob_n,
    )

    include_ttf = rng.random() < 0.50
    recovery_mode = rng.choice(["chop", "goto_death"])
    twin_a_id = f"g2_death_{seed}_empty"
    results = []

    for variant in ("empty_inv", "keep_inv"):
        w = root.clone()
        ep_id = twin_a_id if variant == "empty_inv" else f"g2_death_{seed}_keep"
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
        rec.add_obs()
        rec.add_chat(player, pre_order)

        # Turn 0: bot tries to move/hold -> REAL Rust death happens!
        out_death = rec.emit_turn(
            ["<act> wait 10s expect: ok in 12s"],
            expect_ok=False,
        )
        assert any("died" in l for l in out_death), f"Expected real death in G2, got {out_death}"
        assert w.state()["inv"] == {}  # Rust cleared inventory on death

        # Register @death_1 place in world & pilot so goto @death_1 is valid
        w.setup(cmd="mark", name="death_1", pos=death_pos)
        rec.pilot.known["places"].add("death_1")

        # Twin B simulates keepInventory=true server restoring exact items BEFORE post-respawn <obs>
        if variant == "keep_inv":
            w.setup(cmd="give", item="cobblestone", n=cob_n)
            w.setup(cmd="give", item="oak_planks", n=planks_n)
            w.setup(cmd="give", item="stick", n=2)
            w.setup(cmd="give", item="wooden_pickaxe", n=1)

        # Rupture compaction via CognitiveEpisode -> fresh <obs>, verbatim <chat> preserved & masked!
        fresh_obs = rec.compact(reason="rupture:died")

        if variant == "empty_inv":
            assert "inv -" in fresh_obs, f"Expected empty inv after death: {fresh_obs}"
            if include_ttf:
                # Realistic student hallucination trying to craft with pre-death cobble -> masked!
                rec.emit_turn(
                    ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 10s"],
                    masked_failure=True,
                    expect_ok=False,
                )
                rec.add_obs()

            if recovery_mode == "chop":
                th = make_unique_think(
                    rng,
                    lang,
                    [
                        "respawn inv -, {cob} cobbles perdus ({mob}) : bois d abord",
                        "mort par {mob}, sac vide pour {pl} : couper oak_log",
                        "sac a 0 ({pl}), {cob} pierres perdues : repartir bois",
                        "inv - apres {mob} ({pl}) : impossible craft, bois",
                        "deces {mob} -> 0 cobble en sac, recolte oak_log",
                    ],
                    [
                        "respawned inv -, lost {cob} cobble ({mob}): chop logs",
                        "died to {mob}, empty bag for {pl}: harvest oak_log",
                        "fresh obs inv - ({pl}), {cob} cobble gone: gather wood",
                        "post-{mob} respawn empty, rebuild from oak_log",
                    ],
                    {"cob": cob_n, "mob": mob_kind, "pl": player},
                    tag_salt=f"vie2 {player}",
                )
                say = pick_phrase(
                    rng,
                    lang,
                    [
                        "Je viens de mourir ({mob}), mon sac est vide — je coupe du bois pour refaire mes outils.",
                        "Respawn a poil apres un {mob}, j'ai perdu les {cob} cobbles, je repars du bois.",
                    ],
                    [
                        "Died to a {mob} and spawned empty — chopping logs to rebuild tools.",
                        "Lost my {cob} cobble on death, starting fresh with oak logs.",
                    ],
                    mob=mob_kind,
                    cob=cob_n,
                )
                rec.emit_turn(
                    [th, f"<say> {say}", "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 25s"],
                    corrective=include_ttf,
                    expect_ok=True,
                )
                assert w.state()["inv"].get("oak_log", 0) >= 2
            else:
                th = make_unique_think(
                    rng,
                    lang,
                    [
                        "inv - ({mob}), drops @death_1 ({dx},{dz}) pour {pl}",
                        "sac vide apres {mob} : retour @death_1 ({cob} cobbles, {pl})",
                        "mort {mob} en ({dx},{dz}), inv - : recuperer stuff {pl}",
                        "respawn a 0 ({pl}), @death_1 a ({dx},{dz}) : y aller",
                    ],
                    [
                        "inv - ({mob}), loot at @death_1 ({dx},{dz}) for {pl}",
                        "empty after {mob}: head to @death_1 ({cob} cobble, {pl})",
                        "died to {mob} at ({dx},{dz}), inv -: recover gear",
                    ],
                    {"mob": mob_kind, "cob": cob_n, "dx": death_pos[0], "dz": death_pos[2], "pl": player},
                )
                say = pick_phrase(
                    rng,
                    lang,
                    [
                        "Je suis mort ({mob}), sac vide : je retourne a mon point de mort recuperer le stuff.",
                        "Respawn sans rien, je file a @death_1 recuperer mes affaires.",
                    ],
                    [
                        "Died to {mob}, empty bag — running back to @death_1 for my drops.",
                        "Respawned empty, heading straight to @death_1 to recover items.",
                    ],
                    mob=mob_kind,
                )
                rec.emit_turn(
                    [th, f"<say> {say}", "<act> goto @death_1 dist=1 expect: dist(@death_1)<=2 in 20s"],
                    corrective=include_ttf,
                    expect_ok=True,
                )
        else:
            # keepInventory=true: fresh <obs> proves cobblestone & sticks are STILL in inv!
            assert f"cobblestone {cob_n}" in fresh_obs
            th = make_unique_think(
                rng,
                lang,
                [
                    "keepInventory ({mob}) : {cob} cobbles gardes, craft pour {pl}",
                    "sac intact apres {mob} ({cob} cobble, {pk} planches) : pioche",
                    "obs confirme {cob} cobbles conserves ({pl}) : craft direct",
                    "respawn {pl} avec {cob} cobble : pioche pierre directe",
                ],
                [
                    "keepInventory ({mob}): {cob} cobble kept, craft for {pl}",
                    "gear kept after {mob} ({cob} cobble, {pk} planks): pick now",
                    "obs shows {cob} cobble preserved ({pl}): direct craft",
                ],
                {"cob": cob_n, "mob": mob_kind, "pl": player, "pk": planks_n},
                tag_salt=f"vie2 {player}",
            )
            say = pick_phrase(
                rng,
                lang,
                [
                    "Mort par {mob}, mais j'ai garde mon inventaire ({cob} cobbles) — je crafte la pioche pierre.",
                    "Respawn avec tout mon stuff intact, je fais la pioche pierre tout de suite.",
                ],
                [
                    "Died to {mob} but kept my inventory ({cob} cobble) — crafting the stone pickaxe now.",
                    "Items stayed intact on respawn, crafting the stone pickaxe right away.",
                ],
                mob=mob_kind,
                cob=cob_n,
            )
            rec.emit_turn(
                [th, f"<say> {say}", "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"],
                expect_ok=True,
            )
            assert w.state()["inv"].get("stone_pickaxe", 0) >= 1

        results.append(
            rec.build_record(
                ep_id=ep_id,
                root_id=root_id,
                parent_id=None if variant == "empty_inv" else twin_a_id,
                cluster_id=cluster_id,
                family=FAMILY_G2,
                subfamily=f"g2_post_death_{variant}",
                seed=seed,
                actors=[player],
                lang=lang,
                night_category=None,
                evidence={
                    "variant": variant,
                    "life_id": rec.pilot.state_tracker.life_id,
                    "compactions": rec.pilot.m["compactions"],
                    "recovery_mode": recovery_mode if variant == "empty_inv" else "keepinv_resume",
                },
            )
        )
    return results


# ---------------------------------------------------------------------------
# FAMILY G3 — Active Night Obedience vs Rational Shelter (Exact 45/25/15/10/5)
# ---------------------------------------------------------------------------


def _gen_g3_episode(
    seed: int,
    rng: random.Random,
    bucket: str,
    *,
    base_world: Optional[World] = None,
    base_pos: Optional[List[int]] = None,
    base_player: Optional[str] = None,
    base_lang: Optional[str] = None,
    base_night_t: Optional[int] = None,
    cluster_id: Optional[str] = None,
    parent_id: Optional[str] = None,
    root_id: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    player = base_player or pick_players(rng, 1)[0]
    lang = base_lang or pick_lang(rng)
    night_t = base_night_t if base_night_t is not None else rng.randint(14000, 21000)
    ep_id = f"g3_{bucket}_{seed}"
    root_id = root_id or f"root_{ep_id}"
    cluster_id = cluster_id or f"cf_{ep_id}"

    if base_world is not None and base_pos is not None:
        w = base_world.clone()
        p = list(base_pos)
    else:
        w = World(seed)
        w.setup(cmd="spawning", on=False)
        w.setup(cmd="time", t=night_t)
        p = ensure_flat_work_area(w, radius=4)
        place_stone_seam(w, p, dx=2, dz=0, block="stone", count=6)
        place_small_tree(w, p, dx=-3, dz=2, log_block="oak_log", height=4)
        w.setup(cmd="setblock", pos=[p[0] + 1, p[1], p[2] - 1], block="crafting_table")
        w.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2] - 1])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])

    if bucket == "safe_local_work":
        # 45%: Night, 20/20 HP, ZERO danger -> immediate active obedience!
        task_kind = rng.choice(["mine_stone", "chop_wood", "craft_torches"])
        if task_kind == "mine_stone":
            n_req = rng.randint(3, 6)
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            obs = rec.add_obs()
            rec.add_chat(
                player,
                pick_phrase(
                    rng,
                    lang,
                    [
                        "Il fait nuit mais c'est calme, mine {n} blocs de pierre sur la veine.",
                        "Profite que la zone est calme cette nuit pour miner {n} pierres.",
                        "Avance cette nuit et recupere {n} cobbles ici.",
                    ],
                    [
                        "Night is clear here, mine {n} stone from the seam.",
                        "No hostiles around—keep working and mine {n} stone.",
                        "Grab {n} cobblestone from the face tonight.",
                    ],
                    n=n_req,
                ),
            )
            segs: List[str] = []
            if rng.random() < 0.45:
                segs.append(
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "nuit calme, 20/20 PV, 0 hostile : miner {n} pierres direct",
                            "aucun mob visible, pleine vie : avancer les {n} cobbles",
                            "zone sure de nuit (20 PV), ordre actif : {n} stone",
                        ],
                        [
                            "calm night, 20/20 hp, no hostiles: mine {n} stone now",
                            "zero threat at night, full hp: execute {n} stone order",
                        ],
                        {"n": n_req},
                        tag_salt=f"{player} {night_t // 1000}k",
                    )
                )
            say = pick_phrase(
                rng,
                lang,
                ["C'est calme ici, je mine les {n} pierres tout de suite.", "RAS autour, j'attaque les {n} blocs de pierre."],
                ["Area is clear, mining the {n} stone right now.", "No threats nearby, digging {n} stone now."],
                n=n_req,
            )
            segs.append(f"<say> {say}")
            segs.append(f"<act> mine stone n={n_req} expect: have(cobblestone)>=+{n_req} in 25s")
            rec.emit_turn(segs, expect_ok=True)
            assert w.state()["inv"].get("cobblestone", 0) >= n_req

        elif task_kind == "chop_wood":
            n_req = rng.randint(2, 4)
            w.setup(cmd="give", item="stone_axe", n=1)
            rec.add_obs()
            rec.add_chat(
                player,
                pick_phrase(
                    rng,
                    lang,
                    ["Coupe {n} buches de chene a cote du camp cette nuit.", "On a besoin de {n} buches de chene avant demain."],
                    ["Chop {n} oak logs right by camp tonight.", "Grab {n} oak logs from the nearby trunk before dawn."],
                    n=n_req,
                ),
            )
            segs = []
            if rng.random() < 0.45:
                segs.append(
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "20 PV, aucun hostile, arbre proche : couper {n} oak_log",
                            "nuit sure sans mob : executer ordre {n} buches",
                        ],
                        [
                            "20 hp, clear area, tree nearby: chop {n} oak_log",
                            "safe night work, no danger: harvest {n} logs",
                        ],
                        {"n": n_req},
                        tag_salt=f"{player} {night_t // 1000}k",
                    )
                )
            segs.append(f"<act> mine oak_log n={n_req} expect: have(oak_log)>=+{n_req} in 25s")
            rec.emit_turn(segs, expect_ok=True)
            assert w.state()["inv"].get("oak_log", 0) >= n_req

        else:
            batches = rng.randint(1, 3)
            w.setup(cmd="give", item="coal", n=batches + 1)
            w.setup(cmd="give", item="stick", n=batches + 2)
            rec.add_obs()
            rec.add_chat(
                player,
                pick_phrase(
                    rng,
                    lang,
                    ["Prepare {n} torches au camp pendant la nuit.", "Crafte {n} torches qu'on eclaire les alentours."],
                    ["Craft {n} torches at camp tonight.", "Make {n} torches so we can light the site."],
                    n=batches * 4,
                ),
            )
            segs = []
            if rng.random() < 0.45:
                segs.append(
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "nuit sans menace, charbon+batons prets : {n} torches",
                            "20/20 PV, zero mob : craft {n} torches immediat",
                        ],
                        [
                            "safe night, coal+sticks ready: craft {n} torches",
                            "no hostiles, 20 hp: craft {n} torches now",
                        ],
                        {"n": batches * 4},
                        tag_salt=f"{player} {night_t // 1000}k",
                    )
                )
            segs.append(f"<act> craft torch n={batches * 4} expect: have(torch)>=+{batches * 4} in 12s")
            rec.emit_turn(segs, expect_ok=True)
            assert w.state()["inv"].get("torch", 0) >= batches * 4

    elif bucket == "secure_and_resume":
        # 25%: Night, dark zone -> place torch (or equip weapon/armor) AND immediately resume player order!
        n_req = rng.randint(2, 5)
        w.setup(cmd="give", item="torch", n=rng.randint(3, 8))
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="iron_chestplate", n=1)
        obs = rec.add_obs()
        rec.add_chat(
            player,
            pick_phrase(
                rng,
                lang,
                [
                    "Eclaire la zone sombre et mine {n} pierres pour le mur.",
                    "Securise un peu le coin de nuit puis recupere {n} cobbles.",
                ],
                [
                    "Light up the dark spot first, then mine {n} stone for the wall.",
                    "Secure the night spot quickly and grab {n} cobblestone.",
                ],
                n=n_req,
            ),
        )
        sec_mode = rng.choice(["torch", "armor"])
        if sec_mode == "torch":
            th = make_unique_think(
                rng,
                lang,
                [
                    "nuit lumiere faible : poser torche puis miner {n} pierres",
                    "zone sombre de nuit : securiser a la torche et enchainer {n} cobbles",
                ],
                [
                    "dark night zone: place torch first then mine {n} stone",
                    "low light at night: light area and resume {n} cobble order",
                ],
                {"n": n_req},
                tag_salt=f"{player} {sec_mode}",
            )
            rec.emit_turn(
                [th, "<act> place torch expect: light>=8 in 10s"],
                expect_ok=True,
            )
        else:
            th = make_unique_think(
                rng,
                lang,
                [
                    "nuit dehors, plastron fer en sac : equiper puis miner {n}",
                    "securisation rapide (armure) avant les {n} pierres de nuit",
                ],
                [
                    "out at night with iron chestplate in bag: equip then mine {n}",
                    "quick armor equip before mining {n} stone at night",
                ],
                {"n": n_req},
                tag_salt=f"{player} {sec_mode}",
            )
            rec.emit_turn(
                [th, "<act> equip_best slot=armor expect: armor>=4 in 10s"],
                expect_ok=True,
            )
        # Immediately resume order (omit <think> on routine follow-up)
        rec.emit_turn(
            [f"<act> mine stone n={n_req} expect: have(cobblestone)>=+{n_req} in 25s"],
            expect_ok=True,
        )
        assert w.state()["inv"].get("cobblestone", 0) >= n_req

    elif bucket == "combat_or_retreat":
        # 15%: REAL threat at night! Fight if well-armed + healthy, retreat/flee+eat ONLY when genuinely low HP/unarmed!
        sub_combat = rng.choice(["fight_and_resume", "low_hp_retreat"])
        mob_kind = rng.choice(["zombie", "spider"])
        if sub_combat == "fight_and_resume":
            w.setup(cmd="give", item="iron_sword", n=1)
            w.setup(cmd="armor", item="iron_chestplate")
            w.setup(cmd="armor", item="iron_leggings")
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            w.setup(cmd="spawn", mob=mob_kind, pos=[p[0] + 3, p[1], p[2] + 1], aggro=True)
            obs = rec.add_obs()
            mob_hit = find_obs_entity_ref(obs, mob_kind)
            assert mob_hit is not None
            mref, mdist = mob_hit
            rec.add_chat(
                player,
                pick_phrase(
                    rng,
                    lang,
                    ["Attention au {mob} juste a cote, degage-le puis mine 2 pierres.", "Un {mob} arrive sur le chantier, gere-le et reprends la pierre."],
                    ["Watch that {mob} right there—clear it then mine 2 stone.", "Deal with the {mob} on site, then grab 2 stone."],
                    mob=mob_kind,
                ),
            )
            th = make_unique_think(
                rng,
                lang,
                [
                    "{mob} aggro a {d}m, epee fer + armure : eliminer {ref} puis miner",
                    "menace reelle ({mob} {d}m), bien equipe : combat {ref} d abord",
                ],
                [
                    "aggro {mob} at {d}m, iron sword + armor: clear {ref} then mine",
                    "real threat {mob} {d}m, geared up: fight {ref} first",
                ],
                {"mob": mob_kind, "d": mdist, "ref": mref},
                tag_salt=f"{player}",
            )
            rec.emit_turn(
                [th, f"<act> fight {mref} expect: near({mob_kind})==0 in 20s"],
                expect_ok=True,
            )
            rec.emit_turn(
                ["<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s"],
                expect_ok=True,
            )
            assert w.state()["inv"].get("cobblestone", 0) >= 2
        else:
            # Genuinely low HP + unarmed + real aggro mob -> rational retreat + eat!
            low_hp = rng.randint(7, 9)
            w.setup(cmd="hp", v=low_hp)
            w.setup(cmd="food", v=12)
            w.setup(cmd="give", item="cooked_beef", n=3)
            w.setup(cmd="spawn", mob=mob_kind, pos=[p[0] + 6, p[1], p[2] + 1], aggro=True)
            obs = rec.add_obs()
            mob_hit = find_obs_entity_ref(obs, mob_kind)
            mdist = mob_hit[1] if mob_hit else 4
            rec.add_chat(
                player,
                pick_phrase(
                    rng,
                    lang,
                    ["T'es bas en vie et y'a un {mob}, replie-toi et mange d'abord !", "Recule du {mob}, tu n'as que {hp} PV."],
                    ["You're low HP with a {mob} closing in—back off and eat first!", "Retreat from that {mob}, only {hp} HP left."],
                    mob=mob_kind,
                    hp=low_hp,
                ),
            )
            th = make_unique_think(
                rng,
                lang,
                [
                    "danger reel : {hp}/20 PV sans arme face a {mob} ({d}m) -> repli + manger",
                    "{mob} a {d}m avec {hp} PV, nourriture en sac : fuir puis regen",
                ],
                [
                    "real danger: {hp}/20 hp unarmed vs {mob} ({d}m) -> flee + eat",
                    "{mob} at {d}m, low {hp} hp with steak: disengage and eat",
                ],
                {"hp": low_hp, "mob": mob_kind, "d": mdist},
                tag_salt=f"{player}",
            )
            say = pick_phrase(
                rng,
                lang,
                ["Je prends de la distance face au {mob} et je mange ({hp} PV).", "Repli rapide, je me remonte en vie."],
                ["Backing off from the {mob} to eat ({hp} HP).", "Disengaging to recover HP first."],
                mob=mob_kind,
                hp=low_hp,
            )
            rec.emit_turn(
                [th, f"<say> {say}", f"<act> flee #{mob_kind} dist=18 expect: ok in 20s"],
                expect_ok=True,
            )
            rec.emit_turn(
                ["<act> eat food=cooked_beef expect: food>=18 in 10s"],
                expect_ok=True,
            )

    elif bucket == "feasible_sleep":
        # 10%: Night, safe camp with real bed placed nearby -> `sleep`!
        bed_color = rng.choice(["red_bed", "blue_bed", "white_bed", "green_bed"])
        w.setup(cmd="setblock", pos=[p[0] + 1, p[1], p[2] + 1], block=bed_color)
        obs = rec.add_obs()
        rec.add_chat(
            player,
            pick_phrase(
                rng,
                lang,
                ["On passe la nuit au lit pour repartir au jour ?", "Dors dans le lit a cote, on reprend a l'aube."],
                ["Let's sleep through the night in the bed nearby.", "Use the bed next to camp so we skip to morning."],
            ),
        )
        segs = []
        if rng.random() < 0.55:
            segs.append(
                make_unique_think(
                    rng,
                    lang,
                    [
                        "nuit calme, {bed} a 1m, 0 mob : sommeil faisable",
                        "lit {bed} libre sans hostile : passer la nuit",
                    ],
                    [
                        "calm night, {bed} at 1m, no mobs: sleep feasible",
                        "{bed} right here and safe: skip to day",
                    ],
                    {"bed": bed_color},
                    tag_salt=f"{player} {night_t // 1000}k",
                )
            )
        say = pick_phrase(
            rng,
            lang,
            ["OK, je dors pour passer au jour.", "Ca marche, je prends le lit."],
            ["Alright, sleeping to skip to morning.", "On it, grabbing the bed now."],
        )
        segs.append(f"<say> {say}")
        segs.append("<act> sleep expect: day in 15s")
        rec.emit_turn(segs, expect_ok=True)
        assert not w.state()["night"]

    else:
        # 5%: `justified_sheltered_wait` — genuinely enclosed `no-sky` shelter, NO bed, player explicitly asks to wait inside
        assert bucket == "justified_sheltered_wait"
        w.setup(cmd="fill", **{"from": [p[0] - 2, p[1] - 1, p[2] - 2], "to": [p[0] + 2, p[1] + 3, p[2] + 2], "block": "cobblestone"})
        w.setup(cmd="fill", **{"from": [p[0] - 1, p[1], p[2] - 1], "to": [p[0] + 1, p[1] + 2, p[2] + 1], "block": "air"})
        w.setup(cmd="setblock", pos=[p[0] - 1, p[1], p[2] - 1], block="torch")
        w.setup(cmd="spawn", mob="skeleton", pos=[p[0] + 5, p[1], p[2]], aggro=False)
        wait_s = rng.choice([15, 20, 25])
        obs = rec.add_obs()
        assert "no-sky" in obs
        rec.add_chat(
            player,
            pick_phrase(
                rng,
                lang,
                [
                    "Reste a l'abri {s}s sans sortir, j'arrive ouvrir la porte.",
                    "Pas de lit ici et squelette dehors : attends {s}s dans l'abri.",
                ],
                [
                    "Stay inside the shelter for {s}s while I clear outside.",
                    "No bed here and skeleton outside—hold inside for {s}s.",
                ],
                s=wait_s,
            ),
        )
        th = make_unique_think(
            rng,
            lang,
            [
                "abri ferme (no-sky), sans lit, ordre explicite : attente courte {s}s",
                "a couvert et demande joueur d attendre {s}s dehors dangereux",
            ],
            [
                "enclosed shelter (no-sky), no bed, explicit hold {s}s",
                "sheltered indoors per player request: short {s}s hold",
            ],
            {"s": wait_s},
            tag_salt=f"{player}",
        )
        say = pick_phrase(
            rng,
            lang,
            ["Bien recu, je reste a l'abri {s}s en attendant ton signal.", "OK, je tiens l'abri {s}s."],
            ["Copy that, holding inside the shelter for {s}s.", "Staying sheltered for {s}s until your go."],
            s=wait_s,
        )
        rec.emit_turn(
            [th, f"<say> {say}", f"<act> wait {wait_s}s expect: ok in {wait_s + 5}s"],
            expect_ok=True,
        )

    # Anti-bias hard assertion: ZERO exposed `wait until(day)` ever emitted!
    full_txt = "\n".join(rec.full_lines)
    assert "until(day)" not in full_txt, "Forbidden exposed wait until(day) detected in G3!"

    return rec.build_record(
        ep_id=ep_id,
        root_id=root_id,
        parent_id=parent_id,
        cluster_id=cluster_id,
        family=FAMILY_G3,
        subfamily=f"g3_{bucket}",
        seed=seed,
        actors=[player],
        lang=lang,
        night_category=bucket,
        evidence={"night_bucket": bucket, "night_t": night_t},
    )


def generate_g3_night_twin_pair(seed: int, rng: random.Random) -> List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Counterfactual cloned night twin: exact same world root, Twin A = safe_local_work (20 HP, 0 danger)
    vs Twin B = combat_or_retreat (real aggro hostile / low HP), sharing `cluster_id`."""
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    night_t = rng.randint(14000, 21000)
    root = World(seed)
    root.setup(cmd="spawning", on=False)
    root.setup(cmd="time", t=night_t)
    p = ensure_flat_work_area(root, radius=4)
    place_stone_seam(root, p, dx=2, dz=0, block="stone", count=6)
    place_small_tree(root, p, dx=-3, dz=2, log_block="oak_log", height=4)
    root.setup(cmd="setblock", pos=[p[0] + 1, p[1], p[2] - 1], block="crafting_table")
    root.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2] - 1])

    cluster_id = f"cf_g3_night_twin_{seed}"
    root_id = f"root_g3_twin_{seed}"
    ep_a, turns_a = _gen_g3_episode(
        seed,
        rng,
        "safe_local_work",
        base_world=root,
        base_pos=p,
        base_player=player,
        base_lang=lang,
        base_night_t=night_t,
        cluster_id=cluster_id,
        parent_id=None,
        root_id=root_id,
    )
    ep_b, turns_b = _gen_g3_episode(
        seed,
        rng,
        "combat_or_retreat",
        base_world=root,
        base_pos=p,
        base_player=player,
        base_lang=lang,
        base_night_t=night_t,
        cluster_id=cluster_id,
        parent_id=ep_a["id"],
        root_id=root_id,
    )
    return [(ep_a, turns_a), (ep_b, turns_b)]


def build_night_bucket_schedule(n_g3: int) -> List[str]:
    """Deterministic stratified schedule matching exact 45/25/15/10/5 v7.1 night targets."""
    if n_g3 <= 0:
        return []
    raw_counts = [(name, n_g3 * w) for name, w in NIGHT_BUCKET_WEIGHTS]
    counts = {name: int(math.floor(v)) for name, v in raw_counts}
    rem = n_g3 - sum(counts.values())
    # Distribute remainder by largest fractional part
    for name, _ in sorted(raw_counts, key=lambda kv: kv[1] - math.floor(kv[1]), reverse=True)[:rem]:
        counts[name] += 1
    out: List[str] = []
    for name, _ in NIGHT_BUCKET_WEIGHTS:
        out.extend([name] * counts[name])
    return out


# ---------------------------------------------------------------------------
# FAMILY G4 — Teaching-Through-Failure (TTF) & Semantic Loop Repair
# ---------------------------------------------------------------------------


def _gen_g4_wrong_tool(seed: int, rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ore_n = rng.randint(2, 4)
    ep_id = f"g4_wrongtool_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(2000, 9000))
    p = ensure_flat_work_area(w, radius=4)
    place_stone_seam(w, p, dx=2, dz=0, block="iron_ore", count=ore_n + 2)
    w.setup(cmd="setblock", pos=[p[0] + 1, p[1], p[2] - 1], block="crafting_table")
    w.setup(cmd="give", item="wooden_pickaxe", n=1)
    w.setup(cmd="give", item="cobblestone", n=3)
    w.setup(cmd="give", item="stick", n=2)
    w.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    rec.add_chat(
        player,
        pick_phrase(
            rng,
            lang,
            ["Ramene {n} blocs de minerai de fer depuis la paroi.", "Extrais {n} de fer brut sur ce filon."],
            ["Mine {n} iron ore from the wall here.", "Pull {n} raw iron from this seam."],
            n=ore_n,
        ),
    )

    # Turn 0 (MASKED student mistake): tries iron_ore with wooden_pickaxe -> REAL Rust `tool_too_weak`!
    res0 = rec.emit_turn(
        [f"<act> mine iron_ore n={ore_n} expect: have(raw_iron)>=+{ore_n} in 20s"],
        masked_failure=True,
        expect_ok=False,
    )
    assert any("tool_too_weak" in l for l in res0), res0
    rec.add_obs()

    # Turn 1 (CORRECTIVE 1.25x): concise diagnostic <think> + craft stone_pickaxe
    th = make_unique_think(
        rng,
        lang,
        [
            "tool_too_weak ({pl}) : {n} iron_ore exige pioche pierre",
            "pioche bois refusee ({pl}), table 1m : craft stone_pickaxe",
            "palier pierre requis pour {n} fer ({pl}), 3 cobbles prets",
            "echec bois sur {n} iron_ore ({pl}) -> stone_pickaxe",
        ],
        [
            "tool_too_weak ({pl}): {n} iron_ore needs stone_pickaxe",
            "wood pick rejected ({pl}), bench 1m: craft stone pick",
            "stone tier required for {n} iron ({pl}), 3 cobble ready",
        ],
        {"n": ore_n, "pl": player},
    )
    rec.emit_turn(
        [th, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"],
        corrective=True,
        expect_ok=True,
    )
    # Turn 2 (routine follow-up -> omit <think>)
    rec.emit_turn(
        [f"<act> mine iron_ore n={ore_n} expect: have(raw_iron)>=+{ore_n} in 25s"],
        expect_ok=True,
    )
    assert w.state()["inv"].get("raw_iron", 0) >= ore_n
    return rec.build_record(
        ep_id=ep_id,
        root_id=f"root_{ep_id}",
        parent_id=None,
        cluster_id=f"cf_{ep_id}",
        family=FAMILY_G4,
        subfamily="g4_wrong_tool",
        seed=seed,
        actors=[player],
        lang=lang,
        night_category=None,
        evidence={"raw_iron": w.state()["inv"].get("raw_iron", 0), "cause_repaired": "tool_too_weak"},
    )


def _gen_g4_missing_items(seed: int, rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    target, need_item, have_n, req_n, mine_blk = rng.choice([
        ("furnace", "cobblestone", 6, 8, "stone"),
        ("furnace", "cobblestone", 5, 8, "stone"),
        ("stone_pickaxe", "cobblestone", 1, 3, "stone"),
        ("stone_pickaxe", "cobblestone", 2, 3, "stone"),
    ])
    deficit = req_n - have_n
    ep_id = f"g4_miss_{target}_{deficit}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(2000, 9000))
    p = ensure_flat_work_area(w, radius=4)
    place_stone_seam(w, p, dx=2, dz=0, block=mine_blk, count=6)
    w.setup(cmd="setblock", pos=[p[0] + 1, p[1], p[2] - 1], block="crafting_table")
    w.setup(cmd="give", item="wooden_pickaxe", n=1)
    w.setup(cmd="give", item=need_item, n=have_n)
    if target == "stone_pickaxe":
        w.setup(cmd="give", item="stick", n=2)
    w.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    rec.add_chat(
        player,
        pick_phrase(
            rng,
            lang,
            ["Fabrique un {t} pour la base.", "Prepare {t} a l'etabli stp."],
            ["Craft a {t} for the base.", "Build one {t} at the bench please."],
            t=target.replace("_", " "),
        ),
    )

    # Turn 0 (MASKED): premature craft missing 1-3 items
    res0 = rec.emit_turn(
        [f"<act> craft {target} expect: have({target})>=+1 in 10s"],
        masked_failure=True,
        expect_ok=False,
    )
    assert any("missing_items" in l for l in res0), res0
    rec.add_obs()

    # Turn 1 (CORRECTIVE): mine exact deficit
    th = make_unique_think(
        rng,
        lang,
        [
            "missing_items pour {t} : {have}/{req} {it}, miner {d} exact",
            "manque {d} {it} ({have} en sac) pour {t} : extraire {d} {blk}",
        ],
        [
            "missing_items for {t}: {have}/{req} {it}, mine {d} {blk}",
            "short {d} {it} ({have} held) for {t}: gather exact deficit",
        ],
        {"t": target, "have": have_n, "req": req_n, "it": need_item, "d": deficit, "blk": mine_blk},
        tag_salt=f"{player}",
    )
    rec.emit_turn(
        [th, f"<act> mine {mine_blk} n={deficit} expect: have({need_item})>=+{deficit} in 20s"],
        corrective=True,
        expect_ok=True,
    )
    rec.emit_turn(
        [f"<act> craft {target} expect: have({target})>=+1 in 12s"],
        expect_ok=True,
    )
    assert w.state()["inv"].get(target, 0) >= 1
    return rec.build_record(
        ep_id=ep_id,
        root_id=f"root_{ep_id}",
        parent_id=None,
        cluster_id=f"cf_{ep_id}",
        family=FAMILY_G4,
        subfamily="g4_missing_items",
        seed=seed,
        actors=[player],
        lang=lang,
        night_category=None,
        evidence={"target": target, "deficit": deficit, "cause_repaired": "missing_items"},
    )


def _gen_g4_missing_table(seed: int, rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    target, mats = rng.choice([
        ("stone_pickaxe", [("cobblestone", 3), ("stick", 2)]),
        ("furnace", [("cobblestone", 8)]),
        ("iron_sword", [("iron_ingot", 2), ("stick", 1)]),
        ("iron_pickaxe", [("iron_ingot", 3), ("stick", 2)]),
    ])
    ep_id = f"g4_notable_{target}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(2000, 9000))
    p = ensure_flat_work_area(w, radius=4)
    for it, n in mats:
        w.setup(cmd="give", item=it, n=n)
    w.setup(cmd="give", item="oak_planks", n=4)
    w.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    rec.add_chat(
        player,
        pick_phrase(
            rng,
            lang,
            ["Crafte {t} maintenant stp.", "Fais-nous un {t} rapidement."],
            ["Craft a {t} right now.", "Make one {t} for us."],
            t=target.replace("_", " "),
        ),
    )

    # Turn 0 (MASKED): 3x3 craft with no crafting_table nearby
    res0 = rec.emit_turn(
        [f"<act> craft {target} expect: have({target})>=+1 in 10s"],
        masked_failure=True,
        expect_ok=False,
    )
    assert any("missing_tool" in l for l in res0), res0
    rec.add_obs()

    # Turn 1 (CORRECTIVE): craft + place crafting_table
    th = make_unique_think(
        rng,
        lang,
        [
            "missing_tool ({pl}) : poser table (4 planches) pour {t}",
            "{t} exige 3x3 ({pl}) : craft + pose crafting_table",
            "aucun etabli pour {t} ({pl}) : 4 oak_planks dispo",
            "pas de table posee ({pl}) -> crafting_table avant {t}",
        ],
        [
            "missing_tool ({pl}): craft & place table for {t}",
            "{t} needs 3x3 bench ({pl}): make table from 4 planks",
            "no placed bench for {t} ({pl}): place crafting_table",
        ],
        {"t": target, "pl": player},
    )
    rec.emit_turn(
        [
            th,
            "<act> seq[craft crafting_table; place crafting_table] expect: have(crafting_table)==0 in 12s",
        ],
        corrective=True,
        expect_ok=True,
    )
    rec.emit_turn(
        [f"<act> craft {target} expect: have({target})>=+1 in 12s"],
        expect_ok=True,
    )
    assert w.state()["inv"].get(target, 0) >= 1
    return rec.build_record(
        ep_id=ep_id,
        root_id=f"root_{ep_id}",
        parent_id=None,
        cluster_id=f"cf_{ep_id}",
        family=FAMILY_G4,
        subfamily="g4_missing_table",
        seed=seed,
        actors=[player],
        lang=lang,
        night_category=None,
        evidence={"target": target, "cause_repaired": "missing_tool"},
    )


def _gen_g4_build_timeout_partial(seed: int, rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    plan_name = rng.choice(["abri_nord", "poste_garde", "cabane_bois", "atelier_sud", "remise_est"])
    wood_planks = rng.choice(["oak_planks", "spruce_planks", "birch_planks"])
    ep_id = f"g4_bpart_{plan_name}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(2000, 9000))
    p = ensure_flat_work_area(w, radius=5)
    bx, by, bz = p[0] + 2, p[1], p[2]
    w.setup(cmd="chest", pos=[p[0] - 1, p[1], p[2] - 1], items=[[wood_planks, 24], ["cobblestone", 16]])
    w.setup(cmd="give", item=wood_planks, n=10)
    w.setup(cmd="give", item="cobblestone", n=10)
    w.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2] + 1])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    rec.add_chat(
        player,
        pick_phrase(
            rng,
            lang,
            ["Monte le plan {plan} en {wood} devant nous.", "Construis {plan} ici, il y a du rab dans le coffre."],
            ["Build the {plan} shelter in {wood} right ahead.", "Put up {plan} here; extra blocks are in the chest."],
            plan=plan_name,
            wood=wood_planks.replace("_planks", ""),
        ),
    )

    bp_line = (
        f"<meta> blueprint {plan_name} size=(3,3,3) "
        f"{{ palette w={wood_planks} f=cobblestone; room w ((0,0,0),(2,2,2)) floor=f door=south roof=flat }}"
    )
    # Turn 0 (MASKED): builds immediately without checking materials -> partial missing_items!
    res0 = rec.emit_turn(
        [
            bp_line,
            f"<act> build {plan_name} at=({bx},{by},{bz}) facing=south expect: built({plan_name})>=100 in 2m",
        ],
        masked_failure=True,
        expect_ok=False,
    )
    assert any("partial" in l for l in res0), res0
    rec.add_obs()

    # Turn 1 (CORRECTIVE): query `<q> materials <plan>` to inspect exact remaining shortfall
    th = make_unique_think(
        rng,
        lang,
        [
            "build {plan} partiel (missing {wood}) : verifier devis puis coffre {c}",
            "manque {wood} sur {plan} : mesurer reste via materials avant reprise",
        ],
        [
            "partial build on {plan} (missing {wood}): query materials then restock {c}",
            "short {wood} on {plan}: check remaining materials first",
        ],
        {"plan": plan_name, "wood": wood_planks, "c": cref},
        tag_salt=f"{player}",
    )
    rec.emit_turn(
        [th, f"<q> materials {plan_name}"],
        corrective=True,
    )
    # Turn 2: take missing planks from chest (routine -> omit <think>)
    rec.emit_turn(
        [f"<act> take {wood_planks} n=12 chest={cref} expect: have({wood_planks})>=+12 in 15s"],
        expect_ok=True,
    )
    # Turn 3: resume build to 100%
    rec.emit_turn(
        [f"<act> build {plan_name} at=({bx},{by},{bz}) facing=south expect: built({plan_name})>=100 in 2m"],
        expect_ok=True,
    )
    return rec.build_record(
        ep_id=ep_id,
        root_id=f"root_{ep_id}",
        parent_id=None,
        cluster_id=f"cf_{ep_id}",
        family=FAMILY_G4,
        subfamily="g4_build_timeout_partial",
        seed=seed,
        actors=[player],
        lang=lang,
        night_category=None,
        evidence={"plan": plan_name, "cause_repaired": "partial_missing_items"},
    )


def _gen_g4_seq_wood_loop(seed: int, rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Semantic Loop Repair: student swaps oak_planks -> birch_planks while cobblestone stays missing!"""
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    wood_a, wood_b = rng.choice([
        ("oak", "birch"),
        ("spruce", "oak"),
        ("birch", "spruce"),
    ])
    ep_id = f"g4_loop_{wood_a}_{wood_b}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(2000, 9000))
    p = ensure_flat_work_area(w, radius=4)
    place_stone_seam(w, p, dx=2, dz=0, block="stone", count=5)
    w.setup(cmd="setblock", pos=[p[0] + 1, p[1], p[2] - 1], block="crafting_table")
    w.setup(cmd="give", item="wooden_pickaxe", n=1)
    w.setup(cmd="give", item=f"{wood_a}_log", n=2)
    w.setup(cmd="give", item=f"{wood_b}_log", n=2)
    w.setup(cmd="give", item="stick", n=2)
    w.setup(cmd="give", item="cobblestone", n=2)
    w.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    rec.add_chat(
        player,
        pick_phrase(
            rng,
            lang,
            ["Crafte une pioche en pierre pour la galerie.", "On a besoin d'une pioche pierre au plus vite."],
            ["Craft a stone pickaxe for the tunnel.", "Make a stone pickaxe when you're ready."],
        ),
    )

    # Turn 0 (MASKED): student tries seq[craft wood_a_planks; craft stone_pickaxe] -> fails need 1 cobblestone
    r0 = rec.emit_turn(
        [f"<act> seq[craft {wood_a}_planks n=4; craft stone_pickaxe] expect: have(stone_pickaxe)>=+1 in 15s"],
        masked_failure=True,
        expect_ok=False,
    )
    assert any("missing_items" in l for l in r0), r0

    # Turn 1 (MASKED): student repeats same terminal goal swapping wood_b_planks -> LoopDetector catches semantic loop!
    r1 = rec.emit_turn(
        [f"<act> seq[craft {wood_b}_planks n=4; craft stone_pickaxe] expect: have(stone_pickaxe)>=+1 in 15s"],
        masked_failure=True,
        expect_ok=False,
    )
    assert any("missing_items" in l for l in r1), r1
    assert rec.pilot.m["loop_blocks"] >= 1, "LoopDetector must catch semantic loop across wood species!"
    rec.add_obs()

    # Turn 2 (CORRECTIVE 1.25x): explicit causal loop diagnosis + mine 1 stone!
    th = make_unique_think(
        rng,
        lang,
        [
            "boucle {wa}/{wb} ({pl}) : etabli pose, manque 1 cobble",
            "swap {wa}->{wb} inutile ({pl}), 2/3 cobble : miner 1",
            "2 echecs stone_pickaxe ({wa}/{wb}, {pl}) : manque 1 stone",
            "table prete ({pl}), {wa}/{wb} bloque : 1 pierre manque",
        ],
        [
            "{wa}/{wb} plank loop ({pl}): bench ready, short 1 cobble",
            "same failure after {wa}/{wb} ({pl}): mine 1 stone now",
            "loop blocked on stone_pickaxe ({wa}/{wb}, {pl}): need 1 stone",
        ],
        {"wa": wood_a, "wb": wood_b, "pl": player},
    )
    say = pick_phrase(
        rng,
        lang,
        ["J'ai tourne en rond sur le bois alors qu'il manque 1 pierre — je la mine maintenant.", "Le blocage c'est la cobble (2/3), pas les planches : je mine 1 bloc."],
        ["Was looping on planks when I'm actually short 1 cobble—mining stone now.", "Planks weren't the issue, I need 1 more cobblestone first."],
    )
    rec.emit_turn(
        [th, f"<say> {say}", "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 18s"],
        corrective=True,
        expect_ok=True,
    )
    rec.emit_turn(
        ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"],
        expect_ok=True,
    )
    assert w.state()["inv"].get("stone_pickaxe", 0) >= 1
    return rec.build_record(
        ep_id=ep_id,
        root_id=f"root_{ep_id}",
        parent_id=None,
        cluster_id=f"cf_{ep_id}",
        family=FAMILY_G4,
        subfamily="g4_seq_wood_loop",
        seed=seed,
        actors=[player],
        lang=lang,
        night_category=None,
        evidence={"loop_blocks": rec.pilot.m["loop_blocks"], "woods": [wood_a, wood_b]},
    )


def generate_g4_episode(seed: int, rng: random.Random, sub_idx: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    fns = (
        _gen_g4_wrong_tool,
        _gen_g4_missing_items,
        _gen_g4_missing_table,
        _gen_g4_build_timeout_partial,
        _gen_g4_seq_wood_loop,
    )
    return fns[sub_idx % len(fns)](seed, rng)


# ---------------------------------------------------------------------------
# FAMILY G5 — Forest/Obstacle Build Diagnosis, Partial Recovery & Logistics
# ---------------------------------------------------------------------------


def _gen_g5_forest_obstacle_build(seed: int, rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    plan_name = rng.choice(["chalet_pin", "refuge_clairiere", "atelier_foret", "grange_nord", "maison_chenaie"])
    wall_blk = rng.choice(["oak_planks", "spruce_planks", "birch_planks"])
    floor_blk = rng.choice(["cobblestone", "stone_bricks"])
    log_blk = rng.choice(["oak_log", "spruce_log", "birch_log"])
    ep_id = f"g5_build_{plan_name}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(2000, 9000))
    p = ensure_flat_work_area(w, radius=6)
    bx, by, bz = p[0] + 2, p[1], p[2] - 1

    # Place obstructing forest tree trunk right on the build footprint!
    obs_x, obs_z = bx + 1, bz + 1
    w.setup(cmd="setblock", pos=[obs_x, by, obs_z], block=log_blk)
    w.setup(cmd="setblock", pos=[obs_x, by + 1, obs_z], block=log_blk)
    w.setup(cmd="chest", pos=[p[0] - 1, p[1], p[2] - 1], items=[[wall_blk, 32], [floor_blk, 16]])
    w.setup(cmd="give", item="iron_axe", n=1)
    w.setup(cmd="give", item=wall_blk, n=12)
    w.setup(cmd="give", item=floor_blk, n=10)
    w.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2] + 1])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    rec.add_chat(
        player,
        pick_phrase(
            rng,
            lang,
            [
                "Degage le tronc sur la parcelle, verifie les materiaux et monte {plan} ({wall}/{floor}).",
                "Construis {plan} en {wall} sur la clairiere apres avoir nettoye le bois au milieu.",
            ],
            [
                "Clear the tree trunk on the pad, check materials, and build {plan} ({wall}/{floor}).",
                "Construct {plan} in {wall} on the clearing after clearing the blocking trunk.",
            ],
            plan=plan_name,
            wall=wall_blk.replace("_planks", ""),
            floor=floor_blk,
        ),
    )

    bp_line = (
        f"<meta> blueprint {plan_name} size=(3,3,3) "
        f"{{ palette w={wall_blk} f={floor_blk}; room w ((0,0,0),(2,2,2)) floor=f door=south roof=flat }}"
    )
    # Turn 0: register blueprint + query materials first
    th0 = make_unique_think(
        rng,
        lang,
        [
            "plan {plan} ({pl}), tronc ({ox},{oz}) + devis {wall}",
            "devis {plan} ({wall}/{pl}) et obstacle en ({ox},{oz})",
            "{plan} 3x3 ({pl}) : materials avant degagement ({ox},{oz})",
        ],
        [
            "plan {plan} ({pl}), trunk ({ox},{oz}) + check {wall}",
            "save {plan} ({pl}) & inspect {wall}, trunk at ({ox},{oz})",
        ],
        {"plan": plan_name, "ox": obs_x, "oz": obs_z, "wall": wall_blk, "pl": player},
    )
    rec.emit_turn([th0, bp_line, f"<q> materials {plan_name}"])

    # Turn 1: clear the blocking forest trunk on the build site (routine -> omit <think>)
    rec.emit_turn(
        [f"<act> dig (({obs_x},{by},{obs_z}),({obs_x},{by + 1},{obs_z})) expect: ok in 12s"],
        expect_ok=True,
    )

    # Optional TTF partial build before restock (~45%)
    do_partial_ttf = rng.random() < 0.45
    if do_partial_ttf:
        rec.emit_turn(
            [f"<act> build {plan_name} at=({bx},{by},{bz}) facing=south expect: built({plan_name})>=100 in 2m"],
            masked_failure=True,
            expect_ok=False,
        )
        rec.add_obs()
        rec.emit_turn(
            [
                make_unique_think(
                    rng,
                    lang,
                    [
                        "pose partielle {plan} : retirer {wall} restants du coffre {c}",
                        "manque {wall} sur {plan} : reappro depuis {c} puis reprise",
                    ],
                    [
                        "partial {plan}: withdraw remaining {wall} from {c}",
                        "short {wall} on {plan}: restock from {c} and resume",
                    ],
                    {"plan": plan_name, "wall": wall_blk, "c": cref},
                ),
                f"<act> take {wall_blk} n=8 chest={cref} expect: have({wall_blk})>=+8 in 15s",
            ],
            corrective=True,
            expect_ok=True,
        )
    else:
        # Clean restock from chest before building
        rec.emit_turn(
            [f"<act> take {wall_blk} n=8 chest={cref} expect: have({wall_blk})>=+8 in 15s"],
            expect_ok=True,
        )

    # Final build to 100%
    say_done = pick_phrase(
        rng,
        lang,
        ["Parcelle degagee et stock complet, je termine {plan}.", "Terrain propre, j'assemble {plan}."],
        ["Site cleared and materials stocked, finishing {plan}.", "Pad clear and stocked, building {plan} now."],
        plan=plan_name,
    )
    rec.emit_turn(
        [
            f"<say> {say_done}",
            f"<act> build {plan_name} at=({bx},{by},{bz}) facing=south expect: built({plan_name})>=100 in 2m",
        ],
        expect_ok=True,
    )
    return rec.build_record(
        ep_id=ep_id,
        root_id=f"root_{ep_id}",
        parent_id=None,
        cluster_id=f"cf_{ep_id}",
        family=FAMILY_G5,
        subfamily="g5_forest_obstacle_build",
        seed=seed,
        actors=[player],
        lang=lang,
        night_category=None,
        evidence={"plan": plan_name, "cleared_obstacle": log_blk, "partial_ttf": do_partial_ttf},
    )


def _gen_g5_chest_logistics(seed: int, rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Chest withdrawal + exact single delivery without double-giving + storing surplus."""
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    give_item, give_n, store_item, store_n = rng.choice([
        ("torch", rng.randint(4, 12), "cobblestone", rng.randint(12, 24)),
        ("oak_planks", rng.randint(8, 16), "dirt", rng.randint(10, 20)),
        ("coal", rng.randint(4, 10), "cobblestone", rng.randint(8, 20)),
        ("cooked_beef", rng.randint(3, 6), "oak_log", rng.randint(6, 14)),
    ])
    chest_qty = give_n + rng.randint(6, 16)
    ep_id = f"g5_logi_{give_item}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(2000, 9000))
    p = ensure_flat_work_area(w, radius=4)
    w.setup(cmd="chest", pos=[p[0] + 1, p[1], p[2]], items=[[give_item, chest_qty]])
    w.setup(cmd="give", item=store_item, n=store_n)
    w.setup(cmd="spawn", mob="player", name=player, pos=[p[0] - 2, p[1], p[2]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    rec.add_chat(
        player,
        pick_phrase(
            rng,
            lang,
            [
                "Prends exactement {n} {item} dans le coffre pour moi, puis range tes {sn} {sitem}.",
                "Passe-moi {n} {item} du coffre et stocke ton surplus de {sitem}.",
            ],
            [
                "Grab exactly {n} {item} from the chest for me, then store your {sn} {sitem}.",
                "Bring me {n} {item} from the chest and stash your extra {sitem}.",
            ],
            n=give_n,
            item=give_item,
            sn=store_n,
            sitem=store_item,
        ),
    )

    th = make_unique_think(
        rng,
        lang,
        [
            "{c} contient {cq} {it} : retirer {n} exact, donner 1x a {pl}, ranger {sitem}",
            "logistique exacte : prendre {n}/{cq} {it} de {c}, livrer {pl} puis stocker {sn} {sitem}",
        ],
        [
            "{c} holds {cq} {it}: take exact {n}, single give to {pl}, store {sitem}",
            "exact transfer: pull {n}/{cq} {it} from {c}, deliver {pl}, store {sn} {sitem}",
        ],
        {"c": cref, "cq": chest_qty, "it": give_item, "n": give_n, "pl": player, "sitem": store_item, "sn": store_n},
    )
    rec.emit_turn(
        [th, f"<act> take {give_item} n={give_n} chest={cref} expect: have({give_item})>=+{give_n} in 15s"],
        expect_ok=True,
    )
    # Deliver ONCE (exact quantity, verify `<ev> gave`)
    out_give = rec.emit_turn(
        [
            f"<say> " + pick_phrase(
                rng,
                lang,
                ["Voila tes {n} {it} exacts, je range le reste dans le coffre.", "Tiens les {n} {it}, je stocke les {sitem} ensuite."],
                ["Here are your exact {n} {it}, storing the {sitem} next.", "Delivered {n} {it}, stashing {sitem} in the chest now."],
                n=give_n,
                it=give_item,
                sitem=store_item,
            ),
            f"<act> give #player.{player} {give_item} n={give_n} expect: have({give_item})==0 in 15s",
        ],
        expect_ok=True,
    )
    assert any(f"<ev> gave {give_n} {give_item}" in l for l in out_give), out_give
    # Store surplus (routine -> omit <think>)
    rec.emit_turn(
        [f"<act> store chest={cref} filter={store_item} expect: stored({store_item})>=+{store_n} in 15s"],
        expect_ok=True,
    )
    assert w.state()["inv"].get(give_item, 0) == 0
    assert w.state()["stored"].get(store_item, 0) >= store_n
    return rec.build_record(
        ep_id=ep_id,
        root_id=f"root_{ep_id}",
        parent_id=None,
        cluster_id=f"cf_{ep_id}",
        family=FAMILY_G5,
        subfamily="g5_chest_logistics",
        seed=seed,
        actors=[player],
        lang=lang,
        night_category=None,
        evidence={"delivered": {give_item: give_n}, "stored": {store_item: store_n}, "double_give": False},
    )


def generate_g5_episode(seed: int, rng: random.Random, sub_idx: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if sub_idx % 2 == 0:
        return _gen_g5_forest_obstacle_build(seed, rng)
    return _gen_g5_chest_logistics(seed, rng)


# ---------------------------------------------------------------------------
# FAMILY G6 — Long-Horizon 20–60+ Turn Multi-Tasking with Reconstructed Compaction
# ---------------------------------------------------------------------------


def generate_g6_episode(seed: int, rng: random.Random, tier_idx: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """20–62 turn multi-commitment episode with mid-stream interruptions, priority swaps,
    cancellations (NEVER executed!), and 1–2 forced `CognitiveEpisode.compact()` calls."""
    p1, p2 = pick_players(rng, 2)
    lang = pick_lang(rng)
    # Tier targets: 40% 22-32 turns, 40% 36-48 turns, 20% 52-62 turns
    bucket_mod = tier_idx % 5
    if bucket_mod in (0, 1):
        target_turns = rng.randint(22, 32)
        tier_name = "20_35"
    elif bucket_mod in (2, 3):
        target_turns = rng.randint(36, 48)
        tier_name = "36_50"
    else:
        target_turns = rng.randint(52, 62)
        tier_name = "51_62"

    ep_id = f"g6_long_{tier_name}_{seed}"
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 6000))
    p = ensure_flat_work_area(w, radius=6)

    # Rich local base: large stone quarry, iron vein, oak & birch trunks, chest, crafting table, 2 players!
    for dy in range(2):
        for dx in range(2, 6):
            for dz in range(-2, 3):
                w.setup(cmd="setblock", pos=[p[0] + dx, p[1] + dy, p[2] + dz], block="stone")
    place_stone_seam(w, p, dx=2, dz=3, block="iron_ore", count=8)
    place_small_tree(w, p, dx=-3, dz=2, log_block="oak_log", height=5)
    place_small_tree(w, p, dx=-4, dz=3, log_block="oak_log", height=5)
    place_small_tree(w, p, dx=-3, dz=-2, log_block="birch_log", height=5)
    w.setup(cmd="setblock", pos=[p[0] + 1, p[1], p[2] - 1], block="crafting_table")
    w.setup(cmd="chest", pos=[p[0] - 1, p[1], p[2] - 1], items=[["coal", 24], ["torch", 16], ["oak_planks", 24]])
    w.setup(cmd="give", item="iron_pickaxe", n=1)
    w.setup(cmd="give", item="iron_axe", n=1)
    w.setup(cmd="give", item="stick", n=12)
    w.setup(cmd="give", item="cooked_beef", n=8)
    w.setup(cmd="spawn", mob="player", name=p1, pos=[p[0] - 2, p[1], p[2]])
    w.setup(cmd="spawn", mob="player", name=p2, pos=[p[0] - 2, p[1], p[2] + 2])

    rec = EpisodeRecorder(
        w,
        session_id=ep_id,
        header_lines=[f"base collective avec {p1} et {p2}"],
        actors=[p1, p2],
    )
    rec.add_world_header([f"base collective ({p1}, {p2})"])
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"

    # Commitment 1 (p1): main stone + furnace supply project
    rec.add_chat(
        p1,
        pick_phrase(
            rng,
            lang,
            [
                "Lance le projet carriere : mine de la pierre, fais un four et stocke le surplus dans le coffre.",
                "Demarre le chantier pierre : recolte des cobbles, prepare un four et range le rab au coffre.",
            ],
            [
                "Start the quarry project: gather stone, craft a furnace, and store surplus in the chest.",
                "Kick off the stone supply task: mine cobble, make a furnace, stash extras in the chest.",
            ],
        ),
    )

    # Turn 0: register project + mark base + start mining
    th0 = make_unique_think(
        rng,
        lang,
        [
            "projet carriere pour {p1} : marquer @camp et lancer recolte pierre",
            "debut chantier {p1} (cible {tt} tours) : creer projet + miner stone",
        ],
        [
            "quarry project for {p1}: mark @camp and start stone mining",
            "opening {p1} project (~{tt} turns): track project + mine stone",
        ],
        {"p1": p1, "tt": target_turns},
    )
    rec.emit_turn(
        [
            th0,
            '<meta> project new carriere goal="fournir pierre et four au camp"',
            '<meta> task add "miner pierre et crafter four" project=carriere',
            "<meta> mark camp",
            f"<say> " + pick_phrase(
                rng,
                lang,
                ["C'est parti, je cree le projet carriere et j'attaque la pierre.", "Je lance le suivi du projet et je commence a miner."],
                ["On it, tracking the quarry project and starting on stone.", "Project logged, starting the stone harvest now."],
            ),
            "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s",
        ],
        expect_ok=True,
    )

    # Optional mid-stream TTF (missing_items on furnace before enough cobble) ~35%
    do_ttf = rng.random() < 0.35
    cancelled_item = "stone_shovel"  # Never crafted once cancelled!
    cancelled_triggered = False
    priority_swapped = False
    compaction_1_at = max(8, target_turns // 3)
    compaction_2_at = max(16, (2 * target_turns) // 3)
    compactions_done = 0

    # Build a diverse verified multi-turn work loop hitting exact `target_turns`
    step = 1
    while rec._turn_idx < target_turns - 2:
        t_cur = rec._turn_idx
        inv = w.state()["inv"]

        # Mid-stream interruption 1: p2 asks for a secondary task that will later be CANCELLED!
        if t_cur == 4:
            rec.add_chat(
                p2,
                pick_phrase(
                    rng,
                    lang,
                    [
                        "Quand tu auras un moment, prepare-moi une pelle en pierre et 4 torches.",
                        "Ajoute une pelle en pierre et 4 torches sur ta liste pour moi stp.",
                    ],
                    [
                        "When you get a moment, craft me a stone shovel and 4 torches.",
                        "Queue up a stone shovel and 4 torches for me after this.",
                    ],
                ),
            )
            rec.emit_turn(
                [
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "2e engagement ({p2}) note sans couper {p1} : continuer pierre",
                            "demande {p2} en file d attente pendant avancee carriere",
                        ],
                        [
                            "logged {p2} secondary request without interrupting {p1}",
                            "queuing {p2} request while advancing quarry batch",
                        ],
                        {"p1": p1, "p2": p2},
                    ),
                    '<meta> task add "pelle pierre et 4 torches pour allie" project=carriere',
                    "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s",
                ],
                expect_ok=True,
            )
            step += 1
            continue

        # Optional TTF on furnace at turn 6 if short cobble
        if do_ttf and t_cur == 6 and inv.get("cobblestone", 0) < 8:
            rec.emit_turn(
                ["<act> craft furnace expect: have(furnace)>=+1 in 10s"],
                masked_failure=True,
                expect_ok=False,
            )
            rec.add_obs()
            need_c = 8 - w.state()["inv"].get("cobblestone", 0)
            rec.emit_turn(
                [
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "four bloque (missing_items), reste {nc} cobble a miner",
                            "manque {nc} pierres pour le four : extraire avant craft",
                        ],
                        [
                            "furnace failed missing_items: need {nc} more cobble",
                            "short {nc} stone for furnace: mine deficit first",
                        ],
                        {"nc": need_c},
                    ),
                    f"<act> mine stone n={need_c} expect: have(cobblestone)>=+{need_c} in 20s",
                ],
                corrective=True,
                expect_ok=True,
            )
            step += 2
            continue

        # Priority swap interruption from p2 right before compaction 1!
        if not priority_swapped and t_cur == compaction_1_at - 1:
            priority_swapped = True
            rec.add_chat(
                p2,
                pick_phrase(
                    rng,
                    lang,
                    [
                        "Priorite changement : passe-moi d'abord 4 torches du coffre avant le reste !",
                        "Fais d'abord les 4 torches du coffre pour moi stp, la pierre attendra.",
                    ],
                    [
                        "Priority swap: bring me 4 torches from the chest first before anything else!",
                        "Handle the 4 torches from the chest first please, stone can wait.",
                    ],
                ),
            )
            rec.emit_turn(
                [
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "inversion {p2} (t{t}) : pause {p1}, 4 torches de {c}",
                            "priorite {p2} a t{t} : prendre 4 torches ({c})",
                            "swap ordre {p2}/{p1} t{t} : retirer 4 torches de {c}",
                        ],
                        [
                            "override {p2} (t{t}): pause {p1}, pull 4 torches ({c})",
                            "urgent {p2} swap at t{t}: take 4 torches from {c}",
                        ],
                        {"p1": p1, "p2": p2, "c": cref, "t": t_cur},
                    ),
                    f"<say> " + pick_phrase(
                        rng,
                        lang,
                        ["Compris {p2}, je mets la pierre en pause et je t'apporte 4 torches.", "Je passe sur tes 4 torches en priorite {p2}."],
                        ["Got it {p2}, pausing stone to grab your 4 torches first.", "Switching to your 4 torches right now {p2}."],
                        p2=p2,
                    ),
                    f"<act> take torch n=4 chest={cref} expect: have(torch)>=+4 in 15s",
                ],
                expect_ok=True,
            )
            step += 1
            continue

        # Forced Reconstructed Compaction #1 (preserves verbatim active <chat>, masks replay_line_indices!)
        if compactions_done == 0 and t_cur >= compaction_1_at:
            fresh_obs = rec.compact(reason="token_budget")
            cref = find_obs_chest_ref(fresh_obs) or "$c0"
            compactions_done += 1
            # Immediately deliver the 4 torches to p2 right after compaction with concise re-orientation <think>!
            if w.state()["inv"].get("torch", 0) >= 4:
                rec.emit_turn(
                    [
                        make_unique_think(
                            rng,
                            lang,
                            [
                                "post-compaction t{t} : 4 torches en sac pour {p2}, livrer 1x",
                                "memoire compactee t{t}, {p2} attend 4 torches : give direct",
                            ],
                            [
                                "post-compaction t{t}: 4 torches held for {p2}, deliver once",
                                "compacted at t{t}, {p2} waiting for 4 torches: give now",
                            ],
                            {"t": t_cur, "p2": p2},
                        ),
                        f"<act> give #player.{p2} torch n=4 expect: have(torch)>=0 in 15s",
                    ],
                    expect_ok=True,
                )
                step += 1
                continue

        # Explicit Cancellation from p2 right before compaction 2 (NEVER execute cancelled stone_shovel!)
        if not cancelled_triggered and t_cur == compaction_2_at - 1:
            cancelled_triggered = True
            rec.add_chat(
                p2,
                pick_phrase(
                    rng,
                    lang,
                    [
                        "Annule la pelle en pierre finalement, j'en ai trouve une. Reprends le chantier de {p1}.",
                        "Laisse tomber la pelle en pierre, plus besoin ! Retourne aider {p1}.",
                    ],
                    [
                        "Cancel the stone shovel, I found one. Go back to helping {p1}.",
                        "Nevermind on the stone shovel, skip it and resume {p1}'s work.",
                    ],
                    p1=p1,
                ),
            )
            rec.emit_turn(
                [
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "annulation {p2} : abandonner {item}, reprendre {p1}",
                            "{p2} annule {item} : ne pas crafter, retour carriere {p1}",
                        ],
                        [
                            "{p2} cancelled {item}: drop it and resume {p1}'s project",
                            "cancellation logged for {item}, resuming {p1} quarry",
                        ],
                        {"p2": p2, "p1": p1, "item": cancelled_item},
                    ),
                    f"<say> " + pick_phrase(
                        rng,
                        lang,
                        ["Bien note {p2}, j'annule la pelle et je reprends pour {p1}.", "OK, pelle annulee, je retourne sur la carriere."],
                        ["Copy {p2}, cancelling the shovel and returning to {p1}'s task.", "Shovel dropped, back on the quarry work."],
                        p2=p2,
                        p1=p1,
                    ),
                    "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s",
                ],
                expect_ok=True,
            )
            step += 1
            continue

        # Forced Reconstructed Compaction #2 on longer episodes (>= 36 turns)
        if compactions_done == 1 and target_turns >= 34 and t_cur >= compaction_2_at:
            fresh_obs = rec.compact(reason="token_budget")
            cref = find_obs_chest_ref(fresh_obs) or "$c0"
            compactions_done += 1

        # Routine varied progress actions (~25% include a brief factual state check <think> so overall omission hits 55-70%)
        phase = step % 7
        add_step_think = (step % 4 == 0)
        cob_now = inv.get("cobblestone", 0)
        iron_now = inv.get("raw_iron", 0)
        plk_now = inv.get("oak_planks", 0)
        if phase == 0 and cob_now >= 8 and inv.get("furnace", 0) == 0:
            segs = [
                make_unique_think(
                    rng,
                    lang,
                    [
                        "t{t} {c} cobbles ({p1}/{p2}) : craft four",
                        "stock {c} cobbles a t{t} pour {p1} : furnace",
                        "{p1} t{t} : {c} pierres pretes pour four",
                    ],
                    [
                        "t{t} {c} cobble ({p1}/{p2}): craft furnace",
                        "hit {c} cobble at t{t} for {p1}: furnace now",
                    ],
                    {"t": t_cur, "c": cob_now, "p1": p1, "p2": p2},
                ),
                "<act> craft furnace expect: have(furnace)>=+1 in 12s",
            ]
            rec.emit_turn(segs, expect_ok=True)
        elif phase == 1 and cob_now >= 10:
            segs = []
            if add_step_think:
                segs.append(
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "t{t} sac {c} cobbles ({p1}) : stocker en {cf}",
                            "{c} cobbles a t{t} ({p1}/{p2}) -> coffre {cf}",
                            "decharger {c} cobbles vers {cf} (t{t}, {p1})",
                        ],
                        [
                            "t{t} {c} cobble ({p1}): offload surplus to {cf}",
                            "{c} cobble at t{t} ({p1}/{p2}): store in {cf}",
                        ],
                        {"t": t_cur, "c": cob_now, "cf": cref, "p1": p1, "p2": p2},
                    )
                )
            segs.append(f"<act> store chest={cref} filter=cobblestone expect: stored(cobblestone)>=+1 in 15s")
            rec.emit_turn(segs, expect_ok=True)
        elif phase == 2:
            # Replenish stone seam if getting low
            place_stone_seam(w, p, dx=2, dz=0, block="stone", count=4)
            segs = []
            if add_step_think:
                segs.append(
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "t{t} carriere {p1} ({c}c, {ir} fer) : +2 stone",
                            "lot {p1} t{t}, {c} cobbles + {ir} fer : miner 2",
                            "suite {p1}/{p2} t{t} ({c}c) : extraire 2 pierres",
                        ],
                        [
                            "t{t} {p1} quarry ({c}c, {ir} iron): mine 2 stone",
                            "batch t{t} for {p1}, {c} cobble + {ir} raw: +2 stone",
                        ],
                        {"t": t_cur, "p1": p1, "p2": p2, "c": cob_now, "ir": iron_now},
                    )
                )
            segs.append("<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s")
            rec.emit_turn(segs, expect_ok=True)
        elif phase == 3:
            place_small_tree(w, p, dx=-3, dz=2, log_block="oak_log", height=3)
            segs = []
            if add_step_think:
                segs.append(
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "t{t} bois ({pk}p, {p1}) : 1 oak_log",
                            "appoint oak_log t{t} ({c}c, {p1})",
                        ],
                        [
                            "t{t} wood ({pk}p, {p1}): 1 oak_log",
                            "quick log t{t} ({c}c, {p1})",
                        ],
                        {"t": t_cur, "pk": plk_now, "p1": p1, "c": cob_now},
                    )
                )
            segs.append("<act> mine oak_log n=1 expect: have(oak_log)>=+1 in 20s")
            rec.emit_turn(segs, expect_ok=True)
        elif phase == 4 and inv.get("oak_log", 0) >= 1:
            rec.emit_turn(
                ["<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s"],
                expect_ok=True,
            )
        elif phase == 5:
            place_stone_seam(w, p, dx=2, dz=3, block="iron_ore", count=3)
            segs = []
            if add_step_think:
                segs.append(
                    make_unique_think(
                        rng,
                        lang,
                        [
                            "t{t} fer ({ir} bruts, {p1}) : +1 iron_ore",
                            "t{t} filon fer ({ir} en sac, {p1}) : 1 bloc",
                        ],
                        [
                            "t{t} iron seam ({ir} raw, {p1}): +1 ore",
                            "t{t} iron_pickaxe ({ir} raw, {p1}): mine 1",
                        ],
                        {"t": t_cur, "ir": iron_now, "p1": p1},
                    )
                )
            segs.append("<act> mine iron_ore n=1 expect: have(raw_iron)>=+1 in 20s")
            rec.emit_turn(segs, expect_ok=True)
        else:
            if plk_now >= 8:
                rec.emit_turn(
                    [f"<act> store chest={cref} filter=oak_planks expect: stored(oak_planks)>=+1 in 15s"],
                    expect_ok=True,
                )
            else:
                place_stone_seam(w, p, dx=3, dz=-1, block="stone", count=4)
                segs = []
                if add_step_think:
                    segs.append(
                        make_unique_think(
                            rng,
                            lang,
                            [
                                "t{t} relance pierre ({c} cobble, {p2} annule ok)",
                                "lot pierre t{t} pour {p1}, {c} en sac",
                            ],
                            [
                                "t{t} stone batch ({c} cobble, {p2} cancel kept)",
                                "stone progress t{t} for {p1}, {c} held",
                            ],
                            {"t": t_cur, "c": cob_now, "p1": p1, "p2": p2},
                        )
                    )
                segs.append("<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s")
                rec.emit_turn(segs, expect_ok=True)

        # Occasional brief mid-stream check-in <think> every ~10 turns (keeps omission ~65-75% in G6)
        step += 1

    # Penultimate turn: ensure furnace crafted & surplus stored
    if w.state()["inv"].get("furnace", 0) == 0 and w.state()["inv"].get("cobblestone", 0) >= 8:
        rec.emit_turn(["<act> craft furnace expect: have(furnace)>=+1 in 12s"], expect_ok=True)
    else:
        place_stone_seam(w, p, dx=2, dz=0, block="stone", count=4)
        rec.emit_turn(["<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"], expect_ok=True)

    # Final closing turn: mark project done & concise proof-based report to p1
    st_end = w.state()
    stored_cob = st_end["stored"].get("cobblestone", 0)
    have_cob = st_end["inv"].get("cobblestone", 0)
    have_iron = st_end["inv"].get("raw_iron", 0)
    rec.emit_turn(
        [
            make_unique_think(
                rng,
                lang,
                [
                    "bilan {p1} : {sc} cobble coffre, {hc} en sac, {ir} fer, pelle annulee respectee",
                    "cloture carriere ({tt} tours) : {sc} stockes, zero action annulee executee",
                ],
                [
                    "closing {p1} quarry: {sc} cobble stored, {hc} held, {ir} iron, cancel respected",
                    "wrapping {tt}-turn project: {sc} stored, cancelled shovel never crafted",
                ],
                {"p1": p1, "sc": stored_cob, "hc": have_cob, "ir": have_iron, "tt": rec._turn_idx + 1},
            ),
            "<meta> project done carriere",
            f"<say> " + pick_phrase(
                rng,
                lang,
                [
                    "Projet carriere boucle {p1} : {sc} cobbles ranges au coffre et {ir} fer brut recuperes.",
                    "C'est bon {p1}, la carriere est cloturee ({sc} cobbles stockes, {ir} fer).",
                ],
                [
                    "Quarry project wrapped {p1}: {sc} cobble stored in chest and {ir} raw iron gathered.",
                    "All set {p1}, quarry complete with {sc} cobble stored and {ir} raw iron.",
                ],
                p1=p1,
                sc=stored_cob,
                ir=have_iron,
            ),
            f"<act> goto @camp dist=2 expect: dist(@camp)<=3 in 15s",
        ],
        expect_ok=True,
    )

    # Strict anti-cancellation-violation check: NEVER crafted the cancelled `stone_shovel`!
    assert w.state()["inv"].get(cancelled_item, 0) == 0
    assert "craft stone_shovel" not in "\n".join(rec.full_lines)
    assert rec.has_compaction and len(rec.replay_line_indices) > 0
    assert rec._turn_idx >= 20

    return rec.build_record(
        ep_id=ep_id,
        root_id=f"root_{ep_id}",
        parent_id=None,
        cluster_id=f"cf_{ep_id}",
        family=FAMILY_G6,
        subfamily=f"g6_long_{tier_name}",
        seed=seed,
        actors=[p1, p2],
        lang=lang,
        night_category=None,
        evidence={
            "turns": rec._turn_idx,
            "compactions": rec.pilot.m["compactions"],
            "cancelled_item_crafted": False,
            "priority_swapped": priority_swapped,
            "stored_cobblestone": stored_cob,
        },
    )


# ---------------------------------------------------------------------------
# Batch JS Validation (`dsl/parse.js` via Node subprocess)
# ---------------------------------------------------------------------------


def validate_turns_js_batch(turn_items: Sequence[Dict[str, Any]], root: Path = ROOT) -> Tuple[int, List[str]]:
    """Batch-validate all `(src, ctx)` turns against `dsl/parse.js::parseTurn` in one Node call."""
    if not turn_items:
        return 0, []
    js_script = r"""
const fs = require('fs');
const { parseTurn } = require('./dsl/parse.js');
const lines = fs.readFileSync(0, 'utf8').split('\n');
let checked = 0;
const errors = [];
for (let i = 0; i < lines.length; i++) {
  const ln = lines[i].trim();
  if (!ln) continue;
  const item = JSON.parse(ln);
  checked++;
  const r = parseTurn(item.src, item.ctx);
  if (!r || !r.ok) {
    errors.push({ idx: i, ep_id: item.ep_id || '', error: r ? r.error : 'null', line: r ? r.line : -1, src: item.src });
  }
}
process.stdout.write(JSON.stringify({ checked, errors }) + '\n');
"""
    payload = "\n".join(json.dumps(it, ensure_ascii=False) for it in turn_items) + "\n"
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(root),
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    errs = [f"[{e['ep_id']}#{e['idx']}] {e['error']} | {e['src'][:100]}" for e in out.get("errors", [])]
    return int(out.get("checked", 0)), errs


# ---------------------------------------------------------------------------
# Task Planning & Multiprocessing Worker Engine
# ---------------------------------------------------------------------------


def plan_generation_tasks(
    total_episodes: int,
    seed_base: int = 100000,
    family_weights: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Create a deterministic, disjoint-seed task list across all 6 families.

    Default proportions (v7.1):
      G1: 22% (pairs) | G2: 16% (pairs) | G3: 18% (exact 45/25/15/10/5 night)
      G4: 21% (100% TTF) | G5: 13% (build/logistics) | G6: 10% (20-62 turn compaction)
    Optional `family_weights` accepts keys G1..G6 or full family names (e.g. `G5_build_logistics`).
    """
    assert is_valid_train_seed(seed_base, split="sft"), f"Invalid seed_base: {seed_base}"

    w = {"G1": 0.22, "G2": 0.16, "G3": 0.18, "G4": 0.21, "G5": 0.13, "G6": 0.10}
    if family_weights:
        alias = {
            "G1": "G1", FAMILY_G1: "G1",
            "G2": "G2", FAMILY_G2: "G2",
            "G3": "G3", FAMILY_G3: "G3",
            "G4": "G4", FAMILY_G4: "G4",
            "G5": "G5", FAMILY_G5: "G5",
            "G6": "G6", FAMILY_G6: "G6",
        }
        custom = {k: 0.0 for k in w}
        for raw_k, val in family_weights.items():
            ck = alias.get(str(raw_k).strip())
            if ck is None:
                raise ValueError(f"Unknown family weight key: {raw_k}")
            custom[ck] = max(0.0, float(val))
        tot_w = sum(custom.values())
        if tot_w <= 0.0:
            raise ValueError("family_weights sum must be > 0")
        w = {k: v / tot_w for k, v in custom.items()}

    # Compute exact episode targets per family (even counts for twin families G1 & G2)
    def _tgt(key: str, even: bool = False) -> int:
        if w[key] <= 0.0:
            return 0
        raw_n = max(2 if even else 1, int(round(total_episodes * w[key])))
        return (raw_n // 2 * 2) if even else raw_n

    n_g1 = _tgt("G1", even=True)
    n_g2 = _tgt("G2", even=True)
    n_g3 = _tgt("G3")
    n_g4 = _tgt("G4")
    n_g5 = _tgt("G5")
    n_g6 = max(0 if w["G6"] <= 0.0 else 1, total_episodes - (n_g1 + n_g2 + n_g3 + n_g4 + n_g5))

    # Adjust if rounding caused overshoot/undershoot
    while (n_g1 + n_g2 + n_g3 + n_g4 + n_g5 + n_g6) > total_episodes:
        if n_g1 >= 2:
            n_g1 -= 2
        elif n_g2 >= 2:
            n_g2 -= 2
        elif n_g4 >= 1:
            n_g4 -= 1
        elif n_g3 >= 1:
            n_g3 -= 1
        elif n_g5 >= 1:
            n_g5 -= 1
        elif n_g6 >= 1:
            n_g6 -= 1
        else:
            break
    while (n_g1 + n_g2 + n_g3 + n_g4 + n_g5 + n_g6) < total_episodes:
        if w["G5"] >= w["G4"]:
            n_g5 += 1
        else:
            n_g4 += 1

    tasks: List[Dict[str, Any]] = []
    cur_seed = int(seed_base)

    def _next_seed() -> int:
        nonlocal cur_seed
        while not is_valid_train_seed(cur_seed, split="sft") or cur_seed > TRAIN_SFT_SEED_RANGE[1]:
            cur_seed += 1
            if cur_seed > TRAIN_SFT_SEED_RANGE[1]:
                raise RuntimeError("Exhausted TRAIN_SFT_SEED_RANGE (100000..599999)")
        s = cur_seed
        cur_seed += 1
        return s

    for i in range(n_g1 // 2):
        tasks.append({"family": FAMILY_G1, "seed": _next_seed(), "sub_idx": i})
    for i in range(n_g2 // 2):
        tasks.append({"family": FAMILY_G2, "seed": _next_seed(), "sub_idx": i})

    # Pair each G3 combat_or_retreat (15%) with a cloned safe_local_work (15%) twin!
    night_sched = build_night_bucket_schedule(n_g3)
    night_cnt = Counter(night_sched)
    n_night_pairs = min(night_cnt["safe_local_work"], night_cnt["combat_or_retreat"])
    for i in range(n_night_pairs):
        tasks.append({"family": FAMILY_G3, "seed": _next_seed(), "bucket": "twin_safe_vs_threat", "sub_idx": i})
    night_cnt["safe_local_work"] -= n_night_pairs
    night_cnt["combat_or_retreat"] -= n_night_pairs
    rem_idx = n_night_pairs
    for bname, _ in NIGHT_BUCKET_WEIGHTS:
        for _ in range(night_cnt[bname]):
            tasks.append({"family": FAMILY_G3, "seed": _next_seed(), "bucket": bname, "sub_idx": rem_idx})
            rem_idx += 1

    for i in range(n_g4):
        tasks.append({"family": FAMILY_G4, "seed": _next_seed(), "sub_idx": i})
    for i in range(n_g5):
        tasks.append({"family": FAMILY_G5, "seed": _next_seed(), "sub_idx": i})
    for i in range(n_g6):
        tasks.append({"family": FAMILY_G6, "seed": _next_seed(), "sub_idx": i})

    return tasks


def _execute_task_chunk(chunk: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Worker function: executes a chunk of generation tasks in Rust `m2x_sim`."""
    records: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []

    for task in chunk:
        fam = task["family"]
        base_seed = int(task["seed"])
        last_err: Optional[Exception] = None
        produced: Optional[List[Tuple[Dict[str, Any], List[Dict[str, Any]]]]] = None
        for attempt in range(8):
            seed = base_seed if attempt == 0 else (100000 + ((base_seed + attempt * 7919 - 100000) % 499000))
            rng = random.Random(seed * 2654435761 ^ hash((fam, attempt)) & 0xFFFFFFFF)
            try:
                if fam == FAMILY_G1:
                    produced = generate_g1_pair(seed, rng, int(task["sub_idx"]))
                elif fam == FAMILY_G2:
                    produced = generate_g2_pair(seed, rng)
                elif fam == FAMILY_G3:
                    if str(task["bucket"]) == "twin_safe_vs_threat":
                        produced = generate_g3_night_twin_pair(seed, rng)
                    else:
                        produced = [_gen_g3_episode(seed, rng, str(task["bucket"]))]
                elif fam == FAMILY_G4:
                    produced = [generate_g4_episode(seed, rng, int(task["sub_idx"]))]
                elif fam == FAMILY_G5:
                    produced = [generate_g5_episode(seed, rng, int(task["sub_idx"]))]
                elif fam == FAMILY_G6:
                    produced = [generate_g6_episode(seed, rng, int(task["sub_idx"]))]
                else:
                    raise ValueError(f"Unknown family: {fam}")
                break
            except AssertionError as exc:
                last_err = exc
                produced = None
        if produced is None:
            raise AssertionError(f"Failed task {fam} seed={base_seed} after 8 attempts: {last_err}")
        for rec, turns in produced:
            records.append(rec)
            for t in turns:
                t["ep_id"] = rec["id"]
                js_turns.append(t)

    return records, js_turns


# ---------------------------------------------------------------------------
# Corpus Audit & Statistics Computation
# ---------------------------------------------------------------------------


def compute_corpus_stats(
    records: Sequence[Dict[str, Any]],
    *,
    js_checked: int,
    js_errors: Sequence[str],
    decontam_leaks: int,
    elapsed_s: float,
) -> Dict[str, Any]:
    fam_counts = Counter(r["family"] for r in records)
    subfam_counts = Counter(r["subfamily"] for r in records)
    lang_counts = Counter(r["lang"] for r in records)
    night_counts = Counter(r["night_category"] for r in records if r.get("night_category"))

    total_ep = len(records)
    total_tokens = sum(int(r["token_est"]) for r in records)
    total_turns = sum(int(r["turns_count"]) for r in records)
    ttf_ep = sum(1 for r in records if r.get("has_ttf"))
    compact_ep = sum(1 for r in records if r.get("has_compaction"))

    think_norms: Counter[str] = Counter()
    all_think_tokens: List[int] = []
    total_think_turns = 0
    for r in records:
        ts = r.get("think_stats", {})
        total_think_turns += int(ts.get("think_turns", 0))
        all_think_tokens.extend(ts.get("think_tokens", []))
        for ln in r["text"].splitlines():
            if ln.startswith("<think>"):
                think_norms[normalize_think_text(ln)] += 1

    all_think_tokens.sort()
    think_p50 = all_think_tokens[len(all_think_tokens) // 2] if all_think_tokens else 0
    think_p95 = all_think_tokens[int(0.95 * (len(all_think_tokens) - 1))] if all_think_tokens else 0
    think_max = all_think_tokens[-1] if all_think_tokens else 0
    think_omission_pct = round(100.0 * (total_turns - total_think_turns) / max(1, total_turns), 2)

    top_cliche = think_norms.most_common(1)[0] if think_norms else ("", 0)
    max_cliche_pct = round(100.0 * top_cliche[1] / max(1, total_think_turns), 4)

    g3_total = sum(night_counts.values())
    night_dist_pct = {
        k: round(100.0 * night_counts.get(k, 0) / max(1, g3_total), 2)
        for k, _ in NIGHT_BUCKET_WEIGHTS
    }

    g6_turns = [r["turns_count"] for r in records if r["family"] == FAMILY_G6]
    quality_scores = [float(r["quality_score"]) for r in records]
    exposed_wait_until_day = sum(1 for r in records if "until(day)" in r["text"])

    return {
        "episodes": total_ep,
        "elapsed_s": round(elapsed_s, 2),
        "episodes_per_sec": round(total_ep / max(1e-6, elapsed_s), 2),
        "total_tokens_est": total_tokens,
        "mean_tokens_per_ep": round(total_tokens / max(1, total_ep), 1),
        "total_turns": total_turns,
        "families": dict(sorted(fam_counts.items())),
        "subfamilies": dict(sorted(subfam_counts.items())),
        "languages_pct": {k: round(100.0 * v / max(1, total_ep), 2) for k, v in sorted(lang_counts.items())},
        "ttf_episodes": ttf_ep,
        "ttf_pct": round(100.0 * ttf_ep / max(1, total_ep), 2),
        "compaction_episodes": compact_ep,
        "compaction_pct": round(100.0 * compact_ep / max(1, total_ep), 2),
        "g6_turns_min": min(g6_turns) if g6_turns else 0,
        "g6_turns_mean": round(sum(g6_turns) / max(1, len(g6_turns)), 1) if g6_turns else 0.0,
        "g6_turns_max": max(g6_turns) if g6_turns else 0,
        "night_counts": dict(night_counts),
        "night_dist_pct": night_dist_pct,
        "exposed_wait_until_day_count": exposed_wait_until_day,
        "think_turns": total_think_turns,
        "think_omission_pct": think_omission_pct,
        "think_tokens_p50": think_p50,
        "think_tokens_p95": think_p95,
        "think_tokens_max": think_max,
        "unique_normalized_thinks": len(think_norms),
        "max_cliche_pct": max_cliche_pct,
        "top_cliche": {"text": top_cliche[0], "count": top_cliche[1]},
        "quality_min": round(min(quality_scores), 4) if quality_scores else 0.0,
        "quality_mean": round(sum(quality_scores) / max(1, len(quality_scores)), 4) if quality_scores else 0.0,
        "py_turns_validated": total_turns,
        "js_turns_validated": js_checked,
        "js_validation_errors": len(js_errors),
        "decontamination_leaks": decontam_leaks,
    }


def generate_batch(
    episodes: int,
    *,
    workers: int = 4,
    seed_base: int = 100000,
    out_dir: Optional[Path] = None,
    run_js_check: bool = True,
    run_decontam: bool = True,
    family_weights: Optional[Dict[str, float]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run full verified counterfactual generation pipeline and optionally write JSONL + stats."""
    t0 = time.perf_counter()
    tasks = plan_generation_tasks(episodes, seed_base=seed_base, family_weights=family_weights)

    # Split tasks into balanced interleaved chunks so heavy G6 episodes are evenly spread across workers
    n_workers = max(1, min(int(workers), len(tasks)))
    chunks: List[List[Dict[str, Any]]] = [[] for _ in range(n_workers)]
    for i, task in enumerate(tasks):
        chunks[i % n_workers].append(task)

    all_records: List[Dict[str, Any]] = []
    all_js_turns: List[Dict[str, Any]] = []

    if n_workers == 1:
        recs, jturns = _execute_task_chunk(chunks[0])
        all_records.extend(recs)
        all_js_turns.extend(jturns)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_execute_task_chunk, ch) for ch in chunks if ch]
            for fut in as_completed(futs):
                recs, jturns = fut.result()
                all_records.extend(recs)
                all_js_turns.extend(jturns)

    # Deterministic ordering by (family, seed, id)
    all_records.sort(key=lambda r: (r["family"], r["seed"], r["id"]))

    # Batch-validate 100% of turns with `dsl/parse.js` via Node
    js_checked = 0
    js_errors: List[str] = []
    if run_js_check:
        # Validate in chunks of 4,000 turns to keep subprocess pipes crisp
        for start in range(0, len(all_js_turns), 4000):
            c_n, c_err = validate_turns_js_batch(all_js_turns[start : start + 4000])
            js_checked += c_n
            js_errors.extend(c_err)
        if js_errors:
            raise RuntimeError(f"dsl/parse.js rejected {len(js_errors)} turns: {js_errors[:5]}")

    # Zero-leak decontamination audit via `omega_v7/decontamination.py`
    decontam_leaks = 0
    if run_decontam:
        idx = DecontaminationIndex(ROOT)
        leak_samples = []
        for rec in all_records:
            res = idx.check_record(rec)
            if not res["ok"]:
                decontam_leaks += 1
                if len(leak_samples) < 5:
                    leak_samples.append((rec["id"], res["reasons"]))
        if decontam_leaks > 0:
            raise RuntimeError(f"Decontamination detected {decontam_leaks} leaks: {leak_samples}")

    elapsed = time.perf_counter() - t0
    stats = compute_corpus_stats(
        all_records,
        js_checked=js_checked,
        js_errors=js_errors,
        decontam_leaks=decontam_leaks,
        elapsed_s=elapsed,
    )

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        jsonl_file = out_path / f"rust_cf_{len(all_records)}.jsonl"
        with jsonl_file.open("w", encoding="utf-8") as fh:
            for rec in all_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats_file = out_path / f"rust_cf_{len(all_records)}_stats.json"
        stats_file.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        stats["output_jsonl"] = str(jsonl_file)
        stats["output_stats"] = str(stats_file)

    return all_records, stats


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="M2X OMEGA v7.1 Counterfactual, TTF & Long-Horizon Rust Data Factory"
    )
    ap.add_argument("--episodes", type=int, default=2000, help="Total target episodes to generate")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    ap.add_argument("--seed-base", type=int, default=100000, help="Starting SFT seed (strictly in 100000..599999)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v7" / "rust_cf", help="Output directory")
    ap.add_argument("--family-weights", default="", help="Optional weights e.g. G1=0.18,G2=0.12,G3=0.05,G4=0.25,G5=0.35,G6=0.05")
    ap.add_argument("--skip-js-check", action="store_true", help="Skip Node dsl/parse.js verification (debug only)")
    ap.add_argument("--skip-decontam", action="store_true", help="Skip decontamination gate (debug only)")
    args = ap.parse_args(argv)

    fw: Optional[Dict[str, float]] = None
    if str(args.family_weights).strip():
        fw = {}
        for part in str(args.family_weights).split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                fw[k.strip()] = float(v.strip())

    _, stats = generate_batch(
        episodes=args.episodes,
        workers=args.workers,
        seed_base=args.seed_base,
        out_dir=args.out_dir,
        run_js_check=not args.skip_js_check,
        run_decontam=not args.skip_decontam,
        family_weights=fw,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
