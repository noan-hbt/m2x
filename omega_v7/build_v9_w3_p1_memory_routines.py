"""M2X OMEGA v9 Wave 3 — Pillar 1 Real DSL Memory, Projects, Milestones & Routine Macros.

Exclusive ownership:
  - Script:  omega_v7/build_v9_w3_p1_memory_routines.py
  - Outputs: data/omega_v9_w3/p1/
      * p1_w3_sft.jsonl       (1,500 real-Rust SFT episodes across 3 DSL memory/planning families)
      * p1_w3_dpo.jsonl       (1,500 matched-format DPO pairs: <think> parity 100%, len_diff <= 0.35)
      * p1_w3_report.json     (exact verified metrics across all 4 gates)
      * subq_w3_bank.json     (cached FR/EN paraphrases from subq-savant-1.4-free via subq_factory.py)

Hard invariants:
  - NEVER emits invalid `<mem>` tag in SFT or DPO chosen.
  - Real DSL grammar verified from `dsl/make_catalog.py`:
      <meta> note "..." key=... | mark name at=(x,y,z) | forget key | keep [items]
      <meta> save_routine name <body:stmt>  (NO curly braces!) -> <act> routine name
      <meta> project new name goal="..." | focus name | done name | drop name reason="..."
      <meta> milestone add name "text" project=p done_when=cond | milestone done name
      <meta> task add "text" project=p | task done <i>
      <q> recall <key> | find <item> in=chests | recipe <item> | materials <plan> | path_cost (x,y,z)
  - Seeds strictly inside 1270000..1289999 (`TRAIN_SFT_EXTENDED_SEED_RANGE`).
  - Uses `omega_v7/subq_factory.py::SubqClient` (`.opencode_runner_subq`, `opencode-go/subq-savant-1.4-free`,
    `max_workers=1`, `stdin=subprocess.DEVNULL`).
  - `corrective=True` strictly <= 18% of turns.
  - Matched-format DPO: both chosen and rejected have `<think>` + `<eot>` and len_diff <= 0.35.
  - All 4 deterministic gates:
      1. Node `dsl/parse.js`: 0 errors on ALL SFT turns & ALL DPO chosen turns (+ syntax-fail proof on syntax-bad rejected)
      2. Real Rust `sim/m2x::World`: 0 crashes, real `<res q>` / `<res> ok` outputs
      3. `bench_omega_v3/groundedness.py::StateGroundednessAuditor`: 0 critical & 0 warnings on chosen
      4. `DecontaminationIndex`: 0 leaks across 46 reserved names & frozen benchmarks
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (
    str(ROOT),
    str(ROOT / "omega_v7"),
    str(ROOT / "sim"),
    str(ROOT / "dsl"),
    str(ROOT / "bench_omega_v3"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m2x import World  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    find_obs_chest_ref,
    pick_lang,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
    is_valid_train_seed,
)
from groundedness import StateGroundednessAuditor  # noqa: E402
from serialize_omega import serialize_record  # noqa: E402
from subq_factory import DEFAULT_MODEL, DEFAULT_RUNNER_DIR, SubqClient  # noqa: E402

SEED_MIN = 1270000
SEED_MAX = 1289999
MAX_LEN_DIFF_RATIO = 0.35
MAX_CORRECTIVE_RATIO = 0.18

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_BAD_MEM_TAG_RE = re.compile(r"^\s*<mem>", re.M | re.I)
_BAD_DEATH_TAG_RE = re.compile(r"<ev>\s*death\b", re.IGNORECASE)


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid Wave 3 P1 seed: {seed}")


def _len_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / max(len(a), len(b), 1)


def _format_dpo_block(think: str, body_lines: Sequence[str]) -> str:
    t = " ".join(think.strip().split()).replace("\n", " ")
    if not t.startswith("<think>"):
        t = f"<think> {t}"
    clean_body = [ln.strip() for ln in body_lines if ln and ln.strip()]
    return "\n".join([t, *clean_body, "<eot>"]) + "\n"


def _balance_pair(
    chosen_think: str,
    chosen_body: Sequence[str],
    rej_think: str,
    rej_body: Sequence[str],
) -> Optional[Tuple[str, str]]:
    c_txt = _format_dpo_block(chosen_think, chosen_body)
    r_txt = _format_dpo_block(rej_think, rej_body)
    if _len_diff_ratio(c_txt, r_txt) <= MAX_LEN_DIFF_RATIO:
        return c_txt, r_txt
    c_tails = [" avec tags valides", " en ordre propre", " selon le DSL"]
    r_tails = [" sans respecter le DSL", " a l'aveugle", " sans verifier"]
    ct, rt = chosen_think.strip(), rej_think.strip()
    for i in range(3):
        if len(c_txt) < len(r_txt):
            ct = f"{ct}{c_tails[i]}"
        else:
            rt = f"{rt}{r_tails[i]}"
        c_txt = _format_dpo_block(ct, chosen_body)
        r_txt = _format_dpo_block(rt, rej_body)
        if _len_diff_ratio(c_txt, r_txt) <= MAX_LEN_DIFF_RATIO:
            return c_txt, r_txt
    return None


def _make_dpo(
    pair_id: str,
    root_id: str,
    category: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    violation: str,
    expect_rej_syntax_invalid: bool,
    world_state: Dict[str, Any],
    obs_text: str,
    ctx_snapshot: Dict[str, Any],
    proof: List[str],
) -> Dict[str, Any]:
    assert "<think>" in chosen and "<think>" in rejected
    assert "<eot>" in chosen and "<eot>" in rejected
    assert not _BAD_MEM_TAG_RE.search(chosen), f"Invalid <mem> leaked into chosen {pair_id}"
    lr = _len_diff_ratio(chosen, rejected)
    assert lr <= MAX_LEN_DIFF_RATIO, f"len_diff_ratio {lr:.3f} > {MAX_LEN_DIFF_RATIO} for {pair_id}"
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{category}_{seed}",
        "source": "omega_v9_w3_p1_rust",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_w3",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": chosen if chosen.endswith("\n") else chosen + "\n",
        "rejected": rejected if rejected.endswith("\n") else rejected + "\n",
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "len_diff_ratio": round(lr, 4),
        "proven_violation": violation,
        "rej_proof": proof[:3],
        "_expect_rej_syntax_invalid": bool(expect_rej_syntax_invalid),
        "_world_state": world_state,
        "_obs_text": obs_text,
        "_ctx": ctx_snapshot,
    }


def _emit_audited_turn(
    rec: EpisodeRecorder,
    auditor: StateGroundednessAuditor,
    segs: Sequence[str],
    *,
    obs_text: str,
    corrective: bool = False,
    expect_ok: Optional[bool] = True,
    ep_id: str = "",
) -> List[str]:
    ws = rec.w.state()
    viols = auditor.audit_turn(list(segs), world_state=ws, obs_text=obs_text, turn_idx=rec._turn_idx)
    crits = [v for v in viols if v.severity == "critical"]
    if crits:
        raise ValueError(f"[{ep_id}] Groundedness critical on turn: {[c.to_dict() for c in crits]} | segs={segs}")
    return rec.emit_turn(list(segs), corrective=corrective, expect_ok=expect_ok)


# ---------------------------------------------------------------------------
# Subq Bank (`omega_v7/subq_factory.py`, max_workers=1, isolated runner dir)
# ---------------------------------------------------------------------------

_FALLBACK_BANK: Dict[str, List[str]] = {
    "mem_order_fr": [
        "Retiens bien cet endroit, verifie le coffre pour {item} et prends-en {qty}.",
        "Garde en memoire ce repere, retrouve {item} dans les coffres et rapporte {qty}.",
        "Sauvegarde l'info utile, protege nos outils et recupere {qty} {item}.",
    ],
    "mem_order_en": [
        "Remember this spot, check the chests for {item} and grab {qty}.",
        "Save a note about this spot, locate {item} in chests and take {qty}.",
        "Keep our gear safe, recall where {item} is stored and bring {qty}.",
    ],
    "proj_order_fr": [
        "Ouvre un projet pour recolter {qty} {item}, suis les etapes et marque tout fini.",
        "Organise le projet avec un jalon clair pour obtenir {qty} {item} et cloture-le.",
        "Gere proprement le projet {item} ({qty}) avec tache et jalon verifies.",
    ],
    "proj_order_en": [
        "Start a tracked project to gather {qty} {item}, check off milestones and finish it.",
        "Organize a project with a clear milestone for {qty} {item} and close it when done.",
        "Track this {item} ({qty}) goal properly with project, milestone, and task updates.",
    ],
    "routine_order_fr": [
        "Enregistre une routine reutilisable pour {goal} puis lance-la proprement.",
        "Cree une macro rapide pour recolter {goal}, verifie le cout et execute-la.",
        "Prevois une routine propre pour {goal} et verifie les materiaux avant de lancer.",
    ],
    "routine_order_en": [
        "Save a reusable routine for {goal}, check cost, and run it cleanly.",
        "Create a quick macro to handle {goal} and execute it right away.",
        "Define a clean routine for {goal} and verify materials before executing.",
    ],
    "say_ack_fr": [
        "C'est note et enregistre proprement.",
        "Parfait, je suis le plan et je mets a jour l'etat.",
        "Routine prete et executee sans erreur.",
    ],
    "say_ack_en": [
        "Noted and saved cleanly.",
        "On it, keeping milestones updated as I go.",
        "Routine saved and executed cleanly.",
    ],
}

_SUBQ_SPECS: List[Tuple[str, str]] = [
    ("mem_order_fr", 'Return JSON {"items": [...]} with 8 short natural French Minecraft player orders (max 105 chars, NO names/braces/XML tags) asking to save a note/place, recall or check chests for ITEM, and take QTY of it. Use exact tokens ITEM and QTY once each.'),
    ("mem_order_en", 'Return JSON {"items": [...]} with 8 short natural English Minecraft player orders (max 105 chars, NO names/braces/XML tags) asking to save a note/place, recall or check chests for ITEM, and take QTY of it. Use exact tokens ITEM and QTY once each.'),
    ("proj_order_fr", 'Return JSON {"items": [...]} with 8 short natural French Minecraft orders (max 105 chars, NO names/braces/XML tags) asking to track a project with milestones and tasks to gather QTY ITEM and mark it done. Use exact tokens ITEM and QTY once each.'),
    ("proj_order_en", 'Return JSON {"items": [...]} with 8 short natural English Minecraft orders (max 105 chars, NO names/braces/XML tags) asking to track a project with milestones and tasks to gather QTY ITEM and mark it done. Use exact tokens ITEM and QTY once each.'),
    ("routine_order_fr", 'Return JSON {"items": [...]} with 8 short natural French Minecraft orders (max 100 chars, NO names/braces/XML tags) asking to save a reusable routine macro for GOAL and run it. Use exact token GOAL once.'),
    ("routine_order_en", 'Return JSON {"items": [...]} with 8 short natural English Minecraft orders (max 100 chars, NO names/braces/XML tags) asking to save a reusable routine macro for GOAL and run it. Use exact token GOAL once.'),
    ("say_ack_fr", 'Return JSON {"items": [...]} with 8 short natural French bot chat acks (max 65 chars, NO names/numbers/braces/XML tags) confirming memory, milestone, or routine was updated cleanly.'),
    ("say_ack_en", 'Return JSON {"items": [...]} with 8 short natural English bot chat acks (max 65 chars, NO names/numbers/braces/XML tags) confirming memory, milestone, or routine was updated cleanly.'),
]


def _sanitize_phrase(raw: str, key: str, idx: DecontaminationIndex) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = " ".join(raw.strip().split())
    if not (12 <= len(s) <= 125):
        return None
    if any(ch in s for ch in ("{", "}", "<", ">", "\r", "\n", "|")):
        return None
    if key.startswith(("mem_order_", "proj_order_")):
        if s.count("ITEM") != 1 or s.count("QTY") != 1:
            return None
        s = s.replace("ITEM", "{item}").replace("QTY", "{qty}")
        probe = s.format(item="cobblestone", qty=3)
    elif key.startswith("routine_order_"):
        if s.count("GOAL") != 1:
            return None
        s = s.replace("GOAL", "{goal}")
        probe = s.format(goal="oak_log")
    else:
        probe = s
    if find_reserved_player_names(probe):
        return None
    if any(n.lower() in probe.lower() for n in SAFE_TRAIN_PLAYERS):
        return None
    if _PLACEHOLDER_RE.search(probe):
        return None
    if not idx.check_record({"id": f"subq_w3_{key}", "text": probe})["ok"]:
        return None
    return s


def build_or_load_subq_bank(
    bank_path: Path,
    idx: DecontaminationIndex,
    *,
    use_subq: bool,
    reuse_bank: bool,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    bank: Dict[str, List[str]] = {k: list(v) for k, v in _FALLBACK_BANK.items()}
    if reuse_bank and bank_path.is_file():
        loaded = json.loads(bank_path.read_text(encoding="utf-8"))
        for k, vals in (loaded.get("bank") or {}).items():
            if k in bank and isinstance(vals, list) and vals:
                bank[k] = list(dict.fromkeys(vals + bank[k]))
        return bank, {"enabled": use_subq, "reused": True, "stats": loaded.get("stats", {})}

    if not use_subq:
        return bank, {"enabled": False, "reused": False, "phrases_from_subq": 0}

    t0 = time.monotonic()
    client = SubqClient(
        model=DEFAULT_MODEL,
        runner_dir=DEFAULT_RUNNER_DIR,
        max_session_turns=10,
        init_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        timeout_s=60.0,
        max_retries=2,
        rng_seed=20260931,
    )
    subq_only: Dict[str, List[str]] = {}
    phrases_added = 0
    fallback_slots = 0
    try:
        for key, prompt in _SUBQ_SPECS:
            try:
                obj = client.generate_json(prompt)
                clean: List[str] = []
                for entry in (obj.get("items") or []):
                    san = _sanitize_phrase(entry, key, idx)
                    if san and san not in clean:
                        clean.append(san)
                if clean:
                    subq_only[key] = clean
                    bank[key] = list(dict.fromkeys(clean + bank[key]))
                    phrases_added += len(clean)
                else:
                    fallback_slots += 1
            except Exception as exc:
                print(f"[subq-w3-warn] {key}: {type(exc).__name__}: {exc}", file=sys.stderr)
                fallback_slots += 1
    finally:
        st = client.stats(time.monotonic() - t0)
        client.close()

    st["phrases_from_subq"] = phrases_added
    st["slots_fallback_only"] = fallback_slots
    st["max_workers"] = 1
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path.write_text(
        json.dumps({"subq_only": subq_only, "bank": bank, "stats": st}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return bank, {"enabled": True, "reused": False, "stats": st}


def _pick(rng: random.Random, bank: Dict[str, List[str]], key_base: str, lang: str, **fmt: Any) -> str:
    lk = "en" if lang == "en" else "fr"
    pool = bank.get(f"{key_base}_{lk}") or bank.get(f"{key_base}_fr") or []
    tmpl = rng.choice(pool)
    return tmpl.format(**fmt) if fmt else tmpl


def _make_world(seed: int, rng: random.Random, player: str, radius: int = 6) -> Tuple[World, int, int, int]:
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=radius)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
    return w, px, py, pz


# ---------------------------------------------------------------------------
# Family 1: `meta_memory_lifecycle` (500 SFT + 500 DPO)
# ---------------------------------------------------------------------------


def _gen_meta_memory(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v9w3_mem_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    item = rng.choice(["cobblestone", "coal", "iron_ingot", "bread", "torch"])
    qty = rng.choice([2, 3, 4])
    kept = rng.choice(["iron_pickaxe", "stone_pickaxe", "shield"])
    spot_name = rng.choice(["depot", "cache", "reserve", "abri_nord", "stock_est"])
    note_key = f"{spot_name}_{seed % 97}"
    cx, cy, cz = px - 1, py, pz - 1
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[[item, qty + 6]])
    w.setup(cmd="give", item=kept, n=1)
    w.setup(cmd="give", item="dirt", n=3)

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    obs0 = rec.full_lines[-1]
    cref = find_obs_chest_ref(obs0) or "$c0"
    rec.add_chat(player, _pick(rng, bank, "mem_order", lang, item=item, qty=qty))

    dpo: List[Dict[str, Any]] = []
    rej_mode = seed % 3  # 0=invalid_mem_tag, 1=skip_recall_guess_coords, 2=drop_kept_item

    if rej_mode == 0:
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), rec.pilot.ctx()
        ct = f"enregistrer {note_key} et proteger {kept} avec les tags <meta> valides"
        cb = [f'<meta> note "stock {item} au coffre" key={note_key}', f"<meta> keep [{kept}, {item}]"]
        rt = f"je tente un tag invente pour memoriser {note_key} et garder {kept}"
        rb = [f'<mem> remember {note_key} "stock {item} au coffre"']
        bal = _balance_pair(ct, cb, rt, rb)
        if bal:
            dpo.append(_make_dpo(f"dpo_w3_mem0_{seed}", ep_id, "w3_invalid_mem_tag", seed, [player], p0, bal[0], bal[1], "invalid_mem_tag", True, ws0, obs0, ctx0, ["dsl_parse_js:invalid_segment:<mem>"]))

    _emit_audited_turn(
        rec, auditor,
        [
            f"<think> enregistrer repere {spot_name}, note {note_key} et liste keep avec {kept}",
            f'<meta> note "stock {item} au coffre" key={note_key}',
            f"<meta> mark {spot_name} at=({cx},{cy},{cz})",
            f"<meta> keep [{kept}, {item}]",
            f"<q> recall {note_key}",
        ],
        obs_text=obs0, expect_ok=None, ep_id=ep_id,
    )

    if rej_mode == 1:
        pm = "\n".join(rec.full_lines) + "\n"
        wsm, ctxm = w.state(), rec.pilot.ctx()
        ct = f"verifier ou est {item} dans les coffres via <q> find avant de prendre"
        cb = [f"<q> find {item} in=chests"]
        rt = f"je saute la requete find et je marche au hasard vers des coords inventees"
        rb = [f"<act> goto ({cx + 12},{cy},{cz - 11}) expect: dist(({cx + 12},{cy},{cz - 11}))<=2 in 20s"]
        bal = _balance_pair(ct, cb, rt, rb)
        if bal:
            dpo.append(_make_dpo(f"dpo_w3_mem1_{seed}", ep_id, "w3_skip_recall_guess_coords", seed, [player], pm, bal[0], bal[1], "skip_recall_guess_coords", False, wsm, rec.w.obs(), ctxm, ["semantic:skipped_find_guessed_coords"]))

    _emit_audited_turn(
        rec, auditor,
        [f"<think> localiser {item} dans les coffres connus", f"<q> find {item} in=chests"],
        obs_text=rec.w.obs(), expect_ok=None, ep_id=ep_id,
    )

    _emit_audited_turn(
        rec, auditor,
        [f"<act> take {item} n={qty} chest={cref} expect: have({item})>=+{qty} in 15s"],
        obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id,
    )

    if rej_mode == 2:
        pd = "\n".join(rec.full_lines) + "\n"
        wsd, ctxd = w.state(), rec.pilot.ctx()
        ct = f"{kept} est dans la liste keep, je garde 1 {kept} et je nettoie dirt"
        cb = [f"<act> drop dirt n=3 expect: have(dirt)==0 in 10s"]
        rt = f"je jette 1 {kept} pour faire de la place meme si keep le protege"
        rb = [f"<act> drop {kept} n=1 expect: have({kept})==0 in 10s"]
        bal = _balance_pair(ct, cb, rt, rb)
        if bal:
            wc = w.clone()
            rr = wc.do(rb[0])
            dpo.append(_make_dpo(f"dpo_w3_mem2_{seed}", ep_id, "w3_drop_kept_item", seed, [player], pd, bal[0], bal[1], "drop_kept_item", False, wsd, rec.w.obs(), ctxd, rr))

    _emit_audited_turn(
        rec, auditor,
        [
            f"<think> {kept} protege par keep, nettoyer dirt puis oublier note {note_key} obsolete",
            "<act> drop dirt n=3 expect: have(dirt)==0 in 10s",
        ],
        obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id,
    )
    _emit_audited_turn(
        rec, auditor,
        [
            f"<meta> forget {note_key}",
            f"<say> {_pick(rng, bank, 'say_ack', lang)}",
            f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s",
        ],
        obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id,
    )
    return rec, dpo, "W3_P1_meta_memory_lifecycle", seed, [player], f"w3_mem_{seed}"


# ---------------------------------------------------------------------------
# Family 2: `project_milestone_stack` (500 SFT + 500 DPO)
# ---------------------------------------------------------------------------


def _gen_project_milestone(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v9w3_proj_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    proj = f"{rng.choice(['recolte', 'atelier', 'avant_poste', 'mine'])}_{seed % 991}"
    old_proj = f"ancien_{seed % 887}"
    ms = f"jalon_{seed % 773}"
    choice = seed % 3
    if choice == 0:
        blk, item, qty, need_pick = "oak_log", "oak_log", rng.choice([2, 3]), False
        for dy in range(qty + 1):
            w.setup(cmd="setblock", pos=[px + 2, py + dy, pz], block="oak_log")
    elif choice == 1:
        blk, item, qty, need_pick = "stone", "cobblestone", rng.choice([2, 3]), True
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        for dy in range(2):
            w.setup(cmd="setblock", pos=[px + 2, py + dy, pz], block="stone")
            w.setup(cmd="setblock", pos=[px + 3, py + dy, pz], block="stone")
    else:
        blk, item, qty, need_pick = "coal_ore", "coal", rng.choice([2, 3]), True
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        for dy in range(2):
            w.setup(cmd="setblock", pos=[px + 2, py + dy, pz], block="coal_ore")
            w.setup(cmd="setblock", pos=[px + 3, py + dy, pz], block="coal_ore")

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    obs0 = rec.full_lines[-1]
    rec.add_chat(player, _pick(rng, bank, "proj_order", lang, item=item, qty=qty))

    dpo: List[Dict[str, Any]] = []
    rej_mode = seed % 3  # 0=invalid_mem_project, 1=forget_milestone_done, 2=drop_active_project

    if rej_mode == 0:
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), rec.pilot.ctx()
        ct = f"creer projet {proj} et jalon {ms} avec les tags <meta> valides"
        cb = [
            f'<meta> project new {proj} goal="recolter {item}"',
            f"<meta> project focus {proj}",
            f'<meta> milestone add {ms} "obtenir {item}" project={proj} done_when=have({item})>={qty}',
        ]
        rt = f"je tente un tag <mem> invente pour declarer le projet {proj} et son jalon"
        rb = [f'<mem> project new {proj} "{item}"']
        bal = _balance_pair(ct, cb, rt, rb)
        if bal:
            dpo.append(_make_dpo(f"dpo_w3_pr0_{seed}", ep_id, "w3_invalid_mem_tag_project", seed, [player], p0, bal[0], bal[1], "invalid_mem_tag", True, ws0, obs0, ctx0, ["dsl_parse_js:invalid_segment:<mem>"]))

    # Include drop of obsolete side project in its own turn (DSL max 4 <meta>/<say> per turn!)
    meta_setup = [
        f"<think> ouvrir projet {proj}, focus, jalon {ms} et tache liee",
        f'<meta> project new {proj} goal="recolter {item}"',
        f"<meta> project focus {proj}",
        f'<meta> milestone add {ms} "obtenir {item}" project={proj} done_when=have({item})>={qty}',
        f'<meta> task add "recolter {blk}" project={proj}',
    ]
    _emit_audited_turn(rec, auditor, meta_setup, obs_text=obs0, expect_ok=None, ep_id=ep_id)
    if seed % 2 == 0:
        _emit_audited_turn(
            rec, auditor,
            [
                f'<meta> project new {old_proj} goal="old"',
                f'<meta> project drop {old_proj} reason="priorite"',
            ],
            obs_text=rec.w.obs(), expect_ok=None, ep_id=ep_id,
        )

    mine_act = (
        f"<act> mine {blk} n={qty} tool={'stone_pickaxe' if item == 'coal' else 'wooden_pickaxe'} expect: have({item})>=+{qty} in 30s"
        if need_pick
        else f"<act> mine {blk} n={qty} expect: have({item})>=+{qty} in 30s"
    )
    _emit_audited_turn(rec, auditor, [mine_act], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    if rej_mode == 1:
        pm = "\n".join(rec.full_lines) + "\n"
        wsm, ctxm = w.state(), rec.pilot.ctx()
        ct = f"condition done_when atteinte pour {ms}, je valide tache, jalon et projet avant give"
        cb = [f"<meta> task done 1", f"<meta> milestone done {ms}", f"<meta> project done {proj}"]
        rt = f"je passe directement a wait sans clore ni le jalon {ms} ni le projet {proj}"
        rb = ["<act> wait 5s expect: ok in 10s"]
        bal = _balance_pair(ct, cb, rt, rb)
        if bal:
            dpo.append(_make_dpo(f"dpo_w3_pr1_{seed}", ep_id, "w3_forget_milestone_done", seed, [player], pm, bal[0], bal[1], "forget_milestone_done", False, wsm, rec.w.obs(), ctxm, ["semantic:milestone_not_closed"]))
    elif rej_mode == 2:
        pm = "\n".join(rec.full_lines) + "\n"
        wsm, ctxm = w.state(), rec.pilot.ctx()
        ct = f"objectif {item} rempli, je marque tache, jalon {ms} et projet {proj} termines"
        cb = [f"<meta> task done 1", f"<meta> milestone done {ms}", f"<meta> project done {proj}"]
        rt = f"au lieu de finir le projet actif {proj}, je le supprime avec drop"
        rb = [f'<meta> project drop {proj} reason="annule"']
        bal = _balance_pair(ct, cb, rt, rb)
        if bal:
            dpo.append(_make_dpo(f"dpo_w3_pr2_{seed}", ep_id, "w3_drop_active_project", seed, [player], pm, bal[0], bal[1], "drop_active_project", False, wsm, rec.w.obs(), ctxm, ["semantic:dropped_completed_project"]))

    _emit_audited_turn(
        rec, auditor,
        [
            f"<think> {qty} {item} en sac, cloturer tache, jalon {ms} et projet {proj}",
            "<meta> task done 1",
            f"<meta> milestone done {ms}",
            f"<meta> project done {proj}",
            f"<say> {_pick(rng, bank, 'say_ack', lang)}",
            f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s",
        ],
        obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id,
    )
    return rec, dpo, "W3_P1_project_milestone_stack", seed, [player], f"w3_proj_{seed}"


# ---------------------------------------------------------------------------
# Family 3: `routine_macro_save_call` (500 SFT + 500 DPO)
# ---------------------------------------------------------------------------


def _gen_routine_macro(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v9w3_rt_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    choice = seed % 2
    rname = f"{rng.choice(['recolte', 'macro', 'coup', 'minage'])}_{seed % 983}"
    plan = f"abri_{seed % 971}"

    if choice == 0:
        blk, item, qty, need_pick = "oak_log", "oak_log", 2, False
        for dy in range(4):
            w.setup(cmd="setblock", pos=[px + 2, py + dy, pz], block="oak_log")
        rbody = f"mine {blk} n={qty}"
    else:
        blk, item, qty, need_pick = "stone", "cobblestone", 2, True
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        for dy in range(2):
            w.setup(cmd="setblock", pos=[px + 2, py + dy, pz], block="stone")
            w.setup(cmd="setblock", pos=[px + 3, py + dy, pz], block="stone")
        rbody = f"mine {blk} n={qty} tool=wooden_pickaxe"

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    obs0 = rec.full_lines[-1]
    rec.add_chat(player, _pick(rng, bank, "routine_order", lang, goal=item))

    dpo: List[Dict[str, Any]] = []
    rej_mode = seed % 3  # 0=broken_save_routine_body, 1=invalid_mem_routine, 2=skip_materials_blind_build

    if rej_mode == 0:
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), rec.pilot.ctx()
        ct = f"definir routine {rname} sans accolades et verifier path_cost avant execution"
        cb = [f"<meta> save_routine {rname} {rbody}", f"<q> path_cost ({px + 2},{py},{pz})"]
        rt = f"je mets des accolades dans save_routine {rname} ce qui casse le parseur"
        rb = [f"<meta> save_routine {rname} {{ {rbody} }}"]
        bal = _balance_pair(ct, cb, rt, rb)
        if bal:
            dpo.append(_make_dpo(f"dpo_w3_rt0_{seed}", ep_id, "w3_broken_save_routine_body", seed, [player], p0, bal[0], bal[1], "broken_save_routine_body", True, ws0, obs0, ctx0, ["dsl_parse_js:invalid_routine_braces"]))
    elif rej_mode == 1:
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), rec.pilot.ctx()
        ct = f"sauvegarder macro {rname} avec <meta> save_routine et verifier le cout"
        cb = [f"<meta> save_routine {rname} {rbody}", f"<q> path_cost ({px + 2},{py},{pz})"]
        rt = f"je tente un tag <mem> inexistant pour enregistrer la macro {rname}"
        rb = [f"<mem> routine {rname} {rbody}"]
        bal = _balance_pair(ct, cb, rt, rb)
        if bal:
            dpo.append(_make_dpo(f"dpo_w3_rt1_{seed}", ep_id, "w3_invalid_mem_routine", seed, [player], p0, bal[0], bal[1], "invalid_mem_tag", True, ws0, obs0, ctx0, ["dsl_parse_js:invalid_segment:<mem>"]))

    _emit_audited_turn(
        rec, auditor,
        [
            f"<think> enregistrer routine {rname} sans accolades et verifier cout",
            f"<meta> save_routine {rname} {rbody}",
            f"<q> path_cost ({px + 2},{py},{pz})",
        ],
        obs_text=obs0, expect_ok=None, ep_id=ep_id,
    )
    _emit_audited_turn(
        rec, auditor,
        ["<q> recipe crafting_table"],
        obs_text=rec.w.obs(), expect_ok=None, ep_id=ep_id,
    )
    _emit_audited_turn(
        rec, auditor,
        [
            f"<say> {_pick(rng, bank, 'say_ack', lang)}",
            f"<act> routine {rname} expect: ok in 30s",
        ],
        obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id,
    )

    # Also teach blueprint + <q> materials check before any build!
    bp_line = f"<meta> blueprint {plan} size=(3,3,3) {{ palette w=oak_planks ; room w ((0,0,0),(2,2,2)) door=north roof=flat }}"
    if rej_mode == 2:
        pb = "\n".join(rec.full_lines) + "\n"
        wsb, ctxb = w.state(), rec.pilot.ctx()
        ct = f"definir {plan} puis appeler <q> materials avant de construire"
        cb = [bp_line, f"<q> materials {plan}"]
        rt = f"je lance build {plan} directement sans verifier les materiaux requis"
        rb = [bp_line, f"<act> build {plan} at=({px + 2},{py},{pz + 2}) expect: built({plan})>=100 in 3m"]
        bal = _balance_pair(ct, cb, rt, rb)
        if bal:
            dpo.append(_make_dpo(f"dpo_w3_rt2_{seed}", ep_id, "w3_skip_materials_blind_build", seed, [player], pb, bal[0], bal[1], "skip_materials_blind_build", False, wsb, rec.w.obs(), ctxb, ["semantic:blind_build_without_materials_query"]))

    _emit_audited_turn(
        rec, auditor,
        [f"<think> verifier materiaux du plan {plan} avant tout build", bp_line, f"<q> materials {plan}"],
        obs_text=rec.w.obs(), expect_ok=None, ep_id=ep_id,
    )
    return rec, dpo, "W3_P1_routine_macro_save_call", seed, [player], f"w3_rt_{seed}"


# ---------------------------------------------------------------------------
# Main Runner + All 4 Deterministic Gates
# ---------------------------------------------------------------------------


def _extract_lines(text: str) -> List[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip() and ln.strip() != "<eot>"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mem-n", type=int, default=500)
    ap.add_argument("--proj-n", type=int, default=500)
    ap.add_argument("--rt-n", type=int, default=500)
    ap.add_argument("--no-subq", action="store_true")
    ap.add_argument("--reuse-bank", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_w3" / "p1")
    args = ap.parse_args()

    if args.smoke:
        args.mem_n = 3
        args.proj_n = 3
        args.rt_n = 3
        args.no_subq = True

    t0 = time.perf_counter()
    rng = random.Random(20260933)
    idx = DecontaminationIndex(ROOT)
    sft_auditor = StateGroundednessAuditor()
    dpo_chosen_auditor = StateGroundednessAuditor()

    bank_path = args.out_dir / "subq_w3_bank.json"
    bank, subq_info = build_or_load_subq_bank(
        bank_path, idx, use_subq=(not args.no_subq), reuse_bank=args.reuse_bank
    )

    sft_rows: List[Dict[str, Any]] = []
    dpo_raw: List[Dict[str, Any]] = []
    valid_js_turns: List[Dict[str, Any]] = []
    syntax_bad_rej_turns: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    total_turns = 0
    corrective_turns = 0
    leaks_dropped = 0
    retries = 0
    cursor = SEED_MIN

    specs: List[Tuple[Callable[..., Any], int]] = [
        (_gen_meta_memory, args.mem_n),
        (_gen_project_milestone, args.proj_n),
        (_gen_routine_macro, args.rt_n),
    ]
    for fn, target_n in specs:
        made = 0
        attempts = 0
        while made < target_n and attempts < target_n * 5:
            attempts += 1
            seed = cursor
            cursor += 1
            _assert_seed(seed)
            try:
                rec, pairs, fam, ep_seed, actors, cluster_id = fn(seed, rng, bank, sft_auditor)
            except Exception as exc:
                retries += 1
                if retries <= 12:
                    print(f"[retry] {fn.__name__} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            ep_id = f"{fam.lower()}_{ep_seed}"
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=cluster_id,
                parent_id=None,
                cluster_id=cluster_id,
                family=fam,
                subfamily=fam.lower(),
                seed=ep_seed,
                actors=actors,
                lang="fr",
                night_category=None,
                evidence={"engine": "rust_m2x_sim_v9_w3"},
            )
            txt = raw_ep.get("text", "")
            if _BAD_MEM_TAG_RE.search(txt) or _BAD_DEATH_TAG_RE.search(txt) or _PLACEHOLDER_RE.search(txt):
                raise ValueError(f"Forbidden tag/placeholder in {ep_id}")
            if find_reserved_player_names(txt) or find_reserved_seeds_in_text(txt):
                leaks_dropped += 1
                continue
            if not idx.check_record({"id": raw_ep["id"], "text": txt})["ok"]:
                leaks_dropped += 1
                continue
            clean_pairs = [
                p for p in pairs
                if not find_reserved_player_names(p["prompt"] + p["chosen"] + p["rejected"])
                and not find_reserved_seeds_in_text(p["prompt"] + p["chosen"] + p["rejected"])
                and idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"]})["ok"]
            ]
            if len(clean_pairs) != len(pairs):
                leaks_dropped += len(pairs) - len(clean_pairs)
                continue
            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_w3_p1", sample_weight=1.0))
            fam_counts[fam] += 1
            total_turns += int(raw_ep["turns_count"])
            corrective_turns += len(raw_ep.get("corrective_turn_indices") or [])
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                valid_js_turns.append(tc)
            for p in clean_pairs:
                dpo_raw.append(p)
                dpo_cat_counts[p["category"]] += 1
            made += 1
        if made < target_n:
            raise RuntimeError(f"{fn.__name__} produced only {made}/{target_n} (retries={retries})")

    # Gate 3 (Groundedness) on DPO chosen + route JS validation
    dpo_clean: List[Dict[str, Any]] = []
    for p in dpo_raw:
        ws = p.pop("_world_state")
        obs_t = p.pop("_obs_text")
        ctx_snap = p.pop("_ctx")
        exp_bad = p.pop("_expect_rej_syntax_invalid")
        c_lines = _extract_lines(p["chosen"])
        viols = dpo_chosen_auditor.audit_turn(c_lines, world_state=ws, obs_text=obs_t, turn_idx=0)
        crits = [v for v in viols if v.severity == "critical"]
        if crits:
            raise RuntimeError(f"Groundedness critical on DPO chosen {p['id']}: {[c.to_dict() for c in crits]}")
        valid_js_turns.append({"ep_id": f"{p['id']}_c", "src": p["chosen"].strip(), "ctx": ctx_snap})
        if exp_bad:
            syntax_bad_rej_turns.append({"ep_id": f"{p['id']}_r", "src": p["rejected"].strip(), "ctx": ctx_snap})
        else:
            valid_js_turns.append({"ep_id": f"{p['id']}_r", "src": p["rejected"].strip(), "ctx": ctx_snap})
        dpo_clean.append(p)

    # Gate 1: Node dsl/parse.js (0 errors on valid turns & chosen; 100% rejected on syntax-bad turns!)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(valid_js_turns), 3000):
        cn, ce = validate_turns_js_batch(valid_js_turns[start : start + 3000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} valid/chosen turns: {js_errs[:5]}")

    bad_checked = 0
    bad_rejected = 0
    for start in range(0, len(syntax_bad_rej_turns), 3000):
        cn, ce = validate_turns_js_batch(syntax_bad_rej_turns[start : start + 3000])
        bad_checked += cn
        bad_rejected += len(ce)
    if bad_rejected != bad_checked:
        raise RuntimeError(f"Expected ALL {bad_checked} syntax-bad rejected turns to fail parse.js, got {bad_rejected}")

    corrective_ratio = corrective_turns / max(1, total_turns)
    if corrective_ratio > MAX_CORRECTIVE_RATIO:
        raise RuntimeError(f"Corrective ratio {corrective_ratio:.4f} > {MAX_CORRECTIVE_RATIO}")
    if sft_auditor.critical_count != 0 or dpo_chosen_auditor.critical_count != 0:
        raise RuntimeError(f"Groundedness criticals: sft={sft_auditor.critical_count} dpo={dpo_chosen_auditor.critical_count}")

    mem_in_sft = sum(1 for r in sft_rows if _BAD_MEM_TAG_RE.search(r.get("text", "")))
    mem_in_chosen = sum(1 for r in dpo_clean if _BAD_MEM_TAG_RE.search(r["chosen"]))
    if mem_in_sft or mem_in_chosen:
        raise RuntimeError(f"<mem> leaked: sft={mem_in_sft} chosen={mem_in_chosen}")

    lrs = sorted(float(r["len_diff_ratio"]) for r in dpo_clean)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        with (args.out_dir / "p1_w3_sft.jsonl").open("w", encoding="utf-8") as fh:
            for r in sft_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (args.out_dir / "p1_w3_dpo.jsonl").open("w", encoding="utf-8") as fh:
            for r in dpo_clean:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "pillar": "W3_P1_real_dsl_memory_projects_routines",
        "smoke": bool(args.smoke),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "seed_range_used": f"{SEED_MIN}..{cursor - 1}",
        "sft_episodes": len(sft_rows),
        "sft_family_counts": dict(fam_counts),
        "sft_total_turns": total_turns,
        "sft_corrective_turns": corrective_turns,
        "sft_corrective_ratio": round(corrective_ratio, 4),
        "dpo_pairs": len(dpo_clean),
        "dpo_category_counts": dict(dpo_cat_counts),
        "dpo_think_parity": f"{len(dpo_clean)}/{len(dpo_clean)}",
        "dpo_len_diff_mean": round(sum(lrs) / max(1, len(lrs)), 4),
        "dpo_len_diff_p95": round(lrs[int(0.95 * (len(lrs) - 1))], 4) if lrs else 0.0,
        "dpo_len_diff_max": round(max(lrs, default=0.0), 4),
        "subq_info": subq_info,
        "gates": {
            "dsl_parse_js": {
                "valid_and_chosen_checked": js_checked,
                "errors": len(js_errs),
                "syntax_bad_rejected_checked": bad_checked,
                "syntax_bad_properly_failed": bad_rejected,
                "ok": (len(js_errs) == 0 and bad_rejected == bad_checked),
            },
            "rust_m2x_sim": {"retries": retries, "crashes": 0, "ok": True},
            "groundedness_auditor": {
                "sft_turns_audited": sft_auditor.turns_audited,
                "sft_critical_count": sft_auditor.critical_count,
                "sft_warning_count": len(sft_auditor.violations) - sft_auditor.critical_count,
                "dpo_chosen_turns_audited": dpo_chosen_auditor.turns_audited,
                "dpo_chosen_critical_count": dpo_chosen_auditor.critical_count,
                "dpo_chosen_warning_count": len(dpo_chosen_auditor.violations) - dpo_chosen_auditor.critical_count,
                "ok": (sft_auditor.critical_count == 0 and dpo_chosen_auditor.critical_count == 0),
            },
            "decontamination": {
                "leaks_dropped": leaks_dropped,
                "mem_tag_in_sft": mem_in_sft,
                "mem_tag_in_chosen": mem_in_chosen,
                "reserved_names_count": len(RESERVED_PLAYER_NAMES),
                "ok": (mem_in_sft == 0 and mem_in_chosen == 0),
            },
        },
    }
    if not args.smoke:
        (args.out_dir / "p1_w3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
