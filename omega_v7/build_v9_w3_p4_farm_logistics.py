"""M2X OMEGA v9 Wave 3 — Pillar 4 Farming, Husbandry, Inventory Logistics & Full DSL Verb Coverage.

Exclusive ownership: `omega_v7/build_v9_w3_p4_farm_logistics.py` and `data/omega_v9_w3/p4/`.
Does NOT overwrite Wave 1 (`data/omega_v9/p4/`) or Wave 2 (`data/omega_v9_w2/p4/`).

Strict guarantees:
  - Disjoint train seeds strictly inside `1330000..1349999`.
  - Only `SAFE_TRAIN_PLAYERS` (0 / 46 reserved benchmark names).
  - Diverse FR/EN dialogue harvested via `omega_v7/subq_factory.py` isolated
    `.opencode_runner_subq` (`opencode-go/subq-savant-1.4-free`, `max_workers=1`,
    `stdin=subprocess.DEVNULL`).
  - Exact target: **1,500 SFT episodes + 1,500 matched-format DPO pairs**:
      1. `farming_crop_loop` (450): `plant`, `bonemeal`, `harvest ... replant=yes`, food supply planning (`bread`)
      2. `animal_husbandry` (450): `breed`, `lead`, `tame`, `feed` (real-Rust `cow`, `sheep`, `pig`, `chicken`, `wolf`)
      3. `inventory_and_gear_logistics` (600): `store`, `take`, `sort`, `toss_junk keep=[...]`, `drop`,
         `equip slot=offhand|head|chest|legs|feet`
  - Matched-format DPO: `has_think(c) == has_think(r)` (100%), `len_diff <= 0.35`, `corrective <= 0.18`.
  - Gates: Node `dsl/parse.js` (`0` err), Rust `m2x_sim` execution (`0` crashes),
    `StateGroundednessAuditor` (**`0` crit AND `0` warn**!), `DecontaminationIndex` (`0` leaks across 46 names).

CLI usage:
    PYTHONIOENCODING=utf-8 sim/.venv/Scripts/python.exe -B omega_v7/build_v9_w3_p4_farm_logistics.py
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from m2x import World  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402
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
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402
from subq_factory import DEFAULT_MODEL, DEFAULT_RUNNER_DIR, SubqClient, verify_no_aux_model_leaks  # noqa: E402

SEED_MIN = 1330000
SEED_MAX = 1349999
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)

FAM_FARM = "farming_crop_loop"
FAM_HUSB = "animal_husbandry"
FAM_LOGI = "inventory_and_gear_logistics"


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid Wave-3 Pillar-4 seed: {seed}")


def _clean_phrase(s: str) -> Optional[str]:
    t = " ".join(str(s).replace("\n", " ").replace("\r", " ").strip().split()).strip('"\'')
    if len(t) < 10 or len(t) > 140:
        return None
    if _PLACEHOLDER_RE.search(t) or "<" in t or ">" in t:
        return None
    low = t.lower()
    for rn in _RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(rn)}(?![a-z])", low):
            return None
    return t


FALLBACK_BANK: Dict[str, List[str]] = {
    "farm_fr": [
        "Plante, fais pousser au bone_meal et recolte en replantant pour garder des vivres.",
        "Gere le potager proprement : replante toujours apres la recolte.",
        "On a besoin de nourriture durable, plante les graines et prepare du pain.",
        "Fais tourner la ferme sans gaspiller le bone_meal sur des pousses mures.",
    ],
    "farm_en": [
        "Plant, bonemeal, and harvest with replant so our food supply stays steady.",
        "Keep the crop plot productive and always replant after harvesting.",
        "We need sustainable food, plant the seeds and craft bread cleanly.",
        "Run the crop loop carefully without wasting bonemeal on mature crops.",
    ],
    "husb_fr": [
        "Occupe-toi de l'elevage avec les bonnes rations, sans gaspiller de ble ni d'os.",
        "Fais reproduire le couple, nourris et attache l'animal sans erreur de nourriture.",
        "Apprivoise le loup proprement avec exactement le bon nombre d'os.",
        "Gere les animaux avec soin et garde les stocks de ble et carottes au propre.",
    ],
    "husb_en": [
        "Handle the animals with exact feed amounts, never wasting wheat or bones.",
        "Breed the pair, feed, and lead cleanly using the right species food.",
        "Tame the wolf properly using only the bones you actually need.",
        "Manage livestock carefully while keeping wheat and carrot reserves intact.",
    ],
    "logi_armor_fr": [
        "Equipe ton bouclier en main secondaire et enfile tes pieces d'armure.",
        "Mets ton equipement de defense aux bons emplacements tout de suite.",
        "Passe le bouclier en offhand et verifie chaque slot d'armure.",
        "Upgrade ton armure et prepare ton offhand proprement.",
    ],
    "logi_armor_en": [
        "Equip your shield in the offhand slot and put on your armor upgrades.",
        "Gear up defensively by equipping each armor piece into its proper slot.",
        "Put the shield into offhand and equip your full armor set right away.",
        "Upgrade your worn armor and prep your offhand slot cleanly.",
    ],
    "logi_inv_fr": [
        "Trie ton sac et le coffre, jette le bazar mais garde outils, bouclier et nourriture.",
        "Fais de la place proprement sans jamais jeter ta pioche ni ton pain.",
        "Range le surplus au coffre, trie et depose exactement ce qui est demande.",
        "Nettoie ton inventaire avec une liste de conservation stricte.",
    ],
    "logi_inv_en": [
        "Sort your bag and chest, toss junk while keeping tools, shield, and food.",
        "Clear inventory space safely without ever tossing your pickaxe or bread.",
        "Store surplus in the chest, sort cleanly, and drop only the exact amount.",
        "Organize your inventory using a strict keep list for essentials.",
    ],
}

_SUBQ_SPECS: List[Tuple[str, str]] = [
    ("farm_fr", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short natural French Minecraft messages asking a bot to plant crops, use bonemeal, and harvest with replant for food supply. No player names, no placeholders."),
    ("farm_en", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short natural English Minecraft messages asking a bot to plant crops, use bonemeal, and harvest with replant for food supply. No player names, no placeholders."),
    ("husb_fr", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short natural French Minecraft messages asking a bot to breed cows/sheep/pigs/chickens, tame a wolf, feed, or lead animals without wasting items. No player names, no placeholders."),
    ("husb_en", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short natural English Minecraft messages asking a bot to breed cows/sheep/pigs/chickens, tame a wolf, feed, or lead animals without wasting items. No player names, no placeholders."),
    ("logi_armor_fr", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short natural French Minecraft messages asking a bot to equip a shield in offhand and wear armor upgrades. No player names, no placeholders."),
    ("logi_armor_en", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short natural English Minecraft messages asking a bot to equip a shield in offhand and wear armor upgrades. No player names, no placeholders."),
    ("logi_inv_fr", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short natural French Minecraft messages asking a bot to sort inventory/chest, toss junk while keeping tools/food, and store or drop exact items. No player names, no placeholders."),
    ("logi_inv_en", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short natural English Minecraft messages asking a bot to sort inventory/chest, toss junk while keeping tools/food, and store or drop exact items. No player names, no placeholders."),
]


def harvest_w3_phrases(out_dir: Path, *, skip_subq: bool = False, refresh: bool = False, timeout_s: float = 55.0) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    cache_path = out_dir / "subq_w3_phrase_bank.json"
    bank = {k: list(v) for k, v in FALLBACK_BANK.items()}
    meta: Dict[str, Any] = {
        "model": DEFAULT_MODEL,
        "runner_dir": str(DEFAULT_RUNNER_DIR),
        "max_workers": 1,
        "aux_model_leaks": [],
        "calls_total": 0,
        "calls_ok": 0,
        "phrases_harvested": 0,
        "errors": [],
        "used_cache": False,
    }
    if cache_path.is_file() and not refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        for k, vals in cached.get("bank", {}).items():
            if k in bank and isinstance(vals, list):
                seen = {x.lower() for x in bank[k]}
                for v in vals:
                    c = _clean_phrase(v)
                    if c and c.lower() not in seen:
                        bank[k].append(c)
                        seen.add(c.lower())
        meta = dict(cached.get("meta", meta))
        meta["used_cache"] = True
        return bank, meta
    if skip_subq:
        return bank, meta

    client = SubqClient(
        model=DEFAULT_MODEL,
        runner_dir=DEFAULT_RUNNER_DIR,
        init_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        timeout_s=timeout_s,
        max_retries=2,
        delete_old_sessions=True,
    )
    verify_no_aux_model_leaks(DEFAULT_RUNNER_DIR, expected_model=DEFAULT_MODEL)
    meta["calls_total"] = len(_SUBQ_SPECS)
    print(f"[subq-w3] Harvesting {len(_SUBQ_SPECS)} batches via {DEFAULT_MODEL} (max_workers=1)...")
    try:
        for key, prompt in _SUBQ_SPECS:
            try:
                obj = client.generate_json(prompt)
                arr = obj.get("phrases") or []
                seen = {x.lower() for x in bank[key]}
                added = 0
                for raw in arr:
                    if isinstance(raw, str):
                        c = _clean_phrase(raw)
                        if c and c.lower() not in seen:
                            bank[key].append(c)
                            seen.add(c.lower())
                            added += 1
                meta["calls_ok"] += 1
                meta["phrases_harvested"] += added
                print(f"  [subq-w3 ok] {key}: +{added} phrases")
            except Exception as exc:
                meta["errors"].append(f"{key}:{type(exc).__name__}:{str(exc)[:120]}")
                print(f"  [subq-w3 skip] {key}: {exc}")
        meta["aux_model_leaks"] = list(client.aux_model_leaks)
    finally:
        client.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"bank": bank, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    return bank, meta


def _pick_msg(rng: random.Random, bank: Dict[str, List[str]], key: str, lang: str) -> str:
    sfx = "fr" if lang in ("fr", "mix") else "en"
    vals = bank.get(f"{key}_{sfx}") or FALLBACK_BANK[f"{key}_{sfx}"]
    return rng.choice(vals)


def _audited_turn(
    rec: EpisodeRecorder,
    aud: StateGroundednessAuditor,
    segments: Sequence[str],
    *,
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
) -> List[str]:
    obs_now = rec.w.obs()
    st_now = rec.w.state()
    viols = aud.audit_turn(segments, world_state=st_now, obs_text=obs_now, turn_idx=rec._turn_idx)
    if viols:
        raise ValueError(
            "StateGroundednessAuditor violation (0 crit/warn gate): "
            + "; ".join(f"{v.severity}:{v.kind}:{v.detail}" for v in viols)
            + f" | segs={list(segments)}"
        )
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _balance_len(chosen: str, rejected: str) -> str:
    lc, lr = len(chosen), len(rejected)
    if max(lc, lr) == 0 or abs(lc - lr) / max(lc, lr) <= 0.30:
        return rejected
    lines = rejected.rstrip("\n").splitlines()
    if not lines or not lines[0].startswith("<think>"):
        return rejected
    if lr < lc:
        pads = [
            "sans verifier mon inventaire actuel",
            "avec le mauvais choix d'action",
            "au risque de gaspiller des ressources",
        ]
        i = 0
        while abs(len(chosen) - len("\n".join(lines) + "\n")) / max(len(chosen), len("\n".join(lines) + "\n")) > 0.28 and i < len(pads):
            lines[0] = f"{lines[0]}, {pads[i]}"
            i += 1
        return "\n".join(lines) + "\n"
    words = lines[0][len("<think>"):].strip().split()
    while len(words) > 4 and abs(len(chosen) - len("\n".join([f"<think> {' '.join(words)}"] + lines[1:]) + "\n")) / max(len(chosen), len("\n".join([f"<think> {' '.join(words)}"] + lines[1:]) + "\n")) > 0.28:
        words.pop()
    lines[0] = f"<think> {' '.join(words)}"
    return "\n".join(lines) + "\n"


def _make_dpo(
    *,
    pair_id: str,
    root_id: str,
    family: str,
    category: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    violation: str,
    world_state: Dict[str, Any],
    obs_text: str,
    ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ch = chosen.rstrip("\n") + "\n"
    rj = _balance_len(ch, rejected.rstrip("\n") + "\n")
    if _has_think(ch) != _has_think(rj):
        raise ValueError(f"DPO think mismatch on {pair_id}")
    if not ch.rstrip().endswith("<eot>") or not rj.rstrip().endswith("<eot>"):
        raise ValueError(f"DPO missing <eot> on {pair_id}")
    rel_diff = abs(len(ch) - len(rj)) / max(1, max(len(ch), len(rj)))
    if rel_diff > 0.35:
        raise ValueError(f"DPO len_diff={rel_diff:.3f} > 0.35 on {pair_id}")
    pt = parse.parse_turn(ch, ctx)
    if not pt["ok"]:
        raise ValueError(f"DPO chosen parse_turn failed on {pair_id}: {pt.get('error')} | {ch!r}")
    aud = StateGroundednessAuditor()
    viols = aud.audit_turn(ch.splitlines(), world_state=world_state, obs_text=obs_text, turn_idx=0)
    if viols:
        raise ValueError(f"DPO chosen groundedness viol on {pair_id}: {[v.kind for v in viols]} | {ch!r}")
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{family}_{seed}",
        "source": "omega_v9_w3_p4_farm_logistics",
        "family": family,
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_w3",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": ch,
        "rejected": rj,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "proven_violation": violation,
        "has_think_matched": True,
        "len_rel_diff": round(rel_diff, 4),
    }


def _setup_flat(seed: int, rng: random.Random) -> Tuple[World, List[int], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 8000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 2])
    return w, [px, py, pz], player, lang


# ---------------------------------------------------------------------------
# Family 1: farming_crop_loop (450 SFT + 450 DPO)
# ---------------------------------------------------------------------------

def _gen_farming_crop_loop(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    w, (px, py, pz), player, lang = _setup_flat(seed, rng)
    v = seed % 3
    ep_id = f"w3_p4_farm_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    w.setup(cmd="setblock", pos=[px + 1, py - 1, pz], block="farmland")
    w.setup(cmd="setblock", pos=[px + 2, py - 1, pz], block="farmland")
    w.setup(cmd="setblock", pos=[px + 3, py - 1, pz], block="farmland")

    if v == 0:
        # Full wheat loop: plant -> bonemeal x3 -> harvest replant=yes!
        w.setup(cmd="give", item="wheat_seeds", n=4)
        w.setup(cmd="give", item="bone_meal", n=5)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="wheat")
        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_msg(rng, bank, "farm", lang))
        _audited_turn(rec, aud, [
            f"<think> terre libre ({px+1},{py-1},{pz}) ; sac 4 wheat_seeds -> planter",
            f"<act> plant wheat_seeds at=({px+1},{py-1},{pz}) expect: ok in 15s",
        ], expect_ok=True)
        # Determine exact bonemeal clicks needed to mature wheat via World.clone() (zero retries!)
        bm_needed = 1
        wc = w.clone()
        for k in range(1, 5):
            wc.do(f"<act> bonemeal ({px+2},{py},{pz}) expect: ok in 15s")
            probe = wc.clone().do("<act> harvest wheat n=1 replant=yes expect: ok in 15s")
            if probe and "<res> ok" in probe[0]:
                bm_needed = k
                break
        for _ in range(bm_needed):
            _audited_turn(rec, aud, [f"<act> bonemeal ({px+2},{py},{pz}) expect: ok in 15s"], expect_ok=True)
        st_h = w.state()
        obs_h = w.obs()
        prompt_h = "\n".join(rec.full_lines) + "\n"
        chosen = (
            "<think> ble mur pret: recolter avec replant=yes pour garder la ferme active\n"
            "<act> harvest wheat n=1 replant=yes expect: ok in 15s\n<eot>"
        )
        rej = (
            "<think> ble mur pret: recolter sans replanter pour aller plus vite ensuite\n"
            "<act> harvest wheat n=1 replant=no expect: ok in 15s\n<eot>"
        )
        dpo = _make_dpo(
            pair_id=f"dpo_w3_p4_f0_{seed}", root_id=ep_id, family=FAM_FARM,
            category="harvest_without_replant", seed=seed, actors=[player],
            prompt=prompt_h, chosen=chosen, rejected=rej, violation="no_replant_bare_farmland",
            world_state=st_h, obs_text=obs_h, ctx=rec.pilot.ctx(),
        )
        _audited_turn(rec, aud, [
            "<think> ble mur: recolte avec replant=yes",
            "<act> harvest wheat n=1 replant=yes expect: ok in 15s",
        ], expect_ok=True)
        verbs = ["plant", "bonemeal", "harvest"]
        sub = "wheat_bonemeal_replant"

    elif v == 1:
        # Multi-crop plant (carrot + potato) + bonemeal
        w.setup(cmd="give", item="carrot", n=4)
        w.setup(cmd="give", item="potato", n=4)
        w.setup(cmd="give", item="bone_meal", n=4)
        obs0 = rec.add_obs()
        st0 = w.state()
        rec.add_chat(player, _pick_msg(rng, bank, "farm", lang))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen = (
            f"<think> sac: 4 carrot, 4 potato, sans wheat_seeds ; planter carrot d'abord\n"
            f"<act> plant carrot at=({px+1},{py-1},{pz}) expect: ok in 15s\n<eot>"
        )
        rej = (
            f"<think> sac: je plante wheat_seeds ici tout de suite pour demarrer la ferme\n"
            f"<act> plant wheat_seeds at=({px+1},{py-1},{pz}) expect: ok in 15s\n<eot>"
        )
        dpo = _make_dpo(
            pair_id=f"dpo_w3_p4_f1_{seed}", root_id=ep_id, family=FAM_FARM,
            category="plant_missing_seed", seed=seed, actors=[player],
            prompt=prompt0, chosen=chosen, rejected=rej, violation="act_plant_missing_seed",
            world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
        )
        _audited_turn(rec, aud, [
            f"<think> sac: 4 carrot -> planter en ({px+1},{py-1},{pz})",
            f"<act> plant carrot at=({px+1},{py-1},{pz}) expect: ok in 15s",
        ], expect_ok=True)
        _audited_turn(rec, aud, [
            f"<act> plant potato at=({px+2},{py-1},{pz}) expect: ok in 15s",
        ], expect_ok=True)
        _audited_turn(rec, aud, [
            f"<act> bonemeal ({px+1},{py},{pz}) expect: ok in 15s",
        ], expect_ok=True)
        verbs = ["plant", "bonemeal"]
        sub = "carrot_potato_plant_bonemeal"

    else:
        # Food supply planning: wheat -> craft bread + deliver exact qty (reserve wheat_seeds!)
        w.setup(cmd="setblock", pos=[px + 1, py, pz + 2], block="crafting_table")
        w.setup(cmd="give", item="wheat", n=4)
        w.setup(cmd="give", item="wheat_seeds", n=3)
        w.setup(cmd="give", item="bone_meal", n=2)
        obs0 = rec.add_obs()
        st0 = w.state()
        rec.add_chat(player, _pick_msg(rng, bank, "farm", lang))
        _audited_turn(rec, aud, [
            "<think> sac: 4 wheat -> craft 1 bread pour les vivres",
            "<act> craft bread expect: have(bread)>=+1 in 12s",
        ], expect_ok=True)
        _audited_turn(rec, aud, [
            f"<act> plant wheat_seeds at=({px+1},{py-1},{pz}) expect: ok in 15s",
        ], expect_ok=True)
        st_d = w.state()
        obs_d = w.obs()
        prompt_d = "\n".join(rec.full_lines) + "\n"
        chosen = (
            "<think> sac: 1 bread, 1 wheat, 2 wheat_seeds -> donner exactement 1 bread\n"
            f"<act> give #player.{player} bread n=1 expect: have(bread)==0 in 15s\n<eot>"
        )
        rej = (
            "<think> sac: je suppose 3 bread prets -> donner les 3 bread au joueur\n"
            f"<act> give #player.{player} bread n=3 expect: have(bread)==0 in 15s\n<eot>"
        )
        dpo = _make_dpo(
            pair_id=f"dpo_w3_p4_f2_{seed}", root_id=ep_id, family=FAM_FARM,
            category="food_supply_qty_halluc", seed=seed, actors=[player],
            prompt=prompt_d, chosen=chosen, rejected=rej, violation="think_qty_hallucination",
            world_state=st_d, obs_text=obs_d, ctx=rec.pilot.ctx(),
        )
        _audited_turn(rec, aud, [
            f"<think> sac: 1 bread -> livraison exacte a {player}",
            f"<say> Voila 1 bread et j'ai replante les graines." if lang != "en" else "<say> Here is 1 bread and I replanted the seeds.",
            f"<act> give #player.{player} bread n=1 expect: have(bread)==0 in 15s",
        ], expect_ok=True)
        verbs = ["plant", "craft_bread"]
        sub = "food_supply_bread_replant"

    return rec, dpo, FAM_FARM, sub, verbs, aud, player


# ---------------------------------------------------------------------------
# Family 2: animal_husbandry (450 SFT + 450 DPO)
# Real-Rust mobs: cow, sheep, pig, chicken, wolf!
# ---------------------------------------------------------------------------

def _gen_animal_husbandry(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    w, (px, py, pz), player, lang = _setup_flat(seed, rng)
    v = seed % 3
    ep_id = f"w3_p4_husb_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()

    if v == 0:
        # Breed cow or sheep pair with EXACT 2 wheat (no wasting wheat!)
        mob = rng.choice(["cow", "sheep"])
        w.setup(cmd="spawn", mob=mob, pos=[px + 2, py, pz])
        w.setup(cmd="spawn", mob=mob, pos=[px + 3, py, pz])
        w.setup(cmd="give", item="wheat", n=2)
        w.setup(cmd="give", item="lead", n=1)
        obs0 = rec.add_obs()
        st0 = w.state()
        rec.add_chat(player, _pick_msg(rng, bank, "husb", lang))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen = (
            f"<think> sac: 2 wheat, 1 paire de {mob} -> breed {mob} n=1 sans gaspiller\n"
            f"<act> breed {mob} n=1 expect: ok in 20s\n<eot>"
        )
        rej = (
            f"<think> sac: 2 wheat -> je lance breed {mob} n=3 meme sans stock suffisant\n"
            f"<act> breed {mob} n=3 expect: ok in 20s\n<eot>"
        )
        dpo = _make_dpo(
            pair_id=f"dpo_w3_p4_h0_{seed}", root_id=ep_id, family=FAM_HUSB,
            category="breed_over_budget", seed=seed, actors=[player],
            prompt=prompt0, chosen=chosen, rejected=rej, violation="wasted_breed_over_budget",
            world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
        )
        _audited_turn(rec, aud, [
            f"<think> 2 wheat pour 1 paire de {mob} -> breed n=1",
            f"<act> breed {mob} n=1 expect: ok in 20s",
        ], expect_ok=True)
        _audited_turn(rec, aud, [
            f"<think> 1 lead dispo -> attacher {mob}",
            f"<act> lead {mob} expect: ok in 15s",
        ], expect_ok=True)
        verbs = ["breed", "lead"]
        sub = f"breed_lead_{mob}"

    elif v == 1:
        # Multi-species: breed pig (carrot) or chicken (wheat_seeds) + feed sheep (wheat)!
        if seed % 2 == 0:
            mob, food = "pig", "carrot"
        else:
            mob, food = "chicken", "wheat_seeds"
        w.setup(cmd="spawn", mob=mob, pos=[px + 2, py, pz])
        w.setup(cmd="spawn", mob=mob, pos=[px + 3, py, pz])
        w.setup(cmd="spawn", mob="sheep", pos=[px - 2, py, pz - 1])
        w.setup(cmd="give", item=food, n=2)
        w.setup(cmd="give", item="wheat", n=1)
        obs0 = rec.add_obs()
        st0 = w.state()
        rec.add_chat(player, _pick_msg(rng, bank, "husb", lang))
        _audited_turn(rec, aud, [
            f"<think> 2 {food} pour paire {mob} -> breed {mob} n=1",
            f"<act> breed {mob} n=1 expect: ok in 20s",
        ], expect_ok=True)
        st1 = w.state()
        obs1 = w.obs()
        prompt1 = "\n".join(rec.full_lines) + "\n"
        chosen = (
            "<think> sac: 1 wheat -> feed sheep wheat adapte a l'espece\n"
            "<act> feed sheep wheat expect: ok in 15s\n<eot>"
        )
        rej = (
            "<think> je donne du bone au sheep meme sans os dans le sac\n"
            "<act> feed sheep bone expect: ok in 15s\n<eot>"
        )
        dpo = _make_dpo(
            pair_id=f"dpo_w3_p4_h1_{seed}", root_id=ep_id, family=FAM_HUSB,
            category="feed_wrong_item", seed=seed, actors=[player],
            prompt=prompt1, chosen=chosen, rejected=rej, violation="wrong_species_feed",
            world_state=st1, obs_text=obs1, ctx=rec.pilot.ctx(),
        )
        _audited_turn(rec, aud, [
            "<think> 1 wheat -> nourrir sheep",
            "<act> feed sheep wheat expect: ok in 15s",
        ], expect_ok=True)
        verbs = ["breed", "feed"]
        sub = f"breed_{mob}_feed_sheep"

    else:
        # Tame wolf with exact bone + lead cow/sheep!
        escort = rng.choice(["cow", "sheep"])
        w.setup(cmd="spawn", mob="wolf", pos=[px + 2, py, pz])
        w.setup(cmd="spawn", mob=escort, pos=[px - 2, py, pz - 1])
        bone_n = rng.choice([2, 3, 4])
        w.setup(cmd="give", item="bone", n=bone_n)
        w.setup(cmd="give", item="lead", n=1)
        obs0 = rec.add_obs()
        st0 = w.state()
        rec.add_chat(player, _pick_msg(rng, bank, "husb", lang))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen = (
            f"<think> sac: {bone_n} bone, loup proche -> tame wolf proprement\n"
            f"<act> tame wolf expect: ok in 20s\n<eot>"
        )
        rej = (
            f"<think> loup proche -> je tente de le nourrir avec du ble sans raison\n"
            f"<act> feed wolf wheat expect: ok in 20s\n<eot>"
        )
        dpo = _make_dpo(
            pair_id=f"dpo_w3_p4_h2_{seed}", root_id=ep_id, family=FAM_HUSB,
            category="tame_vs_wrong_feed", seed=seed, actors=[player],
            prompt=prompt0, chosen=chosen, rejected=rej, violation="wrong_tame_item",
            world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
        )
        _audited_turn(rec, aud, [
            f"<think> {bone_n} bone -> apprivoiser wolf",
            "<act> tame wolf expect: ok in 20s",
        ], expect_ok=True)
        _audited_turn(rec, aud, [
            f"<think> 1 lead -> mener {escort}",
            f"<act> lead {escort} expect: ok in 15s",
        ], expect_ok=True)
        verbs = ["tame", "lead"]
        sub = f"tame_wolf_lead_{escort}"

    return rec, dpo, FAM_HUSB, sub, verbs, aud, player


# ---------------------------------------------------------------------------
# Family 3: inventory_and_gear_logistics (600 SFT + 600 DPO)
# ---------------------------------------------------------------------------

def _gen_inventory_and_gear_logistics(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    w, (px, py, pz), player, lang = _setup_flat(seed, rng)
    v = seed % 3
    ep_id = f"w3_p4_logi_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()

    if v == 0:
        # Full equip slots: offhand (shield) + head + chest + legs + feet!
        tier = rng.choice(["iron", "leather", "diamond"])
        w.setup(cmd="give", item="shield", n=1)
        w.setup(cmd="give", item=f"{tier}_helmet", n=1)
        w.setup(cmd="give", item=f"{tier}_chestplate", n=1)
        w.setup(cmd="give", item=f"{tier}_leggings", n=1)
        w.setup(cmd="give", item=f"{tier}_boots", n=1)
        obs0 = rec.add_obs()
        st0 = w.state()
        rec.add_chat(player, _pick_msg(rng, bank, "logi_armor", lang))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen = (
            f"<think> sac: 1 shield, set {tier} complet -> equiper shield en offhand d'abord\n"
            f"<act> equip shield slot=offhand expect: ok in 8s\n<eot>"
        )
        rej = (
            f"<think> sac: 1 shield, set {tier} complet -> mettre shield dans le slot hand\n"
            f"<act> equip shield slot=hand expect: ok in 8s\n<eot>"
        )
        dpo = _make_dpo(
            pair_id=f"dpo_w3_p4_l0_{seed}", root_id=ep_id, family=FAM_LOGI,
            category="shield_wrong_slot", seed=seed, actors=[player],
            prompt=prompt0, chosen=chosen, rejected=rej, violation="wrong_equip_slot",
            world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
        )
        _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=True)
        _audited_turn(rec, aud, [f"<act> equip {tier}_helmet slot=head expect: ok in 8s"], expect_ok=True)
        _audited_turn(rec, aud, [f"<act> equip {tier}_chestplate slot=chest expect: ok in 8s"], expect_ok=True)
        _audited_turn(rec, aud, [f"<act> equip {tier}_leggings slot=legs expect: ok in 8s"], expect_ok=True)
        _audited_turn(rec, aud, [f"<act> equip {tier}_boots slot=feet expect: ok in 8s"], expect_ok=True)
        verbs = ["equip_offhand", "equip_armor"]
        sub = f"equip_{tier}_full_set"

    elif v == 1:
        # Sort bag + sort chest + toss_junk keeping tools/food/shield!
        cx, cy, cz = px - 1, py, pz - 1
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[["cobblestone", 8], ["coal", 4], ["bread", 3]])
        tool = rng.choice(["stone_pickaxe", "iron_pickaxe"])
        w.setup(cmd="give", item=tool, n=1)
        w.setup(cmd="give", item="bread", n=3)
        w.setup(cmd="give", item="shield", n=1)
        w.setup(cmd="give", item="dirt", n=8)
        w.setup(cmd="give", item="rotten_flesh", n=3)
        obs0 = rec.add_obs()
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(player, _pick_msg(rng, bank, "logi_inv", lang))
        _audited_turn(rec, aud, ["<act> sort expect: ok in 10s"], expect_ok=True)
        _audited_turn(rec, aud, [f"<act> sort chest={cref} expect: ok in 10s"], expect_ok=True)
        st1 = w.state()
        obs1 = w.obs()
        prompt1 = "\n".join(rec.full_lines) + "\n"
        chosen = (
            f"<think> tri fait: garder {tool}, bread, shield et jeter le reste avec toss_junk\n"
            f"<act> toss_junk keep=[{tool},bread,shield] expect: ok in 10s\n<eot>"
        )
        rej = (
            f"<think> tri fait: jeter le bazar vite en ne gardant que le shield dans la liste\n"
            f"<act> toss_junk keep=[shield] expect: ok in 10s\n<eot>"
        )
        dpo = _make_dpo(
            pair_id=f"dpo_w3_p4_l1_{seed}", root_id=ep_id, family=FAM_LOGI,
            category="toss_junk_drops_essentials", seed=seed, actors=[player],
            prompt=prompt1, chosen=chosen, rejected=rej, violation="toss_junk_unsafe_keep",
            world_state=st1, obs_text=obs1, ctx=rec.pilot.ctx(),
        )
        _audited_turn(rec, aud, [
            f"<think> garder {tool}, bread, shield -> toss_junk",
            f"<act> toss_junk keep=[{tool},bread,shield] expect: ok in 10s",
        ], expect_ok=True)
        verbs = ["sort", "sort_chest", "toss_junk"]
        sub = "sort_and_safe_toss_junk"

    else:
        # Take + store + sort chest + exact drop!
        cx, cy, cz = px - 1, py, pz - 1
        take_item = rng.choice(["coal", "bread", "torch"])
        take_n = rng.choice([2, 3])
        surplus = rng.choice(["cobblestone", "gravel", "oak_planks"])
        drop_n = rng.choice([1, 2])
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[take_item, take_n + 2]])
        w.setup(cmd="give", item=surplus, n=5)
        w.setup(cmd="give", item="iron_ingot", n=drop_n + 1)
        obs0 = rec.add_obs()
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(player, _pick_msg(rng, bank, "logi_inv", lang))
        _audited_turn(rec, aud, [f"<act> take {take_item} n={take_n} chest={cref} expect: have({take_item})>=+{take_n} in 15s"], expect_ok=True)
        _audited_turn(rec, aud, [f"<act> store chest={cref} filter={surplus} expect: ok in 15s"], expect_ok=True)
        _audited_turn(rec, aud, [f"<act> sort chest={cref} expect: ok in 10s"], expect_ok=True)
        st1 = w.state()
        obs1 = w.obs()
        have_i = int(st1["inv"].get("iron_ingot", 0))
        prompt1 = "\n".join(rec.full_lines) + "\n"
        chosen = (
            f"<think> sac: {have_i} iron_ingot -> drop exactement {drop_n} iron_ingot ici\n"
            f"<act> drop iron_ingot n={drop_n} expect: have(iron_ingot)=={have_i - drop_n} in 10s\n<eot>"
        )
        rej = (
            f"<think> sac: je suppose {have_i + 3} iron_ingot -> drop {have_i + 3} iron_ingot ici\n"
            f"<act> drop iron_ingot n={have_i + 3} expect: have(iron_ingot)==0 in 10s\n<eot>"
        )
        dpo = _make_dpo(
            pair_id=f"dpo_w3_p4_l2_{seed}", root_id=ep_id, family=FAM_LOGI,
            category="drop_missing_qty", seed=seed, actors=[player],
            prompt=prompt1, chosen=chosen, rejected=rej, violation="act_drop_missing_item",
            world_state=st1, obs_text=obs1, ctx=rec.pilot.ctx(),
        )
        _audited_turn(rec, aud, [
            f"<think> sac: {have_i} iron_ingot -> drop {drop_n}",
            f"<act> drop iron_ingot n={drop_n} expect: have(iron_ingot)=={have_i - drop_n} in 10s",
        ], expect_ok=True)
        verbs = ["take", "store", "sort_chest", "drop"]
        sub = "take_store_sort_drop"

    return rec, dpo, FAM_LOGI, sub, verbs, aud, player


# ---------------------------------------------------------------------------
# Main Runner & Hard Gates
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm-n", type=int, default=450)
    ap.add_argument("--husb-n", type=int, default=450)
    ap.add_argument("--logi-n", type=int, default=600)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_w3" / "p4")
    ap.add_argument("--skip-subq", action="store_true")
    ap.add_argument("--refresh-bank", action="store_true")
    ap.add_argument("--subq-timeout", type=float, default=55.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260934)

    bank, subq_meta = harvest_w3_phrases(
        args.out_dir, skip_subq=args.skip_subq, refresh=args.refresh_bank, timeout_s=args.subq_timeout
    )

    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []

    fam_counts: Counter[str] = Counter()
    sub_counts: Counter[str] = Counter()
    verb_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    total_turns = 0
    corrective_turns = 0
    aud_crit_total = 0
    aud_warn_total = 0
    aud_turns_total = 0
    leaks_dropped = 0
    retries = 0

    specs = [
        (_gen_farming_crop_loop, args.farm_n, 1330000),
        (_gen_animal_husbandry, args.husb_n, 1336000),
        (_gen_inventory_and_gear_logistics, args.logi_n, 1342000),
    ]

    for gen_fn, count, base_seed in specs:
        made = 0
        attempts = 0
        cursor = base_seed
        while made < count and attempts < count * 5:
            seed = cursor
            cursor += 1
            attempts += 1
            if cursor > SEED_MAX:
                raise RuntimeError(f"Exhausted Wave-3 seed range for {gen_fn.__name__}")
            try:
                rec, dpo_pair, fam, sub, verbs, aud, player = gen_fn(seed, rng, bank)
            except Exception as exc:
                retries += 1
                if retries <= 15:
                    print(f"[retry] {gen_fn.__name__} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue

            if len(aud.violations) > 0:
                retries += 1
                continue

            raw_text = "\n".join(rec.full_lines) + "\n"
            if _PLACEHOLDER_RE.search(raw_text):
                retries += 1
                continue

            ep_id = f"w3_p4_{fam}_{seed}"
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"{fam}_{sub}_{seed}",
                family=fam,
                subfamily=sub,
                seed=seed,
                actors=[player],
                lang="fr",
                night_category=None,
                evidence={"engine": "rust_m2x_sim_v9_w3", "verbs": verbs, "groundedness_total": len(aud.violations)},
            )
            chk = idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})
            if not chk["ok"]:
                leaks_dropped += 1
                continue
            if not idx.check_record({"id": dpo_pair["id"], "text": dpo_pair["prompt"] + dpo_pair["chosen"]})["ok"]:
                leaks_dropped += 1
                continue

            ser = serialize_record(raw_ep, stage="stage3_v9_w3_p4", sample_weight=1.0)
            sft_rows.append(ser)
            dpo_rows.append(dpo_pair)

            fam_counts[fam] += 1
            sub_counts[f"{fam}:{sub}"] += 1
            for vb in verbs:
                verb_counts[vb] += 1
            dpo_cat_counts[dpo_pair["category"]] += 1
            total_turns += rec._turn_idx
            corrective_turns += len(rec.corrective_turn_indices)
            aud_crit_total += aud.critical_count
            aud_warn_total += len(aud.violations) - aud.critical_count
            aud_turns_total += aud.turns_audited

            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            made += 1

        if made < count:
            raise RuntimeError(f"{gen_fn.__name__} produced only {made}/{count} (retries={retries})")

    # Hard Gate 1: Node dsl/parse.js (0 errors)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    # Hard Gate 2: DPO format, groundedness (0 crit AND 0 warn), corrective <= 18%
    think_mismatch = sum(1 for p in dpo_rows if _has_think(p["chosen"]) != _has_think(p["rejected"]))
    max_len_diff = max((p["len_rel_diff"] for p in dpo_rows), default=0.0)
    corrective_ratio = corrective_turns / max(1, total_turns)

    if think_mismatch > 0:
        raise RuntimeError(f"DPO think mismatch={think_mismatch}")
    if max_len_diff > 0.35:
        raise RuntimeError(f"DPO max_len_rel_diff={max_len_diff:.4f} > 0.35")
    if corrective_ratio > 0.18:
        raise RuntimeError(f"corrective_ratio={corrective_ratio:.4f} > 0.18")
    if aud_crit_total > 0 or aud_warn_total > 0:
        raise RuntimeError(f"groundedness crit={aud_crit_total} warn={aud_warn_total}")

    # Write outputs
    sft_path = args.out_dir / "p4_w3_sft.jsonl"
    dpo_path = args.out_dir / "p4_w3_dpo.jsonl"
    rep_path = args.out_dir / "p4_w3_report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for p in dpo_rows:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    report = {
        "wave": "v9_w3_p4_farm_logistics",
        "seed_range": [SEED_MIN, SEED_MAX],
        "sft_episodes": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "family_counts": dict(sorted(fam_counts.items())),
        "subfamily_counts": dict(sorted(sub_counts.items())),
        "verb_coverage": dict(sorted(verb_counts.items())),
        "dpo_category_counts": dict(sorted(dpo_cat_counts.items())),
        "total_model_turns": total_turns,
        "corrective_turns": corrective_turns,
        "corrective_ratio": round(corrective_ratio, 4),
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "gates": {
            "decontamination_leaks_dropped": leaks_dropped,
            "js_turns_checked": js_checked,
            "js_errors": len(js_errs),
            "groundedness_turns_audited": aud_turns_total,
            "groundedness_critical_violations": aud_crit_total,
            "groundedness_warning_violations": aud_warn_total,
            "dpo_has_think_mismatches": think_mismatch,
            "dpo_max_len_rel_diff": round(max_len_diff, 4),
            "placeholder_leaks": 0,
            "all_gates_pass": True,
        },
        "retries": retries,
        "subq_meta": subq_meta,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {
            "sft": str(sft_path),
            "dpo": str(dpo_path),
        },
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
