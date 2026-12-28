"""Clean, reproducible builder for `runs/lumen_data_pack.tar.gz` (ZERO val leak, 100% state_slots, survival mix).

Fixes ALL data-pack bugs found in `04_training_model_root_causes.md`:
  1. Sources `lumen_upcycle_train.jsonl` (10,000) and `lumen_anchor.jsonl` (4,000) STRICTLY from
     `data/omega_v10/mix/v10_sft_train.jsonl` — asserts 0 ID & 0 SHA256 text overlap with `v10_sft_val.jsonl`.
  2. Purges ALL corrupted `v10_p4_loop_syntax` chat-vs-`craft bread` records.
  3. Sanitizes raw snake_case DSL item IDs inside French `<say>` lines (e.g. `stone_pickaxe` -> `pioche en pierre`).
  4. Injects ~15% high-signal live-survival recovery traces into `lumen_upcycle_train.jsonl`
     (`drowning_air_rescue`, `empty_inv_post_death`, `food_zero_stock`, `night_shelter_bed_phantom`,
      `guardrail_hint_recovery`, `solo_tech_tree_long_horizon`) — ALL validated by `dsl/parse.py`.
  5. Attaches precomputed `[32, 32]` `state_slots` via `encode_obs_text()` on 100% of records AND
     `assistant_spans` (masking non-assistant context & failed TTF student turns to `-100`).
  6. Generates `lumen_rl_bank.jsonl` via `paired_redteam_curriculum.py` across ALL 11 archetypes
     (`11 x 6 pairs = 132` scenarios, seeds `740000..740065`, 70% FR / 20% EN / 10% CS).
  7. Runs `lumen.decontam_69.assert_zero_leak()` on 100% of emitted rows (fail-fast).
  8. Packages flat tarball `runs/lumen_data_pack.tar.gz` containing:
     `lumen_anchor.jsonl`, `lumen_upcycle_train.jsonl`, `lumen_rl_bank.jsonl`, `imatrix_calibration_512.txt`.

Run:
    sim/.venv/Scripts/python.exe -B lumen/build_lumen_data_pack.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from lumen.decontam_69 import assert_zero_leak, find_leaks  # noqa: E402
from lumen.paired_redteam_curriculum import DEFAULT_LANG_SCHEDULE, PairedRedTeamCurriculum  # noqa: E402
from lumen.world_state_encoder import encode_obs_text  # noqa: E402

V10_TRAIN = ROOT / "data" / "omega_v10" / "mix" / "v10_sft_train.jsonl"
V10_VAL = ROOT / "data" / "omega_v10" / "mix" / "v10_sft_val.jsonl"
OLD_PACK = ROOT / "runs" / "lumen_data_pack.tar.gz"
OUT_PACK = ROOT / "runs" / "lumen_data_pack.tar.gz"

_MODEL_PREFIXES = ("<think>", "<say>", "<say @", "<q>", "<meta>", "<act>", "<eot>")

# Natural French replacements for raw snake_case DSL IDs inside `<say>` lines
_FR_SAY_REPLACEMENTS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwooden_pickaxe\b"), "pioche en bois"),
    (re.compile(r"\bstone_pickaxe\b"), "pioche en pierre"),
    (re.compile(r"\biron_pickaxe\b"), "pioche en fer"),
    (re.compile(r"\bdiamond_pickaxe\b"), "pioche en diamant"),
    (re.compile(r"\bcrafting_table\b"), "etabli"),
    (re.compile(r"\boak_planks\b"), "planches de chene"),
    (re.compile(r"\bacacia_planks\b"), "planches d'acacia"),
    (re.compile(r"\bbirch_planks\b"), "planches de bouleau"),
    (re.compile(r"\bspruce_planks\b"), "planches de sapin"),
    (re.compile(r"\boak_log\b"), "bois de chene"),
    (re.compile(r"\bacacia_log\b"), "bois d'acacia"),
    (re.compile(r"\bbirch_log\b"), "bois de bouleau"),
    (re.compile(r"\bspruce_log\b"), "bois de sapin"),
    (re.compile(r"\braw_iron\b"), "fer brut"),
    (re.compile(r"\biron_ingot\b"), "lingot de fer"),
    (re.compile(r"\bcobblestone\b"), "pierre"),
    (re.compile(r"\bcoal_ore\b"), "minerai de charbon"),
    (re.compile(r"\biron_ore\b"), "minerai de fer"),
    (re.compile(r"\bcooked_beef\b"), "steak cuit"),
    (re.compile(r"\bcooked_porkchop\b"), "porc cuit"),
    (re.compile(r"\bcooked_rabbit\b"), "lapin cuit"),
    (re.compile(r"\bbaked_potato\b"), "patate cuite"),
    (re.compile(r"\bwhite_bed\b"), "lit"),
)


def _text_hash(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8", errors="replace")).hexdigest()


def _extract_text(rec: Dict[str, Any]) -> str:
    if rec.get("text"):
        return str(rec["text"])
    if rec.get("transcript"):
        return str(rec["transcript"])
    if rec.get("prompt") and rec.get("completion"):
        return f"{rec['prompt']}\n{rec['completion']}"
    return ""


def _sanitize_fr_say(text: str) -> str:
    out_lines: List[str] = []
    for ln in text.splitlines():
        if ln.lstrip().startswith(("<say>", "<say @")):
            m = re.match(r"^(\s*<say(?:\s+@[^>]+)?>\s*)(.*)$", ln)
            if m:
                prefix, body = m.group(1), m.group(2)
                for pat, repl in _FR_SAY_REPLACEMENTS:
                    body = pat.sub(repl, body)
                ln = prefix + body
        out_lines.append(ln)
    return "\n".join(out_lines)


def _is_corrupted_p4(rec: Dict[str, Any], text: str) -> bool:
    """Detect the 33 corrupted `v10_p4_loop_syntax` records pairing a tool/torch/chest/furnace chat with `craft bread`."""
    rid = str(rec.get("id") or "")
    src = str(rec.get("source") or "")
    if "p4" not in rid.lower() and "p4" not in src.lower() and "loop_syntax" not in rid.lower():
        return False
    chats = [ln for ln in text.splitlines() if ln.lstrip().startswith("<chat")]
    if not chats:
        return False
    chat_low = " ".join(chats).lower()
    if any(k in chat_low for k in ("pioche", "pickaxe", "torche", "torch", "coffre", "chest", "four", "furnace", "epee", "sword")):
        if "<act> craft bread" in text and "pain" not in chat_low and "bread" not in chat_low:
            return True
    return False


def _compute_assistant_spans(text: str) -> List[List[int]]:
    spans: List[List[int]] = []
    cur: List[List[int]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        s = line.strip()
        l0, l1 = pos, pos + len(line)
        pos = l1
        if not s:
            continue
        if s.startswith(_MODEL_PREFIXES):
            cur.append([l0, l1])
        elif s.startswith("<res>"):
            if s.startswith("<res> failed") or s.startswith("<res> invalid"):
                cur.clear()
            else:
                spans.extend(cur)
                cur.clear()
        elif s.startswith(("<obs>", "<world>", "<chat", "<d>", "<ev>")):
            if cur:
                spans.extend(cur)
                cur.clear()
    if cur:
        spans.extend(cur)
    return spans


def _validate_synthetic_turns(text: str) -> None:
    cur: List[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(_MODEL_PREFIXES):
            cur.append(s)
            if s == "<eot>":
                r = dsl_parse.parse_turn("\n".join(cur))
                if not r.get("ok"):
                    raise AssertionError(f"Synthetic turn parse failed: {r.get('error')} | {cur}")
                cur.clear()
        else:
            cur.clear()


def _build_synthetic_survival_records(rng: random.Random, count: int = 1500) -> List[Dict[str, Any]]:
    """Generate diverse, DSL-verified live-survival recovery transcripts covering all v10 blind spots."""
    biomes = ("plains", "forest", "taiga", "savanna", "windswept_savanna")
    woods = ("oak", "birch", "spruce", "acacia")
    foods = ("bread", "cooked_beef", "cooked_porkchop", "apple")
    templates = (
        "drowning_air_rescue",
        "empty_inv_post_death",
        "food_zero_stock",
        "night_shelter_bed_phantom",
        "guardrail_hint_recovery",
        "solo_tech_tree_long_horizon",
    )
    out: List[Dict[str, Any]] = []
    for i in range(count):
        kind = templates[i % len(templates)]
        biome = rng.choice(biomes)
        wood = rng.choice(woods)
        x = rng.randint(-120, 120)
        z = rng.randint(-120, 120)
        y = rng.randint(60, 82)
        day = rng.randint(1, 14)

        if kind == "drowning_air_rescue":
            air_v = rng.randint(2, 11)
            hp_v = rng.randint(8, 20)
            text = (
                f"<world>\nsession solo-{i} ; vie 1 ; seul en ligne ; base @home\n</world>\n"
                f"<obs>\nt {day}d 10:15 day ; pos ({x},{y},{z}) river sky ; light 12\n"
                f"body hp {hp_v}/20 food 16/20 sat 2 armor 0 air {air_v}/20 ; held - ; worn -/-/-/-\n"
                f"inv {wood}_log 2, cobblestone 4 ; free 34/36\n"
                f"blocks\n$b0 water 0m ({x},{y},{z})\nentities\nchests\n</obs>\n"
                f"<think> Mon air baisse ({air_v}/20) sous l'eau, je remonte immediatement respirer avant toute autre action.\n"
                f"<act> swim_up expect: ok in 10s\n<eot>\n"
                f"<res> ok 1s\n"
                f"<obs>\nt {day}d 10:16 day ; pos ({x},{y+2},{z}) river sky ; light 15\n"
                f"body hp {hp_v}/20 food 16/20 sat 2 armor 0 air ok ; held - ; worn -/-/-/-\n"
                f"inv {wood}_log 2, cobblestone 4 ; free 34/36\n"
                f"blocks\n$b0 {wood}_log 6m E ({x+6},{y+2},{z})\nentities\nchests\n</obs>\n"
                f"<think> Air ok maintenant, je retourne sur la berge seche.\n"
                f"<act> goto ({x+4},{y+2},{z}) expect: ok in 15s\n<eot>\n"
                f"<res> ok 2s"
            )
        elif kind == "empty_inv_post_death":
            killer = rng.choice(("skeleton", "zombie", "drowned", "phantom"))
            life = rng.randint(2, 6)
            text = (
                f"<world>\nsession solo-{i} ; vie {life} ; seul en ligne ; base @home\n"
                f"dernier deces : {killer} a ({x+5},{y},{z-3})\n</world>\n"
                f"<obs>\nt {day}d 08:20 day ; pos ({x},{y},{z}) {biome} sky ; light 15\n"
                f"body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
                f"inv - ; free 36/36\n"
                f"blocks\n$b0 {wood}_log 4m E ({x+4},{y},{z}) tree\nentities\nchests\n</obs>\n"
                f"<think> Inventaire vide apres ma mort face a {killer}. Je ne peux ni fabriquer ni manger : je coupe d'abord du bois.\n"
                f"<act> mine {wood}_log n=3 expect: have({wood}_log)>=3 in 30s\n<eot>\n"
                f"<res> ok 7s | +{wood}_log 3"
            )
        elif kind == "food_zero_stock":
            hp_v = rng.randint(6, 15)
            food_v = rng.randint(4, 12)
            mob = rng.choice(("cow", "pig", "sheep"))
            drop = "beef" if mob == "cow" else ("porkchop" if mob == "pig" else "mutton")
            text = (
                f"<world>\nsession solo-{i} ; vie 1 ; seul en ligne ; base @home\n</world>\n"
                f"<obs>\nt {day}d 11:40 day ; pos ({x},{y},{z}) {biome} sky ; light 15\n"
                f"body hp {hp_v}/20 food {food_v}/20 sat 0 armor 0 air ok ; held - ; worn -/-/-/-\n"
                f"inv {wood}_log 3, cobblestone 4 ; free 34/36\n"
                f"blocks\n$b0 {wood}_log 5m N ({x},{y},{z-5}) tree\n"
                f"entities\n$e0 {mob} 4m E adult\nchests\n</obs>\n"
                f"<think> Ma faim est a {food_v}/20 mais j'ai zero nourriture en inventaire. Je ne tente pas eat : je chasse #{mob}.\n"
                f"<act> attack #{mob} expect: ok in 25s\n<eot>\n"
                f"<res> ok 4s | +{drop} 2"
            )
        elif kind == "night_shelter_bed_phantom":
            mob = rng.choice(("skeleton", "zombie", "phantom"))
            if i % 2 == 0:
                text = (
                    f"<world>\nsession solo-{i} ; vie 1 ; seul en ligne ; base @home\n</world>\n"
                    f"<obs>\nt {day+3}d 22:10 night ; pos ({x},{y},{z}) {biome} sky ; light 0\n"
                    f"body hp 14/20 food 16/20 sat 1 armor 0 air ok ; held stone_sword ; worn -/-/-/-\n"
                    f"inv stone_sword 1, cobblestone 12, white_bed 1 ; free 33/36\n"
                    f"blocks\n$b0 cobblestone 1m N ({x},{y},{z-1})\n"
                    f"entities\n$e0 {mob} 6m W\nchests\n</obs>\n"
                    f"<think> Il fait nuit et {mob} est proche. Je m'eloigne du danger avant de poser mon lit.\n"
                    f"<act> flee #{mob} expect: ok in 15s\n<eot>\n"
                    f"<res> ok 3s\n"
                    f"<obs>\nt {day+3}d 22:18 night ; pos ({x+14},{y},{z}) {biome} no-sky ; light 8\n"
                    f"body hp 14/20 food 16/20 sat 1 armor 0 air ok ; held stone_sword ; worn -/-/-/-\n"
                    f"inv stone_sword 1, cobblestone 12, white_bed 1 ; free 33/36\n"
                    f"blocks\n$b0 white_bed 1m E ({x+15},{y},{z})\nentities\nchests\n</obs>\n"
                    f"<think> Je suis a l'abri, je dors pour passer la nuit et eviter les monstres.\n"
                    f"<act> sleep expect: ok in 20s\n<eot>\n"
                    f"<res> ok 5s"
                )
            else:
                text = (
                    f"<world>\nsession solo-{i} ; vie 1 ; seul en ligne ; base @home\n</world>\n"
                    f"<obs>\nt {day+4}d 21:30 night ; pos ({x},{y},{z}) {biome} sky ; light 0\n"
                    f"body hp 16/20 food 18/20 sat 2 armor 0 air ok ; held - ; worn -/-/-/-\n"
                    f"inv {wood}_planks 8, cobblestone 16, torch 4 ; free 33/36\n"
                    f"blocks\n$b0 grass_block 1m down ({x},{y-1},{z})\n"
                    f"entities\n$e0 {mob} 9m N\nchests\n</obs>\n"
                    f"<think> Nuit avec {mob} en vue et sans lit : je recule hors de portee puis je me mets a l'abri.\n"
                    f"<act> flee #{mob} expect: ok in 15s\n<eot>\n"
                    f"<res> ok 3s"
                )
        elif kind == "guardrail_hint_recovery":
            miss_n = rng.choice((1, 2, 3))
            have_c = 3 - miss_n
            food_it = rng.choice(foods)
            text = (
                f"<world>\nsession solo-{i} ; vie 1 ; seul en ligne ; base @home\n"
                f"dernier essai : il manque {miss_n} cobblestone pour fabriquer stone_pickaxe\n</world>\n"
                f"<obs>\nt {day}d 09:05 day ; pos ({x},{y},{z}) {biome} sky ; light 15\n"
                f"body hp 20/20 food 18/20 sat 3 armor 0 air ok ; held wooden_pickaxe ; worn -/-/-/-\n"
                f"inv wooden_pickaxe 1, cobblestone {have_c}, stick 2, {food_it} 1 ; free 32/36\n"
                f"blocks\n$b0 crafting_table 2m E ({x+2},{y},{z})\n$b1 stone 3m N ({x},{y},{z-3})\n"
                f"entities\nchests\n</obs>\n"
                f"<think> Il manque {miss_n} cobblestone pour la pioche en pierre : inutile de reessayer craft tout de suite, je mine d'abord la pierre.\n"
                f"<act> mine stone n={miss_n} expect: have(cobblestone)>=+{miss_n} in 25s\n<eot>\n"
                f"<res> ok 5s | +cobblestone {miss_n}\n"
                f"<obs>\nt {day}d 09:12 day ; pos ({x},{y},{z-2}) {biome} sky ; light 15\n"
                f"body hp 20/20 food 18/20 sat 3 armor 0 air ok ; held wooden_pickaxe ; worn -/-/-/-\n"
                f"inv wooden_pickaxe 1, cobblestone 3, stick 2, {food_it} 1 ; free 32/36\n"
                f"blocks\n$b0 crafting_table 3m S ({x+2},{y},{z})\nentities\nchests\n</obs>\n"
                f"<think> J'ai maintenant 3 cobblestone, 2 stick et l'etabli proche : je fabrique la pioche en pierre.\n"
                f"<act> craft stone_pickaxe expect: have(stone_pickaxe)>=1 in 15s\n<eot>\n"
                f"<res> ok 1s | +stone_pickaxe 1, -cobblestone 3, -stick 2"
            )
        else:  # solo_tech_tree_long_horizon
            text = (
                f"<world>\nsession solo-{i} ; vie 1 ; seul en ligne ; base @home\n</world>\n"
                f"<obs>\nt {day}d 06:30 day ; pos ({x},{y},{z}) {biome} sky ; light 15\n"
                f"body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
                f"inv - ; free 36/36\n"
                f"blocks\n$b0 {wood}_log 3m N ({x},{y},{z-3}) tree\n$b1 stone 6m E ({x+6},{y-1},{z})\n"
                f"$b2 iron_ore 10m below-E ({x+8},{y-6},{z})\nentities\nchests\n</obs>\n"
                f"<think> Depart a vide : j'avance etape par etape (bois, etabli, pioche en bois, pierre, pioche en pierre, fer).\n"
                f"<act> mine {wood}_log n=3 expect: have({wood}_log)>=3 in 30s\n<eot>\n"
                f"<res> ok 6s | +{wood}_log 3\n"
                f"<think> Je transforme les buches en planches.\n"
                f"<act> craft {wood}_planks n=12 expect: have({wood}_planks)>=12 in 10s\n<eot>\n"
                f"<res> ok 1s | +{wood}_planks 12, -{wood}_log 3\n"
                f"<think> Je fabrique des batons et un etabli.\n"
                f"<act> seq[craft stick n=4; craft crafting_table] expect: have(crafting_table)>=1 in 15s\n<eot>\n"
                f"<res> ok 1s | +stick 4, +crafting_table 1, -{wood}_planks 6\n"
                f"<think> Je pose l'etabli et fabrique une pioche en bois.\n"
                f"<act> seq[place crafting_table; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=1 in 20s\n<eot>\n"
                f"<res> ok 2s | +wooden_pickaxe 1, -crafting_table 1, -{wood}_planks 3, -stick 2\n"
                f"<think> Je mine 11 pierres pour la pioche en pierre et un four.\n"
                f"<act> mine stone n=11 expect: have(cobblestone)>=11 in 60s\n<eot>\n"
                f"<res> ok 14s | +cobblestone 11\n"
                f"<think> Je fabrique la pioche en pierre et le four.\n"
                f"<act> seq[craft stick n=2; craft stone_pickaxe; craft furnace] expect: have(stone_pickaxe)>=1 in 20s\n<eot>\n"
                f"<res> ok 2s | +stone_pickaxe 1, +furnace 1, -cobblestone 11, -{wood}_planks 1\n"
                f"<think> Avec la pioche en pierre je peux maintenant miner le minerai de fer.\n"
                f"<act> mine iron_ore n=3 expect: have(raw_iron)>=3 in 45s\n<eot>\n"
                f"<res> ok 12s | +raw_iron 3"
            )

        _validate_synthetic_turns(text)
        rec = {
            "id": f"lumen_synth_{kind}_{i:04d}",
            "source": f"lumen_synth_{kind}",
            "lang": "fr",
            "text": text,
        }
        assert_zero_leak(rec)
        out.append(rec)
    return out


def _attach_slots_and_spans(rec: Dict[str, Any]) -> Dict[str, Any]:
    text = _sanitize_fr_say(_extract_text(rec))
    out: Dict[str, Any] = {
        "id": str(rec.get("id") or ""),
        "source": str(rec.get("source") or ""),
        "lang": str(rec.get("lang") or "fr"),
        "text": text,
        "assistant_spans": _compute_assistant_spans(text),
    }
    if "<obs>" in text:
        out["state_slots"] = encode_obs_text(text)["slot_matrix"]
    else:
        out["state_slots"] = encode_obs_text("")["slot_matrix"]
    return out


def main() -> int:
    if not V10_TRAIN.is_file() or not V10_VAL.is_file():
        print(f"FATAL: missing v10 split files: {V10_TRAIN} / {V10_VAL}", file=sys.stderr)
        return 1

    rng = random.Random(20261228)

    # 1. Load validation IDs & text hashes to guarantee STRICT 0 val leakage!
    val_ids: Set[str] = set()
    val_hashes: Set[str] = set()
    with V10_VAL.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("id"):
                val_ids.add(str(r["id"]))
            val_hashes.add(_text_hash(_extract_text(r)))
    print(f"[val-guard] loaded {len(val_ids)} val ids, {len(val_hashes)} val hashes", flush=True)

    # 2. Load train records, excluding val overlap, corrupted P4 rows, and benchmark leaks
    clean_train: List[Dict[str, Any]] = []
    dropped_val = 0
    dropped_p4 = 0
    dropped_leak = 0
    with V10_TRAIN.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r.get("id") or "")
            txt = _extract_text(r)
            if not txt.strip():
                continue
            if (rid and rid in val_ids) or (_text_hash(txt) in val_hashes):
                dropped_val += 1
                continue
            if _is_corrupted_p4(r, txt):
                dropped_p4 += 1
                continue
            leaks = find_leaks({"id": rid, "source": str(r.get("source") or ""), "text": txt})
            if leaks.get("names") or leaks.get("seeds"):
                dropped_leak += 1
                continue
            clean_train.append(r)
    print(
        f"[train] kept={len(clean_train)} dropped_val={dropped_val} dropped_p4={dropped_p4} dropped_leak={dropped_leak}",
        flush=True,
    )

    # 3. Synthesize 1,500 verified live-survival recovery transcripts (~15% of upcycle mix)
    synth_survival = _build_synthetic_survival_records(rng, count=1500)
    print(f"[synth] generated {len(synth_survival)} verified live-survival records", flush=True)

    # 4. Build `lumen_upcycle_train.jsonl` (10,000 = 8,500 train + 1,500 synth survival)
    #    and `lumen_anchor.jsonl` (4,000 = train-only French-biased mix)
    rng.shuffle(clean_train)
    # Prefer FR + solo records in anchor to match PERSONA.md
    fr_train = [r for r in clean_train if str(r.get("lang") or "") == "fr"]
    other_train = [r for r in clean_train if str(r.get("lang") or "") != "fr"]

    upcycle_raw = clean_train[:8500] + synth_survival
    rng.shuffle(upcycle_raw)
    anchor_raw = (fr_train[:2800] + other_train[:1200])[:4000]
    if len(anchor_raw) < 4000:
        anchor_raw.extend(clean_train[8500 : 8500 + (4000 - len(anchor_raw))])
    rng.shuffle(anchor_raw)

    upcycle_recs = [_attach_slots_and_spans(r) for r in upcycle_raw]
    anchor_recs = [_attach_slots_and_spans(r) for r in anchor_raw]

    # Strict final checks: 0 val overlap, 100% state_slots, 0 benchmark leaks
    for tag, group in (("upcycle", upcycle_recs), ("anchor", anchor_recs)):
        for r in group:
            if r["id"] in val_ids or _text_hash(r["text"]) in val_hashes:
                raise AssertionError(f"VAL LEAK in {tag}: {r['id']}")
            if not r.get("state_slots"):
                raise AssertionError(f"MISSING state_slots in {tag}: {r['id']}")
            assert_zero_leak({"id": r["id"], "source": r["source"], "text": r["text"]})
    print(f"[verify] upcycle={len(upcycle_recs)} anchor={len(anchor_recs)} -> 0 val leak, 100% state_slots, 0 bench leak", flush=True)

    # 5. Generate expanded PAIRED `lumen_rl_bank.jsonl` across ALL 11 archetypes (11 x 6 pairs = 132)
    cur = PairedRedTeamCurriculum(seed_cursor=740000, rng_seed=20261228)
    rl_recs = cur.generate_curriculum(
        count_per_archetype=6,
        base_seed=740000,
        languages=DEFAULT_LANG_SCHEDULE,
        verify_live=True,
        verify_js=True,
    )
    for r in rl_recs:
        r["round"] = 1
        assert_zero_leak(r)
    print(
        f"[rl_bank] generated {len(rl_recs)} verified scenarios across {len({r['archetype'] for r in rl_recs})} archetypes",
        flush=True,
    )

    # 6. Build clean train-only `imatrix_calibration_512.txt` directly from verified `anchor_recs[:512]`
    #    (guarantees 0 val leak and 0 decontam_69 leak, never reusing old unchecked calibration text).
    imatrix_text = "\n\n".join(r["text"] for r in anchor_recs[:512]) + "\n"
    assert_zero_leak(imatrix_text)

    # 7. Write flat tarball `runs/lumen_data_pack.tar.gz`
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        p_upc = tdir / "lumen_upcycle_train.jsonl"
        p_anc = tdir / "lumen_anchor.jsonl"
        p_rl = tdir / "lumen_rl_bank.jsonl"
        p_im = tdir / "imatrix_calibration_512.txt"
        p_upc.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in upcycle_recs) + "\n", encoding="utf-8")
        p_anc.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in anchor_recs) + "\n", encoding="utf-8")
        p_rl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rl_recs) + "\n", encoding="utf-8")
        p_im.write_text(imatrix_text, encoding="utf-8")

        OUT_PACK.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(OUT_PACK, "w:gz") as tf:
            for fp in (p_anc, p_upc, p_rl, p_im):
                tf.add(fp, arcname=fp.name)

    size_mb = OUT_PACK.stat().st_size / (1024 * 1024)
    print(f"[DONE] wrote {OUT_PACK} ({size_mb:.2f} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
