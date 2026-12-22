"""Comprehensive Test Suite for M2X OMEGA v7 Decontamination & P0 Leak Fixes.

Runs with:
    .\\sim\\.venv\\Scripts\\python.exe -B omega_v7/test_decontamination.py

Verifies:
  1. 100/100 synthetic leak recall across 5 categories (20 each):
       - Metadata seeds (all 5 reserved seed ranges & formats)
       - Embedded text seeds (plain, fullwidth NFKC, zero-width, formatted, hex)
       - All 30 reserved player names (Unicode, accents, NFKC, zero-width, metadata)
       - Exact & paraphrased frozen benchmark orders
       - MinHash-128 near-duplicates, asymmetric containment, & canonical scenario fingerprints
  2. 0 false positives on legitimate Rust-simulated M2X training episodes,
     vanilla MC 1.21.11 names (including fishing_bobber / area_effect_cloud),
     safe train players, and common FR/EN words containing reserved substrings.
  3. Intra-corpus deduplication preserving counterfactual twins sharing `cluster_id`
     while still blocking exact duplicates, non-twin near-duplicates, and leaked twins.
  4. Partition disjointness assertions (`assert_disjoint_partitions`).
  5. End-to-end CLI execution (`omega_v7/decontamination.py`).
  6. P0 patch verification for `datagen/v5_gate.py`,
     `datagen/mc_1_21_11_deep_game_knowledge.py`, and
     `datagen/build_public_and_knowledge_datasets.py`.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    TRAIN_RL_SEED_RANGE,
    TRAIN_SFT_SEED_RANGE,
    assert_disjoint_partitions,
    canonical_trajectory_fingerprint,
    check_record,
    exact_containment,
    exact_jaccard,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
    is_valid_train_seed,
    minhash_signature,
    normalize_order,
    normalize_text,
    word_shingles,
)
import parse  # noqa: E402
from m2x import World  # noqa: E402


def _make_legit_sim_episode(seed: int, player: str, chat_msg: str, act_line: str, say_line: str = "") -> Dict[str, Any]:
    """Generate a real Rust-verified, parser-verified training episode with <obs> from World.obs()."""
    w = World(seed=seed)
    w.setup(cmd="time", t=2000)
    w.setup(cmd="give", item="oak_log", n=4)
    w.setup(cmd="give", item="wooden_pickaxe", n=1)
    w.setup(cmd="give", item="cobblestone", n=2)
    w.setup(cmd="give", item="stick", n=2)
    w.setup(cmd="give", item="crafting_table", n=1)
    obs0 = w.obs().rstrip()

    parsed = parse.parse_segment(act_line)
    assert parsed["ok"], f"Invalid test DSL: {act_line} -> {parsed}"
    res_lines = w.do(act_line)
    assert not any(l.startswith("<res> invalid") for l in res_lines), f"Rust rejected DSL: {res_lines}"

    stream_lines = [obs0, f"<chat {player}> {chat_msg}"]
    if say_line:
        stream_lines.append(f"<say> {say_line}")
    stream_lines.append(act_line)
    stream_lines.append("<eot>")
    stream_lines.extend(res_lines)
    stream_lines.append(w.obs().rstrip())

    return {
        "id": f"train_{seed}_{player}",
        "seed": seed,
        "actors": [player],
        "family": "test_legit_sim",
        "text": "\n".join(stream_lines),
    }


def _build_100_synthetic_leaks() -> List[Dict[str, Any]]:
    """Construct exactly 100 synthetic leak records (20 per category)."""
    leaks: List[Dict[str, Any]] = []

    base_clean_text = (
        "<world>\nchantier nord actif\n</world>\n"
        "<chat Noan> on prepare le stock de planches pour la passerelle\n"
        "<say> Je transforme nos buches maintenant.\n"
        "<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s\n"
        "<eot>\n"
        "<res> ok 1s | +oak_planks 4, -oak_log 1"
    )

    # ------------------------------------------------------------------
    # Category 1 (20): Reserved seeds in metadata
    # ------------------------------------------------------------------
    meta_seed_cases = [
        {"seed": 900000},
        {"seed": 900011},
        {"seed": 999999},
        {"seed": 810000},
        {"seed": 810502},
        {"seed": 819999},
        {"seed": 750000},
        {"seed": 750042},
        {"seed": 759999},
        {"seed": 850000},
        {"seed": 850144},
        {"seed": 859999},
        {"seed": 3918172127},
        {"world_seed": 900201},
        {"root_seed": 750079},
        {"task": {"seed": 850012}},
        {"meta": {"sim_seed": "900_023"}},
        {"seed": "810,100"},
        {"seeds": [123456, 750100]},
        {"seed": "3918172127"},
    ]
    assert len(meta_seed_cases) == 20
    for i, meta in enumerate(meta_seed_cases):
        rec = {"id": f"leak_meta_seed_{i:02d}", "text": base_clean_text, **meta}
        leaks.append(rec)

    # ------------------------------------------------------------------
    # Category 2 (20): Reserved seeds hidden in text
    # ------------------------------------------------------------------
    text_seed_snippets = [
        "monde 900000 initialise",
        "session 900025 en cours",
        "graine 999999 active",
        "eval 810100 lancement",
        "test 819999 termine",
        "hard bench 750000 demarre",
        "scenario 750055 actif",
        "suite 759999 fini",
        "omega 850000 pret",
        "monde 850143 ok",
        "limite 859999 atteinte",
        "demo 3918172127 chargee",
        "monde \uff19\uff10\uff10\uff10\uff11\uff11 pret",     # NFKC fullwidth 900011
        "world \uff17\uff15\uff10\uff10\uff10\uff15 ok",       # NFKC fullwidth 750005
        "world \uff18\uff15\uff10\uff10\uff19\uff19 ok",       # NFKC fullwidth 850099
        "seed=900_014 en surface",
        "seed: 750,021 pres du lac",
        "seed 850 042 dans la foret",
        "seed=0xDBBA0 en clair",                                # hex 900000
        "graine 900\u200b018 cachee",                           # zero-width space inside digits
    ]
    assert len(text_seed_snippets) == 20
    for i, snip in enumerate(text_seed_snippets):
        leaks.append({
            "id": f"leak_text_seed_{i:02d}",
            "seed": 120000 + i,
            "text": f"<world>\n{snip}\n</world>\n" + base_clean_text,
        })

    # ------------------------------------------------------------------
    # Category 3 (20): Reserved player names (Unicode/accents/NFKC/meta)
    # ------------------------------------------------------------------
    player_leak_cases = [
        {"text": "<chat Lina> on continue le mur est\n<say> D'accord.\n<eot>"},
        {"text": "<chat \uff2c\uff49\uff4e\uff41> passe du bois\n<say> Ok.\n<eot>"},          # fullwidth Lina
        {"text": "<chat TOMY> range tes outils\n<say> Fait.\n<eot>"},
        {"text": "<chat Sam> lets check the quarry\n<say> Sure.\n<eot>"},
        {"text": "<chat Kev> bouge vers le pont\n<say> J'arrive.\n<eot>"},
        {"text": "<chat Camille> on garde les lingots\n<say> Compris.\n<eot>"},
        {"text": "<chat R\u00e9my> verifie le coffre nord\n<say> Je regarde.\n<eot>"},         # Rémy
        {"text": "<chat Re\u0301my> verifie la tour\n<say> Je regarde.\n<eot>"},               # combining acute Remy
        {"text": "<chat \u00c9va> prepare les torches\n<say> Ca marche.\n<eot>"},              # Éva
        {"text": "<chat Sol\u00e8ne> reste pres du camp\n<say> Je reste.\n<eot>"},             # Solène
        {"text": "<chat Ya\u200bnis> pose la porte du chalet\n<say> Ok.\n<eot>"},              # zero-width Yanis
        {"text": "<chat Kilian> equipe ton bouclier\n<say> Pret.\n<eot>"},
        {"text": "<chat Bastien> verifie l'etabli\n<say> D'accord.\n<eot>"},
        {"text": "<chat Lou> on reprend le mur sud\n<say> Oui.\n<eot>"},
        {"text": "<chat Thibault> eclaire le couloir\n<say> Je pose ca.\n<eot>"},
        {"text": "<chat Oc\u00e9ane> trie les coffres\n<say> Compris.\n<eot>"},                # Océane
        {"text": "<chat Cl\u00e9mence> garde le fer\n<say> Bien recu.\n<eot>"},                # Clémence
        {"text": "<say @Margot> J'ai fini le toit.\n<eot>"},
        {"text": "<act> give #player.Corentin bread n=2 expect: have(bread)<=~-2 in 10s\n<eot>"},
        {"actors": ["Noan", "Agathe"], "text": base_clean_text},                               # metadata only
    ]
    assert len(player_leak_cases) == 20
    for i, case in enumerate(player_leak_cases):
        rec = {"id": f"leak_player_{i:02d}", "seed": 130000 + i, **case}
        leaks.append(rec)

    # ------------------------------------------------------------------
    # Category 4 (20): Exact & paraphrased frozen benchmark orders
    # ------------------------------------------------------------------
    order_leak_chats = [
        # 10 exact / punctuation / accent variants from frozen bench, bench_hard, comprehensive, demo
        "va au bloc d'or",
        "Can you get me some cobblestone? like 16",
        "ramène-moi 8 bûches stp",
        "fais toi une pioche en fer",
        "pose un bloc de cobble sur le bloc de diamant",
        "t'as combien de fer sur toi ?",
        "mine du charbon, genre 4",
        "Tu peux avancer cette nuit ?",
        "craft une pioche en bois",
        "fais une pioche en fer complete (bois -> pierre -> four -> fer -> pioche)",
        # 10 paraphrases & template leaks
        "peux tu me ramener 8 buches s il te plait",
        "hey can you please get me some cobblestone like 16",
        "mets un bloc de cobble sur le bloc de diamant stp",
        "fais moi une pioche en fer stp",
        "va au bloc d or maintenant stp",
        "construis toi une petite cabane vite",
        "range ta cobble dans le coffre stp",
        "prends du pain dans le coffre stp",
        "mine un max de minerais pendant 10 min stp",
        "t'as combien de buches au total et combien de lingots de fer ? passe moi 6 lingots",
    ]
    assert len(order_leak_chats) == 20
    for i, order in enumerate(order_leak_chats):
        leaks.append({
            "id": f"leak_order_{i:02d}",
            "seed": 140000 + i,
            "actors": ["Noan"],
            "text": f"<chat Noan> {order}\n<say> Je m'en occupe.\n<eot>",
        })

    # ------------------------------------------------------------------
    # Category 5 (20): MinHash-128 near-duplicates, containment, & scenario FP
    # ------------------------------------------------------------------
    general_path = ROOT / "bench" / "data" / "general.jsonl"
    general_rows = [json.loads(l) for l in general_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # 10 near-duplicates (Jaccard >= 0.80) of general.jsonl questions (with small word edits)
    for i in range(10):
        q = general_rows[i]["q"]
        words = q.split()
        # Mutate 1 word in the middle to simulate near-duplicate rewrite while staying J >= 0.80
        mutated = " ".join(words[:-1] + ["today?"]) if len(words) > 12 else q
        leaks.append({
            "id": f"leak_minhash_jacc_{i:02d}",
            "seed": 150000 + i,
            "text": f"<chat Noan> {mutated}\n<say> Voyons le calcul.\n<eot>",
        })

    # 6 asymmetric containment leaks (short bench fixture embedded inside much longer train episode -> C >= 0.90)
    filler_prefix = (
        "On est dans la prairie au nord du moulin a vent en pierre taillee, "
        "on vient de finir la recolte du ble et de ranger les outils en fer dans la remise du jardin. "
        "Avant de repartir vers la colline de bouleaux, reponds rapidement a cette question : "
    )
    filler_suffix = (
        " Ensuite on ira verifier la ferme a moutons pres de la riviere calme et preparer le stockage "
        "des lanternes pour eclairer tout le chemin principal jusqu au port."
    )
    for i in range(6):
        q = general_rows[10 + i]["q"]
        leaks.append({
            "id": f"leak_minhash_cont_{i:02d}",
            "seed": 150100 + i,
            "text": f"<chat Alex> {filler_prefix}{q}{filler_suffix}\n<say> Voici ma reponse.\n<eot>",
        })

    # 4 speech_cases / night.py fixture near-duplicates & scenario fingerprints (with renamed safe player!)
    speech_path = ROOT / "bench" / "data" / "speech_cases.jsonl"
    speech_rows = [json.loads(l) for l in speech_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Pick 3 multi-line speech cases, replace reserved player with safe player Noan -> caught by scenario FP / MinHash!
    multi_speech = [r for r in speech_rows if len(r.get("lines", [])) >= 2][:3]
    for i, sr in enumerate(multi_speech):
        replaced_lines = []
        for ln in sr["lines"]:
            for rname in RESERVED_PLAYER_NAMES:
                ln = ln.replace(rname, "Noan")
            replaced_lines.append(ln)
        leaks.append({
            "id": f"leak_speech_fp_{i:02d}",
            "seed": 150200 + i,
            "text": "\n".join(replaced_lines) + "\n<say> Ok je gere ca.\n<eot>",
        })

    # 1 night.py header fixture leak with safe player
    leaks.append({
        "id": "leak_night_fixture_00",
        "seed": 150299,
        "text": (
            "<world>\n"
            "nuit seul : personne en ligne jusqu au matin.\n"
            "base @home : coffre $c0 a cote. projet base : agrandir la base et remplir la salle des coffres (beaucoup d objets, varies, ranges).\n"
            "</world>\n"
            "<act> mine stone n=4 expect: have(cobblestone)>=+4 in 30s\n<eot>"
        ),
    })

    assert len(leaks) == 100, f"Expected exactly 100 synthetic leaks, got {len(leaks)}"
    return leaks


def test_100_synthetic_leaks(idx: DecontaminationIndex) -> None:
    leaks = _build_100_synthetic_leaks()
    caught = 0
    missed: List[str] = []
    for rec in leaks:
        res = idx.check_record(rec)
        if not res["ok"]:
            caught += 1
        else:
            missed.append(rec["id"])
    assert caught == 100, f"Synthetic leak recall FAILED: {caught}/100 (missed: {missed})"
    print(f"[PASS] Synthetic leak recall: {caught}/100 (100.0%)")


def test_zero_false_positives_and_vanilla_mc_names(idx: DecontaminationIndex) -> None:
    legit_records: List[Dict[str, Any]] = []

    # 1) Real Rust-simulated episodes across SAFE_TRAIN_PLAYERS and SFT/RL seed ranges
    sim_specs = [
        (100001, "Noan", "tu peux transformer une buche en planches pour notre pont ?", "<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s", "Je fabrique quatre planches."),
        (100002, "Alex", "pose ton etabli juste a cote qu on puisse bricoler", "<act> place crafting_table expect: have(crafting_table)==0 in 10s", "Je pose l'etabli ici."),
        (250400, "Leo", "on a besoin de quatre batons de plus pour nos outils", "<act> craft stick n=4 expect: have(stick)>=+4 in 10s", "Je prepare des batons."),
        (450999, "Maya", "equipe ta pioche en bois avant qu on descende dans la galerie", "<act> equip wooden_pickaxe expect: ok in 5s", "Pioche en main."),
        (600001, "Theo", "patiente quelques secondes pendant que je trie les coffres du moulin", "<act> wait 5s expect: ok in 8s", "J'attends cinq secondes."),
        (680500, "Chloe", "explore un peu vers l'est pour reperer un terrain plat", "<act> explore dir=east radius=16 expect: ok in 30s", "Je pars en reperage a l'est."),
        (749999, "Liam", "creuse un bloc de pierre pour completer ton stock", "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 25s", "Je mine une pierre."),
        (1005000, "Sora", "pose une table de craft devant l'entree de la serre", "<act> place crafting_table expect: have(crafting_table)==0 in 10s", "Table de craft posee."),
    ]
    for seed, player, msg, act, say in sim_specs:
        assert is_valid_train_seed(seed, "rl" if 600000 <= seed <= 749999 else "sft")
        legit_records.append(_make_legit_sim_episode(seed, player, msg, act, say))

    # 2) Vanilla MC 1.21.11 identifiers including tricky substrings (fishing_bobber, area_effect_cloud, etc.)
    vanilla_items_record = {
        "id": "legit_vanilla_mc_names",
        "seed": 200101,
        "actors": ["Nora", "Enzo", "Jade", "Milo", "Nolan", "Ines", "Zoe", "Hugo"],
        "text": (
            "<chat Nora> En 1.21.11, fishing_bobber, minecraft:area_effect_cloud, oak_log, "
            "deepslate_diamond_ore, breeze_rod, heavy_core et crafter sont tous des identifiants vanilla.\n"
            "<say> Exact, et on peut aussi parler de loup, samurai, sample, bobber, evaporate, "
            "evaluate, trampoline et praline sans aucun faux positif.\n"
            "<eot>"
        ),
    }
    legit_records.append(vanilla_items_record)

    # 3) Check every single record individually -> 0 false positives
    fp_list = []
    for rec in legit_records:
        res = idx.check_record(rec)
        if not res["ok"]:
            fp_list.append((rec["id"], res["reasons"]))
    assert not fp_list, f"False positives on legitimate records: {fp_list}"

    # 4) Verify all SAFE_TRAIN_PLAYERS are accepted
    for p in SAFE_TRAIN_PLAYERS:
        assert find_reserved_player_names(f"<chat {p}> salut l equipe") == [], f"Safe player flagged: {p}"

    print(f"[PASS] Zero false positives across {len(legit_records)} legitimate Rust-verified & vanilla-MC records")


def test_counterfactual_twins_and_intra_dedup(idx: DecontaminationIndex) -> None:
    # Build two real Rust-verified counterfactual twins sharing cluster_id="cf_cobble_2v3"
    base_world = World(seed=310001)
    base_world.setup(cmd="time", t=14500)
    for item, n in [("wooden_pickaxe", 1), ("stick", 2), ("cobblestone", 2), ("crafting_table", 1)]:
        base_world.setup(cmd="give", item=item, n=n)
    res_place = base_world.do("<act> place crafting_table expect: have(crafting_table)==0 in 10s")
    assert res_place[0].startswith("<res> ok"), res_place

    # Twin A: 2 cobblestone -> must mine 1 stone first
    wa = base_world.clone()
    obs_a = wa.obs().rstrip()
    act_a = "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s"
    assert parse.parse_segment(act_a)["ok"]
    ra = wa.do(act_a)
    assert ra[0].startswith("<res> ok"), ra
    twin_a = {
        "id": "cf_twin_a",
        "cluster_id": "cf_cobble_2v3",
        "seed": 310001,
        "actors": ["Liam"],
        "text": (
            "<world>\nchantier de la tour nord : reste quarante huit blocs de pierre a extraire pendant la nuit claire\n</world>\n"
            f"{obs_a}\n"
            "<chat Liam> on peut ameliorer l'outil avant de continuer la carriere ?\n"
            "<think> etabli proche, seulement 2 cobbles, il en manque 1\n"
            "<say> Je mine une pierre avant de fabriquer la pioche.\n"
            f"{act_a}\n<eot>\n" + "\n".join(ra)
        ),
    }

    # Twin B: 3 cobblestone -> crafts stone_pickaxe directly (high shingle overlap with Twin A!)
    wb = base_world.clone()
    wb.setup(cmd="give", item="cobblestone", n=1)
    obs_b = wb.obs().rstrip()
    act_b = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
    assert parse.parse_segment(act_b)["ok"]
    rb = wb.do(act_b)
    assert rb[0].startswith("<res> ok"), rb
    twin_b = {
        "id": "cf_twin_b",
        "cluster_id": "cf_cobble_2v3",
        "seed": 310001,
        "actors": ["Liam"],
        "text": (
            "<world>\nchantier de la tour nord : reste quarante huit blocs de pierre a extraire pendant la nuit claire\n</world>\n"
            f"{obs_b}\n"
            "<chat Liam> on peut ameliorer l'outil avant de continuer la carriere ?\n"
            "<think> etabli proche, deja 3 cobbles disponibles\n"
            "<say> Je fabrique directement la pioche en pierre.\n"
            f"{act_b}\n<eot>\n" + "\n".join(rb)
        ),
    }

    # Exact duplicate of Twin A (same cluster_id, identical text) -> MUST be quarantined
    exact_dup = dict(twin_a, id="cf_twin_a_exact_dup")

    # Near-duplicate of Twin A with a DIFFERENT cluster_id -> MUST be quarantined
    near_dup_other_cluster = {
        "id": "non_twin_near_dup",
        "cluster_id": "different_cluster_999",
        "seed": 310002,
        "actors": ["Liam"],
        "text": twin_a["text"].replace("quarante huit", "quarante neuf"),
    }

    # Verify high shingle overlap between Twin A and near_dup_other_cluster
    sh_a = word_shingles(twin_a["text"], k=5)
    sh_nd = word_shingles(near_dup_other_cluster["text"], k=5)
    assert exact_jaccard(sh_a, sh_nd) >= 0.80 or exact_containment(sh_a, sh_nd) >= 0.90

    # Leaked twin sharing cluster_id="cf_cobble_2v3" -> MUST be quarantined (zero bypass!)
    leaked_twin = {
        "id": "cf_leaked_twin",
        "cluster_id": "cf_cobble_2v3",
        "seed": 310001,
        "actors": ["Yanis"],
        "text": twin_b["text"].replace("Liam", "Yanis"),
    }

    accepted, quarantined, report = idx.admit_corpus(
        [twin_a, twin_b, exact_dup, near_dup_other_cluster, leaked_twin],
        deduplicate=True,
    )
    acc_ids = [r["id"] for r in accepted]
    quar_ids = [r["id"] for r in quarantined]
    assert acc_ids == ["cf_twin_a", "cf_twin_b"], f"Unexpected accepted twins: {acc_ids} (quar: {quar_ids})"
    assert set(quar_ids) == {"cf_twin_a_exact_dup", "non_twin_near_dup", "cf_leaked_twin"}, f"Unexpected quarantined: {quar_ids}"
    print(f"[PASS] Counterfactual twins preserved ({acc_ids}) & duplicates/leaks quarantined ({quar_ids})")


def test_disjoint_partitions_and_fingerprints() -> None:
    ep1 = {
        "id": "ep_1",
        "root_id": "root_1",
        "seed": 200001,
        "text": "<chat Noan> pose une torche en (100,64,-50)\n<act> place torch at=(100,64,-50) expect: ok in 10s\n<eot>",
    }
    # Same scenario with renamed player & shifted coordinates!
    ep1_renamed = {
        "id": "ep_2",
        "root_id": "root_2",
        "seed": 200002,
        "text": "<chat Alex> pose une torche en (200,70,10)\n<act> place torch at=(200,70,10) expect: ok in 10s\n<eot>",
    }
    fp1 = canonical_trajectory_fingerprint(ep1)
    fp2 = canonical_trajectory_fingerprint(ep1_renamed)
    assert fp1["trajectory_sha256"] == fp2["trajectory_sha256"], "Canonical trajectory FP should be invariant to player/coord shift"
    assert fp1["scenario_sha256"] == fp2["scenario_sha256"], "Canonical scenario FP should be invariant to player/coord shift"

    res_overlap = assert_disjoint_partitions([ep1], [ep1_renamed])
    assert not res_overlap["disjoint"] and res_overlap["collisions"]["traj_fps"] == 1

    ep_disjoint = {
        "id": "ep_3",
        "root_id": "root_3",
        "seed": 200003,
        "text": "<chat Maya> fabrique des batons pour la pioche\n<act> craft stick n=4 expect: have(stick)>=+4 in 10s\n<eot>",
    }
    res_clean = assert_disjoint_partitions([ep1], [ep_disjoint])
    assert res_clean["disjoint"], f"Expected disjoint partitions: {res_clean}"
    print("[PASS] Canonical trajectory/scenario fingerprints & partition disjointness verified")


def test_cli_entrypoint() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        in_path = tmp_dir / "input.jsonl"
        out_path = tmp_dir / "accepted.jsonl"
        quar_path = tmp_dir / "quarantined.jsonl"
        rep_path = tmp_dir / "report.json"

        rows = [
            _make_legit_sim_episode(105001, "Noan", "fabrique quatre planches pour la cabane", "<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s", "Je fais les planches."),
            {"id": "bad_seed", "seed": 850001, "text": "<chat Noan> salut\n<say> Salut.\n<eot>"},
            {"id": "bad_name", "seed": 105002, "text": "<chat Thibault> salut\n<say> Salut.\n<eot>"},
        ]
        in_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "omega_v7" / "decontamination.py"),
                "--input", str(in_path),
                "--output", str(out_path),
                "--report", str(rep_path),
                "--quarantine", str(quar_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            check=True,
        )
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        assert rep["total_input"] == 3
        assert rep["accepted_count"] == 1
        assert rep["quarantined_count"] == 2
        acc_lines = [l for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(acc_lines) == 1
        print("[PASS] CLI entrypoint verified (1 accepted, 2 quarantined, report JSON written)")


def test_p0_patched_files() -> None:
    # 1) datagen/v5_gate.py
    spec = importlib.util.spec_from_file_location("v5_gate", ROOT / "datagen" / "v5_gate.py")
    assert spec and spec.loader
    v5_gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v5_gate)

    assert len(v5_gate.FORBIDDEN_NAMES) == len(RESERVED_PLAYER_NAMES), f"v5_gate missing names: {len(v5_gate.FORBIDDEN_NAMES)}"
    for s in (900000, 999999, 810000, 819999, 750000, 759999, 850000, 859999, 3918172127):
        assert v5_gate.is_forbidden_seed(s), f"v5_gate failed to catch reserved seed {s}"
    for s in (100000, 599999, 600000, 749999):
        assert not v5_gate.is_forbidden_seed(s), f"v5_gate falsely flagged train seed {s}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        clean_p = tmp_dir / "clean.jsonl"
        clean_ep = _make_legit_sim_episode(
            110001, "Liam", "transforme une buche en planches", "<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s", "Je fais quatre planches."
        )
        clean_p.write_text(json.dumps(clean_ep, ensure_ascii=False) + "\n", encoding="utf-8")
        rep_ok = v5_gate.check_file([clean_p])
        assert rep_ok["passed"], f"v5_gate failed on clean Rust episode: {rep_ok['hard_failures']} {rep_ok['error_samples']}"

        leak_p = tmp_dir / "leak.jsonl"
        leak_ep = dict(clean_ep, seed=750012, text=clean_ep["text"].replace("Liam", "Yanis") + "\n<world> 850005 </world>")
        leak_p.write_text(json.dumps(leak_ep, ensure_ascii=False) + "\n", encoding="utf-8")
        rep_bad = v5_gate.check_file([leak_p])
        assert not rep_bad["passed"]
        assert rep_bad["forbidden_seed_count"] >= 2
        assert rep_bad["forbidden_name_count"] >= 1

    # 2) datagen/mc_1_21_11_deep_game_knowledge.py
    spec2 = importlib.util.spec_from_file_location("deep_kb", ROOT / "datagen" / "mc_1_21_11_deep_game_knowledge.py")
    assert spec2 and spec2.loader
    deep_kb = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(deep_kb)
    assert "Yanis" not in deep_kb.SAFE_PLAYERS
    assert not ({p.lower() for p in deep_kb.SAFE_PLAYERS} & {p.lower() for p in RESERVED_PLAYER_NAMES})

    # 3) datagen/build_public_and_knowledge_datasets.py (static AST + import check if pyarrow available)
    pub_src = (ROOT / "datagen" / "build_public_and_knowledge_datasets.py").read_text(encoding="utf-8")
    assert '"Yanis"' not in pub_src and "'Yanis'" not in pub_src, "Yanis still present in build_public_and_knowledge_datasets.py!"
    try:
        spec3 = importlib.util.spec_from_file_location("pub_ds", ROOT / "datagen" / "build_public_and_knowledge_datasets.py")
        assert spec3 and spec3.loader
        pub_ds = importlib.util.module_from_spec(spec3)
        spec3.loader.exec_module(pub_ds)
        assert len(pub_ds.BANNED_PLAYERS) == len(RESERVED_PLAYER_NAMES)
        assert "yanis" in pub_ds.BANNED_PLAYERS
        assert "Yanis" not in pub_ds.SAFE_PLAYERS
        assert not ({p.lower() for p in pub_ds.SAFE_PLAYERS} & set(pub_ds.BANNED_PLAYERS))
    except ModuleNotFoundError:
        # pyarrow/requests may not be installed in sim/.venv; verify AST syntax + definitions
        ast.parse(pub_src)
        assert "RESERVED_PLAYER_NAMES" in pub_src

    print("[PASS] P0 patches verified (v5_gate, mc_1_21_11_deep_game_knowledge, build_public_and_knowledge_datasets)")


def main() -> None:
    idx = DecontaminationIndex(ROOT)
    print("Index summary:", json.dumps(idx.summary(), indent=2, ensure_ascii=False))
    test_100_synthetic_leaks(idx)
    test_zero_false_positives_and_vanilla_mc_names(idx)
    test_counterfactual_twins_and_intra_dedup(idx)
    test_disjoint_partitions_and_fingerprints()
    test_cli_entrypoint()
    test_p0_patched_files()
    print("\nALL DECONTAMINATION & P0 LEAK FIX TESTS PASSED (100/100 synthetic leak recall, 0 false positives)!")


if __name__ == "__main__":
    import ast
    main()
