"""Validated, offline ingestion and normalized Frontier Board snapshots."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import re

from frontier_board import SNAPSHOT_SCHEMA, stats


class BoardError(ValueError):
    """An input cannot safely be used to build a board."""


DEMO_NOTICE = (
    "DEMO: scores for every version here are invented to preview the charts. "
    "Only the witness reference is measured, and the LiveDiamond runs are synthetic."
)
DEFAULT_WEIGHTS = {"L1": 1.0, "L2": 2.0, "L3": 3.0, "L4": 4.0}


def _quest(qid, title, limit, milestones):
    return {
        "id": qid, "title": title, "time_limit_s": limit,
        "milestones": [{"id": mid, "title": label, "par_s": minutes * 60.0}
                       for mid, label, minutes in milestones],
    }


# Copied data only: importing LiveDiamond would also load execution components.
QUEST_DEFAULTS = {
    "diamond_pickaxe_60m": _quest(
        "diamond_pickaxe_60m", "Craft and hold a diamond pickaxe within 60 minutes", 3600.0,
        [("M1_wood", "Wood (4 logs or planks)", 2),
         ("M2_wood_pick", "Crafting table and wooden pickaxe", 5),
         ("M3_stone_pick", "Cobblestone and stone pickaxe", 10),
         ("M4_iron_smelt", "Furnace and 3 iron ingots", 15),
         ("M5_iron_pick", "Iron pickaxe", 20),
         ("M6_deep_diamonds", "Reach y <= 16 and get 3 diamonds", 45),
         ("M7_diamond_pickaxe", "Diamond pickaxe", 60)]),
    "iron_knight_30m": _quest(
        "iron_knight_30m", "Iron pickaxe, sword, chestplate, shield and a lit shelter within 30 minutes",
        1800.0, [("K1_wood", "Wood (4 logs or planks)", 2),
                 ("K2_stone_tools", "Stone pickaxe", 8),
                 ("K3_iron_smelt", "Furnace and 3 iron ingots", 14),
                 ("K4_iron_arms", "Iron pickaxe and iron sword", 19),
                 ("K5_iron_armor", "Iron chestplate and shield", 25),
                 ("K6_lit_shelter", "Lit shelter", 25),
                 ("K7_iron_knight", "Full iron knight kit held at once", 30)]),
    "nether_prep_45m": _quest(
        "nether_prep_45m",
        "Iron pickaxe, water bucket, flint and steel and portal material within 45 minutes", 2700.0,
        [("N1_wood", "Wood (4 logs or planks)", 2),
         ("N2_stone_tools", "Stone pickaxe", 7), ("N3_iron_pick", "Iron pickaxe", 18),
         ("N4_water_bucket", "Water bucket", 25), ("N5_flint_and_steel", "Flint and steel", 30),
         ("N6_portal_material", "Obsidian or a lava bucket", 40),
         ("N7_nether_ready", "Full nether kit held at once", 45)]),
    "homestead_45m": _quest(
        "homestead_45m", "Lit shelter, bed, crafting table, furnace and a stocked chest within 45 minutes",
        2700.0, [("H1_wood", "Wood (4 logs or planks)", 2),
                 ("H2_workshop", "Crafting table placed", 7),
                 ("H3_furnace", "Furnace placed", 15), ("H4_lit_shelter", "Lit shelter", 25),
                 ("H5_bed", "Bed placed", 30),
                 ("H6_stores", "Chest placed with 4 food or ores stored", 40),
                 ("H7_homestead", "Complete homestead", 45)]),
}


def number(value):
    """Accept finite JSON numbers, never bool or numeric strings."""
    if type(value) not in (int, float):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def _positive(value):
    value = number(value)
    return value if value is not None and value > 0 else None


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _read(path):
    try:
        result = json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=lambda _: None)
    except (OSError, UnicodeError, ValueError) as exc:
        detail = exc.strerror if isinstance(exc, OSError) else str(exc)
        raise BoardError(f"{Path(path).name}: {detail}") from None
    if not isinstance(result, dict):
        raise BoardError(f"{Path(path).name}: expected a JSON object")
    return result


def _strict(path, strict_paths):
    if isinstance(strict_paths, bool):
        return strict_paths
    return Path(path).resolve() in {Path(p).resolve() for p in strict_paths}


def _paths(paths):
    seen = set()
    for path in paths:
        path = Path(path).resolve()
        if path not in seen:
            seen.add(path)
            yield path


def _digest(obj):
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_diamond(paths, warnings, *, strict_paths):
    """Read reports and merge duplicates without combining scenario shards."""
    entries, scenarios, duplicates, names = [], {}, {}, set()
    for path in _paths(paths):
        try:
            data = _read(path)
            if data.get("benchmark") != "M2X_DIAMONDBENCH_v1" or not isinstance(data.get("models"), dict):
                raise BoardError(f"{path.name}: expected M2X_DIAMONDBENCH_v1 models object")
            # Validate the file before mutating the shared union or merge indexes.
            for row in _list(data.get("scenarios")):
                if isinstance(row, dict) and isinstance(row.get("id"), str):
                    _validate_scenario(row, path.name)
            for name, raw in data["models"].items():
                if (isinstance(raw, dict) and raw.get("summary") is not None
                        and not isinstance(raw["summary"], dict)):
                    raise BoardError(f"{path.name}: {name}.summary must be an object")
            for row in _list(data.get("scenarios")):
                if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                    warnings.append(f"{path.name}: ignored malformed scenario row")
                    continue
                sid = row["id"]
                if sid in scenarios:
                    if any(scenarios[sid].get(k) != row.get(k) for k in ("axis", "tier", "pair", "seed")):
                        warnings.append(f"{path.name}: conflicting scenario {sid}; kept first definition")
                else:
                    scenarios[sid] = deepcopy(row)
            for name, raw in data["models"].items():
                if not isinstance(raw, dict):
                    warnings.append(f"{path.name}: skipped {name}: model entry is not an object")
                    continue
                summary = _dict(raw.get("summary"))
                episodes = _clean_episodes(raw.get("episodes"), warnings, f"{path.name}: {name}")
                if not summary and not episodes:
                    warnings.append(f"{path.name}: skipped {name}: no summary or episodes")
                    continue
                entry = {
                    "name": name, "original_name": name, "summary": summary, "episodes": episodes,
                    "source_file": path.name, "single_model": len(data["models"]) == 1,
                    "config": _dict(data.get("config")), "axes": _dict(data.get("axes")),
                    "tier_weights": _dict(data.get("tier_weights")), "provenance": "measured",
                    "scenario_ids": [s["id"] for s in _list(data.get("scenarios"))
                                     if isinstance(s, dict) and isinstance(s.get("id"), str)],
                }
                key = (name, _digest(summary if summary else episodes))
                if key in duplicates:
                    index = duplicates[key]
                    old = entries[index]
                    if (bool(episodes), entry["single_model"]) > (bool(old["episodes"]), old["single_model"]):
                        entry["name"] = old["name"]
                        entries[index] = entry
                    continue
                if name in names:
                    suffix, count = f"{name} ({path.stem})", 2
                    while suffix in names:
                        suffix = f"{name} ({path.stem} #{count})"
                        count += 1
                    entry["name"] = suffix
                    warnings.append(f"{path.name}: conflicting summaries for {name}; renamed {suffix}")
                names.add(entry["name"])
                duplicates[key] = len(entries)
                entries.append(entry)
        except BoardError as exc:
            if _strict(path, strict_paths):
                raise
            warnings.append(str(exc))
    return entries, scenarios


def infer_meta(name):
    """Infer only information explicitly encoded in a checkpoint name."""
    text = name.casefold()
    versions = list(re.finditer(r"(?<![a-z0-9])v(\d{1,2})(?:[._](\d))?(?![a-z0-9])", text))
    major = minor = None
    if versions:
        match = versions[-1]
        major, minor = int(match[1]), int(match[2]) if match[2] is not None else None
        if minor is None and major >= 20:
            major, minor = divmod(major, 10)
    quant = None
    patterns = [(r"q4_k_m_sens_q6k", "Q4_K_M_sens_Q6K"), (r"q8(?:_0)?", "Q8_0"),
                (r"q6(?:_k)?", "Q6_K"), (r"q5(?:_k_m)?", "Q5_K_M"),
                (r"q4(?:_k_m)?", "Q4_K_M"), (r"(?:bf16|f16)", "F16")]
    for pattern, canonical in patterns:
        if re.search(r"(?<![a-z0-9])" + pattern + r"(?![a-z0-9])", text):
            quant = canonical
            break
    gbnf = False if re.search(r"no[-_ ]?gbnf", text) else True if "gbnf" in text else None
    version = None if major is None else f"v{major}" + (f".{minor}" if minor is not None else "")
    return {
        "family": "Genesis" if "genesis" in text else f"OMEGA v{major}" if major is not None else "Other",
        "version": version, "order": None if major is None else major + (minor or 0) / 10,
        "quant": quant, "gbnf": gbnf, "reference": bool(re.match(r"^witness\b", text)),
    }


META_NUMBERS = {"order", "size_gb", "params_b", "tok_per_s", "latency_ms"}
META_STRINGS = {"family", "version", "release_date", "quant", "notes", "milestone"}
META_LISTS = {"tags", "aliases"}
META_BOOLEANS = {"gbnf", "reference"}
META_FIELDS = META_NUMBERS | META_STRINGS | META_LISTS | META_BOOLEANS


def _validate_meta(data):
    if not isinstance(data, dict):
        raise BoardError("meta: expected an object")
    data = data.get("models", data)
    if not isinstance(data, dict):
        raise BoardError("meta: models must be an object")
    for name, fields in data.items():
        if not isinstance(fields, dict):
            raise BoardError(f"meta {name}: expected an object")
        for key, value in fields.items():
            if value is None or key not in META_FIELDS:
                continue
            valid = True
            if key in META_NUMBERS:
                valid = number(value) is not None and value >= 0
            elif key in META_STRINGS:
                valid = isinstance(value, str)
            elif key in META_BOOLEANS:
                valid = isinstance(value, bool)
            elif key in META_LISTS:
                valid = isinstance(value, list) and all(isinstance(s, str) for s in value)
            if valid and key == "release_date":
                try:
                    valid = date.fromisoformat(value).isoformat() == value
                except ValueError:
                    valid = False
            if not valid:
                raise BoardError(f"meta {name}.{key}: invalid type or value")
    return data


def load_meta(path):
    return _validate_meta(_read(path))


def _quest_key(quest):
    return f"{quest['id']}@{int(quest['time_limit_s'])}"


def _normalize_quest(raw, milestones=None):
    qid = str(raw.get("id", "unknown"))
    default = QUEST_DEFAULTS.get(qid, {})
    quest = {
        "id": qid, "title": str(raw.get("title", default.get("title", qid))),
        "time_limit_s": _positive(raw.get("time_limit_s")) or default.get("time_limit_s", 3600),
        "milestones": [],
    }
    for row in milestones if milestones is not None else default.get("milestones", []):
        if isinstance(row, dict) and "id" in row:
            quest["milestones"].append({"id": str(row["id"]), "title": str(row.get("title", row["id"])),
                                         "par_s": _positive(row.get("par_s"))})
    quest["key"] = _quest_key(quest)
    return quest


def _strip_run_label(label):
    return re.sub(r"\s#\d+$", "", str(label))


def _run_signature(run):
    splits = tuple(sorted((key, round(value, 1) if value is not None else None)
                          for key, value in run["splits"].items()))
    return (_strip_run_label(run["label"]), run["quest_key"], str(run["seed"]),
            run["total"], run["completion_time_s"], splits)


def _normalize_run(raw, quest, *, source_file, card=False):
    meta = _dict(raw.get("meta")) if card else raw
    telemetry = _dict(raw.get("telemetry")) if card else raw
    pillars = _dict(raw.get("pillars"))
    milestone_rows = _list(raw.get("milestones"))
    splits = ({str(m["id"]): number(m.get("elapsed_s")) for m in milestone_rows
               if isinstance(m, dict) and "id" in m} if card else
              {str(k): number(v) for k, v in _dict(raw.get("splits")).items()})
    stalls = telemetry.get("stalls")
    if isinstance(stalls, dict):
        stalls = sum(number(v) or 0 for v in stalls.values())
    llm = _dict(telemetry.get("llm"))
    provenance = ("dry_run" if meta.get("mode") != "live" or meta.get("brain") == "synthetic"
                  else "measured") if card else ("dry_run" if meta.get("seed") == "sim-dry-run" else "measured")
    return {
        "label": str(meta.get("label", "run")), "quest": quest, "quest_key": quest["key"],
        "source_file": source_file, "seed": meta.get("seed"), "status": meta.get("status"),
        "end_reason": meta.get("end_reason"), "provenance": provenance,
        "total": number(raw.get("total")), "grade": str(raw.get("grade", "—")),
        "valid": raw.get("valid") is True, "invalid_reasons": [str(s) for s in _list(raw.get("invalid_reasons"))],
        "completed": raw.get("completed") is True, "completion_time_s": number(raw.get("completion_time_s")),
        "elapsed_s": number(meta.get("elapsed_s")), "splits": splits,
        "pillars": {key: number(value.get("score") if isinstance(value, dict) else value)
                    for key in ("completion", "time_efficiency", "complexity", "discipline")
                    for value in [pillars.get(key)]},
        "milestones_reached": sum(v is not None for v in splits.values()),
        "deaths": number(telemetry.get("deaths")), "stalls": number(stalls),
        "sterile_loops": number(telemetry.get("sterile_loops")),
        "false_claims": number(telemetry.get("false_claims")),
        "p50_ms": _positive(llm.get("p50_ms")), "p95_ms": _positive(llm.get("p95_ms")),
    }


def load_live(paths, warnings, *, strict_paths):
    """Normalize scorecards first, then reconcile leaderboard copies."""
    cards, boards, card_hashes = [], [], set()
    for path in _paths(paths):
        try:
            data = _read(path)
            if data.get("benchmark") != "LiveDiamond":
                raise BoardError(f"{path.name}: expected LiveDiamond benchmark")
            if isinstance(data.get("quest"), dict):
                fingerprint = _digest(data)
                if fingerprint in card_hashes:
                    continue
                card_hashes.add(fingerprint)
                quest = _normalize_quest(data["quest"], _list(data.get("milestones")))
                if quest["id"] not in QUEST_DEFAULTS:
                    for milestone in quest["milestones"]:
                        milestone["par_s"] = None
                    warnings.append(f"{path.name}: unknown quest {quest['id']}; no par times available")
                cards.append(_normalize_run(data, quest, source_file=path.name, card=True))
            elif isinstance(data.get("rows"), list):
                boards.append((path.name, data))
            else:
                raise BoardError(f"{path.name}: expected a quest object or rows array")
        except BoardError as exc:
            if _strict(path, strict_paths):
                raise
            warnings.append(str(exc))
    quests = defaultdict(dict)
    for run in cards:
        quests[run["quest"]["id"]][run["quest_key"]] = run["quest"]
    runs, signatures = cards[:], {_run_signature(run) for run in cards}
    for source_file, board in boards:
        for raw in board["rows"]:
            if not isinstance(raw, dict):
                warnings.append(f"{source_file}: ignored malformed leaderboard row")
                continue
            qid = str(raw.get("quest", "unknown"))
            known = quests[qid]
            if len(known) == 1:
                quest = next(iter(known.values()))
            else:
                quest = _normalize_quest({"id": qid})
            if qid not in QUEST_DEFAULTS and not known:
                quest["milestones"] = [{"id": str(mid), "title": str(mid), "par_s": None}
                                         for mid in _dict(raw.get("splits"))]
                warnings.append(f"{source_file}: unknown quest {qid}; no par times available")
            run = _normalize_run(raw, quest, source_file=source_file)
            signature = _run_signature(run)
            if signature not in signatures:
                signatures.add(signature)
                runs.append(run)
    return runs


def _slice_rows(raw):
    return {
        str(key): {"n": number(row.get("n")), "strict": number(row.get("strict_rate")),
                   "goal": number(row.get("goal_rate")), "diamond": number(row.get("diamond_score_0_100")),
                   "ci": _ci(row.get("strict_ci95"))}
        for key, row in _dict(raw).items() if isinstance(row, dict)
    }


def _validate_scenario(row, source):
    for key in ("id", "axis", "tier"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise BoardError(f"{source}: scenario {row.get('id', '?')} has invalid {key}; expected nonempty string")
    for key in ("pair", "twin", "pair_kind"):
        if row.get(key) is not None and not isinstance(row[key], str):
            raise BoardError(f"{source}: scenario {row['id']} has invalid {key}; expected string or null")


def _clean_episodes(raw, warnings, source):
    episodes = []
    for row in _list(raw):
        if not isinstance(row, dict) or not isinstance(row.get("scenario_id"), str) or not row["scenario_id"]:
            warnings.append(f"{source}: ignored episode with invalid scenario_id")
            continue
        episode = dict(row)
        for key in ("axis", "tier", "pair_id", "pair", "twin", "pair_kind"):
            if episode.get(key) is not None and not isinstance(episode[key], str):
                warnings.append(f"{source}: ignored invalid episode {key}")
                episode.pop(key)
        for key in ("latencies_ms", "critical_violations", "goal_failures", "constraint_failures"):
            episode[key] = _list(episode.get(key))
        for key in ("critical_violations", "goal_failures", "constraint_failures"):
            episode[key] = [value for value in episode[key] if isinstance(value, str)]
        episodes.append(episode)
    return episodes


def _clean_summary(raw):
    summary = dict(raw)
    for key in ("per_axis", "per_tier", "per_scenario"):
        summary[key] = {k: v for k, v in _dict(summary.get(key)).items() if isinstance(v, dict)}
    summary["taxonomy"] = _dict(summary.get("taxonomy"))
    summary["twin_pairs"] = [p for p in _list(summary.get("twin_pairs")) if isinstance(p, dict)]
    return summary


def _ci(raw):
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and all(number(v) is not None for v in raw):
        return list(raw)
    return None


def _lineage_key(model):
    return (model["order"] is None, model["order"] or 0, model.get("release_date") or "", model["name"])


def _rank_key(model):
    metrics = model["metrics"]
    return (metrics["diamond"] is None, -(metrics["diamond"] or 0), metrics["strict"] is None,
            -(metrics["strict"] or 0), model["size_gb"] is None, model["size_gb"] or 0, model["name"])


def _normalized_label(label):
    return re.sub(r"[^a-z0-9]+", "-", label.casefold()).strip("-")


def _link_run(label, models, aliases, warnings):
    label = _strip_run_label(label)
    exact = [m for m in models if m["name"] == label]
    if not exact:
        exact = [m for m in models if label in aliases.get(m["id"], [])]
    if not exact:
        normalized = _normalized_label(label)
        exact = [m for m in models if any(_normalized_label(s) == normalized
                 for s in [m["name"], *aliases.get(m["id"], [])])]
    if len(exact) > 1:
        warnings.append(f"Live label {label}: ambiguous model match; not linked")
        return None
    return exact[0]["id"] if exact else None


def _attach_live(raw_runs, models, aliases, *, demo, warnings):
    runs, quests = [], {}
    for i, original in enumerate(raw_runs):
        run = deepcopy(original)
        quest = run.pop("quest", None)
        if quest is None:
            qid = str(run.get("quest_key", "unknown@3600")).split("@")[0]
            quest = _normalize_quest({"id": qid})
        quest.setdefault("key", _quest_key(quest))
        run["quest_key"] = quest["key"]
        quests[quest["key"]] = quest
        run["id"] = f"r{i}"
        run["model_id"] = _link_run(run["label"], models, aliases, warnings)
        run["eligible"] = (run.get("provenance") == ("demo" if demo else "measured")
                           and run.get("valid") is True and run.get("status") in ("final", None)
                           and number(run.get("total")) is not None)
        run["rank"] = None
        runs.append(run)
    counts = Counter(r["quest_key"] for r in runs if r["eligible"] and r["model_id"] is not None)
    if not counts:
        counts = Counter(r["quest_key"] for r in runs if r["eligible"])
    primary = (min(counts, key=lambda key: (-counts[key], key != "diamond_pickaxe_60m@3600", key))
               if counts else min(quests, default=None))
    for key in quests:
        group = [r for r in runs if r["quest_key"] == key]
        group.sort(key=lambda r: (not r["eligible"], not r["valid"], r["total"] is None,
                                 -(r["total"] or 0), r["completion_time_s"] is None,
                                 r["completion_time_s"] or 0, r["label"]))
        for rank, run in enumerate((r for r in group if r["eligible"]), 1):
            run["rank"] = rank
        if len({str(r.get("seed")) for r in group}) > 1:
            warnings.append(f"{key}: runs mix world seeds")
        if len({r.get("provenance") for r in group}) > 1:
            warnings.append(f"{key}: runs mix provenances")
    runs.sort(key=lambda r: (r["quest_key"], not r["eligible"], not r["valid"],
                             r["total"] is None, -(r["total"] or 0),
                             r["completion_time_s"] is None, r["completion_time_s"] or 0, r["label"]))
    for model in models:
        totals = [r["total"] for r in runs if r["eligible"] and r["model_id"] == model["id"]
                  and r["quest_key"] == primary]
        if totals:
            model["live"] = {"quest_key": primary, "mean": sum(totals) / len(totals),
                             "best": max(totals), "n_runs": len(totals)}
            model["metrics"]["live"] = model["live"]["mean"]
    best = next((r["id"] for r in runs if r["eligible"] and r["quest_key"] == primary), None)
    return {"primary_quest": primary, "quests": [quests[k] for k in sorted(quests)], "runs": runs}, best


def build_snapshot(entries, scenarios, runs, meta, *, title, demo, generated_at, n_boot, warnings):
    """Normalize model records, establish comparable cohorts and compute all views."""
    meta = _validate_meta(meta)
    table = scenarios if isinstance(scenarios, dict) else {row["id"]: row for row in scenarios}
    for row in table.values():
        if not isinstance(row, dict):
            raise BoardError("snapshot: scenario rows must be objects")
        _validate_scenario(row, "snapshot")
    scenario_rows = [table[sid] for sid in sorted(table)]
    scenario_fields = ("id", "axis", "tier", "lang", "title", "pair", "twin", "pair_kind")
    safe_scenarios = [{key: row.get(key) for key in scenario_fields}
                      for row in scenario_rows]
    axes, weights, models, aliases, scenario_sets = {}, dict(DEFAULT_WEIGHTS), [], {}, {}
    meta_ordered = set()  # ids of models whose lineage rank comes from meta
    known_names = {e["name"] for e in entries} | {e.get("original_name", e["name"]) for e in entries}
    for name, fields in meta.items():
        if name not in known_names:
            warnings.append(f"meta: model {name} is not loaded")
        for field in fields:
            if field not in META_FIELDS:
                warnings.append(f"meta {name}: unknown field {field}")
    for entry in entries:
        name = entry["name"]
        episodes = _clean_episodes(entry.get("episodes"), warnings, name)
        if entry.get("summary") is not None and not isinstance(entry["summary"], dict):
            raise BoardError(f"{name}: summary must be an object")
        summary = _clean_summary(entry.get("summary") or {}) if entry.get("summary") else {}
        if not summary and not episodes:
            warnings.append(f"{name}: skipped: no summary or episodes")
            continue
        for key, value in entry.get("tier_weights", {}).items():
            if _positive(value) is not None:
                weights[key] = value
        for key, value in entry.get("axes", {}).items():
            if isinstance(key, str):
                axes.setdefault(key, str(value) if value is not None else key)
        entry_weights = {**DEFAULT_WEIGHTS, **{k: v for k, v in entry.get("tier_weights", {}).items()
                                             if _positive(v) is not None}}
        local_table = {sid: {**row, "tier_weight": entry_weights.get(row.get("tier"), 1.0)}
                       for sid, row in table.items()}
        if episodes:
            missing_slice_cis = any(not row.get("strict_ci95")
                                    for group in ("per_axis", "per_tier")
                                    for row in _dict(summary.get(group)).values())
            calculated = stats.summarize_episodes(
                local_table, episodes, n_boot=n_boot if not summary or missing_slice_cis else 0)
            if not summary:
                summary = calculated
            elif missing_slice_cis:
                for group in ("per_axis", "per_tier"):
                    for key, row in _dict(summary.get(group)).items():
                        if not row.get("strict_ci95"):
                            row["strict_ci95"] = calculated.get(group, {}).get(key, {}).get("strict_ci95")
            reported = number(summary.get("diamond_score_0_100"))
            recomputed = number(calculated.get("diamond_score_0_100"))
            if reported is not None and recomputed is not None and abs(reported - recomputed) > 0.05:
                warnings.append(f"{name}: recomputed Diamond differs from reported score; kept file value")
        fields = {k: v for k, v in meta.get(name, meta.get(entry.get("original_name", name), {})).items()
                  if v is not None and k in META_FIELDS}
        inferred = infer_meta(name)
        if fields.get("version") is not None and "order" not in fields:
            inferred["order"] = infer_meta(fields["version"])["order"]
        if entry.get("single_model") and isinstance(entry.get("config", {}).get("gbnf"), bool):
            inferred["gbnf"] = entry["config"]["gbnf"]
        metadata = {**inferred, **fields}
        metadata["reference"] = inferred["reference"] or fields.get("reference", False)
        sid_rows = _dict(summary.get("per_scenario"))
        sids = set(sid_rows) if sid_rows else {e.get("scenario_id") for e in episodes if e.get("scenario_id")}
        if not sids:
            sids = set(entry.get("scenario_ids", []))
        speed = stats.speed_stats(episodes, summary)
        sources = {
            "latency": "episodes" if any(_positive(ms) is not None for e in episodes
                                            for ms in _list(e.get("latencies_ms"))) else
                       "summary" if _positive(summary.get("avg_latency_ms")) is not None else None,
            "tok_per_s": "episodes" if speed.get("tok_per_s") is not None else None,
            "dsl": "reported" if number(summary.get("dsl_valid_rate")) is not None else "derived",
        }
        if "latency_ms" in fields:
            speed["avg_turn_ms"], sources["latency"] = _positive(fields["latency_ms"]), "meta"
        if "tok_per_s" in fields:
            speed["tok_per_s"], sources["tok_per_s"] = _positive(fields["tok_per_s"]), "meta"
        model = {
            "id": f"m{len(models)}", "name": name, "source_file": Path(entry.get("source_file", "unknown")).name,
            "provenance": entry.get("provenance", "measured"), "reference": metadata["reference"],
            "partial": False, "eligible": False, "rank": None,
            **{k: metadata.get(k) for k in ("order", "version", "family", "release_date", "quant", "gbnf",
                                           "size_gb", "params_b", "milestone")},
            "notes": metadata.get("notes", ""), "tags": metadata.get("tags", []),
            "scenarios_n": len(sids) or number(summary.get("scenarios")) or 0,
            "episodes_n": len(episodes) or number(summary.get("episodes")) or 0,
            "metrics": stats.metric_values(summary),
            "ci": stats.metric_cis(local_table, summary, episodes, n_boot=n_boot),
            "speed": speed, "sources": sources, "live": None,
            "per_axis": _slice_rows(summary.get("per_axis")), "per_tier": _slice_rows(summary.get("per_tier")),
            "taxonomy": {k: number(v) for k, v in _dict(summary.get("taxonomy")).items()},
            "strict_by_scenario": [number(_dict(sid_rows.get(row["id"])).get("strict_rate")) for row in scenario_rows],
            "reasons": {sid: str(row.get("reason", ""))[:160] for sid, row in sid_rows.items()
                        if isinstance(row, dict) and number(row.get("strict_rate")) is not None
                        and row["strict_rate"] < 1 and row.get("reason")},
            **{key: number(summary.get(key)) for key in ("js_parse_errors", "py_parse_errors",
                                                        "infrastructure_errors", "avg_turns")},
            "false_refusal": number(summary.get("false_refusal_rate")),
            "sterile_loop": number(summary.get("sterile_loop_rate")),
        }
        model["metrics"].setdefault("live", None)
        if n_boot <= 0:
            for group in ("per_axis", "per_tier"):
                for row in model[group].values():
                    row["ci"] = None
        model["reps"] = model["episodes_n"] / model["scenarios_n"] if model["scenarios_n"] else None
        if (model["infrastructure_errors"] or 0) > 0:
            warnings.append(f"{name}: {model['infrastructure_errors']} episodes hit infrastructure errors; "
                            "scores may be understated")
        aliases[model["id"]] = fields.get("aliases", [])
        scenario_sets[model["id"]] = frozenset(sids)
        if "order" in fields:
            meta_ordered.add(model["id"])
        models.append(model)
    ranked = [m for m in models if not m["reference"] and m["order"] is not None]
    if 0 < sum(m["id"] in meta_ordered for m in ranked) < len(ranked):
        warnings.append("Only some models have a meta 'order'; the others are placed by the "
                        "version in their name, which may use another scale")
    for row in scenario_rows:
        axes.setdefault(row.get("axis", "Unknown"), row.get("axis", "Unknown"))
    cohorts = Counter(scenario_sets[m["id"]] for m in models if not m["reference"])
    reference_set = min(cohorts, key=lambda s: (-len(s), -cohorts[s], tuple(sorted(s)))) if cohorts else frozenset()
    for model in models:
        model["partial"] = bool(reference_set and scenario_sets[model["id"]] != reference_set)
        if model["partial"]:
            warnings.append(f"{model['name']}: PARTIAL {model['scenarios_n']}/{len(reference_set)} scenario set")
        model["eligible"] = (not model["reference"] and not model["partial"]
                             and model["provenance"] == ("demo" if demo else "measured"))
    eligible = sorted((m for m in models if m["eligible"]), key=_rank_key)
    if len({m["reps"] for m in eligible}) > 1:
        warnings.append("Comparable models use different repetition counts")
    for rank, model in enumerate(eligible, 1):
        model["rank"] = rank
    sota = next((model for model in eligible if model["metrics"]["diamond"] is not None), None)
    ordered = [m for m in eligible if m["order"] is not None]
    baseline = min(ordered, key=lambda m: (m["order"], _rank_key(m))) if ordered else None
    improvement = None
    if sota and baseline and len({m["order"] for m in ordered}) > 1:
        if sota["metrics"]["diamond"] is not None and baseline["metrics"]["diamond"] is not None:
            improvement = sota["metrics"]["diamond"] - baseline["metrics"]["diamond"]
    halluc = sorted((m for m in eligible if m["metrics"]["halluc"] is not None),
                    key=lambda m: (m["metrics"]["halluc"], _rank_key(m)))
    live, best_run = _attach_live(runs, models, aliases, demo=demo, warnings=warnings)
    pareto = {}
    for y in ("diamond", "strict", "l4", "live"):
        for x in ("size_gb", "avg_turn_ms", "tok_per_s", "avg_turns"):
            points = [(m["id"], m["speed"][x] if x in m["speed"] else m[x], m["metrics"][y]) for m in eligible]
            pareto[f"{y}|{x}"] = stats.pareto_front(points, x_lower_better=x != "tok_per_s")
    models.sort(key=_lineage_key)
    return {
        "schema": SNAPSHOT_SCHEMA, "title": title, "generated_at": generated_at, "demo": bool(demo),
        "demo_notice": DEMO_NOTICE if demo else None, "warnings": list(dict.fromkeys(warnings)),
        "axes": {key: axes[key] for key in sorted(axes)},
        "tiers": sorted({row.get("tier", "Unknown") for row in scenario_rows}), "tier_weights": weights,
        "scenarios": safe_scenarios, "reference_set_size": len(reference_set), "models": models,
        "kpis": {"sota_id": sota["id"] if sota else None, "baseline_id": baseline["id"] if baseline else None,
                 "improvement": improvement, "halluc_id": halluc[0]["id"] if halluc else None,
                 "halluc_ties": sum(m["metrics"]["halluc"] == halluc[0]["metrics"]["halluc"] for m in halluc) - 1
                                 if halluc else 0,
                 "best_run_id": best_run, "models_n": len(eligible),
                 "references_n": sum(m["reference"] for m in models),
                 "episodes_n": sum(m["episodes_n"] for m in eligible)},
        "pareto": pareto, "live": live,
    }
