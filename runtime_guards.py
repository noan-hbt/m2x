"""M2X v2 · Garde-fous unifiés issus de `minecraft-autonome` (M2 + M4 graphe + B2 + S1 + F10/MAP-Elites + ResourceAudit).

Greffé sur la boucle live `bench/live.py` (zéro modification du banc figé `bench/run.py`) :
1. **Métacognition `M2` anti-boucle** : détecte immédiatement `missing_items` / `tool_too_weak` /
   `no_target_known` ou 2× la même action ratée, invalide la méthode en `M4` (`✗`) et injecte `<ev> m2_switch ...`.
2. **Mémoire typée `M4` à graphe de liens (≤ 6 liens/fiche)** : validité stricte `✓ / ? / ✗`
   (seule l'observation directe écrit `✗`), propagation 1 saut, **engagements protégés jamais évincés**,
   et **`F13` (`✓ -> ?`, jamais `✗`) à chaque reconnexion**.
3. **Journal durable `B2` (SQLite WAL + `synchronous=FULL`)** : gèle tout transfert `give` interrompu
   à travers redémarrages jusqu'à preuve directe.
4. **Pool d'essai `S1`** : annule tout réveil Cortex inutile si une observation directe tranche déjà le doute.
5. **Identité `F10` (Soi/Affect/Envies) + Curiosité libre *Learning Progress* + Archive créative `MAP-Elites`** :
   propose des envies/projets spontanés sans plafond castrateur ni chaos destructeur.
6. **Audit pré-craft `ResourceAuditGuard`** : vérifie les quantités bois/planches/bâtons avant un `seq` de craft
   et alerte `<ev> resource_check` si le stock est insuffisant.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ===========================================================================
# M4 · Fiches typées + liens typés (max 6/fiche) + propagation 1 saut
# ===========================================================================


@dataclass
class M4Link:
    target_id: str
    relation: str  # "REQUIRES" | "BLOCKS" | "BELONGS_TO"


@dataclass
class M4LiveCard:
    card_id: str
    kind: str  # "COMMITMENT" | "FACT" | "METHOD" | "PROJECT"
    validity: str  # "✓" | "?" | "✗"
    text: str
    settled: bool = False
    failures: int = 0
    links: List[M4Link] = field(default_factory=list)

    def add_link(self, target_id: str, relation: str, max_links: int = 6) -> bool:
        for lk in self.links:
            if lk.target_id == target_id and lk.relation == relation:
                return True
        if len(self.links) >= max_links:
            return False
        self.links.append(M4Link(target_id=target_id, relation=relation))
        return True


# ===========================================================================
# S1 · Pool d'essai partagé (annulation réveil par observation directe)
# ===========================================================================


class TrialPoolS1Live:
    """Annule un réveil Cortex en vol dès qu'une observation directe tranche le doute."""

    def __init__(self) -> None:
        self._in_flight: Dict[str, bool] = {}
        self.cancelled_count: int = 0

    def register_wake(self, topic_id: str) -> bool:
        if self._in_flight.get(topic_id, False):
            return False
        self._in_flight[topic_id] = True
        return True

    def resolve_by_observation(self, topic_id: str) -> bool:
        if self._in_flight.pop(topic_id, False):
            self.cancelled_count += 1
            return True
        return False

    def reset(self) -> None:
        self._in_flight.clear()


# ===========================================================================
# F10 + Curiosité Learning Progress + Archive créative MAP-Elites
# ===========================================================================


@dataclass(frozen=True)
class CreativeProjectIdea:
    idea_id: str
    domain: str
    complexity: int  # 1=simple, 2=moyen, 3=ambitieux
    description_fr: str
    utility: float
    originality: float
    is_destructive_chaos: bool = False


class F10CuriosityEngineV2:
    """Identité persistante + curiosité libre (Learning Progress + habituation) + archive MAP-Elites."""

    def __init__(self) -> None:
        self.desires: Dict[str, float] = {
            "exploration": 0.75,
            "architecture": 0.70,
            "mining": 0.75,
            "agriculture": 0.55,
            "cooperation": 0.90,
        }
        self.affect: Dict[str, float] = {"valence": 0.0, "arousal": 0.0, "curiosity_spark": 0.5}
        self.domain_visits: Dict[str, int] = {}
        self.creative_archive: Dict[Tuple[str, int], CreativeProjectIdea] = {}

    def reset_affect(self) -> None:
        self.affect = {"valence": 0.0, "arousal": 0.0, "curiosity_spark": 0.5}

    @staticmethod
    def learning_progress(err_before: float, err_after: float) -> float:
        return max(0.0, float(err_before) - float(err_after))

    def reinforce(self, domain: str, delta: float) -> float:
        cur = self.desires.get(domain, 0.5)
        nxt = max(0.10, min(1.50, cur + delta))
        self.desires[domain] = round(nxt, 3)
        self.domain_visits[domain] = self.domain_visits.get(domain, 0) + 1
        return nxt

    def propose_idea(self, idea: CreativeProjectIdea) -> bool:
        if idea.is_destructive_chaos or idea.utility < 0.30:
            return False
        niche = (idea.domain, idea.complexity)
        prev = self.creative_archive.get(niche)
        if prev is None or (idea.utility + idea.originality) > (prev.utility + prev.originality):
            self.creative_archive[niche] = idea
            return True
        return False

    def next_autonomous_spark(self) -> str:
        """Choisit un domaine motivant (envie F10 × habituation naturelle 1/sqrt(visits))."""
        best_dom = "exploration"
        best_score = -1.0
        for dom, desire in self.desires.items():
            visits = self.domain_visits.get(dom, 0) + 1
            score = desire / math.sqrt(float(visits))
            if score > best_score:
                best_score = score
                best_dom = dom
        self.domain_visits[best_dom] = self.domain_visits.get(best_dom, 0) + 1
        prompts = {
            "exploration": "explorer les environs pour reperer un bon filon ou un nouveau biome",
            "architecture": "ameliorer ou securiser la base avec un petit amenagement utile",
            "mining": "miner du charbon, de la pierre et du fer pour monter en equipement",
            "agriculture": "preparer une source de nourriture durable pres de la base",
            "cooperation": "verifier si les coffres sont bien ranges et si un joueur a besoin daide",
        }
        return prompts.get(best_dom, "explorer et preparer la survie")


# ===========================================================================
# Audit pré-craft léger (évite les erreurs de comptage bûches/planches)
# ===========================================================================


def parse_inventory_from_obs(obs_text: str) -> Dict[str, int]:
    """Extrait `{item: qty}` de la ligne `inv ...` d'une fiche `<obs>` M2X."""
    inv: Dict[str, int] = {}
    for line in obs_text.splitlines():
        if line.startswith("inv "):
            body = line[4:].split(";")[0].strip()
            if not body or body == "empty":
                continue
            for part in body.split(","):
                toks = part.strip().split()
                if len(toks) == 2 and toks[1].isdigit():
                    inv[toks[0]] = inv.get(toks[0], 0) + int(toks[1])
    return inv


def audit_craft_wood_sufficiency(obs_text: str, act_line: str) -> Optional[str]:
    """Détecte en amont si un `seq[...craft crafting_table...wooden_pickaxe]` manque de planches/bûches."""
    if "crafting_table" in act_line and "wooden_pickaxe" in act_line:
        inv = parse_inventory_from_obs(obs_text)
        logs = sum(v for k, v in inv.items() if k.endswith("_log"))
        planks = sum(v for k, v in inv.items() if k.endswith("_planks"))
        sticks = inv.get("stick", 0)
        # Table (4 planches) + 2 bâtons (2 planches si sticks < 2) + pioche (3 planches) = 9 planches (ou 7 si sticks>=2)
        needed_planks = 7 if sticks >= 2 else 9
        total_planks_avail = planks + 4 * logs
        if total_planks_avail < needed_planks:
            missing_logs = math.ceil((needed_planks - total_planks_avail) / 4.0)
            return (
                f"<ev> resource_check planches insuffisantes ({total_planks_avail}/{needed_planks}) : "
                f"coupe dabord au moins {missing_logs} buche(s)"
            )
    return None


# ===========================================================================
# Contrôleur unifié M2XRuntimeGuards v2
# ===========================================================================


class M2XRuntimeGuards:
    """Module unifié M2 + M4 (graphe + F13) + B2 (SQLite WAL) + S1 + F10/MAP-Elites pour `bench/live.py`."""

    def __init__(self, state_dir: str | Path):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_json = self.state_dir / "m4_f10_state.json"
        self.journal_db = self.state_dir / "b2_transfers.sqlite"

        self.cards: Dict[str, M4LiveCard] = {}
        self.f10 = F10CuriosityEngineV2()
        self.desires = self.f10.desires  # alias rétro-compatible
        self.trial_pool_s1 = TrialPoolS1Live()

        self._action_failures: Dict[str, int] = {}
        self._last_failed_act: Optional[str] = None

        self._conn = sqlite3.connect(str(self.journal_db), isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=FULL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS give_journal (
                attempt_id TEXT PRIMARY KEY,
                beneficiary TEXT NOT NULL,
                item TEXT NOT NULL,
                qty INTEGER NOT NULL,
                status TEXT NOT NULL,
                ts REAL NOT NULL
            );
            """
        )
        self.load_and_apply_f13()

    def load_and_apply_f13(self) -> int:
        """Recharge M4 + F10 Soi/Envies/MAP-Elites, remet Affect/S1 à zéro et applique F13 (`✓ -> ?`)."""
        self.f10.reset_affect()
        self.trial_pool_s1.reset()
        if not self.state_json.exists():
            return 0
        try:
            data = json.loads(self.state_json.read_text(encoding="utf-8"))
        except Exception:
            return 0
        changed = 0
        self.cards.clear()
        for c in data.get("cards", []):
            val = str(c.get("validity", "?"))
            if val == "✓":
                val = "?"  # F13 : reconnexion passe ✓ -> ?, jamais ✗
                changed += 1
            links = [
                M4Link(target_id=str(lk["target_id"]), relation=str(lk["relation"]))
                for lk in (c.get("links") or [])
            ]
            card = M4LiveCard(
                card_id=str(c["card_id"]),
                kind=str(c.get("kind", "FACT")),
                validity=val,
                text=str(c.get("text", "")),
                settled=bool(c.get("settled", False)),
                failures=int(c.get("failures", 0)),
                links=links,
            )
            self.cards[card.card_id] = card
        if isinstance(data.get("desires"), dict):
            self.f10.desires.update({str(k): float(v) for k, v in data["desires"].items()})
        for ij in data.get("creative_archive", []):
            self.f10.propose_idea(
                CreativeProjectIdea(
                    idea_id=str(ij["idea_id"]),
                    domain=str(ij["domain"]),
                    complexity=int(ij["complexity"]),
                    description_fr=str(ij["description_fr"]),
                    utility=float(ij["utility"]),
                    originality=float(ij["originality"]),
                )
            )
        return changed

    def propagate_invalidation_one_hop(self, source_card_id: str) -> int:
        """Propagation 1 saut M4 : si `source_card_id` passe à `✗`, les fiches qui en dépendent passent à `?`."""
        changed = 0
        for c in self.cards.values():
            if c.card_id == source_card_id:
                continue
            for lk in c.links:
                if lk.target_id == source_card_id and lk.relation == "REQUIRES" and c.validity == "✓":
                    c.validity = "?"
                    changed += 1
        return changed

    def save(self) -> None:
        """Sauvegarde atomique de M4 + F10 Soi/Envies + archive MAP-Elites (jamais Affect ni S1)."""
        bundle = {
            "cards": [
                {
                    "card_id": c.card_id,
                    "kind": c.kind,
                    "validity": c.validity,
                    "text": c.text,
                    "settled": c.settled,
                    "failures": c.failures,
                    "links": [{"target_id": lk.target_id, "relation": lk.relation} for lk in c.links],
                }
                for c in self.cards.values()
            ],
            "desires": self.f10.desires,
            "creative_archive": [
                {
                    "idea_id": i.idea_id,
                    "domain": i.domain,
                    "complexity": i.complexity,
                    "description_fr": i.description_fr,
                    "utility": i.utility,
                    "originality": i.originality,
                }
                for i in self.f10.creative_archive.values()
            ],
        }
        tmp = self.state_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.state_json)

    def world_header_lines(self) -> List[str]:
        """Injecte les engagements M4 actifs + transferts B2 gelés dans le `<world>` de démarrage."""
        lines: List[str] = []
        active_comms = [c for c in self.cards.values() if c.kind == "COMMITMENT" and not c.settled]
        for c in active_comms[:5]:
            lines.append(f"engagement_m4 ({c.validity}): {c.text}")
        frozen = self.frozen_transfers()
        for row in frozen[:3]:
            lines.append(
                f"transfert_b2_gele: {row['qty']} {row['item']} pour {row['beneficiary']} "
                "(ne pas renvoyer sans preuve directe)"
            )
        return lines

    def frozen_transfers(self) -> List[Dict[str, object]]:
        rows = self._conn.execute(
            "SELECT attempt_id, beneficiary, item, qty FROM give_journal WHERE status = 'IN_FLIGHT'"
        ).fetchall()
        return [dict(r) for r in rows]

    def on_player_chat(self, chat_line: str) -> Optional[str]:
        """Extrait un éventuel engagement joueur depuis `<chat NAME> texte` vers M4."""
        m = re.match(r"<chat\s+([^>]+)>\s*(.+)", chat_line.strip())
        if not m:
            return None
        speaker, msg = m.group(1).strip(), m.group(2).strip()
        low = msg.lower()
        if any(k in low for k in ("donne", "apporte", "passe", "ramene", "ramène", "construis", "craft", "fais")):
            cid = f"comm:{speaker}:{abs(hash(msg)) % 100000}"
            self.cards[cid] = M4LiveCard(
                card_id=cid,
                kind="COMMITMENT",
                validity="?",
                text=f"{speaker}: {msg[:120]}",
                settled=False,
            )
            self.save()
            return cid
        return None

    def on_turn_result(self, last_act: str, last_res: str, last_obs: str = "") -> List[str]:
        """Analyse le dernier `<act>` + `<res>` et renvoie les événements `<ev>` M2/B2/M4/ResourceAudit."""
        injected: List[str] = []
        act_norm = " ".join(last_act.strip().split())
        res_norm = last_res.strip()

        # 1. Journal durable B2 sur les verbes `give`
        give_match = re.search(r"\bgive\s+([^\s;]+)\s+([^\s;]+)(?:\s+n=(\d+))?", act_norm)
        if give_match:
            benef = give_match.group(1)
            item = give_match.group(2)
            qty = int(give_match.group(3) or 1)
            att_id = f"give:{benef}:{item}:{int(time.time() * 1000)}"
            if res_norm.startswith("<res> ok"):
                self._conn.execute(
                    "INSERT OR REPLACE INTO give_journal VALUES (?, ?, ?, ?, 'CONFIRMED', ?)",
                    (att_id, benef, item, qty, time.time()),
                )
                self.f10.reinforce("cooperation", +0.05)
            elif res_norm.startswith("<res> interrupted"):
                self._conn.execute(
                    "INSERT OR REPLACE INTO give_journal VALUES (?, ?, ?, ?, 'IN_FLIGHT', ?)",
                    (att_id, benef, item, qty, time.time()),
                )
                injected.append(
                    f"<ev> b2_freeze transfert incertain ({qty} {item} -> {benef}) gele : verifier avant tout renvoi"
                )

        # 2. Métacognition M2 anti-boucle + invalidation M4 ✗ sur observation directe
        is_fail = res_norm.startswith(("<res> failed", "<res> partial", "<res> invalid"))
        if is_fail and act_norm:
            cnt = self._action_failures.get(act_norm, 0) + 1
            self._action_failures[act_norm] = cnt
            self._last_failed_act = act_norm

            if cnt >= 2:
                mid = f"method:{abs(hash(act_norm)) % 100000}"
                self.cards[mid] = M4LiveCard(
                    card_id=mid,
                    kind="METHOD",
                    validity="✗",
                    text=f"Echec {cnt}x: {act_norm[:80]} -> {res_norm[:60]}",
                    failures=cnt,
                )
                self.propagate_invalidation_one_hop(mid)

            if "missing_items" in res_norm:
                need_part = res_norm.split("|", 1)[-1].strip() if "|" in res_norm else res_norm
                injected.append(
                    f"<ev> m2_switch manque materiau ({need_part}) : ne repete pas ce craft, recolte d'abord ce qui manque"
                )
            elif "tool_too_weak" in res_norm:
                injected.append(
                    "<ev> m2_switch outil trop faible : fabrique d'abord une pioche de palier superieur avant de miner"
                )
            elif cnt >= 2:
                injected.append(
                    f"<ev> m2_switch action echouee {cnt}x : change completement d'approche au lieu de repeter"
                )

            if last_obs:
                res_warn = audit_craft_wood_sufficiency(last_obs, act_norm)
                if res_warn:
                    injected.append(res_warn)
            self.save()
        elif res_norm.startswith("<res> ok"):
            if act_norm in self._action_failures:
                del self._action_failures[act_norm]
            self._last_failed_act = None
            self.trial_pool_s1.resolve_by_observation("active_action")
            if "mine" in act_norm or "strip_mine" in act_norm:
                self.f10.reinforce("mining", +0.03)
            elif "build" in act_norm or "place" in act_norm:
                self.f10.reinforce("architecture", +0.03)
            elif "explore" in act_norm:
                self.f10.reinforce("exploration", +0.03)

        return injected

    def idle_curiosity_event(self) -> str:
        """Génère une impulsion autonome F10/Learning Progress quand Maax est libre sans ordre en cours."""
        return f"<ev> f10_drive idee autonome : {self.f10.next_autonomous_spark()}"

    def close(self) -> None:
        self.save()
        self._conn.close()
