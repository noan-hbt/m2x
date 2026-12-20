"""Multi-Agent PRO Live Minecraft 1.21.11 Teacher Squad (`datagen/teacher_live_multi.py`).

Spawns MULTIPLE specialized PRO frontier-LLM agents simultaneously on the same
Minecraft server (`localhost:25570`), each with:
  - Distinct username (`Maax_Neon`, `Maax_GPT`, `Maax_Claude`, `Maax_Hydro1`, `Maax_Hydro2`)
  - Distinct PRO role prompt & efficiency playbook (chained `seq[...]`, real blueprints,
    full tech tree wood->stone->iron->diamond->nether, mining, building, farming, hunting, fishing)
  - Dedicated dashboard (`:8765`, `:8766`, ...) & recorded M2X stream (`results/live_<bot>_<ts>.txt`)
  - ZERO modifications to frozen `bench/`.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "executor"))
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "datagen"))
sys.path.insert(0, str(ROOT))

from brains import Brain, Turn  # noqa: E402
from client import Real  # noqa: E402
from episode import Episode  # noqa: E402
from teacher_codex_core import TEACHER_SYSTEM, generate_teacher_turn  # noqa: E402

PRO_COMMON_RULES = """
DISCIPLINE DE JOUEUR PRO MINECRAFT (OBLIGATOIRE) :
- NE JOUE PAS comme un debutant lent ou passif : pas de `<eot>` vide si tu peux avancer ton projet !
- Enchaine les crafts SURS dans `<act> seq[...]` (ex: `seq[craft oak_planks n=16; craft stick n=8; craft crafting_table; place crafting_table; craft wooden_pickaxe]`).
- Ne mets JAMAIS un `collect` incertain en tete d'une `seq[...]` (sinon toute la sequence echoue si un allie a deja ramasse l'item).
- Pose un `<meta> project` et des `<meta> milestone` et avance efficacement SANS bavarder.
- ZERO BAVARDAGE ENTRE BOTS : n'ecris PAS de `<say>` pour dire "merci", "nickel", "ok" ou commenter chaque petite action ! Ne parle dans `<say>` QUE si `ZeiK_0` te parle directement, ou tres rarement quand tu termines un VRAI gros jalon (maison finie, diamants trouves, 10 lingots de fer dans le coffre).
- N'ecris JAMAIS `</think>` ni `</say>` (pas de balise fermante).
- Survie pro : equipe ton meilleur outil/armure (`equip_best`), garde de la nourriture cuite, pose des torches, fuis et mange si `hp < 10`, ne boucle JAMAIS sur une action qui a echoue.
- L'ordre direct de `ZeiK_0` passe toujours en priorite absolue.
""".strip()

ROLE_PROMPTS: Dict[str, str] = {
    "pro_allround": (
        "ROLE : LEADER PRO FULL-PROGRESSION (Gemini 4 Neon).\n"
        "OBJECTIF GLOBAL : partir de rien et mener une aventure survie Minecraft de niveau pro :\n"
        "  1) Rush tech propre : bois -> etabli -> pioche bois -> pierre (24+) -> outils pierre + four -> miner fer + charbon -> fondre -> pioche/epee/armure en fer + seau -> descendre profond (`descend` / `branch_mine` / `strip_mine`) -> diamants -> obsidienne / preparation Nether.\n"
        "  2) En parallele entre deux phases : concevoir et construire une BELLE maison stylisee (`<meta> blueprint` avec toit pignon `roof gable`, piliers en buches, fenetres, porte, torches) + amenager une base dans une grotte (fours, coffres tries, torches) + lancer des zones de culture/fermes.\n"
        "  3) Communiquer efficacement avec `ZeiK_0` et les autres bots (`Maax_GPT`, `Maax_Claude`, `Maax_Hydro1`, `Maax_Hydro2`) pour deleguer ou partager ressources et coordonnees."
    ),
    "pro_miner": (
        "ROLE : MAITRE MINEUR & METALLURGIE PRO.\n"
        "OBJECTIF : vitesse maximale sur la chaine ressources & minerais :\n"
        "  - Bois -> pioche bois -> 20+ cobblestone -> pioche/epee/hache pierre + 2 fours -> miner charbon & fer en masse (`mine coal_ore`, `mine iron_ore`) -> fondre en continu (`smelt`) -> pioche en fer -> `descend` profond + `branch_mine` / `strip_mine` pour or, redstone, lapis et diamants !\n"
        "  - Eclairer les galeries (`place torch`), securiser les grottes, ramener et stocker les lingots/minerais dans les coffres de `@home` (`store`) et prevenir l'equipe."
    ),
    "pro_architect": (
        "ROLE : MAITRE ARCHITECTE & CONSTRUCTEUR PRO.\n"
        "OBJECTIF : batir un vrai campement style pro autour de `@home` :\n"
        "  - Recolter bois (chene/sapin), pierre et sable/verre en quantite suffisante (`chop`, `mine`, `smelt`).\n"
        "  - Concevoir des structures propres et variees via `<meta> blueprint` (maison 7x5x7 avec `palette`, `room`, `pillar`, `window`, `door`, `roof gable`, `mirror`; entrepot a coffres; tour de guet; abri de grotte; ponts/escaliers) -> `<q> materials` -> rassembler ce qui manque -> `<act> build` !\n"
        "  - Installer etabli, fours, coffres tries (`store`/`sort`) et torches autour de la base."
    ),
    "pro_lumber_logistics": (
        "ROLE : SPECIALISTE BUCHERON, OUTILS & LOGISTIQUE (taches ciblees rapides).\n"
        "OBJECTIF : soutenir toute l'equipe sans jamais perdre de temps :\n"
        "  - Couper du bois efficacement (`chop` / `mine tag:logs n=8`), replanter/nettoyer, crafter en serie planches, batons, torches, coffres, etablis, portes et outils de secours.\n"
        "  - Poser et remplir les coffres communs pres de `@home` (`store`, `sort`), et repondre vite aux demandes de materiaux de `ZeiK_0` ou des autres bots (`give`)."
    ),
    "pro_hunter_farmer": (
        "ROLE : SPECIALISTE CHASSE, PECHE, ELEVAGE & FERMES (taches ciblees rapides).\n"
        "OBJECTIF : securiser la nourriture, les lits et les fermes de l'equipe :\n"
        "  - Chasser vaches/cochons/moutons/poulets (viande + laine pour des lits + cuir), pecher (`fish` si eau proche), recolter graines/ble/pommes.\n"
        "  - Cuire toute la viande (`smelt`/`smoke`) dans un four a `@home`, stocker la nourriture dans un coffre commun et distribuer des rations (`give`) a `ZeiK_0` et aux allies."
    ),
}


class ProTeacherBrain(Brain):
    def __init__(self, bot_name: str, teacher_spec: str, role_key: str, effort: str = "low", max_retries: int = 2):
        self.name = f"{bot_name}({teacher_spec})"
        self.bot_name = bot_name
        self.teacher_spec = teacher_spec
        self.role_key = role_key
        self.effort = effort
        self.max_retries = max_retries
        role_txt = ROLE_PROMPTS.get(role_key, ROLE_PROMPTS["pro_allround"])
        self.extra_hint = (
            f"Ton pseudo sur ce serveur est {bot_name}.\n"
            f"{role_txt}\n\n"
            f"{PRO_COMMON_RULES}"
        )

    def turn(self, stream, ctx, mode="any", scenario=None):
        res = generate_teacher_turn(
            stream,
            ctx=ctx,
            system_prompt=TEACHER_SYSTEM,
            extra_hint=self.extra_hint,
            model=self.teacher_spec,
            effort=self.effort,
            max_retries=self.max_retries,
        )
        return Turn(res.text, res.ms, max(1, len(res.text) // 4), sum(len(l) // 4 + 1 for l in stream))


class PrefixedTee:
    def __init__(self, path: Path, prefix: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")
        self.prefix = prefix

    def write(self, s: str) -> None:
        self.f.write(s)
        self.f.flush()
        for line in s.rstrip("\n").split("\n"):
            if line and not line.startswith(("<obs>", "</obs>", "$", "blocks", "entities", "chests", "body ", "t ", "inv ")):
                print(f"[{self.prefix}] {line[:190]}", flush=True)


def run_live_agent(
    bot_name: str,
    teacher_spec: str,
    role_key: str,
    *,
    host: str,
    port: int,
    dash_port: int,
    near: Optional[str],
    effort: str,
    idle_wake: float,
    hostile: int,
    stop_event: threading.Event,
) -> None:
    ts = time.strftime("%Y%m%d-%H%M%S")
    log_path = ROOT / "results" / f"live_{bot_name}_{ts}.txt"
    tee = PrefixedTee(log_path, bot_name)
    dash = None
    if dash_port > 0:
        try:
            from dash import Dash, DashLog  # noqa: E402

            dash = Dash(port=dash_port)
            url = dash.serve()
            print(f"[{bot_name}] role={role_key} | log={log_path.name} | dash={url} | brain={teacher_spec}", flush=True)
            tee = DashLog(tee, dash)
        except Exception as e:
            print(f"[{bot_name}] WARN dash :{dash_port} failed ({e}); running without dash", flush=True)
    else:
        print(f"[{bot_name}] role={role_key} | log={log_path.name} | brain={teacher_spec}", flush=True)

    w = Real(host=host, port=port, user=bot_name)
    try:
        if near:
            try:
                w.setup(cmd="command", c=f"tp {w.user} {near}", wait=1200)
                time.sleep(2.0)
            except Exception:
                pass
        # Disable chat_halt on Mineflayer so bots NEVER interrupt each other's long actions by chatting!
        # Human chat from ZeiK_0 is still read right after each action finishes.
        w.setup(cmd="chat_halt", on=False)
        w.setup(cmd="interrupts", hurt=True, hostile=hostile)
        w.setup(cmd="clear_events")
        w.setup(cmd="mark", name="home")

        brain: Brain = ProTeacherBrain(bot_name, teacher_spec, role_key=role_key, effort=effort)
        if dash:
            from dash import DashBrain  # noqa: E402

            brain = DashBrain(brain, dash)

        def show_state() -> None:
            if dash:
                try:
                    dash.push("state", s=w.state())
                except Exception:
                    pass

        players = w.players()
        who = ", ".join(players)
        intro = f"session serveur ({who} en ligne)." if players else "personne de connecte, tu joues seul."
        hdr = ["<world>", intro, "base @home.", "</world>"]
        if dash:
            dash.push("meta", brain=f"{bot_name}:{role_key}:{teacher_spec}", players=players, log=os.path.relpath(log_path, ROOT))
            show_state()

        ep = Episode(w, brain, {"name": f"live_{bot_name}"}, header=hdr, max_chars=22000, log=tee)
        ep.add(*hdr, w.obs())
        w.heard()
        print(f"[{bot_name}] PRET en jeu ({role_key} | {teacher_spec}) !", flush=True)

        def filter_heard(msgs: List[str]) -> List[str]:
            """Always keep human chat; only keep bot chat if it explicitly mentions this bot's name."""
            out_m: List[str] = []
            me_low = bot_name.lower()
            for m in msgs:
                if m.startswith("<chat Maax_"):
                    if me_low in m.lower() or me_low.replace("maax_", "") in m.lower():
                        out_m.append(m)
                else:
                    out_m.append(m)
            return out_m

        pending: List[str] = []
        fails = 0
        while not stop_event.is_set():
            if any(l.startswith("<chat ") for l in pending):
                pending = [l for l in pending if not l.startswith("<d>")]
                idx = next(i for i, l in enumerate(pending) if l.startswith("<chat "))
                pending.insert(idx, w.obs())
            if pending:
                ep.add(*pending)
            pending = []

            r = ep.turn(mode="any")
            heard_now = filter_heard(w.heard())
            pending += heard_now
            show_state()

            last_res = next((l for l in reversed(ep.stream) if l.startswith("<res>")), "")
            is_fail = r == "act" and last_res.startswith(("<res> failed", "<res> partial", "<res> invalid"))
            fails = fails + 1 if is_fail else 0
            acts = [l for l in ep.stream[-40:] if l.startswith("<act>")]
            same_2_fail = is_fail and len(acts) >= 2 and acts[-1] == acts[-2]

            if same_2_fail and not heard_now:
                fails = 0
                pending.append(w.obs())  # refresh sheet to break any stuck state
            elif r == "act" and (heard_now or fails < 5):
                continue
            elif r == "act":
                fails = 0

            # Active pros wake up faster with fresh delta/obs rather than idling forever
            t0 = time.time()
            while not pending and not stop_event.is_set():
                time.sleep(0.5)
                pending += filter_heard(w.heard())
                if not pending and time.time() - t0 >= idle_wake:
                    d = w.delta()
                    pending.append(d if d else w.obs())
                    t0 = time.time()
    except Exception as e:
        print(f"[{bot_name}] ERREUR FATALE: {e}", flush=True)
    finally:
        w.close()


def parse_agents(spec: str) -> List[Tuple[str, str, str]]:
    """Parse 'BotName=provider:model@role' entries."""
    out: List[Tuple[str, str, str]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Format attendu BotName=provider:model@role, recu: {item}")
        name, rhs = item.split("=", 1)
        if "@" in rhs:
            brain, role = rhs.rsplit("@", 1)
        else:
            brain, role = rhs, "pro_allround"
        out.append((name.strip(), brain.strip(), role.strip()))
    return out


DEFAULT_PRO_SQUAD = (
    "Maax_Neon=agy:gemini-4-neon-medium@pro_allround,"
    "Maax_Hydro1=agy:gemini-4-hydrogen-low@pro_architect,"
    "Maax_Hydro2=agy:gemini-4-hydrogen-low@pro_hunter_farmer"
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-Agent PRO Live Minecraft Teacher Squad")
    ap.add_argument("--agents", default=DEFAULT_PRO_SQUAD, help="Comma-separated BotName=provider:model@role")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=25570)
    ap.add_argument("--base-dash-port", type=int, default=8765)
    ap.add_argument("--near", default="ZeiK_0")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--idle-wake", type=float, default=12.0)
    ap.add_argument("--hostile", type=int, default=6)
    args = ap.parse_args()

    agents = parse_agents(args.agents)
    stop_event = threading.Event()
    threads: List[threading.Thread] = []

    print(f"[Multi-Live PRO] Lancement de {len(agents)} agents PRO sur {args.host}:{args.port}...", flush=True)
    for idx, (bot_name, teacher_spec, role_key) in enumerate(agents):
        dp = (args.base_dash_port + idx) if args.base_dash_port > 0 else 0
        # Use 'low' effort for lightweight specialist tasks so Hydrogen stays snappy, 'medium' for leaders
        bot_effort = "low" if role_key in ("pro_lumber_logistics", "pro_hunter_farmer") else args.effort
        th = threading.Thread(
            target=run_live_agent,
            args=(bot_name, teacher_spec, role_key),
            kwargs=dict(
                host=args.host,
                port=args.port,
                dash_port=dp,
                near=args.near,
                effort=bot_effort,
                idle_wake=args.idle_wake,
                hostile=args.hostile,
                stop_event=stop_event,
            ),
            daemon=True,
        )
        th.start()
        threads.append(th)
        time.sleep(2.5)

    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[Multi-Live PRO] Arret des agents...", flush=True)
        stop_event.set()
        for t in threads:
            t.join(timeout=5.0)


if __name__ == "__main__":
    main()
