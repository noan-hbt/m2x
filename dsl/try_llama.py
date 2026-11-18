"""Smoke test of the turn grammar in a real llama-server (K2 on :8090): the grammar must load, outputs must
parse with parse.py, and we measure the per-token cost of the grammar.
    python try_llama.py [port]
"""
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gbnf import turn_grammar  # noqa: E402
from parse import parse_turn  # noqa: E402

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
CTX = {"refs": {"b": 3, "e": 2, "c": 1}, "places": ["home"], "routines": [], "blueprints": [], "players": ["ZeiK_0"]}

SYS = """Tu es Maax, un joueur Minecraft. Tu reponds par des lignes:
<think> courte reflexion
<say> message chat (francais familier)
<act> STMT expect: COND in DUREE   (une action, expect obligatoire)
<q> requete (recall, find, recipe, scan)
<eot> pour finir.
Verbes: goto mine chop craft smelt place fight flee eat store take give come_to say wait...
Refs de la fiche: $b0.. blocs, $e0.. entites, $c0.. coffres. Conditions: have(x)>=+4, hp>=~-2, dist(@home)<3, near(zombie)==0.
Exemple:
<think> faut du bois
<act> chop n=3 expect: have(tag:logs)>=+3 in 1m
<eot>"""

SHEETS = [
    ("""<obs>
t 1d 19:40 night ; pos (12,70,-8) plains sky ; light 4
body hp 6/20 food 12/20 ; held stone_sword
inv oak_log 6, cobblestone 52, bread 3 ; free 25/36
blocks
$b0 crafting_table 2m E (13,70,-8)
$b1 iron_ore 6m below-N (12,64,-11) x3
$b2 oak_log 9m W (3,71,-6) tree
entities
$e0 zombie 7m NW hp 20
$e1 player ZeiK_0 4m S
chests
$c0 @home 30m "outils" 14/27
</obs>
<chat ZeiK_0> attention y a un zombie""", "act"),
    ("""<obs>
t 1d 08:10 day ; pos (40,64,12) forest sky ; light 15
body hp 20/20 food 18/20 ; held air
inv oak_log 2 ; free 34/36
blocks
$b0 oak_log 3m N (40,65,9) tree
$b1 birch_log 8m E (48,64,12) tree
$b2 stone 5m below (40,59,12)
entities
$e0 cow 6m SW hp 10
$e1 player ZeiK_0 10m W
chests
$c0 @home 80m "bouffe" 3/27
</obs>
<chat ZeiK_0> tu peux me faire une table de craft stp""", "act"),
]


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main():
    g = turn_grammar(CTX, mode="any")
    for sheet, _ in SHEETS:
        for use_g in (True, False):
            body = {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": sheet}],
                    "max_tokens": 120, "temperature": 0.7, "cache_prompt": True}
            if use_g:
                body["grammar"] = g
            r = post("/v1/chat/completions", body)
            out = r["choices"][0]["message"]["content"]
            t = r.get("timings", {})
            tag = "GRAMMAR" if use_g else "free   "
            print(f"--- {tag} {t.get('predicted_n')} tok, {t.get('predicted_per_token_ms', 0):.1f} ms/tok, "
                  f"prompt {t.get('prompt_ms', 0):.0f} ms")
            print(out)
            if use_g:
                p = parse_turn(out, CTX)
                print("parse:", "OK" if p["ok"] else p)


if __name__ == "__main__":
    main()
