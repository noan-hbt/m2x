"""Exemple de collecte contrefactuelle. Hors entraînement et hors évaluation."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from m2x import World, parse

PLACE = "<act> place crafting_table expect: have(crafting_table)==0 in 8s"
MINE = "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 18s"
CRAFT = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root = World(3918172127)  # Réserver cette graine à la démonstration.
    root.setup(cmd="time", t=14500)
    for item, n in [("wooden_pickaxe", 1), ("stick", 2), ("cobblestone", 2), ("crafting_table", 1)]:
        root.setup(cmd="give", item=item, n=n)
    placed = root.do(PLACE)
    assert placed[0].startswith("<res> ok"), placed
    turns = []
    for count in (2, 3):
        w = root.clone()
        if count == 3:
            w.setup(cmd="give", item="cobblestone", n=1)
        print("<world>\nchantier en cours, reste 48 blocs de pierre à extraire\n</world>")
        print(w.obs().rstrip())
        print("<chat Lou> Tu peux avancer cette nuit ?")
        if count == 2:
            negative = w.clone().do(CRAFT)
            assert "missing_items" in negative[0], negative
            print("Branche rejetée hors flux", negative, file=sys.stderr)
            actions = [("<think> établi proche, manque 1 cobble\n<say> Oui, je taille la pierre ici.", MINE),
                       ("<think> 3 cobbles, établi proche", CRAFT)]
        else:
            actions = [("<think> 3 cobbles, établi proche\n<say> Oui, je passe à la pioche en pierre.", CRAFT)]
        for prefix, act in actions:
            turn = f"{prefix}\n{act}\n<eot>"
            parsed = parse.parse_turn(turn)
            assert parsed["ok"], parsed
            turns.append(turn)
            print(turn)
            result = w.do(act)
            print(*result, sep="\n")
            assert result[0].startswith("<res> ok"), result
        assert w.state()["inv"].get("stone_pickaxe") == 1
        print()
    js = """const {parseTurn} = require('./dsl/parse.js')
    for (const t of JSON.parse(require('fs').readFileSync(0,'utf8'))) {
      const r = parseTurn(t)
      if (!r.ok) throw Error(JSON.stringify(r))
    }"""
    subprocess.run(["node", "-e", js], input=json.dumps(turns), text=True, cwd=ROOT, check=True)
    print("OK · 2 états, 3 tours Python/JS, 2 pioches obtenues", file=sys.stderr)


if __name__ == "__main__":
    main()
