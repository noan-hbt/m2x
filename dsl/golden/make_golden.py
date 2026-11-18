"""Builds golden/dsl.jsonl from the hand-written cases below, using parse.py as the reference.
Each case: (kind, src, expect) with expect = True (must parse) or a substring the error must contain.
Review the printed ASTs after a change; test_golden.py / test_golden.js then pin them.
    python golden/make_golden.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from parse import parse_cond, parse_expect, parse_segment, parse_stmt, parse_turn  # noqa: E402

CTX = {"refs": {"b": 4, "e": 2, "c": 1}, "places": ["home", "mine_1"], "routines": ["wood"],
       "blueprints": ["cabane"], "players": ["ZeiK_0"]}

OK = True
CASES = [
    # ---- statements: movement
    ("stmt", "goto @home", OK),
    ("stmt", "goto (-40,12,88) dist=2", OK),
    ("stmt", "goto (~,~-1,~2)", OK),
    ("stmt", "goto #player.ZeiK_0 dist=3", OK),
    ("stmt", "goto crafting_table", OK),
    ("stmt", "goto $b2", OK),
    ("stmt", "goto $e1 dist=2.5", OK),
    ("stmt", "goto cow", OK),
    ("stmt", "goto tag:logs", OK),
    ("stmt", "follow #player.ZeiK_0 dist=4", OK),
    ("stmt", "flee #creeper dist=12", OK),
    ("stmt", "flee $e0", OK),
    ("stmt", "explore dir=north radius=64 prefer=unexplored", OK),
    ("stmt", "explore prefer=birch_forest", OK),
    ("stmt", "descend to_y=-58 mode=stairs", OK),
    ("stmt", "pillar_up 5 block=dirt", OK),
    ("stmt", "bridge east 10 block=cobblestone", OK),
    ("stmt", "swim_up", OK),
    # ---- gathering
    ("stmt", "mine iron_ore n=3", OK),
    ("stmt", "mine $b1 n=3 tool=stone_pickaxe", OK),
    ("stmt", "mine tag:coal_ores n=8 near=@mine_1", OK),
    ("stmt", "chop n=4 species=birch_log", OK),
    ("stmt", "chop at=$b3", OK),
    ("stmt", "strip_mine west len=32 y=-54", OK),
    ("stmt", "dig ((0,64,0),(3,66,3))", OK),
    ("stmt", "break $b0", OK),
    ("stmt", "break [(1,2,3),(1,3,3)]", OK),
    ("stmt", "break front", OK),
    ("stmt", "harvest wheat n=16 replant=yes", OK),
    ("stmt", "shear #sheep", OK),
    ("stmt", "shear sheep", OK),
    # ---- craft / world
    ("stmt", "craft oak_planks n=16", OK),
    ("stmt", "craft iron_pickaxe", OK),
    ("stmt", "smelt raw_iron n=8 fuel=coal", OK),
    ("stmt", "stonecut stone stone_bricks n=16", OK),
    ("stmt", "trade $e1 2 n=4", OK),
    ("stmt", "place torch at=(~,~,~1)", OK),
    ("stmt", "place cobblestone at=[(~,~-1,~1),(~1,~-1,~1)]", OK),
    ("stmt", "place oak_planks at=((0,64,0),(4,64,4))", OK),
    ("stmt", "use air on=$b0", OK),
    ("stmt", "use flint_and_steel on=(10,64,3)", OK),
    ("stmt", "use water_bucket on=below", OK),
    ("stmt", "goto moon", "unknown target 'moon'"),
    ("stmt", "build cabane at=(12,70,-8) facing=south", OK),
    # ---- combat / inventory / farm / social
    ("stmt", "fight #zombie until(hp<8)", OK),
    ("stmt", "fight $e0", OK),
    ("stmt", "shoot #skeleton n=5", OK),
    ("stmt", "shield dur=5s", OK),
    ("stmt", "retreat to=@home", OK),
    ("stmt", "eat", OK),
    ("stmt", "eat food=bread", OK),
    ("stmt", "equip iron_helmet slot=head", OK),
    ("stmt", "equip_best slot=armor", OK),
    ("stmt", "store chest=$c0 filter=[cobblestone, dirt, tag:logs]", OK),
    ("stmt", "store chest=@home keep=[torch, bread]", OK),
    ("stmt", "take iron_ingot n=10 chest=$c0", OK),
    ("stmt", "toss_junk keep=[diamond, iron_ingot]", OK),
    ("stmt", "breed cow n=2", OK),
    ("stmt", "feed #wolf bone", OK),
    ("stmt", "say \"j'arrive\"", OK),
    ("stmt", "say \"il a dit \\\"salut\\\"\"", OK),
    ("stmt", "say \"a \\\\ b\"", OK),
    ("stmt", "say \"a\\nb\"", "escapes are allowed"),
    ("stmt", "say \"pas fini", "unexpected"),
    ("stmt", "whisper #player.ZeiK_0 \"viens voir\"", OK),
    ("stmt", "give #player.ZeiK_0 bread n=4", OK),
    ("stmt", "come_to $e1 dist=2", OK),
    ("stmt", "wait 30s", OK),
    ("stmt", "wait 2m timeout=3m", OK),
    ("stmt", "stop", OK),
    # ---- composition
    ("stmt", "seq[chop n=4; craft oak_planks n=16]", OK),
    ("stmt", "seq[craft iron_pickaxe; say \"fini\"] until(have(iron_pickaxe)>=1)", OK),
    ("stmt", "if(night) goto @home else chop n=2", OK),
    ("stmt", "if(hp<6 & hostile<8) seq[retreat to=@home; eat] else fight #zombie", OK),
    ("stmt", "if(rain) if(sky) goto @home else wait 5s", OK),
    ("stmt", "repeat(3) seq[mine stone n=8; store chest=$c0]", OK),
    ("stmt", "routine wood", OK),
    ("stmt", "mine coal_ore n=8 until(inv_full | hp<10)", OK),
    ("stmt", "mine coal_ore until(!sky & (y<0 | light<4))", OK),
    ("stmt", "goto @home timeout=1m max=3", OK),
    # ---- statement errors
    ("stmt", "mine oak_plank", "did you mean oak_planks"),
    ("stmt", "craft oak_planks n=two", "<n> must be int"),
    ("stmt", "mine", "missing <block>"),
    ("stmt", "goto @home @mine_1", "too many arguments"),
    ("stmt", "goto @nowhere", "unknown place '@nowhere'"),
    ("stmt", "goto $b9", "not on the sheet ($b0..$b3)"),
    ("stmt", "goto $c3", "not on the sheet ($c0..$c0)"),
    ("stmt", "fight $x1", "unknown reference"),
    ("stmt", "mine $e0", "must be blockref"),
    ("stmt", "routine woood", "unknown routine 'woood' (known: wood)"),
    ("stmt", "build chateau", "unknown blueprint 'chateau'"),
    ("stmt", "fight #zombi", "did you mean zombie"),
    ("stmt", "fight #player", "#player needs a name"),
    ("stmt", "give #player.Bob bread", "unknown player 'Bob'"),
    ("stmt", "Goto @home", "ids are lowercase"),
    ("stmt", "craft oak_planks n=4 n=8", "given twice"),
    ("stmt", "craft oak_planks colour=red", "has no option 'colour'"),
    ("stmt", "recall \"fer\"", "is a query: write it in <q>"),
    ("stmt", "note \"x\"", "is a meta statement: write it in <meta>"),
    ("stmt", "wall stone (0,0,0) (3,0,0) h=3", "blueprint primitive"),
    ("stmt", "chopp n=2", "did you mean chop"),
    ("stmt", "seq[chop n=4; craft oak_planks", "expected ']'"),
    ("stmt", "repeat(0) chop", "repeat count must be 1..1000"),
    ("stmt", "wait 30", "<dur> must be duration"),
    ("stmt", "pillar_up 3 block=diamond_sword", "unknown block 'diamond_sword'"),
    ("stmt", "explore prefer=moon", "unknown biome or block"),
    ("stmt", "equip iron_helmet slot=hat", "slot must be one of"),
    # ---- conditions
    ("cond", "hp<8", OK),
    ("cond", "have(oak_log)>=+4", OK),
    ("cond", "have(tag:logs)>=16", OK),
    ("cond", "hp>=~-4", OK),
    ("cond", "y<-30", OK),
    ("cond", "dist(@home)<3.5", OK),
    ("cond", "dist($e0)>16", OK),
    ("cond", "near(zombie)==0", OK),
    ("cond", "stored(cobblestone)>=1000 & chests>=20", OK),
    ("cond", "built(cabane)>=100", OK),
    ("cond", "!night & (hp>10 | food>=18)", OK),
    ("cond", "!(night | rain)", OK),
    ("cond", "ok", OK),
    ("cond", "hp < 8", OK),
    ("cond", "hp<", "expected a number"),
    ("cond", "mana<3", "unknown condition"),
    ("cond", "hp>=~", "'~' needs a number"),
    ("cond", "have(oak_logg)>2", "did you mean oak_log"),
    ("cond", "near(stone)>2", "unknown mob 'stone'"),
    # ---- expect
    ("expect", "have(tag:logs)>=+4, hp>=~-2 in 40s", OK),
    ("expect", "ok in 2s", OK),
    ("expect", "built(cabane)>=100 in 6m", OK),
    ("expect", "hp>5", "expected ', <condition>' or 'in <duration>'"),
    ("expect", "hp>5 in 10", "expected a duration"),
    # ---- segments
    ("segment", "<act> goto @home until(dist(@home)<2) expect: hp>=~-2, dist(@home)<3 in 25s", OK),
    ("segment", "<act> mine $b1 n=3 expect: have(raw_iron)>=+3 in 1m", OK),
    ("segment", "<act> seq[chop n=4; craft oak_planks n=16; say \"fini\"] expect: have(oak_planks)>=+16 in 2m", OK),
    ("segment", "<act> mine iron_ore n=3", "every <act> needs one"),
    ("segment", "<act> recall \"x\" expect: ok in 1s", "is a query"),
    ("segment", "<q> find diamond in=chests", OK),
    ("segment", "<q> find diamond in=nether", "in must be one of"),
    ("segment", "<q> recall \"ou est le fer\" n=3", OK),
    ("segment", "<q> recipe iron_pickaxe", OK),
    ("segment", "<q> materials cabane", OK),
    ("segment", "<q> scan radius=16 filter=ores", OK),
    ("segment", "<q> goto @home", "is an action: write it in <act>"),
    ("segment", "<q> recipe iron_pickaxe until(hp<5)", "after the end of the statement"),
    ("segment", "<meta> note \"creepers a l'ouest de la base la nuit\" key=home_danger", OK),
    ("segment", "<meta> mark iron_vein at=$b1", OK),
    ("segment", "<meta> forget iron_vein", OK),
    ("segment", "<meta> keep [diamond, iron_ingot, tag:logs]", OK),
    ("segment", "<meta> save_routine wood2 seq[chop n=4; craft oak_planks n=16] until(inv_full)", OK),
    ("segment", "<meta> project new base goal=\"grosse base en pierre\"", OK),
    ("segment", "<meta> project focus base", OK),
    ("segment", "<meta> project drop mine reason=\"trop de lave\"", OK),
    ("segment", "<meta> project build base", "needs one of: new, focus, done, drop"),
    ("segment", "<meta> milestone add coffres \"salle des coffres\" project=base done_when=stored(tag:logs)>=500 & chests>=20", OK),
    ("segment", "<meta> milestone done coffres", OK),
    ("segment", "<meta> task add \"poser des torches autour\" project=base", OK),
    ("segment", "<meta> task done 2", OK),
    ("segment", "<meta> seq[note \"a\"; note \"b\"]", "only allowed in <act>"),
    ("segment", "<meta> blueprint cabane size=(7,6,9) { palette w=oak_planks l=oak_log g=glass_pane c=cobblestone s=spruce_stairs ; floor c ((0,0,0),(6,0,8)) ; hollow w ((0,1,0),(6,4,8)) ; pillar l (0,1,0) h=4 ; mirror x ; mirror z ; window g ((2,2,0),(4,3,0)) ; door oak_door (3,1,0) facing=north ; roof gable s ((0,5,0),(6,5,8)) axis=z overhang=1 }", OK),
    ("segment", "<meta> blueprint tour size=(5,12,5) { palette s=stone_bricks m=mossy_stone_bricks ; room s ((0,0,0),(4,10,4)) floor=m door=south roof=flat ; stairs s (1,1,1) (3,3,1) ; wall m (0,0,0) (4,0,0) h=2 ; clear ((1,11,1),(3,11,3)) }", OK),
    ("segment", "<meta> blueprint b size=(3,2,2) { palette a=stone b=glass ; layer y=0 [\"aaa\", \"aba\"] ; layer y=1 [\"a.a\", \"_a_\"] }", OK),
    ("segment", "<meta> blueprint b size=(3,1,2) { palette a=stone ; layer y=0 [\"a.x\", \"_aa\"] }", "layer char 'x' is not a palette key"),
    ("segment", "<meta> blueprint b size=(3,1,2) { palette a=stone ; layer y=0 [\"aaaa\", \"aaa\"] }", "must be 3 chars"),
    ("segment", "<meta> blueprint b size=(3,1,2) { palette a=stone ; layer y=0 [\"aaa\"] }", "needs 2 rows"),
    ("segment", "<meta> blueprint b size=(3,1,2) { palette a=stone ; layer [\"aaa\", \"aaa\"] }", "layer' needs y="),
    ("segment", "<meta> blueprint b size=(4,4,4) { fill stone ((0,0,0),(4,0,0)) }", "x=4 is outside the blueprint size"),
    ("segment", "<meta> blueprint b size=(4,4,4) { fill stone ((0,0,0),(~,0,0)) }", "local integers"),
    ("segment", "<meta> blueprint b size=(4,4,4) { floor stone ((0,0,0),(3,1,3)) }", "single height"),
    ("segment", "<meta> blueprint b size=(4,4,4) { wall stone (0,0,0) (3,1,0) h=2 }", "same y"),
    ("segment", "<meta> blueprint b size=(4,4,4) { goto @home }", "not a blueprint primitive"),
    ("segment", "<meta> blueprint b size=(4,4,4) { fill z ((0,0,0),(1,1,1)) }", "unknown block 'z'"),
    ("segment", "<meta> blueprint b { fill stone ((0,0,0),(1,1,1)) }", "needs size="),
    ("segment", "<meta> blueprint b size=(0,4,4) { clear ((0,0,0),(0,0,0)) }", "integers 1..64"),
    ("segment", "<meta> blueprint b size=(4,4,4) { palette ab=stone }", "single letters"),
    ("segment", "<say> bon jrentre il fait nuit", OK),
    ("segment", "<say @ZeiK_0> jarrive frr", OK),
    ("segment", "<say @Bob> salut", "unknown player 'Bob'"),
    ("segment", "<think> zombie proche et jai 6 pv", OK),
    ("segment", "<think>", "needs text"),
    ("segment", "<eot>", OK),
    ("segment", "<eot> encore", "nothing may follow"),
    ("segment", "act: goto @home", "a line must start with"),
    # ---- turns
    ("turn", "<think> nuit, je rentre\n<meta> mark spot\n<say> bon jrentre\n<act> goto @spot expect: dist(@spot)<2 in 30s\n<eot>", OK),
    ("turn", "<meta> blueprint abri size=(3,3,3) { hollow cobblestone ((0,0,0),(2,2,2)) }\n<act> build abri at=(~,~,~2) expect: built(abri)>=100 in 2m\n<eot>", OK),
    ("turn", "<q> find iron_ingot in=chests\n<eot>", OK),
    ("turn", "<say> ok\n<eot>", OK),
    ("turn", "<eot>", OK),
    ("turn", "<act> wait 5s expect: ok in 6s\n<think> trop tard", "cannot come after"),
    ("turn", "<act> wait 5s expect: ok in 6s\n<q> recipe torch\n<eot>", "one <act> or <q> per turn"),
    ("turn", "<think> a\n<think> b\n<think> c\n<eot>", "at most 2 <think>"),
    ("turn", "<act> wait 5s expect: ok in 6s", "must end with <eot>"),
    ("turn", "<act> goto @spot expect: ok in 9s\n<eot>", "unknown place '@spot'"),
]

FNS = {"stmt": parse_stmt, "cond": parse_cond, "expect": parse_expect, "segment": parse_segment, "turn": parse_turn}


def main():
    out = []
    bad = 0
    for kind, src, exp in CASES:
        r = FNS[kind](src, CTX)
        if exp is True:
            if not r["ok"]:
                print(f"FAIL (should parse) {kind}: {src}\n   -> {r}")
                bad += 1
                continue
            out.append({"kind": kind, "src": src, "ok": True, "ast": r["ast"]})
        else:
            if r["ok"] or exp not in r["error"]:
                print(f"FAIL (want error '{exp}') {kind}: {src}\n   -> {r}")
                bad += 1
                continue
            rec = {"kind": kind, "src": src, "ok": False, "error": r["error"], "at": r["at"]}
            if "line" in r:
                rec["line"] = r["line"]
            out.append(rec)
    with open(os.path.join(HERE, "dsl.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"ctx": CTX}, ensure_ascii=False) + "\n")
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{len(out)} golden cases written, {bad} failing")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
