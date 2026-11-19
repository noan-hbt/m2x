"""Tests for sft/build.py (stdlib only): masks, windows, wake positions, loop cut, filters, mix shares.

    sim/.venv/Scripts/python sft/test_build.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402

OBS = ["<obs>", "t 1d 07:00 day", "</obs>"]


def spans_text(s):
    return "".join(s["text"][b:e] for b, e in s["targets"])


def test_short_mask():
    stream = "\n".join(OBS + [
        "<act> mine stone n=4 expect: ok in 1m",          # background (pre_do): no <eot> after
        "<res> ok 20s | +cobblestone 4",
        "<chat Jade> viens",
        "<think> jy vais",
        "<act> come_to #player.Jade expect: ok in 1m",
        "<eot>",
        "<res> ok 9s",
        "<eot>",
    ])
    [s] = build.samples_of({"family": "social", "task": {"seed": 1, "who": "Jade"}, "stream": stream}, "families", "short")
    assert spans_text(s) == "<think> jy vais\n<act> come_to #player.Jade expect: ok in 1m\n<eot>\n<eot>\n", spans_text(s)
    assert "mine stone" not in spans_text(s)
    assert s["text"].endswith("<eot>\n")


def test_long_windows():
    w0 = "\n".join(["<world>", "x", "</world>"] + OBS + ["<think> a", "<act> chop n=1 expect: ok in 1m", "<eot>", "<res> ok 5s"])
    w1 = "\n".join(["<world>", "y", "</world>", "<think> a", "<act> chop n=1 expect: ok in 1m", "<eot>", "<res> ok 5s"] + OBS
                   + ["<think> b", "<act> chop n=2 expect: ok in 1m", "<eot>"])
    ss = build.samples_of({"family": "night", "task": {"seed": 5}, "windows": [w0, w1]}, "night", "long")
    assert len(ss) == 2
    assert "<think> a" in spans_text(ss[0])
    assert "<think> a" not in spans_text(ss[1]) and "<think> b" in spans_text(ss[1])   # replayed lines = context


def test_wake_positions():
    lines = OBS + ["<d> hp 8", "<think> pause", "<act> wait 30s expect: ok in 30s", "<eot>", "<res> ok 8s"]
    labels = [None] * 3 + [{"y": "think"}, None, None, None, {"y": "none"}]
    [s] = build.samples_of({"task": {"family": "survival", "seed": 2}, "lines": lines, "labels": labels}, "wake", "wake")
    assert [y for _, y in s["wake"]] == ["think", "none"]
    p = s["wake"][0][0]
    assert s["text"][:p].endswith("<d> hp 8") and s["text"][p] == "\n"
    p = s["wake"][1][0]
    assert s["text"][:p].endswith("<res> ok 8s")


def test_loop_cut():
    turn = ["<think> go", "<act> build maison at=(1,2,3) expect: built(maison)>=100 in 2m", "<eot>", "<res> ok 0s"]
    good = ["<think> je mine", "<act> mine stone n=16 expect: ok in 1m", "<eot>", "<res> ok 30s | +cobblestone 16"]
    text = "\n".join(OBS + good * 6 + turn * 6) + "\n"
    best, cut = build.loops(text)
    assert best == 6 and cut is not None
    assert text[cut:].startswith("<think> go\n<act> build")     # cut at the 2nd turn of the run
    assert text[:cut].count("build maison") == 1
    assert build.loops("\n".join(OBS + good * 8))[1] is None     # repeats that gain items are not loops


def test_filters():
    orders = {build.norm("fais moi une pioche en fer")}
    mk = lambda **k: dict(dict(seed=1, who=["Jade"], text="\n".join(OBS + ["<chat Jade> salut", "<eot>"]) + "\n",
                               targets=[[0, 5]], wake=[]), **k)
    assert build.reject(mk(), orders) is None
    assert build.reject(mk(seed=900123), orders) == "bench_seed"
    assert build.reject(mk(who=["Lina"]), orders) == "bench_name"
    assert build.reject(mk(text="<chat Jade> Fais-moi une pioche en FER !\n<eot>\n"), orders) == "bench_order"
    assert build.reject(mk(text="<act> x\n<res> invalid 0s | bad\n"), orders) == "invalid"
    assert build.reject(mk(targets=[]), orders) == "no_target"


def test_split_is_per_seed():
    a = dict(src="night", seed=77)
    assert build.is_val(a, 0.5) == build.is_val(dict(a, part=3), 0.5)
    n = sum(build.is_val(dict(src="x", seed=i), 0.02) for i in range(20000))
    assert 250 < n < 550, n


def test_shares_cap():
    cfg = {"group_caps": {"long": 0.28}, "sources": [
        {"name": "s", "group": "long", "weight": 40}, {"name": "n", "group": "long", "weight": 20},
        {"name": "f", "weight": 30}, {"name": "g", "weight": 10}, {"name": "k", "weight": 50}]}
    w = build.shares(cfg, {"s": 1, "n": 1, "f": 1, "g": 1, "k": 0})
    assert abs(sum(w.values()) - 1) < 1e-9
    assert abs(w["s"] + w["n"] - 0.28) < 1e-9 and abs(w["s"] / w["n"] - 2) < 1e-9
    assert abs(w["f"] / w["g"] - 3) < 1e-9 and "k" not in w


def test_key_cap_and_mix():
    rng = random.Random(0)
    pool = [dict(id=f"a{i}", key="her:diamond->iron_pickaxe", tok=10) for i in range(80)] + \
           [dict(id=f"b{i}", key="her:x->stick", tok=10) for i in range(20)]
    out, cut = build.cap_keys(pool, 0.5, rng)
    assert sum(s["key"].endswith("iron_pickaxe") for s in out) == 50 and cut == 300
    train, plan = build.mix({"p": out}, {"p": 1.0}, 1200, 2, rng)
    assert plan["p"]["took"] == 1200 and plan["p"]["epochs"] == 1.71
    assert len({s["id"] for s in train}) == len(train)              # repeats get their own id


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"ok {name}")
    print("OK")
