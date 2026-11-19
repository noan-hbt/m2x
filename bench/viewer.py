"""Live view of a bench run on the real server (--world real --view): what the brain reads and writes, in game.

Not part of the frozen bench: it only reads the stream and sends display commands (bossbar, tellraw, spectate)
through the executor's raw `command` setup, between brain calls. Scores and timings are unchanged, apart from the
few ms the commands take.

- bossbar (top of the screen): suite, episode i/n, scenario name, running score;
- chat (players other than the bot only): order, model lines (think grey, act aqua, q/meta purple, say white),
  results (ok green, failures red), events yellow;
- --follow NAME: puts NAME's camera on the bot (`/spectate`, NAME must be in spectator mode).
- --quiet: the chat keeps only the order, the bot's own chat (it is already a real chat message) and the verdict;
  thoughts, actions and results go to the action bar (above the hotbar), so the chat stays readable;
- --pause S: S seconds between episodes, with the verdict on screen (title).
"""
import time
import json

BOT = "Maax"
TARGET = f"@a[name=!{BOT}]"
MODEL_TAGS = ("<think>", "<act>", "<q>", "<meta>", "<say", "<eot>")
MAX_TEXT = 170         # chat commands sent by the bot are capped at 256 chars

STYLE = [  # (prefix, label, color, italic)
    ("<chat", None, "gold", False),
    ("<think>", "pense", "gray", True),
    ("<act>", "agit", "aqua", False),
    ("<q>", "demande", "light_purple", False),
    ("<meta>", "note", "dark_purple", False),
    ("<say", "dit", "white", False),
    ("<res", None, None, False),
    ("<ev>", "événement", "yellow", False),
    ("<d>", "vu", "yellow", False),
]


class View:
    def __init__(self, follow=None, echo=True, quiet=False, pause=0.0):
        self.follow, self.echo, self.quiet, self.pause = follow, echo, quiet, pause
        self.world = None
        self.live = False
        self.act = ""
        self.ok = self.n = 0

    def cmd(self, c):
        try:
            self.world.call("setup", cmd={"cmd": "command", "c": c, "wait": 50})
        except Exception:
            pass                                    # display must never break an episode

    def tell(self, text, color="white", italic=False, bold=False):
        text = text if len(text) <= MAX_TEXT else text[:MAX_TEXT - 1] + "…"
        comp = {"text": text, "color": color}
        if italic:
            comp["italic"] = True
        if bold:
            comp["bold"] = True
        self.cmd(f"tellraw {TARGET} " + json.dumps(comp, ensure_ascii=False, separators=(",", ":")))

    def bar_text(self, text, color="white", italic=False):
        """Action bar line (quiet mode): replaced by the next one, never piles up."""
        text = text if len(text) <= 90 else text[:89] + "…"
        comp = {"text": text, "color": color}
        if italic:
            comp["italic"] = True
        self.cmd(f"title {TARGET} actionbar " + json.dumps(comp, ensure_ascii=False, separators=(",", ":")))

    def quiet_server(self):
        """Admin feedback off: without it every display command the bot runs shows up as a grey
        `[Maax: Showing new actionbar title for ...]` line in the chat of every op. Both rule spellings
        (1.21.11 renamed game rules to snake_case; the wrong one only fails for the bot)."""
        for r in ("logAdminCommands", "log_admin_commands", "sendCommandFeedback", "send_command_feedback",
                  "commandBlockOutput", "command_block_output"):
            self.cmd(f"gamerule {r} false")

    def live_start(self, world):
        """Live play (bench/live.py): bossbar = what the bot is doing, action bar = what it thinks, chat = real
        messages only."""
        self.world = world
        self.live = True
        self.quiet_server()
        self.cmd("bossbar add m2x \"M2X\"")
        self.cmd(f"bossbar set m2x players {TARGET}")
        self.cmd("bossbar set m2x max 1")
        self.cmd("bossbar set m2x value 1")
        self.boss("Maax : prêt", "white")

    def boss(self, text, color="blue"):
        text = text if len(text) <= 80 else text[:79] + "…"
        self.cmd("bossbar set m2x name " + json.dumps({"text": text}, ensure_ascii=False))
        self.cmd(f"bossbar set m2x color {color}")

    def start(self, world, suite, i, total, name):
        """Called after the scenario's setup (the bot is in place)."""
        self.world = world
        self.quiet_server()
        self.cmd("bossbar add m2x \"M2X\"")
        self.cmd(f"bossbar set m2x players {TARGET}")
        self.cmd(f"bossbar set m2x max {total}")
        self.cmd(f"bossbar set m2x value {i}")
        self.cmd("bossbar set m2x color blue")
        self.bar(suite, i, total, name)
        self.tell(f"━━ {suite} {i + 1}/{total} : {name} ━━", "blue", bold=True)
        if self.follow:
            self.cmd(f"spectate {BOT} {self.follow}")
        if self.echo:
            print(f"   ▶ {name}", flush=True)

    def bar(self, suite, i, total, name):
        title = f"M2X · {suite} {i + 1}/{total} · {name} · réussis {self.ok}/{self.n}"
        self.cmd("bossbar set m2x name " + json.dumps({"text": title}, ensure_ascii=False))

    def end(self, r):
        self.n += 1
        ok = bool(r.get("ok"))
        self.ok += ok
        self.tell(f"{'✔ réussi' if ok else '✘ raté'} ({r.get('end', '?')})", "green" if ok else "red", bold=True)
        self.cmd(f"bossbar set m2x color {'green' if ok else 'red'}")
        if self.pause > 0:
            sub = json.dumps({"text": str(r.get("end", "")), "color": "gray"}, ensure_ascii=False)
            self.cmd(f"title {TARGET} times 5 {int(self.pause * 20)} 10")
            self.cmd(f"title {TARGET} subtitle {sub}")
            self.cmd(f"title {TARGET} title " + json.dumps({"text": "réussi" if ok else "raté", "color": "green" if ok else "red"}, ensure_ascii=False))
            time.sleep(self.pause)

    def line(self, l):
        l = l.strip()
        if not l or l.startswith(("<obs>", "<world>", "<eot>")):
            return
        if self.echo:
            print("     " + l.replace("\n", " ")[:200], flush=True)
        if self.live and self.quiet:
            return self.live_line(l)
        for prefix, label, color, italic in STYLE:
            if not l.startswith(prefix):
                continue
            if prefix == "<chat":                      # "<chat Lina> coupe du bois" -> "[Lina] coupe du bois"
                who, _, msg = l[len("<chat"):].partition(">")
                return self.tell(f"[{who.strip()}] {msg.strip()}", color)
            if prefix == "<say":
                _, _, msg = l.partition(">")
                if self.quiet:
                    return None                        # the bot already said it in the real chat
                return self.tell(f"{BOT} : {msg.strip()}", color)
            if self.quiet:
                body = l.partition(">")[2].strip()
                if prefix == "<res":
                    return self.bar_text(f"→ {body}", "green" if body.startswith("ok") else "red")
                return self.bar_text(f"{label} : {body}", color, italic)
            if prefix == "<res":
                body = l.partition(">")[2].strip()
                return self.tell(f"  → {body}", "green" if body.startswith("ok") else "red")
            body = l.partition(">")[2].strip()
            return self.tell(f"{BOT} {label} : {body}", color, italic)
        self.tell(l, "dark_gray")                      # untagged / unknown line


    def live_line(self, l):
        """Live + quiet: nothing in the chat (players see their own messages and the bot's real ones)."""
        body = l.partition(">")[2].strip()
        if l.startswith("<think>"):
            return self.bar_text("💭 " + body, "gray", True)
        if l.startswith("<act>"):
            self.act = body.split(" expect:")[0]
            return self.boss("⚒ " + self.act, "blue")
        if l.startswith("<res>"):
            head = body.split("|")[0].split()
            st, code = (head[0] if head else "?"), " ".join(head[2:])
            color = {"ok": "green", "partial": "yellow", "interrupted": "purple"}.get(st, "red")
            return self.boss(f"⚒ {self.act} → {st} {code}".strip(), color)
        return None


class ViewBrain:
    """Wraps a brain: shows the stream lines added since its last call, then its own output."""

    def __init__(self, brain, view):
        self.brain, self.view = brain, view
        self.seen = 0
        self.pending = None

    def __getattr__(self, k):
        return getattr(self.brain, k)

    def episode(self, world, suite, i, total, name):
        """Next episode; the view starts at its first brain call, i.e. once the setup has placed the bot."""
        self.pending = (world, suite, i, total, name)

    def reset(self):
        self.seen = 0
        return self.brain.reset()

    def turn(self, stream, ctx, mode="any", scenario=None):
        if self.pending:
            self.view.start(*self.pending)
            self.pending = None
        if len(stream) < self.seen:                    # stream compacted
            self.seen = 0
        for item in stream[self.seen:]:
            for l in str(item).split("\n") if not str(item).startswith(("<obs>", "<world>")) else []:
                if not l.strip().startswith(MODEL_TAGS):   # the model's own lines were shown when it wrote them
                    self.view.line(l)
        t = self.brain.turn(stream, ctx, mode=mode, scenario=scenario)
        for l in t.text.split("\n"):
            self.view.line(l)
        self.seen = len(stream)
        return t
