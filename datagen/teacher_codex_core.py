"""Multi-Provider Frontier Teacher Engine for M2X v6 dataset & live multiplayer.

Supports official authenticated CLIs on Windows without bypassing any auth:
  - `codex:gpt-6.2-sol`                         (ChatGPT subscription via codex.exe)
  - `claude2:sonnet` / `claude2:opus`           (Claude subscription via .claude-2 + claude.exe)
  - `claude:sonnet`                             (Primary Claude CLI profile)
  - `opencode:opencode/deepseek-v4.1-flash-free`(DeepSeek v4.1 Flash via opencode.exe)
  - `opencode:openrouter/~google/gemini-flash-latest` (Gemini via OpenCode/OpenRouter)

Validates EVERY turn with `dsl/parse.py` (`parse_turn`) and auto-repairs syntax errors.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dsl"))
sys.path.insert(0, str(ROOT / "bench"))

import parse  # noqa: E402
from prompt import SYSTEM as BASE_SYSTEM  # noqa: E402

MODEL_PREFIXES = ("<think>", "<meta>", "<say>", "<say @", "<q>", "<act>", "<eot>")
FORBIDDEN_PREFIXES = ("<obs>", "</obs>", "<res>", "<res q>", "<ev>", "<d>", "<chat ", "<world>", "</world>")

TEACHER_ADDENDUM = """
REGLE STRICTE DE FORMAT & INTELLIGENCE (M2X v6 TEACHER) :
1. Reponds UNIQUEMENT avec les lignes de ton tour M2X. ZERO markdown (pas de ```), ZERO explication hors balises.
2. Ordre obligatoire des balises dans un tour :
   - 1 a 2 lignes `<think> ...` courtes, naturelles, variees et concretes (adaptees a la situation exacte, jamais de phrase robotique repetee).
   - Optionnel : `<meta> ...` (project/milestone/blueprint/note/mark).
   - Optionnel : `<say> ...` ou `<say @NOM> ...` TOUJOURS AVANT `<act>` ou `<q>` (JAMAIS apres !).
   - Au plus UNE ligne `<act> ... expect: ... in ...` OU une ligne `<q> ...`.
   - Termine TOUJOURS par `<eot>` sur sa propre ligne.
3. N'INVENTE JAMAIS `<obs>`, `<res>`, `<ev>`, `<d>`, `<chat>` ou `<world>`.
4. ANTI-BOUCLE ABSOLU :
   - Si la derniere action a echoue (`failed` / `partial` / `interrupted`), NE REPETE JAMAIS exactement la meme `<act>`.
   - `tool_too_weak` (ex: stone needs wooden_pickaxe, iron_ore needs stone_pickaxe) -> craft d'abord la pioche requise (bois -> planches -> batons -> etabli -> pioche).
   - `no_path` vers un mob (ex: creeper/skeleton sous terre `below-...`) -> abandonne ce combat inutile, continue ta tache ou mets-toi en securite.
   - `not hungry` ou `food >= 18` -> N'APPELLE PAS `eat` (sauf si `hp < 16` et `food < 20`).
   - `no_target_known` sur `sleep` (pas de lit) -> ne boucle pas `sleep`, construis/creuse un abri ou eclaire/attends en securite.
   - `no_target_known` sur `store` (pas de coffre) -> verifie si tu as deja un coffre en inventaire avant d'en crafter un, pose-le, puis `store`.
5. COMPTAGE EXACT : lis attentivement `inv ...`, `body hp/food`, `pos`, `blocks`, `entities`, `chests` dans le dernier `<obs>` et les derniers `<res>` / `<d>`. Ne te trompe jamais sur tes quantites.
6. TON MAAX : pote de serveur Minecraft, francais familier naturel et court en minuscules sans accents ni emojis ("jarrive", "cest bon", "tkt", "attends je fais une pioche"). Si un joueur te donne un ordre ou te parle, reponds-lui clairement et obeis en priorite.
7. Identifiants Minecraft stricts en minuscules (`oak_log`, `oak_planks`, `cobblestone`, `stone_pickaxe`, `tag:logs`, `#player.Nom`, `#zombie`, `$b0`, `$e0`, `$c0`, `@home`).
""".strip()

TEACHER_SYSTEM = BASE_SYSTEM.rstrip() + "\n\n" + TEACHER_ADDENDUM


def find_codex_bin() -> str:
    found = shutil.which("codex")
    if found and found.lower().endswith(".exe"):
        return found
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "OpenAI" / "Codex" / "bin" / "codex.exe",
        Path(r"C:\Users\noanh\AppData\Local\Programs\OpenAI\Codex\bin\codex.exe"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    if found:
        return found
    raise FileNotFoundError("codex.exe introuvable")


def find_claude_bin() -> str:
    candidates = [
        Path(os.environ.get("USERPROFILE", "")) / ".local" / "bin" / "claude.exe",
        Path(r"C:\Users\noanh\.local\bin\claude.exe"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    found = shutil.which("claude")
    if found:
        return found
    raise FileNotFoundError("claude.exe introuvable")


def find_opencode_bin() -> str:
    candidates = [
        Path(os.environ.get("APPDATA", "")) / "npm" / "node_modules" / "opencode-ai" / "bin" / "opencode.exe",
        Path(r"C:\Users\noanh\AppData\Roaming\npm\node_modules\opencode-ai\bin\opencode.exe"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    found = shutil.which("opencode")
    if found:
        return found
    raise FileNotFoundError("opencode.exe introuvable")


def find_agy_bin() -> str:
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "agy" / "bin" / "agy.exe",
        Path(r"C:\Users\noanh\AppData\Local\agy\bin\agy.exe"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    found = shutil.which("agy")
    if found:
        return found
    raise FileNotFoundError("agy.exe introuvable")


def parse_teacher_spec(spec: str) -> Tuple[str, str]:
    """Parse 'provider:model' (defaults to 'codex:<spec>' if no provider prefix)."""
    s = spec.strip()
    if ":" in s:
        prov, model = s.split(":", 1)
        prov = prov.strip().lower()
        if prov in ("codex", "claude", "claude2", "opencode", "agy"):
            return prov, model.strip()
    return "codex", s


@dataclass
class TeacherTurnResult:
    text: str
    ok: bool
    ms: float
    retries: int
    provider: str = "codex"
    model: str = "gpt-6.2-sol"
    error: str = ""
    raw_last: str = ""


def _clean_raw_turn(raw: str, *, allow_implicit_think: bool = False) -> str:
    """Strip markdown fences and keep only valid M2X turn lines up to <eot>.

    DeepSeek models sometimes strip a leading literal `<think>` token because
    their reasoning parser intercepts it; when `allow_implicit_think=True`, a
    short untagged leading thought line right before `<say>`/`<act>`/`<meta>`/`<q>`
    is restored as `<think> ...`.
    """
    txt = (raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not txt:
        return "<eot>"
    txt = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", txt)
    txt = re.sub(r"\n```$", "", txt)

    lines: List[str] = []
    seen_non_think = False
    for line in txt.split("\n"):
        s = line.strip()
        if not s or s.startswith("```"):
            continue
        if s.startswith(FORBIDDEN_PREFIXES):
            break
        if s.startswith(MODEL_PREFIXES):
            # Strip XML-style closing tags (Gemini sometimes emits </think> or </say>)
            s = re.sub(r"</(?:think|say|act|meta|q)>\s*$", "", s).strip()
            # Ensure space after <think> / <say> if missing (e.g. "<think>rien...")
            s = re.sub(r"^(<(?:think|say|act|meta|q)>)([^\s])", r"\1 \2", s)
            if not s.startswith("<think>"):
                seen_non_think = True
            lines.append(s)
            if s == "<eot>":
                break
        elif allow_implicit_think and not seen_non_think and not s.startswith("<") and len(s) <= 180:
            # Strip stray closing </think> if present
            s_clean = s.replace("</think>", "").strip()
            if s_clean:
                lines.append(f"<think> {s_clean}")

    if not lines:
        return "<eot>"
    if lines[-1] != "<eot>":
        lines.append("<eot>")
    return "\n".join(lines)


def _check_turn_invariants(turn_text: str, ctx: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
    lines = [l.strip() for l in turn_text.strip().split("\n") if l.strip()]
    if not lines:
        return False, "empty turn"
    if lines[-1] != "<eot>":
        return False, "turn must end with <eot>"

    pt = parse.parse_turn("\n".join(lines), ctx=ctx)
    if not pt.get("ok"):
        err = pt.get("error", "parse_turn failed")
        bad_line = pt.get("line")
        return False, f"DSL parse_turn error (line {bad_line}): {err}"

    seen_act_or_q = False
    for line in lines:
        if line.startswith(("<act>", "<q>")):
            if seen_act_or_q:
                return False, "at most one <act> or <q> per turn"
            seen_act_or_q = True
        elif line.startswith(("<say>", "<say @")):
            if seen_act_or_q:
                return False, "<say> must ALWAYS come BEFORE <act> or <q>, never after"
        elif line.startswith(FORBIDDEN_PREFIXES):
            return False, f"forbidden environment tag in model turn: {line[:40]}"

    return True, ""


def call_codex_once(
    prompt: str,
    *,
    model: str = "gpt-6.2-sol",
    effort: str = "low",
    timeout_s: float = 90.0,
    codex_bin: Optional[str] = None,
) -> Tuple[str, float, str]:
    exe = codex_bin or find_codex_bin()
    fd, out_path = tempfile.mkstemp(prefix="m2x_codex_", suffix=".txt")
    os.close(fd)
    cmd = [
        exe,
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--skip-git-repo-check",
        "--ignore-rules",
        "-s",
        "read-only",
        "-m",
        model,
        "-c",
        f'model_reasoning_effort="{effort}"',
        "-o",
        out_path,
        "-",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            cwd=str(ROOT),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        out_text = ""
        if os.path.exists(out_path):
            with open(out_path, "r", encoding="utf-8", errors="replace") as f:
                out_text = f.read().strip()
        if proc.returncode != 0 and not out_text:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()
            return "", ms, err[-500:]
        return out_text, ms, ""
    except subprocess.TimeoutExpired:
        return "", (time.perf_counter() - t0) * 1000.0, f"codex exec timed out after {timeout_s}s"
    finally:
        try:
            os.remove(out_path)
        except OSError:
            pass


def call_claude_once(
    prompt: str,
    *,
    model: str = "sonnet",
    use_secondary_profile: bool = True,
    timeout_s: float = 90.0,
) -> Tuple[str, float, str]:
    exe = find_claude_bin()
    env = dict(os.environ)
    if use_secondary_profile:
        env["CLAUDE_CONFIG_DIR"] = str(Path(os.environ.get("USERPROFILE", r"C:\Users\noanh")) / ".claude-2")
    cmd = [
        exe,
        "-p",
        "--model",
        model,
        "--output-format",
        "text",
        "--no-session-persistence",
        "--tools",
        "",
        "--disable-slash-commands",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            cwd=str(ROOT),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        out_text = (proc.stdout or "").strip()
        if proc.returncode != 0 and not out_text:
            return "", ms, (proc.stderr or f"rc={proc.returncode}").strip()[-500:]
        return out_text, ms, ""
    except subprocess.TimeoutExpired:
        return "", (time.perf_counter() - t0) * 1000.0, f"claude timed out after {timeout_s}s"


def call_opencode_once(
    prompt: str,
    *,
    model: str = "opencode/deepseek-v4.1-flash-free",
    timeout_s: float = 90.0,
) -> Tuple[str, float, str]:
    exe = find_opencode_bin()
    # Direct .exe invocation avoids cmd.exe `<` / `>` mangling and supports up to ~32KB args
    safe_prompt = prompt if len(prompt) <= 24000 else prompt[-24000:]
    cmd = [
        exe,
        "run",
        "--pure",
        "--format",
        "json",
        "-m",
        model,
        safe_prompt,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            cwd=str(ROOT),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        texts: List[str] = []
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
                if ev.get("type") == "text":
                    t = (ev.get("part") or {}).get("text")
                    if t:
                        texts.append(str(t))
            except Exception:
                pass
        out_text = "".join(texts).strip()
        if proc.returncode != 0 and not out_text:
            return "", ms, (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[-500:]
        return out_text, ms, ""
    except subprocess.TimeoutExpired:
        return "", (time.perf_counter() - t0) * 1000.0, f"opencode timed out after {timeout_s}s"


def call_agy_once(
    prompt: str,
    *,
    model: str = "gemini-4-neon-low",
    timeout_s: float = 90.0,
) -> Tuple[str, float, str]:
    exe = find_agy_bin()
    # Native .exe CreateProcessW supports up to 32KB args; keep safely below 24KB
    no_tools_prefix = "IMPORTANT: N'appelle AUCUN outil (pas de fichier, pas de terminal, pas de recherche). Reponds uniquement en texte brut avec les lignes du tour M2X.\n\n"
    safe_prompt = no_tools_prefix + (prompt if len(prompt) <= 22000 else prompt[-22000:])
    cmd = [
        exe,
        "--disable-slash-commands",
        "--output-format",
        "text",
        "--model",
        model,
        "-p",
        safe_prompt,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            cwd=str(ROOT),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        out_text = (proc.stdout or "").strip()
        if proc.returncode != 0 and not out_text:
            return "", ms, (proc.stderr or f"rc={proc.returncode}").strip()[-500:]
        return out_text, ms, ""
    except subprocess.TimeoutExpired:
        return "", (time.perf_counter() - t0) * 1000.0, f"agy timed out after {timeout_s}s"


def call_teacher_raw(
    prompt: str,
    *,
    teacher_spec: str = "codex:gpt-6.2-sol",
    effort: str = "low",
    timeout_s: float = 90.0,
) -> Tuple[str, float, str, str, str]:
    provider, model = parse_teacher_spec(teacher_spec)
    if provider == "codex":
        raw, ms, err = call_codex_once(prompt, model=model, effort=effort, timeout_s=timeout_s)
    elif provider == "claude2":
        raw, ms, err = call_claude_once(prompt, model=model, use_secondary_profile=True, timeout_s=timeout_s)
    elif provider == "claude":
        raw, ms, err = call_claude_once(prompt, model=model, use_secondary_profile=False, timeout_s=timeout_s)
    elif provider == "opencode":
        raw, ms, err = call_opencode_once(prompt, model=model, timeout_s=timeout_s)
    elif provider == "agy":
        raw, ms, err = call_agy_once(prompt, model=model, timeout_s=timeout_s)
    else:
        raise ValueError(f"Unsupported provider: {provider}")
    return raw, ms, err, provider, model


def generate_teacher_turn(
    stream_lines: Sequence[str],
    *,
    ctx: Optional[Dict[str, Any]] = None,
    system_prompt: str = TEACHER_SYSTEM,
    extra_hint: str = "",
    model: str = "codex:gpt-6.2-sol",
    effort: str = "low",
    max_retries: int = 2,
    timeout_s: float = 90.0,
    codex_bin: Optional[str] = None,
) -> TeacherTurnResult:
    """Generate ONE validated M2X turn from any supported frontier teacher with DSL auto-repair."""
    provider, model_name = parse_teacher_spec(model)
    stream_text = "\n".join(stream_lines)
    max_stream = 15000 if provider in ("opencode", "agy") else 22000
    if len(stream_text) > max_stream:
        stream_text = stream_text[-max_stream:]

    base_prompt = (
        f"{system_prompt}\n\n"
        + (f"CONSIGNE SUPPLEMENTAIRE :\n{extra_hint}\n\n" if extra_hint else "")
        + "=== FLUX M2X EN COURS ===\n"
        + stream_text
        + "\n=== TON TOUR (ecris UNIQUEMENT les lignes M2X jusqu'a <eot>) ===\n"
    )

    total_ms = 0.0
    last_err = ""
    last_raw = ""
    prompt = base_prompt
    allow_implicit_think = provider == "opencode"

    for attempt in range(max_retries + 1):
        raw, ms, call_err, _, _ = call_teacher_raw(
            prompt,
            teacher_spec=f"{provider}:{model_name}",
            effort=effort,
            timeout_s=timeout_s,
        )
        total_ms += ms
        last_raw = raw
        if call_err and not raw:
            last_err = call_err
            continue

        cleaned = _clean_raw_turn(raw, allow_implicit_think=allow_implicit_think)
        ok, err = _check_turn_invariants(cleaned, ctx=ctx)
        if ok:
            return TeacherTurnResult(
                text=cleaned,
                ok=True,
                ms=total_ms,
                retries=attempt,
                provider=provider,
                model=model_name,
                error="",
                raw_last=raw,
            )

        last_err = err
        prompt = (
            base_prompt
            + f"\nTa reponse precedente etait invalide :\n{cleaned}\n"
            + f"Erreur exacte du parseur M2X : {err}\n"
            + "Corrige IMMEDIATEMENT la syntaxe et renvoie UNIQUEMENT un tour M2X valide se terminant par <eot>.\n"
        )

    return TeacherTurnResult(
        text="<eot>",
        ok=False,
        ms=total_ms,
        retries=max_retries,
        provider=provider,
        model=model_name,
        error=last_err,
        raw_last=last_raw,
    )
