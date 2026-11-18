"""M2X teacher client: async, disk-cached, cost/quota tracking. Not a coding harness.

Two providers:
  - "chatgpt"    : ChatGPT subscription via the Codex backend (token from `codex login`, ~/.codex/auth.json)
  - "openrouter" : OpenRouter chat completions (OPENROUTER_API_KEY)

    t = Teacher()
    r = await t.ask(Req(model="gpt-6-luna", system="...", user="...", effort="high"))
    r.text, r.json, r.cost_usd, r.cached

Secrets come from the environment / auth files only. Requests are scanned for personal data before sending.
"""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import os
import random
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

CHATGPT_BASE = "https://chatgpt.com/backend-api/codex"
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
OAUTH_TOKEN_URL = "https://auth.openai.com/oauth/token"
CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
# Teacher per job (eval 2026-11-18, results/teacher_eval_v1.jsonl): Luna is enough for language, Sol low for judgment.
TEACHERS = {"language": ("gpt-6-luna", "high"), "judge": ("gpt-6.2-sol", "low")}
DEFAULT_CACHE = Path(os.environ.get("M2X_TEACHER_CACHE", Path.home() / ".cache" / "m2x" / "teacher.sqlite"))

# Things that must never leave the machine. Extend with M2X_PRIVACY_BLOCK="a,b,c".
_PRIVACY = [r"[\w.+-]+@[\w-]+\.[\w.]+", r"(?i:zeik_0)", r"(?i:noanh)", r"(?i:c:\\users\\)", r"/root/", r"/home/\w+"]
_PRIVACY += [re.escape(w) for w in os.environ.get("M2X_PRIVACY_BLOCK", "").split(",") if w.strip()]
PRIVACY_RE = re.compile("|".join(_PRIVACY))


class TeacherError(Exception):
    pass


class PrivacyError(TeacherError):
    pass


class BudgetError(TeacherError):
    pass


@dataclass
class Req:
    model: str
    user: str | list[dict] = ""          # str, or a list of {"role", "content"} turns (system excluded)
    system: str = ""
    provider: str = "chatgpt"            # "chatgpt" | "openrouter"
    effort: str | None = None            # reasoning effort: low|medium|high|xhigh|max (None = model default)
    max_tokens: int | None = None        # openrouter only (the Codex backend ignores it)
    temperature: float | None = None     # openrouter only
    schema: dict | None = None           # JSON schema -> structured output, parsed into Resp.json
    variant: int = 0                     # different variant = different cache key (several samples of one prompt)
    meta: dict = field(default_factory=dict)  # passed through to the output, not part of the cache key

    def messages(self) -> list[dict]:
        return [{"role": "user", "content": self.user}] if isinstance(self.user, str) else list(self.user)

    def key(self) -> str:
        d = dataclasses.asdict(self)
        d.pop("meta")
        return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass
class Resp:
    text: str
    json: Any = None
    model: str = ""
    provider: str = ""
    in_tok: int = 0
    out_tok: int = 0
    reason_tok: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    cached: bool = False
    quota: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def row(self) -> dict:
        return dataclasses.asdict(self)


class Cache:
    def __init__(self, path: Path | str = DEFAULT_CACHE):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS r (k TEXT PRIMARY KEY, v TEXT, t REAL)")
        self.db.commit()

    def get(self, k: str) -> dict | None:
        row = self.db.execute("SELECT v FROM r WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k: str, v: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO r VALUES (?,?,?)", (k, json.dumps(v, ensure_ascii=False), time.time()))
        self.db.commit()


class ChatGPTAuth:
    """Reads/refreshes the Codex CLI ChatGPT login (rotating refresh token written back so `codex` keeps working)."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json")
        self.lock = asyncio.Lock()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            raise TeacherError(f"no ChatGPT login ({self.path}); run: codex login --device-auth")
        self.data = json.loads(self.path.read_text())
        tok = self.data.get("tokens") or {}
        if not tok.get("access_token"):
            raise TeacherError(f"{self.path} has no ChatGPT tokens (API-key login?)")
        self.access, self.refresh_tok = tok["access_token"], tok.get("refresh_token")
        self.account = tok.get("account_id") or _jwt(tok.get("id_token", "")).get(
            "https://api.openai.com/auth", {}).get("chatgpt_account_id")

    def expires_soon(self) -> bool:
        exp = _jwt(self.access).get("exp", 0)
        return exp and exp - time.time() < 300

    async def refresh(self, http: httpx.AsyncClient, stale: str | None = None) -> None:
        async with self.lock:
            self._load()                      # another process (codex) may have refreshed already
            if stale is not None and self.access != stale and not self.expires_soon():
                return
            r = await http.post(OAUTH_TOKEN_URL, json={"client_id": CODEX_CLIENT_ID, "grant_type": "refresh_token",
                                                        "refresh_token": self.refresh_tok, "scope": "openid profile email"})
            if r.status_code != 200:
                raise TeacherError(f"ChatGPT token refresh failed {r.status_code}: {r.text[:200]}; re-run codex login")
            j = r.json()
            tok = self.data.setdefault("tokens", {})
            for k in ("access_token", "refresh_token", "id_token"):
                if j.get(k):
                    tok[k] = j[k]
            self.data["last_refresh"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2))
            os.chmod(tmp, 0o600)
            tmp.replace(self.path)
            self._load()


def _jwt(t: str) -> dict:
    try:
        p = t.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)))
    except Exception:
        return {}


class Teacher:
    def __init__(self, cache: Cache | str | Path | None = DEFAULT_CACHE, concurrency: dict | None = None,
                 budget_usd: float | None = None, retries: int = 6, timeout: float = 300,
                 transport: httpx.AsyncBaseTransport | None = None, auth_path: str | None = None):
        self.cache = cache if isinstance(cache, Cache) or cache is None else Cache(cache)
        conc = {"chatgpt": 4, "openrouter": 16, **(concurrency or {})}
        self.sem = {k: asyncio.Semaphore(v) for k, v in conc.items()}
        self.budget = budget_usd
        self.retries = retries
        self.http = httpx.AsyncClient(timeout=timeout, transport=transport, http2=False)
        self.auth_path = auth_path
        self._auth: ChatGPTAuth | None = None
        self.session = str(uuid.uuid4())
        self.stats = {"calls": 0, "cached": 0, "errors": 0, "cost_usd": 0.0, "in_tok": 0, "out_tok": 0}
        self.quota: dict = {}

    async def close(self) -> None:
        await self.http.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        await self.close()

    @property
    def auth(self) -> ChatGPTAuth:
        if self._auth is None:
            self._auth = ChatGPTAuth(self.auth_path)
        return self._auth

    # ------------------------------------------------------------------ public
    async def ask(self, req: Req) -> Resp:
        k = req.key()
        if self.cache and (hit := self.cache.get(k)):
            self.stats["cached"] += 1
            return Resp(**{**hit, "cached": True, "meta": req.meta})
        check_privacy(req)
        if self.budget is not None and self.stats["cost_usd"] >= self.budget:
            raise BudgetError(f"budget {self.budget}$ reached ({self.stats['cost_usd']:.4f}$)")
        call = {"chatgpt": self._chatgpt, "openrouter": self._openrouter}[req.provider]
        delay = 2.0
        for attempt in range(self.retries + 1):
            try:
                async with self.sem[req.provider]:
                    t0 = time.monotonic()
                    resp = await call(req)
                    resp.latency_s = round(time.monotonic() - t0, 3)
                if req.schema is not None:
                    resp.json = json.loads(_strip_fence(resp.text))
                break
            except _Retry as e:
                self.stats["errors"] += 1
                if attempt == self.retries:
                    raise TeacherError(f"giving up after {attempt + 1} tries: {e}") from None
                wait = e.after if e.after else delay * (0.5 + random.random())
                await asyncio.sleep(min(wait, 120))
                delay = min(delay * 2, 60)
            except json.JSONDecodeError as e:
                self.stats["errors"] += 1
                self.stats["cost_usd"] += resp.cost_usd  # the bad answer was still paid for
                if attempt == self.retries:
                    raise TeacherError(f"invalid JSON from {req.model}: {e}") from None
        resp.provider, resp.meta = req.provider, req.meta
        self.stats["calls"] += 1
        self.stats["cost_usd"] += resp.cost_usd
        self.stats["in_tok"] += resp.in_tok
        self.stats["out_tok"] += resp.out_tok
        if self.cache:
            self.cache.put(k, {**resp.row(), "meta": {}})
        return resp

    async def ask_many(self, reqs: list[Req], on_done=None) -> list[Resp | Exception]:
        async def one(r):
            try:
                out = await self.ask(r)
            except (TeacherError, httpx.HTTPError) as e:
                out = e
            if on_done:
                on_done(r, out)
            return out
        return await asyncio.gather(*(one(r) for r in reqs))

    # ------------------------------------------------------------- providers
    async def _chatgpt(self, req: Req) -> Resp:
        if self.auth.expires_soon():
            await self.auth.refresh(self.http)
        body: dict[str, Any] = {
            "model": req.model,
            "instructions": req.system or "You are a helpful assistant.",
            "input": [{"type": "message", "role": m["role"],
                       "content": [{"type": "input_text" if m["role"] == "user" else "output_text",
                                    "text": m["content"]}]} for m in req.messages()],
            "tools": [], "tool_choice": "auto", "parallel_tool_calls": False,
            "store": False, "stream": True, "include": [],
        }
        if req.effort:
            body["reasoning"] = {"effort": req.effort}
        if req.schema is not None:
            body["text"] = {"format": {"type": "json_schema", "name": "out", "strict": True, "schema": req.schema}}
        token = self.auth.access
        headers = {"Authorization": f"Bearer {token}", "chatgpt-account-id": self.auth.account or "",
                   "OpenAI-Beta": "responses=experimental", "originator": "codex_cli_rs",
                   "session_id": self.session, "accept": "text/event-stream", "content-type": "application/json"}
        async with self.http.stream("POST", f"{CHATGPT_BASE}/responses", json=body, headers=headers) as r:
            self._read_quota(r.headers)
            if r.status_code == 401:
                await self.auth.refresh(self.http, stale=token)
                raise _Retry("401, token refreshed", after=0.1)
            if r.status_code != 200:
                txt = (await r.aread()).decode(errors="replace")[:500]
                if r.status_code in (429, 500, 502, 503, 504, 520, 522, 524):
                    raise _Retry(f"{r.status_code} {txt}", after=_retry_after(r.headers, txt))
                raise TeacherError(f"chatgpt {r.status_code}: {txt}")
            text, usage, final = [], {}, None
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                ev = json.loads(data)
                typ = ev.get("type", "")
                if typ == "response.output_text.delta":
                    text.append(ev.get("delta", ""))
                elif typ == "response.completed":
                    final = ev.get("response", {})
                    usage = final.get("usage") or {}
                elif typ in ("response.failed", "error"):
                    err = (ev.get("response") or {}).get("error") or ev.get("error") or ev
                    msg = json.dumps(err)[:300]
                    if "rate" in msg.lower() or "overloaded" in msg.lower() or "server_error" in msg:
                        raise _Retry(msg)
                    raise TeacherError(f"chatgpt failed: {msg}")
            if final is None:
                raise _Retry("stream ended without response.completed")
        out = "".join(text) or _output_text(final)
        return Resp(text=out, model=final.get("model", req.model), in_tok=usage.get("input_tokens", 0),
                    out_tok=usage.get("output_tokens", 0),
                    reason_tok=(usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
                    quota=dict(self.quota))

    async def _openrouter(self, req: Req) -> Resp:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise TeacherError("OPENROUTER_API_KEY not set (source ~/.m2x_secrets)")
        msgs = ([{"role": "system", "content": req.system}] if req.system else []) + req.messages()
        body: dict[str, Any] = {"model": req.model, "messages": msgs, "usage": {"include": True}}
        if req.max_tokens:
            body["max_tokens"] = req.max_tokens
        if req.temperature is not None:
            body["temperature"] = req.temperature
        if req.effort:
            body["reasoning"] = {"effort": req.effort}
        if req.schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "out", "strict": True, "schema": req.schema}}
        r = await self.http.post(f"{OPENROUTER_BASE}/chat/completions", json=body,
                                 headers={"Authorization": f"Bearer {key}", "X-Title": "m2x-teacher"})
        if r.status_code != 200:
            if r.status_code in (408, 429, 500, 502, 503, 504):
                raise _Retry(f"{r.status_code} {r.text[:300]}", after=_retry_after(r.headers, r.text))
            raise TeacherError(f"openrouter {r.status_code}: {r.text[:500]}")
        j = r.json()
        if "error" in j:
            raise _Retry(json.dumps(j["error"])[:300])
        u = j.get("usage") or {}
        return Resp(text=j["choices"][0]["message"].get("content") or "", model=j.get("model", req.model),
                    in_tok=u.get("prompt_tokens", 0), out_tok=u.get("completion_tokens", 0),
                    reason_tok=(u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
                    cost_usd=float(u.get("cost") or 0.0))

    def _read_quota(self, h: httpx.Headers) -> None:
        q = {k: v for k, v in h.items() if k.startswith(("x-codex-", "x-ratelimit-")) and k != "x-codex-turn-state"}
        if q:
            self.quota = q


class _Retry(Exception):
    def __init__(self, msg: str, after: float | None = None):
        super().__init__(msg)
        self.after = after


def _retry_after(h: httpx.Headers, body: str = "") -> float | None:
    if h.get("retry-after"):
        try:
            return float(h["retry-after"])
        except ValueError:
            pass
    m = re.search(r'"resets_in_seconds"\s*:\s*(\d+)', body)
    return float(m.group(1)) if m else None


def _output_text(resp: dict | None) -> str:
    out = []
    for item in (resp or {}).get("output", []) or []:
        for c in item.get("content", []) or []:
            if c.get("type") == "output_text":
                out.append(c.get("text", ""))
    return "".join(out)


def _strip_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        s = s.rsplit("```", 1)[0]
    return s


def check_privacy(req: Req) -> None:
    blob = req.system + json.dumps(req.user, ensure_ascii=False)
    m = PRIVACY_RE.search(blob)
    if m:
        raise PrivacyError(f"request blocked: looks like personal data ({m.group(0)!r})")
