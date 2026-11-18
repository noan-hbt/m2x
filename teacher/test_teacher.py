"""Offline tests for teacher/client.py (httpx.MockTransport, no network, fake auth file).

  sim/.venv/bin/python teacher/test_teacher.py
"""
import asyncio
import base64
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import BudgetError, PrivacyError, Req, Teacher, TeacherError  # noqa: E402

TMP = Path(tempfile.mkdtemp())
os.environ["OPENROUTER_API_KEY"] = "test-key"


def fake_jwt(exp: float) -> str:
    b = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return f"{b({'alg': 'none'})}.{b({'exp': int(exp)})}.sig"


def write_auth(exp: float) -> Path:
    p = TMP / "auth.json"
    p.write_text(json.dumps({"tokens": {"access_token": fake_jwt(exp), "refresh_token": "r1", "account_id": "acc"}}))
    return p


def sse(*events) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


class Server:
    """Scripted fake for both providers. `script` = list of responses served in order (then the last one repeats)."""

    def __init__(self, script):
        self.script, self.calls, self.inflight, self.max_inflight = list(script), [], 0, 0

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if request.url.path == "/oauth/token":
            return httpx.Response(200, json={"access_token": fake_jwt(time.time() + 3600), "refresh_token": "r2"})
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        await asyncio.sleep(0.01)
        self.inflight -= 1
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        return item(request) if callable(item) else item


def chat_ok(text="salut", cost=0.001):
    return httpx.Response(200, json={"model": "m", "choices": [{"message": {"content": text}}],
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 3, "cost": cost}})


def gpt_ok(text="yo"):
    return httpx.Response(200, headers={"x-codex-primary-used-percent": "12"}, content=sse(
        {"type": "response.output_text.delta", "delta": text[:1]},
        {"type": "response.output_text.delta", "delta": text[1:]},
        {"type": "response.completed", "response": {"model": "gpt-6-luna", "usage": {
            "input_tokens": 20, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 2}}}}))


def mk(server, **kw):
    kw.setdefault("cache", TMP / f"c{time.monotonic_ns()}.sqlite")
    return Teacher(transport=httpx.MockTransport(server), auth_path=str(write_auth(time.time() + 3600)), **kw)


async def t_openrouter_and_cache():
    s = Server([chat_ok("bonjour")])
    t = mk(s)
    r1 = await t.ask(Req(model="x/y", provider="openrouter", user="dis bonjour"))
    r2 = await t.ask(Req(model="x/y", provider="openrouter", user="dis bonjour"))
    r3 = await t.ask(Req(model="x/y", provider="openrouter", user="dis bonjour", variant=1))
    assert r1.text == "bonjour" and not r1.cached and r2.cached and not r3.cached, (r1, r2, r3)
    assert len(s.calls) == 2 and abs(t.stats["cost_usd"] - 0.002) < 1e-9
    body = json.loads(s.calls[0].content)
    assert body["usage"] == {"include": True} and body["messages"][-1]["content"] == "dis bonjour"


async def t_chatgpt_stream():
    s = Server([gpt_ok("yo frr")])
    t = mk(s)
    r = await t.ask(Req(model="gpt-6-luna", system="sois bref", user="salut", effort="high"))
    assert r.text == "yo frr" and r.in_tok == 20 and r.reason_tok == 2, r
    assert r.quota.get("x-codex-primary-used-percent") == "12"
    req = s.calls[0]
    assert req.url.path == "/backend-api/codex/responses" and req.headers["chatgpt-account-id"] == "acc"
    body = json.loads(req.content)
    assert body["instructions"] == "sois bref" and body["reasoning"] == {"effort": "high"} and body["store"] is False


async def t_retry_429_then_ok():
    s = Server([httpx.Response(429, headers={"retry-after": "0.05"}, text="slow down"),
                httpx.Response(503, text="busy"), chat_ok("ok")])
    t = mk(s)
    r = await t.ask(Req(model="m", provider="openrouter", user="a"))
    assert r.text == "ok" and len(s.calls) == 3 and t.stats["errors"] == 2


async def t_hard_error_no_retry():
    s = Server([httpx.Response(400, text="bad model")])
    t = mk(s)
    try:
        await t.ask(Req(model="m", provider="openrouter", user="a"))
        raise AssertionError("expected error")
    except TeacherError as e:
        assert "400" in str(e) and len(s.calls) == 1


async def t_401_refresh():
    s = Server([httpx.Response(401, text="expired"), gpt_ok("re")])
    t = mk(s)
    r = await t.ask(Req(model="gpt-6-luna", user="a"))
    paths = [c.url.path for c in s.calls]
    assert r.text == "re" and paths == ["/backend-api/codex/responses", "/oauth/token", "/backend-api/codex/responses"]
    saved = json.loads((TMP / "auth.json").read_text())
    assert saved["tokens"]["refresh_token"] == "r2" and (TMP / "auth.json").stat().st_mode & 0o777 == 0o600


async def t_expired_token_refreshed_first():
    s = Server([gpt_ok()])
    t = Teacher(transport=httpx.MockTransport(s), auth_path=str(write_auth(time.time() + 10)), cache=None)
    await t.ask(Req(model="gpt-6-luna", user="a"))
    assert [c.url.path for c in s.calls][0] == "/oauth/token"


async def t_json_schema_and_bad_json_retry():
    s = Server([chat_ok("pas du json"), chat_ok('```json\n{"a": 1}\n```')])
    t = mk(s)
    r = await t.ask(Req(model="m", provider="openrouter", user="a", schema={"type": "object"}))
    assert r.json == {"a": 1} and len(s.calls) == 2
    assert abs(t.stats["cost_usd"] - 0.002) < 1e-9  # failed answer still counted


async def t_privacy():
    t = mk(Server([chat_ok()]))
    for bad in ["mail moi a a.b@gmail.com", "tp ZeiK_0", "voir /root/m2x"]:
        try:
            await t.ask(Req(model="m", provider="openrouter", user=bad))
            raise AssertionError(bad)
        except PrivacyError:
            pass


async def t_budget():
    s = Server([chat_ok(cost=0.6)])
    t = mk(s, budget_usd=1.0)
    await t.ask(Req(model="m", provider="openrouter", user="1"))
    await t.ask(Req(model="m", provider="openrouter", user="2"))
    try:
        await t.ask(Req(model="m", provider="openrouter", user="3"))
        raise AssertionError("budget")
    except BudgetError:
        pass
    r = await t.ask(Req(model="m", provider="openrouter", user="1"))  # cached answers stay free
    assert r.cached


async def t_concurrency():
    s = Server([chat_ok()])
    t = mk(s, concurrency={"openrouter": 3})
    res = await t.ask_many([Req(model="m", provider="openrouter", user=str(i)) for i in range(20)])
    assert all(r.text == "salut" for r in res) and s.max_inflight == 3, s.max_inflight


async def t_stream_error_event():
    s = Server([httpx.Response(200, content=sse({"type": "response.failed", "response": {
        "error": {"code": "invalid_prompt", "message": "nope"}}}))])
    t = mk(s)
    try:
        await t.ask(Req(model="gpt-6-luna", user="a"))
        raise AssertionError("expected")
    except TeacherError as e:
        assert "invalid_prompt" in str(e)


async def main():
    tests = [v for k, v in globals().items() if k.startswith("t_")]
    ok = 0
    for f in tests:
        try:
            await f()
            ok += 1
            print("ok  ", f.__name__)
        except Exception as e:
            print("FAIL", f.__name__, type(e).__name__, e)
    print(f"{ok}/{len(tests)} passed")
    sys.exit(0 if ok == len(tests) else 1)


if __name__ == "__main__":
    asyncio.run(main())
