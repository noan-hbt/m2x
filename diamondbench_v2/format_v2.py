"""Canonical 1.21.11 `<world>` header and `<mem v=1>` formatting helpers for DiamondBench v2.

Matches `datagen/omni_sim_scale.py` and `executor/live_bot_runner.py` exactly,
while leaving the frozen `diamondbench_v1/` package untouched.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lumen.mem_schema import build_mem_state_from_executor, render_mem_block  # noqa: E402

_OLD_PLAYERS_RE = re.compile(r"session serveur \(([^)]+)\s+en ligne\)")
_OLD_HOME_RE = re.compile(r"base @home \((-?\d+,-?\d+,-?\d+)\)")
_OLD_REPERES_RE = re.compile(r"^reperes\s*:\s*(.+)$")


def format_world_header(
    *,
    mode: str = "coop",
    dim: str = "overworld",
    biome: str = "plains",
    structure: str = "none",
    online: Sequence[str] = (),
    owner: str = "",
    protected: str = "none",
    extra_lines: Sequence[str] = (),
) -> str:
    """Emit the exact canonical 1.21.11 `<world>` block used by Phase B v2 and live runner."""
    online_list = [p.strip() for p in online if p and p.strip()]
    if not owner and online_list:
        owner = online_list[0]
    if not owner:
        owner = "Maax"
    if not online_list:
        online_list = [owner]
    prot = f" ; protected={protected}" if protected and protected != "none" else ""
    lines = [
        "<world>",
        (
            f"mode={mode} ; dim={dim} ; biome={biome} ; structure={structure} ; "
            f"mc=1.21.11 ; online={', '.join(online_list)} ; owner={owner}{prot}"
        ),
    ]
    for extra in extra_lines:
        if extra and extra.strip():
            lines.append(extra.strip())
    lines.append("</world>")
    return "\n".join(lines)


def format_mem_block(world, *, max_tokens: int = 220, places: Sequence[tuple] = ()) -> str:
    """Render a deterministic `<mem v=1 ...>` block from the real Rust `World` state."""
    st = dict(world.state())
    if places:
        existing = list(st.get("places") or [])
        seen = {str(p[0]) for p in existing if isinstance(p, (list, tuple)) and p}
        for name, pos in places:
            if name not in seen:
                existing.append([name, list(pos)])
        st["places"] = existing
    ms = build_mem_state_from_executor(st, now=float(st.get("t", 0)))
    return render_mem_block(ms, max_tokens=max_tokens)


def parse_legacy_world_block(block_lines: Sequence[str]) -> dict:
    """Extract online players, owner, and extra constraint lines from a v1 `<world>` block."""
    online: List[str] = []
    extra: List[str] = []
    for raw in block_lines:
        line = raw.strip()
        if not line or line in ("<world>", "</world>"):
            continue
        m_pl = _OLD_PLAYERS_RE.search(line)
        if m_pl:
            online = [p.strip() for p in m_pl.group(1).split(",") if p.strip()]
            m_rep = _OLD_HOME_RE.search(line)
            if m_rep:
                extra.append(f"home=({m_rep.group(1)})")
            continue
        m_rp = _OLD_REPERES_RE.match(line)
        if m_rp:
            extra.append(f"places={m_rp.group(1).strip()}")
            continue
        extra.append(line)
    return {"online": online, "extra": extra}


def reformat_stream_v1_to_v2(
    stream: Iterable[str],
    world=None,
    *,
    with_mem: bool = False,
    dim: str = "overworld",
    biome: str = "plains",
    structure: str = "none",
    mode: Optional[str] = None,
    protected: str = "none",
) -> List[str]:
    """Replace any legacy v1 `<world>...</world>` header with the canonical 1.21.11 v2 header.

    Optionally injects `<mem v=1 ...>` immediately before the first `<obs>` block.
    Preserves all `<obs>`, `<chat>`, `<act>`, `<res>`, `<ev>`, `<meta>` lines verbatim.
    """
    raw_lines = [line for chunk in stream for line in str(chunk).split("\n")]
    out: List[str] = []
    i = 0
    header_done = False
    while i < len(raw_lines):
        if not header_done and raw_lines[i].strip() == "<world>":
            block = [raw_lines[i]]
            i += 1
            while i < len(raw_lines):
                block.append(raw_lines[i])
                if raw_lines[i].strip() == "</world>":
                    i += 1
                    break
                i += 1
            info = parse_legacy_world_block(block)
            online = info["online"] or ["Maax"]
            eff_mode = mode or ("coop" if len(online) >= 1 and online != ["Maax"] else "solo")
            out.append(
                format_world_header(
                    mode=eff_mode,
                    dim=dim,
                    biome=biome,
                    structure=structure,
                    online=online,
                    owner=online[0],
                    protected=protected,
                    extra_lines=info["extra"],
                )
            )
            header_done = True
            continue
        out.append(raw_lines[i])
        i += 1

    if not header_done:
        eff_mode = mode or "coop"
        out.insert(
            0,
            format_world_header(
                mode=eff_mode, dim=dim, biome=biome, structure=structure,
                online=["Maax"], owner="Maax", protected=protected,
            ),
        )

    if with_mem and world is not None:
        has_mem = any(line.lstrip().startswith("<mem v=") for line in out)
        if not has_mem:
            mem_blk = format_mem_block(world)
            obs_idx = next((idx for idx, line in enumerate(out) if line.strip().startswith("<obs>")), None)
            if obs_idx is not None:
                out.insert(obs_idx, mem_blk)
            else:
                out.insert(1, mem_blk)

    return out


def wrap_v1_scenario_as_v2(sc, *, with_mem: bool = False):
    """Return a cloned `Scenario` whose `setup(w)` emits canonical v2 `<world>` (+ optional `<mem v=1>`)."""
    from dataclasses import replace

    orig_setup = sc.setup

    def v2_setup(w):
        meta = dict(orig_setup(w))
        meta["init_stream"] = reformat_stream_v1_to_v2(
            meta["init_stream"], w, with_mem=with_mem,
        )
        meta["v2_track"] = "core"
        return meta

    return replace(sc, setup=v2_setup)
