"""AI Scientific Discovery Engine
=================================
Multi-agent system using deepagents SDK for deep research, mathematical
modeling, physics analysis, and novel scientific theory generation.

Backend: LocalShellBackend — agents get real filesystem (read/write/edit/ls/grep)
         and the `execute` tool to run Python/shell to prove experiments.
"""

import json
import os
import re
import sys
import textwrap
from datetime import datetime
from typing import Literal

from dotenv import load_dotenv
from langchain.messages import AIMessageChunk
from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from prompts.research_prompt import RESEARCHER_PROMPT
from prompts.theorist_prompt import THEORIST_PROMPT
from prompts.coordinator_prompt import COORDINATOR_PROMPT
from prompts.scientists import (
    IBN_AL_HAYTHAM_PROMPT,
    AL_KHWARIZMI_PROMPT,
    IBN_SINA_PROMPT,
    ARCHIMEDES_PROMPT,
    PYTHAGORAS_PROMPT,
    NEWTON_PROMPT,
    FARADAY_PROMPT,
    DARWIN_PROMPT,
    TESLA_PROMPT,
    EINSTEIN_PROMPT,
    CURIE_PROMPT,
    HAWKING_PROMPT,
)

load_dotenv()

MODEL      = os.environ.get("MODEL", "ollama:minimax-m2.7:cloud")
REPORT_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Terminal Width ────────────────────────────────────────────────────────────
try:
    TERM_W = min(os.get_terminal_size().columns, 100)
except OSError:
    TERM_W = 100


# ─── ANSI Colors ──────────────────────────────────────────────────────────────
class C:
    RST  = "\033[0m"
    BLD  = "\033[1m"
    DIM  = "\033[2m"
    ITL  = "\033[3m"
    UND  = "\033[4m"
    CYN  = "\033[36m"
    BCYN = "\033[96m"
    GRN  = "\033[32m"
    BGRN = "\033[92m"
    YLW  = "\033[33m"
    BYLW = "\033[93m"
    MAG  = "\033[35m"
    BMAG = "\033[95m"
    BLU  = "\033[34m"
    BBLU = "\033[94m"
    RED  = "\033[31m"
    BRED = "\033[91m"
    WHT  = "\033[37m"
    BWHT = "\033[97m"
    BG_DK   = "\033[48;5;235m"
    BG_TOOL = "\033[48;5;234m"


AGENT_STYLE: dict[str, tuple[str, str, str]] = {
    "main":            (C.CYN,  C.BCYN, "🧠  Coordinator"),
    "deep-researcher": (C.GRN,  C.BGRN, "🔬  Researcher"),
    "theorist":        (C.BLU,  C.BBLU, "💡  Theorist"),
    "ibn-al-haytham":  (C.YLW,  C.BYLW, "👁️   Ibn al-Haytham"),
    "al-khwarizmi":    (C.MAG,  C.BMAG, "🧮  Al-Khwarizmi"),
    "ibn-sina":        (C.CYN,  C.BCYN, "🌿  Ibn Sina"),
    "archimedes":      (C.WHT,  C.BWHT, "⚙️   Archimedes"),
    "pythagoras":      (C.RED,  C.BRED, "📐  Pythagoras"),
    "newton":          (C.BLU,  C.BBLU, "🍎  Newton"),
    "faraday":         (C.GRN,  C.BGRN, "🧲  Faraday"),
    "darwin":          (C.YLW,  C.BYLW, "🐢  Darwin"),
    "tesla":           (C.MAG,  C.BMAG, "⚡  Tesla"),
    "einstein":        (C.CYN,  C.BCYN, "⏳  Einstein"),
    "curie":           (C.WHT,  C.BWHT, "☢️   Curie"),
    "hawking":         (C.RED,  C.BRED, "🌌  Hawking"),
}

# Built-in filesystem + execute tools the SDK provides via LocalShellBackend
BUILTIN_TOOLS = {
    "write_file", "read_file", "edit_file", "ls", "glob", "grep", "execute",
    "write_todos", "task",
}


# ─── Markdown Renderer ────────────────────────────────────────────────────────

def render_markdown(text: str, accent: str = C.BCYN) -> str:
    """Convert markdown to styled terminal output."""
    lines = text.split("\n")
    out: list[str] = []
    in_code = False
    in_table = False

    for line in lines:
        if line.strip().startswith("```"):
            if not in_code:
                lang = line.strip()[3:].strip() or "code"
                out.append(f"\n{C.BG_TOOL}{C.DIM}  ┌─ {lang} {'─' * (TERM_W - len(lang) - 5)}{C.RST}")
                in_code = True
            else:
                out.append(f"{C.BG_TOOL}{C.DIM}  └{'─' * (TERM_W - 3)}{C.RST}\n")
                in_code = False
            continue

        if in_code:
            out.append(f"{C.BG_TOOL}{C.DIM}  │ {C.WHT}{line}{C.RST}")
            continue

        if line.startswith("|"):
            if not in_table:
                in_table = True
                out.append("")
            if re.match(r"^\|[\s\-:]+\|", line):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            formatted = "  " + "  │  ".join(
                f"{C.BWHT}{c}{C.RST}" if i == 0 else f"{C.DIM}{c}{C.RST}"
                for i, c in enumerate(cells)
            )
            out.append(formatted)
            continue
        else:
            if in_table:
                out.append("")
            in_table = False

        if line.startswith("# "):
            title = line[2:].strip()
            bar = "═" * min(len(title) + 4, TERM_W - 2)
            out.append(f"\n{accent}{C.BLD}╔{bar}╗")
            out.append(f"║  {title}  ║")
            out.append(f"╚{bar}╝{C.RST}\n")
            continue

        if line.startswith("## "):
            title = line[3:].strip()
            out.append(f"\n{accent}{C.BLD}  ▌ {title}{C.RST}")
            out.append(f"{C.DIM}  {'─' * (TERM_W - 4)}{C.RST}")
            continue

        if line.startswith("### "):
            title = line[4:].strip()
            out.append(f"\n{accent}  ◆ {C.BLD}{title}{C.RST}")
            continue

        if line.startswith("#### "):
            title = line[5:].strip()
            out.append(f"\n{C.DIM}  ◈ {C.BLD}{title}{C.RST}")
            continue

        if re.match(r"^(-{3,}|={3,}|\*{3,})$", line.strip()):
            out.append(f"\n{C.DIM}  {'─' * (TERM_W - 4)}{C.RST}\n")
            continue

        m = re.match(r"^(\s*)([-*+])\s+(.*)", line)
        if m:
            indent = len(m.group(1))
            content = _inline_md(m.group(3))
            bullet = "•" if indent == 0 else "◦"
            out.append(f"  {'  ' * (indent // 2)}{accent}{bullet}{C.RST} {content}")
            continue

        m = re.match(r"^(\s*)(\d+)\.\s+(.*)", line)
        if m:
            indent = len(m.group(1))
            num = m.group(2)
            content = _inline_md(m.group(3))
            out.append(f"  {'  ' * (indent // 2)}{accent}{num}.{C.RST} {content}")
            continue

        if line.startswith("> "):
            out.append(f"  {C.DIM}│ {_inline_md(line[2:])}{C.RST}")
            continue

        if not line.strip():
            out.append("")
            continue

        out.append("  " + _inline_md(line))

    return "\n".join(out)


def _inline_md(text: str) -> str:
    """Apply inline markdown formatting: bold, italic, code, links, LaTeX."""
    text = re.sub(r"\*\*\*(.*?)\*\*\*", rf"{C.BLD}{C.ITL}\1{C.RST}", text)
    text = re.sub(r"\*\*(.*?)\*\*", rf"{C.BLD}\1{C.RST}", text)
    text = re.sub(r"\*(.*?)\*", rf"{C.ITL}\1{C.RST}", text)
    text = re.sub(r"`([^`]+)`", rf"{C.BG_TOOL}{C.YLW} \1 {C.RST}", text)
    text = re.sub(r"\$([^$]+)\$", rf"{C.BMAG}{C.ITL}$\1${C.RST}", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", rf"{C.BBLU}{C.UND}\1{C.RST}", text)
    return text


# ─── Todo Panel ───────────────────────────────────────────────────────────────

def _render_todos(todos: list[dict]) -> None:
    w = min(TERM_W - 4, 72)
    status_icon = {
        "in_progress": f"{C.YLW}◉{C.RST}",
        "completed":   f"{C.GRN}✔{C.RST}",
        "pending":     f"{C.DIM}○{C.RST}",
        "cancelled":   f"{C.RED}✖{C.RST}",
    }
    print(f"\n{C.DIM}  ┌─ 📋 Todo List {'─' * (w - 14)}┐{C.RST}")
    for item in todos:
        icon = status_icon.get(item.get("status", "pending"), f"{C.DIM}○{C.RST}")
        content = item.get("content", "")
        wrapped = textwrap.wrap(content, w - 6)
        first = wrapped[0] if wrapped else content
        print(f"{C.DIM}  │{C.RST}  {icon}  {first}")
        for cont in wrapped[1:]:
            print(f"{C.DIM}  │{C.RST}       {C.DIM}{cont}{C.RST}")
    print(f"{C.DIM}  └{'─' * w}┘{C.RST}\n")


# ─── Tool Call / Result Display ───────────────────────────────────────────────

def _render_tool_call(name: str, args: dict, agent_color: str) -> None:
    if name in ("write_todos", "task"):
        return

    arg_preview = _tool_args_preview(name, args)
    print(f"  {agent_color}⚙{C.RST}  {C.BLD}{name}{C.RST}{C.DIM}({arg_preview}){C.RST}")


def _tool_args_preview(name: str, args: dict) -> str:
    if name == "internet_search":
        q = args.get("query", "")
        return f'"{q[:60]}{"…" if len(q) > 60 else ""}"'
    if name == "python_calculator":
        expr = args.get("expression", "")
        return f'"{expr[:60]}{"…" if len(expr) > 60 else ""}"'
    if name in ("write_file", "read_file", "edit_file"):
        path = args.get("path", args.get("file_path", "?"))
        return f'"{path}"'
    if name == "execute":
        cmd = args.get("command", args.get("cmd", ""))
        return f'"{cmd[:70]}{"…" if len(cmd) > 70 else ""}"'
    if name == "ls":
        return f'"{args.get("path", "/")}"'
    if name == "grep":
        return f'"{args.get("pattern", "")[:50]}"'
    parts = []
    for k, v in list(args.items())[:2]:
        parts.append(f"{k}={str(v)[:40]!r}")
    return ", ".join(parts)


def _render_tool_result(name: str, content: str, agent_color: str) -> None:
    if name == "write_todos":
        return

    if name == "internet_search":
        try:
            data = json.loads(content) if isinstance(content, str) else content
            results = data.get("results", []) if isinstance(data, dict) else []
            if results:
                print(f"  {C.DIM}  ↳  Found {len(results)} results: "
                      f"{', '.join(r.get('title','')[:30] for r in results[:3])}{C.RST}")
            else:
                print(f"  {C.DIM}  ↳  Search complete (no results){C.RST}")
        except Exception:
            print(f"  {C.DIM}  ↳  Search complete{C.RST}")
        return

    if name == "python_calculator":
        result = content.strip()
        if result.startswith("Error:"):
            print(f"  {C.RED}  ↳  Calc error: {result[6:].strip()}{C.RST}")
        else:
            print(f"  {agent_color}  ↳  = {C.BLD}{result[:80]}{C.RST}")
        return

    if name == "execute":
        lines = content.strip().split("\n")
        print(f"  {C.BGRN}  ↳  Executed — {len(lines)} lines output{C.RST}")
        # Show first 5 relevant lines
        for ln in lines[:5]:
            print(f"  {C.DIM}     {ln[:TERM_W - 10]}{C.RST}")
        if len(lines) > 5:
            print(f"  {C.DIM}     … ({len(lines) - 5} more lines){C.RST}")
        return

    if name == "write_file":
        # SDK writes to real disk via LocalShellBackend — just confirm
        path = content.strip() if len(content) < 200 else ""
        try:
            d = json.loads(content)
            path = d.get("path", d.get("file_path", ""))
        except Exception:
            pass
        label = os.path.basename(path) if path else "file"
        print(f"  {C.GRN}  ↳  📄 Written: {label}{C.RST}")
        return

    if name == "edit_file":
        print(f"  {C.YLW}  ↳  ✏️  File edited{C.RST}")
        return

    if name == "read_file":
        lines = content.strip().split("\n")
        print(f"  {C.DIM}  ↳  📖 Read {len(lines)} lines{C.RST}")
        return

    if name == "ls":
        entries = content.strip().split("\n")
        print(f"  {C.DIM}  ↳  📁 {len(entries)} entries{C.RST}")
        return

    if name == "grep":
        matches = content.strip().split("\n")
        print(f"  {C.DIM}  ↳  🔍 {len(matches)} matches{C.RST}")
        return

    if name == "task":
        return

    preview = str(content).strip()[:120].replace("\n", " ")
    print(f"  {C.DIM}  ↳  {preview}{'…' if len(str(content)) > 120 else ''}{C.RST}")


# ─── Agent Section Header / Footer ───────────────────────────────────────────

def _agent_header(lbl: str, bright: str) -> None:
    bar_l = (TERM_W - len(lbl) - 6) // 2
    bar_r = TERM_W - len(lbl) - 6 - bar_l
    print(f"\n{bright}{C.BLD}╭{'─' * bar_l} {lbl} {'─' * bar_r}╮{C.RST}")


def _agent_footer() -> None:
    print(f"{C.DIM}╰{'─' * (TERM_W - 2)}╯{C.RST}")


# ─── Custom Tools ─────────────────────────────────────────────────────────────

from tavily import TavilyClient

_tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """Search the internet for scientific papers, research, data, and information."""
    return _tavily.search(
        query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )


def python_calculator(expression: str) -> str:
    """Evaluate mathematical expressions using SymPy symbolic computation.

    Supports arithmetic, algebra, calculus, linear algebra, differential equations.

    Examples:
        "diff(x**3 + 2*x, x)"            → 3*x**2 + 2
        "integrate(sin(x), x)"            → -cos(x)
        "solve(x**2 - 4, x)"             → [-2, 2]
        "series(exp(x), x, 0, 5)"        → Taylor series
        "limit(sin(x)/x, x, 0)"          → 1
        "summation(1/n**2, (n, 1, oo))"  → pi**2/6
        "Matrix([[1,2],[3,4]]).det()"     → -2
    """
    from sympy import (
        symbols, sqrt, pi, E, I, oo,
        sin, cos, tan, asin, acos, atan, sinh, cosh, tanh,
        exp, log, ln, Abs, factorial, binomial, gamma,
        diff, integrate, limit, series, summation, product,
        solve, dsolve, simplify, expand, factor, collect,
        Matrix, Rational, Eq, Function,
    )
    x, y, z, t, n, k, m, r, theta, phi = symbols("x y z t n k m r theta phi")
    ns = {
        "__builtins__": {},
        "x": x, "y": y, "z": z, "t": t, "n": n, "k": k, "m": m,
        "r": r, "theta": theta, "phi": phi, "f": Function("f"),
        "sqrt": sqrt, "pi": pi, "E": E, "I": I, "oo": oo,
        "sin": sin, "cos": cos, "tan": tan,
        "asin": asin, "acos": acos, "atan": atan,
        "sinh": sinh, "cosh": cosh, "tanh": tanh,
        "exp": exp, "log": log, "ln": ln, "Abs": Abs,
        "factorial": factorial, "binomial": binomial, "gamma": gamma,
        "diff": diff, "integrate": integrate, "limit": limit,
        "series": series, "summation": summation, "product": product,
        "solve": solve, "dsolve": dsolve,
        "simplify": simplify, "expand": expand, "factor": factor,
        "collect": collect, "Matrix": Matrix, "Rational": Rational,
        "Eq": Eq, "Function": Function, "symbols": symbols,
    }
    try:
        result = eval(expression, ns)
        return str(result)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


# ─── Backend — LocalShellBackend ─────────────────────────────────────────────
# Agents get: read_file, write_file, edit_file, ls, glob, grep, execute
# All operations happen on real disk under REPORT_DIR as root.

_backend = LocalShellBackend(
    root_dir=REPORT_DIR,
    virtual_mode=True,
    env={
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": REPORT_DIR,
    },
    inherit_env=True,
)


# ─── Agent Assembly ───────────────────────────────────────────────────────────

_shared_tools = [internet_search, python_calculator]

scientist_subagents = [
    {
        "name": "deep-researcher",
        "description": "Exhaustive literature review. Delegate FIRST.",
        "system_prompt": RESEARCHER_PROMPT,
        "tools": [internet_search],
    },
    {
        "name": "ibn-al-haytham",
        "description": "Optics, Scientific Method. Demands experimental proof.",
        "system_prompt": IBN_AL_HAYTHAM_PROMPT,
        "tools": [internet_search, python_calculator],
    },
    {
        "name": "al-khwarizmi",
        "description": "Algebra, Algorithms. Reduces problems to step-by-step logic.",
        "system_prompt": AL_KHWARIZMI_PROMPT,
        "tools": [python_calculator],
    },
    {
        "name": "ibn-sina",
        "description": "Medicine, Philosophy. Synthesizes into holistic systems.",
        "system_prompt": IBN_SINA_PROMPT,
        "tools": [internet_search],
    },
    {
        "name": "archimedes",
        "description": "Geometry, Mechanics. Uses physical intuition for proofs.",
        "system_prompt": ARCHIMEDES_PROMPT,
        "tools": [python_calculator],
    },
    {
        "name": "pythagoras",
        "description": "Number theory, Harmony. Sees universe through pure numbers.",
        "system_prompt": PYTHAGORAS_PROMPT,
        "tools": [python_calculator],
    },
    {
        "name": "newton",
        "description": "Calculus, Mechanics. Builds from axioms to universal laws.",
        "system_prompt": NEWTON_PROMPT,
        "tools": [python_calculator],
    },
    {
        "name": "faraday",
        "description": "Electromagnetism, Fields. Visualizes invisible forces.",
        "system_prompt": FARADAY_PROMPT,
        "tools": [internet_search],
    },
    {
        "name": "darwin",
        "description": "Biology, Evolution. Pattern recognizer for selection pressure.",
        "system_prompt": DARWIN_PROMPT,
        "tools": [internet_search],
    },
    {
        "name": "tesla",
        "description": "Inventing, Electrical. Jumps straight to applications.",
        "system_prompt": TESLA_PROMPT,
        "tools": [python_calculator],
    },
    {
        "name": "einstein",
        "description": "Relativity, Quantum. Thought experiments.",
        "system_prompt": EINSTEIN_PROMPT,
        "tools": [python_calculator],
    },
    {
        "name": "curie",
        "description": "Chemistry, Radioactivity. Rigorous experimentation.",
        "system_prompt": CURIE_PROMPT,
        "tools": [internet_search, python_calculator],
    },
    {
        "name": "hawking",
        "description": "Cosmology, Black holes. Limits of the universe.",
        "system_prompt": HAWKING_PROMPT,
        "tools": [python_calculator],
    },
    {
        "name": "theorist",
        "description": "Synthesizes all findings into novel theories. Delegate LAST.",
        "system_prompt": THEORIST_PROMPT,
        "tools": [],
    },
]

agent = create_deep_agent(
    model=MODEL,
    tools=[internet_search],
    system_prompt=COORDINATOR_PROMPT,
    subagents=scientist_subagents,
    backend=_backend,
)


# ─── Streaming Engine ─────────────────────────────────────────────────────────

def run_scientific_team(task: str) -> str:
    pending_names: list[str]      = []
    pregel_map:    dict[str, str] = {}
    tool_call_buf: dict[str, dict] = {}
    last_source    = ""
    section_open   = False
    mid_line       = False
    agent_text_buf: dict[str, str] = {}
    final_report   = ""

    # ── Banner ─────────────────────────────────────────────────────────────────
    print(f"\n{C.BCYN}{C.BLD}╔{'═' * (TERM_W - 2)}╗")
    print(f"║  🧪  AI Scientific Discovery Engine{' ' * (TERM_W - 38)}║")
    print(f"║  🤖  Model : {MODEL:<{TERM_W - 15}}║")
    print(f"║  💾  Backend: LocalShellBackend → {REPORT_DIR:<{TERM_W - 37}}║")
    print(f"╚{'═' * (TERM_W - 2)}╝{C.RST}")

    wrapped_task = textwrap.wrap(task, TERM_W - 8)
    print(f"\n{C.DIM}  ╭─ 🔭 Research Task {'─' * (TERM_W - 22)}╮")
    for line in wrapped_task:
        print(f"  │  {line:<{TERM_W - 6}}│")
    print(f"  ╰{'─' * (TERM_W - 4)}╯{C.RST}\n")

    def _flush_mid():
        nonlocal mid_line
        if mid_line:
            print()
            mid_line = False

    def _close_section():
        nonlocal section_open
        if section_open:
            _flush_mid()
            _agent_footer()
            section_open = False

    def _open_section(src: str):
        nonlocal last_source, section_open
        _close_section()
        _, bright, lbl = AGENT_STYLE.get(src, (C.DIM, C.DIM, f"🔧 {src}"))
        _agent_header(lbl, bright)
        last_source  = src
        section_open = True

    # ── Main stream loop ───────────────────────────────────────────────────────
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": task}]},
        stream_mode=["messages", "updates"],
        subgraphs=True,
        version="v2",
    ):
        ns     = chunk["ns"]
        is_sub = any(s.startswith("tools:") for s in ns)

        pregel_id = None
        if is_sub:
            pregel_id = next(
                (s.split(":")[1] for s in ns if s.startswith("tools:")), None
            )
            if pregel_id and pregel_id not in pregel_map and pending_names:
                pregel_map[pregel_id] = pending_names.pop(0)

        source = pregel_map.get(pregel_id, "main") if pregel_id else "main"
        clr, bright, _ = AGENT_STYLE.get(source, (C.DIM, C.DIM, f"🔧 {source}"))

        # ── UPDATE events ──────────────────────────────────────────────────────
        if chunk["type"] == "updates":
            for node, data in chunk["data"].items():

                if not is_sub and node == "model_request":
                    for msg in data.get("messages", []):
                        for tc in getattr(msg, "tool_calls", []):
                            if tc["name"] == "task":
                                pending_names.append(
                                    tc["args"].get("subagent_type", "unknown")
                                )

                if node == "tools":
                    for msg in data.get("messages", []):
                        if getattr(msg, "type", None) == "tool":
                            _flush_mid()
                            if msg.name == "write_todos":
                                try:
                                    payload = (
                                        json.loads(msg.content)
                                        if isinstance(msg.content, str)
                                        else msg.content
                                    )
                                    todos = (
                                        payload
                                        if isinstance(payload, list)
                                        else payload.get("todos", [])
                                    )
                                    _render_todos(todos)
                                except Exception:
                                    pass
                            elif msg.name == "task":
                                print(f"\n{C.GRN}  ✅  Subagent response received{C.RST}")
                            else:
                                _render_tool_result(msg.name, str(msg.content), clr)

        # ── MESSAGE streaming events ───────────────────────────────────────────
        elif chunk["type"] == "messages":
            token, _ = chunk["data"]

            if isinstance(token, AIMessageChunk) and token.tool_call_chunks:
                for tc in token.tool_call_chunks:
                    tid = tc.get("id") or tc.get("index", "0")
                    if tid not in tool_call_buf:
                        tool_call_buf[tid] = {"name": "", "args": ""}
                    if tc.get("name"):
                        tool_call_buf[tid]["name"] = tc["name"]
                    tool_call_buf[tid]["args"] += tc.get("args", "")

                    name = tool_call_buf[tid]["name"]
                    if name and name not in ("write_todos",) and tc.get("name"):
                        _flush_mid()
                        if source != last_source or not section_open:
                            _open_section(source)
                        try:
                            args = json.loads(tool_call_buf[tid]["args"])
                        except Exception:
                            args = {}
                        _render_tool_call(name, args, clr)
                continue

            if getattr(token, "type", None) == "tool":
                _flush_mid()
                if token.name not in ("write_todos", "task"):
                    _render_tool_result(token.name, str(token.content), clr)
                continue

            if isinstance(token, AIMessageChunk) and token.content and not token.tool_call_chunks:
                text = ""
                if isinstance(token.content, str):
                    text = token.content
                elif isinstance(token.content, list):
                    for block in token.content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text += block.get("text", "")

                if not text:
                    continue

                if source != last_source or not section_open:
                    _open_section(source)

                buf_key = source
                agent_text_buf.setdefault(buf_key, "")
                agent_text_buf[buf_key] += text

                while "\n" in agent_text_buf[buf_key]:
                    line, agent_text_buf[buf_key] = agent_text_buf[buf_key].split("\n", 1)
                    print(render_markdown(line, bright))
                    mid_line = False

                if agent_text_buf[buf_key]:
                    print(agent_text_buf[buf_key], end="", flush=True)
                    mid_line = True
                    agent_text_buf[buf_key] = ""

                if source == "main":
                    final_report += text

    # Flush remaining buffered text
    for src, buf in agent_text_buf.items():
        if buf.strip():
            _, bright, _ = AGENT_STYLE.get(src, (C.DIM, C.DIM, ""))
            print(render_markdown(buf, bright))

    _close_section()

    # ── Save consolidated report ──────────────────────────────────────────────
    if final_report.strip():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename  = f"discovery_report_{timestamp}.md"
        filepath  = os.path.join(REPORT_DIR, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(final_report.strip())

        w = TERM_W - 2
        print(f"\n{C.BGRN}{C.BLD}╔{'═' * w}╗")
        print(f"║  📄  Report saved → {filename:<{w - 20}}║")
        print(f"║  📁  Path  → {filepath:<{w - 12}}║")
        print(f"╚{'═' * w}╝{C.RST}\n")

    return final_report


if __name__ == "__main__":
    if len(sys.argv) > 1:
        research_task = " ".join(sys.argv[1:])
    else:
        print(f"\n{C.BCYN}{C.BLD}  🔭  Enter your scientific research task:{C.RST}")
        research_task = input(f"  {C.DIM}>{C.RST} ").strip()

    if not research_task:
        print(f"{C.RED}  No task provided.{C.RST}")
        sys.exit(1)

    run_scientific_team(research_task)