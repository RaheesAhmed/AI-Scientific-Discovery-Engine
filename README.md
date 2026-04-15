# 🧪 AI Scientific Discovery Engine

> A multi-agent AI system that conducts autonomous deep research, derives mathematical models, performs physics analysis, and synthesizes **novel scientific theories** — powered by the [deepagents](https://github.com/langchain-ai/deepagents) SDK.

---

## 🌟 What It Does

You give it a scientific question. The AI team does the rest:

1. **🔬 Deep Researcher** — Scours the internet for papers, experiments, and data
2. **📐 Mathematician** — Derives equations, builds models, computes with SymPy
3. **⚛️ Physicist** — Applies physical laws, dimensional analysis, thought experiments
4. **💡 Theorist** — Synthesizes everything into **novel theories, hypotheses, and predictions**

The final output is a structured **Markdown discovery report** saved to disk.

---

## 🏗️ Architecture

```
User Input: Research Question
        │
        ▼
  ┌─────────────────┐
  │  🧠 Coordinator  │  ← Orchestrates the team, writes todos, delegates tasks
  └────────┬────────┘
           │
     ┌─────┼─────────────────────┐
     ▼     ▼                     ▼                     ▼
  🔬 Deep  📐 Mathematician   ⚛️ Physicist          💡 Theorist
  Researcher  (SymPy calc)   (Physics analysis)   (Novel synthesis)
  (Web search)
     │           │                 │                     │
     └───────────┴─────────────────┴─────────────────────┘
                                   │
                                   ▼
                     📄 discovery_report_<timestamp>.md
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env`:

```env
TAVILY_API_KEY=your_tavily_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here   # if using cloud models
```

Get a free Tavily key at [tavily.com](https://tavily.com) — used for web search.

### 3. Run

```bash
# Interactive mode
uv run main.py

# Direct query
uv run main.py "Why does time flow in one direction? Derive a mathematical framework."
```

---

## 🤖 Model Switching

Switch any model at runtime via environment variable — **no code changes needed**:

```bash
# Default (MiniMax via Ollama cloud)
uv run main.py

# OpenAI
MODEL=openai:gpt-4o uv run main.py

# Anthropic
MODEL=anthropic:claude-sonnet-4-6 uv run main.py

# Google
MODEL=google_genai:gemini-3-flash-preview uv run main.py

# Local Ollama
MODEL=ollama:qwen3 uv run main.py

# OpenRouter (use OPENROUTER_API_KEY)
MODEL=openrouter:meta-llama/llama-3.3-70b-instruct uv run main.py
```

Supports any [LangChain chat model](https://python.langchain.com/docs/integrations/chat/) with tool calling.

---

## 📁 Project Structure

```
engineers/
├── main.py                  # Entry point + streaming engine + UI
├── coordinator_prompt.py    # System prompt for the supervisor agent
├── research_prompt.py       # System prompt for the Deep Researcher
├── mathematician_prompt.py  # System prompt for the Mathematician
├── physicist_prompt.py      # System prompt for the Physicist
├── theorist_prompt.py       # System prompt for the Theorist
├── pyproject.toml           # Dependencies
├── .env                     # API keys (not committed)
└── discovery_report_*.md    # Generated reports (auto-saved)
```

---

## 🛠️ Tools Available

| Tool | Used By | Purpose |
|------|---------|---------|
| `internet_search` | Coordinator, Researcher | Tavily web search for papers and data |
| `python_calculator` | Mathematician, Physicist | SymPy symbolic math & numerical computation |

### `python_calculator` examples

```python
# Calculus
"diff(x**3 + 2*x, x)"           # → 3*x**2 + 2
"integrate(sin(x), x)"           # → -cos(x)
"limit(sin(x)/x, x, 0)"         # → 1

# Algebra
"solve(x**2 - 4, x)"            # → [-2, 2]
"factor(x**3 - x)"              # → x*(x - 1)*(x + 1)

# Series
"series(exp(x), x, 0, 5)"       # → Taylor series

# Statistics
"summation(1/n**2, (n, 1, oo))" # → pi**2/6

# Linear algebra
"Matrix([[1, 2], [3, 4]]).det()" # → -2
```

---

## 📊 Terminal UI

The streaming output features a rich terminal UI:

- **Agent section headers** — each agent gets a clearly labeled section
- **Todo panel** — live todo list with ✔ / ◉ / ○ status icons
- **Tool calls** — clean `⚙ tool_name("args preview")` format
- **Tool results** — smart formatting per tool (search summaries, calc results)
- **Markdown rendering** — headers, tables, code blocks, bold, equations all rendered inline
- **Virtual file interception** — agent `write_file` calls are saved to the project directory

---

## 📄 Sample Output

The system generates structured discovery reports like:

```markdown
# Scientific Discovery Report: Unified Efficiency Amplification Theory

## Executive Summary
Novel unified theory explaining why QLoRA + Flash Attention + Gradient
Checkpointing combine multiplicatively (not additively), achieving 13x
memory reduction for 7B model training on a 10GB consumer GPU.

## Novel Theory
**Efficiency Amplification Principle (EAP)**: Techniques targeting
orthogonal memory components produce multiplicative reduction...

## Predictions
- Combined reduction: 68.3GB → 5.2GB (13.1x)
- Optimal checkpoint frequency: c* = √L ≈ 6 for 32-layer transformer
...
```

---

## 🧪 Example Research Prompts

**Frontier science (maximum stress test):**
```
Dark energy constitutes 68% of the universe but has no accepted physical
explanation. Apply renormalization group theory to vacuum energy and propose
a novel modification to general relativity that resolves both the cosmological
constant problem and the Hubble tension. Derive testable predictions.
```

**Cross-disciplinary (hard):**
```
The origin of biological homochirality — why all life uses L-amino acids
and D-sugars — is unsolved. Propose a novel physical mechanism using weak
nuclear force parity violation and quantum tunneling rates. Derive the
mathematical probability differential and predict a falsifiable measurement.
```

**Applied ML (medium):**
```
What are the theoretical limits of transformer scaling? Derive new scaling
laws that account for attention complexity, data quality, and hardware
constraints. Predict when we hit diminishing returns.
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `deepagents` | Multi-agent orchestration framework |
| `langchain` | LLM abstractions and tool calling |
| `langchain-ollama` | Ollama model integration |
| `tavily-python` | Web search API |
| `sympy` | Symbolic mathematics engine |
| `python-dotenv` | Environment variable management |

---

## 🔑 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `TAVILY_API_KEY` | ✅ Yes | Web search (get free at tavily.com) |
| `OPENROUTER_API_KEY` | Optional | For OpenRouter cloud models |
| `MODEL` | Optional | Override default model (default: `ollama:minimax-m2.7:cloud`) |

---

## 📝 License

MIT
