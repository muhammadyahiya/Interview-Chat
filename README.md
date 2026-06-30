# 🤖 Interview Chatbot — LangChain + LangGraph Edition

An **agentic AI interview-preparation assistant** orchestrated with **LangGraph**
and built on **LangChain (LCEL)** chains over a **local Ollama `llama3.2`** model.

This is a ground-up re-architecture of the CrewAI version focused on **speed**
(parallel graph execution), **reliability** (deterministic orchestration instead
of fragile small-model tool-calling), and **production practices**.

## ✨ Highlights
- **Pluggable LLM backend** — uses the **HuggingFace Inference API**
  (`Qwen/Qwen2.5-7B-Instruct` by default) when `HUGGINGFACE_API_KEY` is set and
  reachable, and **automatically falls back to local Ollama** otherwise. Set
  `LLM_PROVIDER=auto|huggingface|ollama`. HF cuts generation latency from minutes
  (local CPU) to a few seconds.
- **Fast question generation** — a single batched LLM call produces every
  interview phase at once, run **concurrently** with coding-problem generation;
  a full 20-question High interview generates in **~3-5s** (was 5+ min).
- **Batch evaluation** — answers are collected during the interview and
  **evaluated all at once** at the end (concurrent `chain.batch`), so each
  question is instant to move past.
- **LangGraph orchestration** with **parallel fan-out / fan-in** — resume
  analysis runs first, then skills + HR questions + technical questions are
  generated **concurrently**, then aggregated.
- **LangChain deep-research subgraph** — expands a topic into sub-queries,
  searches them **in parallel** (`Send` map-reduce), and synthesises a sourced
  briefing.
- **Profile onboarding** — first-run wizard captures name, target role,
  experience, preferred language, interests, and goal.
- **Metrics dashboard** — score trend over time, activity by type/topic, best/
  average scores, and a recent-activity table.
- **Topic selection** — pick any topic (Python, AI Engineering, Claude/LLM
  Architect, DevOps, …) or type your own; it drives every flow.
- **In-browser coding interview** — generated problems + a **split-screen code
  editor** (streamlit-ace) in any language. Python runs in a sandboxed
  subprocess; all languages get an LLM evaluation with a score.
- **Two-tier memory** — short-term session memory (running context) + long-term
  per-user history (JSONL) that powers the dashboard and survives restarts.
- **Phased mock interview** (Introduction → Technical → Behavioural → Coding →
  Closing) with **difficulty levels** (Low: 10 Qs, Medium: 15, High: 20),
  **inline coding problems** (Python DSA: lists, loops, classes, algorithms),
  **per-question scoring with color badges**, and an **overall report** with
  **phase breakdown** — inspired by
  [iprepbot](https://github.com/muhammadyahiya/iprepbot).
- **Learning path** — when scores are below 70%, the app **web-searches** for
  tutorials, articles, and guides for the weak areas and displays them inline.
- **Voice mode** in the mock interview — **read questions aloud (TTS)** and
  **answer by speaking into your mic (STT)**, transcribed into the answer box.
  STT uses **OpenAI Whisper** (via faster-whisper, offline); TTS uses **edge-tts**
  (Microsoft neural voices, high quality). Fallbacks: Google Web Speech for STT,
  macOS `say` / gTTS for TTS.
- **Question-bank grounding**, **user-defined skills**, **MCP tools** via
  `langchain-mcp-adapters`, **web search** with DuckDuckGo (no API key).
- **Production practices**: typed `TypedDict` graph state with reducers,
  per-node fallbacks, LLM `.with_retry()`, `MemorySaver` checkpointing,
  structured logging, pydantic-settings config, and a 51-test pytest suite.

## 🧱 Architecture
```
src/interview_chatbot_lg/
├── config.py             # pydantic-settings configuration
├── llm.py                # ChatOllama + OllamaEmbeddings factory + health check
├── chains/               # LCEL chains + carefully tuned, anti-redundancy prompts
│   ├── prompts.py
│   └── interview_chains.py
├── graph/                # LangGraph orchestration
│   ├── state.py          # typed state + reducers
│   ├── interview_graph.py# parallel resume→[skills‖hr‖tech]→aggregate
│   └── research_graph.py # deep-research map-reduce subgraph
├── tools/                # web search, resume RAG, question bank, coding, MCP
├── memory/               # short-term session + long-term history store
├── skills/               # user-extensible skill registry
├── auth/                 # file-based login + rich profile (hashed passwords)
├── topics.py             # preset topics + coding languages
├── utils/                # PDF read / report generation
├── service.py            # high-level API used by UI + CLI
└── cli.py
app/streamlit_app.py      # Streamlit UI (onboarding, dashboard, coding, …)
```

## 🚀 Quick start
```bash
# Prerequisites: uv + Ollama running with the model
ollama serve
ollama pull llama3.2

cd interview-chatbot-lg
uv sync                       # install
uv run interview-chatbot-lg health     # verify Ollama
uv run streamlit run app/streamlit_app.py
```
For faster parallel execution, allow Ollama to serve concurrent requests:
```bash
OLLAMA_NUM_PARALLEL=4 ollama serve
```

### Voice mode (mock interview)
Out of the box: **STT** uses OpenAI Whisper (`faster-whisper`, offline — downloads
the `base` model on first use). **TTS** uses `edge-tts` (Microsoft neural voices,
needs internet). Offline/fallback TTS: macOS `say` or gTTS.

## 🧪 Tests
```bash
uv run --extra dev pytest
```
Tests isolate storage to a temp dir and stub the LLM, so they need no live model.

## ⚙️ Configuration (`.env`)
| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto` (HF if key set, else Ollama), `huggingface`, or `ollama` |
| `HUGGINGFACE_API_KEY` | _(empty)_ | HF Inference API token (also accepts `HF_API_KEY`) |
| `HF_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | HF chat model id |
| `HF_TIMEOUT` | `120` | HF request timeout (s) |
| `HF_MAX_NEW_TOKENS` | `1024` | HF max new tokens per call |
| `LLM_MODEL` | `llama3.2` | Ollama model name (fallback) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `LLM_TEMPERATURE` | `0.3` | Generation temperature |
| `LLM_NUM_PARALLEL` | `3` | Max concurrent LLM calls (parallel nodes + batch eval) |
| `WEB_SEARCH_MAX_RESULTS` | `5` | Web search result count |
| `DEEP_RESEARCH_MAX_QUERIES` | `4` | Sub-queries per deep-research run |
| `MCP_CONFIG_PATH` | _(empty)_ | Path to MCP servers JSON |

## 🔌 MCP tools (optional)
Point `MCP_CONFIG_PATH` at a JSON file (see `config/mcp_servers.example.json`).
Tools from the configured stdio servers are loaded as LangChain tools.
