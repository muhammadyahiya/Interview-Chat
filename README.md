# 🤖 Interview Chatbot

An **agentic AI interview-preparation assistant**. It analyses a candidate's
resume, generates tailored HR and technical questions, evaluates answers,
matches a resume to a job description, and performs live web search & deep
research — all orchestrated with **CrewAI** agents running on a **local Ollama
`llama3.2`** model (no cloud keys required).

## ✨ Features

| Capability | Description |
|---|---|
| 👤 **User login** | Register / login with profile (name, email, target role). Passwords are PBKDF2-hashed. |
| 📄 **Resume upload** | Upload a PDF or paste text; a keyword-RAG tool feeds relevant snippets to agents. |
| 🎯 **Interview prep** | Multi-agent pipeline: resume analysis → skill extraction → HR questions → technical questions. |
| 🎤 **Mock interview** | Submit answers and get scored, structured feedback. |
| 📊 **JD match** | Compare a resume against a job description (match %, gaps, suggestions). |
| 🔍 **Web search** | DuckDuckGo-backed search tool (no API key). |
| 🔬 **Deep research** | Multi-step research agent that expands a topic, searches, and synthesises a briefing. |
| 🧩 **Skills** | User-defined, file-backed "skills" (instructions) injected into agents at runtime. |
| 🔌 **MCP tools** | Connect stdio Model Context Protocol servers and expose their tools to agents. |

## 🧱 Architecture

```
src/interview_chatbot/
├── config.py            # pydantic-settings configuration
├── llm.py               # Ollama / LiteLLM factory + health check
├── auth/                # file-based user store (hashed passwords)
├── agents/              # CrewAI agent factories
├── tasks/               # CrewAI task factories
├── tools/               # resume RAG, web search, deep research, MCP bridge
├── skills/              # user-extensible skill registry + agent tool
├── crew/                # coordinator: wires agents + tools + tasks
├── utils/               # PDF read / report generation
└── cli.py               # headless CLI (health / interview / match / research)
app/streamlit_app.py     # Streamlit UI
tests/                   # pytest suite
```

## 🚀 Quick start

### 1. Prerequisites
- [uv](https://docs.astral.sh/uv/) installed
- [Ollama](https://ollama.com) running with the model pulled:
  ```bash
  ollama serve
  ollama pull llama3.2
  ```

### 2. Install
```bash
cd interview-chatbot
uv sync
cp .env.example .env   # already created; edit if needed
```

### 3. Check the LLM connection
```bash
uv run interview-chatbot health
```

### 4. Launch the UI
```bash
uv run cd frontend && streamlit run app.py
```

### 5. Headless CLI examples
```bash
uv run interview-chatbot interview --role "Senior Python Developer" --resume resume.txt
uv run interview-chatbot match --resume resume.txt --jd jd.txt
uv run interview-chatbot research --topic "FastAPI interview questions"
```

## 🔌 Enabling MCP tools (optional)
Create a config file (see `config/mcp_servers.example.json`) and point the
environment at it:
```bash
echo 'MCP_CONFIG_PATH=config/mcp_servers.example.json' >> .env
```
Each server's tools become available to the agents automatically.

## 🧪 Tests
```bash
uv run pytest            # full suite
```
The suite isolates storage to a temp dir and does **not** require a live LLM.

## ⚙️ Configuration (`.env`)
| Variable | Default | Purpose |
|---|---|---|
| `LLM_MODEL` | `ollama/llama3.2` | LiteLLM model id |
| `LLM_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `LLM_API_KEY` | _(empty)_ | Only for cloud providers |
| `WEB_SEARCH_MAX_RESULTS` | `5` | Web search result count |
| `DEEP_RESEARCH_MAX_QUERIES` | `4` | Sub-queries per deep-research run |
| `MCP_CONFIG_PATH` | _(empty)_ | Path to MCP servers JSON |

## 📝 Notes
- `llama3.2` (3B) is small; agentic tool-use can occasionally be imperfect.
  Web search and deep research are also exposed directly in the UI so the
  features work regardless of the LLM's tool-calling reliability.
- To use a more capable cloud model, set `LLM_MODEL` and `LLM_API_KEY`.

## Mock-interview prep & learning cycle

1. **Login / register**, upload a resume (PDF or paste) — it is saved per user and used to pick assessment skills.
2. **📝 Assessment** — diagnostic quiz on skills detected from the resume (or custom skills).
3. **💻 Coding Lab** — *Launch* opens a coding window (modal); Python solutions run against hidden-style test cases in a sandboxed subprocess (isolated interpreter, empty env, 5s timeout, CPU/file rlimits — best-effort local sandbox, use a container for untrusted users).
4. **📚 Learning Path** — skills scoring below 70% get URL resources and bite-size "byte" lessons (you can add your own URLs). Completing all items unlocks a **re-test** (prefers unseen questions).
5. **📈 History** — every attempt is stored per user; per-skill first → latest improvement and score trend.

Code lives in `src/interview_chatbot/prep/` (`content.py` question/challenge/resource bank, `store.py`, `quiz.py`, `coding.py`, `learning.py`); tests in `tests/test_prep.py` use dummy data and need no LLM.

## LLM providers

Default is **OpenRouter** (`LLM_MODEL=openrouter/openai/gpt-oss-20b:free`, key in `OPENROUTER_API_KEY`). Hugging Face: `LLM_MODEL=huggingface/<repo>` with `HF_TOKEN`. Local Ollama: `LLM_MODEL=ollama/llama3.2` and `LLM_BASE_URL=http://localhost:11434`. Copy `.env.example` to `.env`.


## Project layout & Docker

```
backend/    FastAPI API + agents/prep logic (src/interview_chatbot), tests, backend/.env.example
frontend/   Streamlit UI (app.py) that calls the backend over HTTP (BACKEND_URL)
Dockerfile.backend  Dockerfile.frontend  docker-compose.yml
```

**Deploy both containers with one command**

```bash
cp backend/.env.example backend/.env      # set OPENROUTER_API_KEY (or HF_TOKEN) and LLM_MODEL
cp .env.example .env                      # optional: SECRET_KEY, BACKEND_PORT, FRONTEND_PORT
docker compose up --build -d
```

- Frontend: http://localhost:8501 · Backend API: http://localhost:8000 (docs at `/docs`)
- Stop: `docker compose down` (user data persists in the `backend-data` volume; `down -v` deletes it).
- Using Ollama from a container: set `LLM_BASE_URL=http://host.docker.internal:11434` in `backend/.env`.
- Set a strong `SECRET_KEY` in production (signs login tokens).

**Without Docker**

```bash
cd backend && uv run uvicorn interview_chatbot.api.app:app --port 8000
cd frontend && pip install -r requirements.txt && BACKEND_URL=http://localhost:8000 streamlit run app.py
cd backend && uv run --extra dev pytest        # tests
```
