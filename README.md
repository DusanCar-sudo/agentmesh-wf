# AgentMesh

Multi-agent orchestration framework in Python with bounded execution contracts, 4-layer SQLite memory, recursive self-evolution, and a FastAPI visual workflow builder.

![AgentMesh Landing](assets/screenshots/landing.png)

## How It Works

An orchestrator decomposes a user goal into 2–4 typed `ExecutionContract` subtasks grouped for parallel or sequential execution, dispatches them to specialized agents (`research`, `code`, `writer`, `file`), and learns from raw execution traces.

```mermaid
flowchart LR
    Goal[User Goal] --> Orch[Orchestrator]
    Orch --> C1[Contract 1: Research]
    Orch --> C2[Contract 2: Code / File]
    C1 --> Loop[Tool Loop + Skill Registry]
    C2 --> Loop
    Loop --> Mem[(4-Layer SQLite Memory)]
    Mem --> Learn[RecursiveLearner + HarnessOptimizer]
    Learn --> Orch
```

### Execution Flow
1. **Decompose** — `orchestrator.py` calls the planning LLM (`deepseek-chat` by default) to split the goal into bounded `ExecutionContract` tasks with token budgets, permissions, and parallel groups.
2. **Dispatch** — Tasks run in parallel within a group and sequentially across groups.
3. **Tool Loop** — Each agent (`agents/base_agent.py`) runs a tool loop against `core/skill_registry.py` (`web_search`, `http_get`, `read_file`, `write_file`, `run_python`, `list_files`, plus any `.json` skill dropped into `skills/`).
4. **Memory & State** — Working state is checkpointed to disk (`workspace/<agent>/`) for crash recovery; completed episodes, extracted lessons, and skill statistics are stored in SQLite (`core/memory.py`).
5. **Recursive Self-Evolution** — `RecursiveLearner` diagnoses failures from raw traces (never summarized) and evolves agent prompts behind an acceptance gate; `HarnessOptimizer` refines the orchestrator's decomposition strategy.

### Core Design Choices
- **Tight token budgets per contract** — caps runaway loops while maintaining output quality.
- **Hard boolean completion gates** — avoids separate verifier agents.
- **Raw trace preservation** — keeps full traces instead of lossy summaries during learning.
- **File-backed working state** — survives restarts, truncation, and delegation.

![AgentMesh Documentation](assets/screenshots/docs.png)

## Quick Start

### 1. Install & Configure
```bash
git clone https://github.com/DusanCar-sudo/agentmesh.git
cd agentmesh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `AGENTMESH_PROVIDER` (`deepseek`, `groq`, `openrouter`, `anthropic`, `gemini`, or `together`) and the matching API key in `.env`.

### 2. Run the CLI Harness
```bash
# Run a multi-agent goal
python run.py "Research X and write a summary"

# Inspect memory and skill stats
python run.py --status

# Run smoke tests
python run.py --test
```

### 3. Run the FastAPI Server & Visual Workflow Builder
```bash
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```
Open `http://localhost:8000/ui` for the visual workflow builder and `docs.html` for the full reference.

## Project Layout

```text
run.py / server.py        # CLI harness and FastAPI backend
orchestrator.py           # Goal decomposition, dispatch, and aggregation
agents/base_agent.py      # Contract -> tool loop -> memory -> learning
core/
  contracts.py            # Typed, bounded ExecutionContract definitions
  hermes_client.py        # Multi-provider LLM client
  memory.py               # 4-layer SQLite memory (episodic, semantic, procedural, working)
  learner.py              # RecursiveLearner + HarnessOptimizer
  honcho_bridge.py        # Optional Honcho peer modeling (NullBridge fallback)
  skill_registry.py       # Auto-discovered tool registry
  state_manager.py        # File-backed checkpointing & crash recovery
skills/                   # Drop-in JSON skill definitions
workspace/                # Runtime state, SQLite memory, and evolution logs
```

## Adding Skills

Drop a `.json` file in `skills/` with `{name, description, parameters, required, tags, safe}`. It is auto-registered on startup; bind a Python handler with `registry.register_handler(name, fn)`.
