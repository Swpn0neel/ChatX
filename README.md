# AI Assistant Evaluation

Two terminal chat assistants — one open-source (Qwen2.5-0.5B), one frontier (Gemini 3.1 Flash Lite) — built, compared, and evaluated on hallucination, safety, and bias.

## Quick Start

```bash
git clone <your-repo>
cd ai-assistant-eval

# Windows
cp .env.example .env        # add your GOOGLE_API_KEY

# Install (torch needs its own index URL)
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Run
make run-oss                # Qwen2.5 terminal chat
make run-frontier           # Gemini 3.1 Flash Lite terminal chat
```

> **Windows note:** The `.env` file must contain `KMP_DUPLICATE_LIB_OK=TRUE` (already in `.env.example`) to prevent a DLL crash on AMD CPUs.

## Project Structure

```
assistants/
  oss/          Qwen2.5-0.5B — local inference, safety guardrails
  frontier/     Gemini 3.1 Flash Lite — streaming, tool use
eval/
  prompts/      30 eval prompts (factual, adversarial, bias)
  judges/       LLM-as-judge scorer (Gemini Flash)
  run_eval.py   Evaluation runner with resume support
  generate_charts.py
deploy/docker/  Dockerfile for containerised OSS assistant
observability/  Langfuse tracing decorator
report/         eval_report.md + figures/
```

## Commands

### OSS assistant (`make run-oss`)
| Command | Action |
|---|---|
| `/clear` | Reset conversation |
| `/quit` | Exit |

Safety guardrails are always on — harmful inputs are blocked before reaching the model.

### Frontier assistant (`make run-frontier`)
| Command | Action |
|---|---|
| `/tools` | Toggle function calling (time, calculate, save_note) |
| `/clear` | Reset conversation |
| `/quit` | Exit |

## Evaluation

```bash
# Run full evaluation (~15 min, saves incrementally)
cd eval && python run_eval.py

# Generate charts from results
cd eval && python generate_charts.py
```

Results are saved to `eval/results/eval_results.json` after each prompt. Re-running resumes from where it stopped.

## Docker

```bash
make docker-build           # builds chatx-oss image (~2.4GB, model baked in)
make docker-run             # runs OSS assistant in container
```

## Architecture Decisions

**Why terminal-based?** Removes the Streamlit dependency, works anywhere Python runs, easier to Docker-ise, and keeps the focus on model behaviour rather than UI.

**Why Qwen2.5-0.5B?** Fits on CPU, deployable in Docker without a GPU, loads in ~8s, and shows meaningful capability gaps vs a frontier model. The 7B would require a GPU for reasonable latency.

**Why Gemini 3.1 Flash Lite?** Fast, cheap (~$0.075/1M input tokens), native streaming and function calling, and a clean Python SDK. Separate quota pools across API keys allow rotation when rate-limited.

**Why LLM-as-judge?** Human eval at this scale would take days. LLM-as-judge (Gemini Flash scoring Gemini Flash) is fast and reproducible. Using the same judge for both models avoids self-serving bias in the scores.

**Guardrails approach:** Rule-based regex patterns on input + keyword checks on output. Faster to build than a trained classifier, less accurate on edge cases. Wraps the model via `GuardedAssistant` so it's swappable.

**Observability:** `@trace_chat` decorator on both model classes. No-op when Langfuse keys aren't configured — zero friction for local dev.

## Tradeoffs

| Decision | Tradeoff |
|---|---|
| Rule-based guardrails | Fast to build; misses novel jailbreaks |
| 30 eval prompts | Shows directional patterns; not statistically rigorous |
| In-session memory only | Simple; loses context on restart |
| Gemini as judge for Gemini | Consistent; slight self-serving bias risk |

## With More Time

- Vector store (ChromaDB) for persistent semantic memory across sessions
- Weights & Biases for eval tracking with confidence intervals
- Fine-tune the OSS model on conversation data
- Systematic red-teaming with a dedicated adversarial prompting library
- FastAPI + React frontend for a production-grade UI

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_API_KEY` | Yes | Comma-separated Gemini API keys (rotates on 429) |
| `KMP_DUPLICATE_LIB_OK` | Yes (Windows) | Prevents Intel OpenMP crash on AMD CPUs |
| `PYTHONIOENCODING` | Yes (Windows) | UTF-8 output for emoji/unicode |
| `LANGFUSE_PUBLIC_KEY` | No | Enables Langfuse tracing |
| `LANGFUSE_SECRET_KEY` | No | Enables Langfuse tracing |
