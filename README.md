<p align="center"><img src="docs/cover.svg" alt="Jarvis routes each spoken request to Quick, Think or Code" width="760"></p>

# Jarvis

**A voice assistant that runs on your computer and decides on its own whether to answer fast, think hard or write code.**

<p>
<img alt="Demo: coming soon" src="https://img.shields.io/badge/demo-coming_soon-lightgrey">
<img alt="Speech and answers run locally" src="https://img.shields.io/badge/speech_%2B_answers-local-2ea043">
<img alt="Python, Ollama, Whisper, Piper" src="https://img.shields.io/badge/stack-Python_%C2%B7_Ollama_%C2%B7_Whisper_%C2%B7_Piper-3572A5">
<img alt="Tests: pytest" src="https://img.shields.io/badge/tests-pytest-007ec6">
</p>

<!-- DEMO: replace this comment with ![Jarvis demo](docs/demo.gif) once recorded (keep it under 5 MB) -->

## Why it exists

Most assistants send every question to the cloud and answer everything with the same model. Jarvis listens, works out what kind of request it is, and sends it to the right pipeline: a short spoken answer, a step-by-step reasoned one, or a coding agent. Speech recognition, the voice and everyday answers run on your own machine, and every code change waits in a review dashboard until you keep it.

## How it works

```
Your voice -> Silero VAD -> Whisper (speech to text) -> semantic router
                                                        |-> Quick: Ollama, 1-2 spoken sentences
                                                        |-> Think: Ollama, reasons out loud
                                                        |-> Code:  Antigravity CLI -> diff review dashboard
                                            -> Piper (text to speech)
```

## Benchmarks

| Metric | Result |
|---|---|
| Routing accuracy on a labelled set of spoken requests | coming soon |
| End of speech to first spoken word (Quick route) | coming soon |

<!-- Fill these from a script in tests/ so anyone can re-run them. -->

---

## Details

A voice-controlled AI assistant that uses semantic routing to direct queries to the appropriate processing pipeline: **Quick**, **Think**, or **Code**.

## Architecture

```
User Voice → STT (Whisper) → Semantic Router → Intent Classification → Pipeline
                                                              │
                                              ┌─────────────┼─────────────┐
                                              ▼             ▼             ▼
                                           jarvis_quick  jarvis_think  jarvis_code
                                              │             ▼             ▼
                                              │         Ollama Chat   Antigravity CLI
                                              │         (LLM)         (gpt-oss-120b-medium)
                                              ▼             ▼             ▼
                                           TTS Output    TTS Output   Diff UI
```

## Components

- **`jarvis.py`** — Main voice pipeline: STT → Semantic Router → Ollama/Antigravity CLI → TTS
- **`router.py`** — HTTP proxy server for AnythingLLM integration, with semantic intent routing
- **`ui_server.py`** — Code review dashboard displaying git diffs via FastAPI
- **`start_router.bat`** — Startup script

## Semantic Router Configuration

The router uses `sentence-transformers/all-MiniLM-L6-v2` for embedding and `LocalIndex` for vector storage.

### Routes

| Route | Threshold | Aggregation | Purpose |
|-------|-----------|-------------|---------|
| `jarvis_quick` | None (default 0.5) | mean | Simple queries, quick answers |
| `jarvis_think` | 0.45 | mean | Complex reasoning tasks |
| `jarvis_code` | 0.45 | max | Code generation tasks via Antigravity CLI (`gpt-oss-120b-medium`) |

### Key Fix (aggregation="max")

The `SemanticRouter` defaults to `aggregation="mean"` which averages top-k scores. This caused the code route's mean score (~0.44) to fall below its threshold (0.45), silently defaulting to QUICK. Using `aggregation="max"` ensures the best matching utterance score is used, correctly routing code requests.

## Usage

```bash
# Start JARVIS voice assistant
start_router.bat

# Or start the HTTP proxy server
python router.py
```

## TTS Engine

Uses Piper with `en_US-lessac-medium.onnx` for high-quality voice synthesis.

## Models

- **STT**: Whisper `base.en` (CPU)
- **LLM**: Configurable via `ACTIVE_MODEL` (default: `llama3.2:3b`)
- **Router Encoder**: `sentence-transformers/all-MiniLM-L6-v2`
- **TTS**: Piper `en_US-lessac-medium.onnx`
