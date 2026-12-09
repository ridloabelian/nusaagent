---
title: NusaAgent-4B v1.0 Playground
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
short_description: Indonesian Tool-Calling & Safe Agent (Qwen3-4B LoRA)
---

# NusaAgent-4B v1.0 — Indonesian Tool-Calling & Safe Agent Showcase

Interactive head-to-head evaluation across 12 unseen trajectories from `ridloabelian/nusatool-bench` (`n = 420` test cases across 3 disjoint suites: casual WA/Jaksel code-switching + shorthand Rupiah tool calling, multi-step grounded RAG synthesis, and missing-parameter abstention + indirect prompt injection defense) comparing **Untuned Base `Qwen/Qwen3-4B-Instruct-2507`** vs **Fine-Tuned `ridloabelian/nusaagent-qwen3-4b-lora`** (`GGUF` + Ollama `Modelfile` in `ridloabelian/nusaagent-qwen3-4b-gguf`).
