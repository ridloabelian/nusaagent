---
title: NusaAgent v2.0 & v1.0 Playground
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
short_description: Indonesian Multi-Step MCP Orchestrator (NusaAgent v2 & v1)
---

# NusaAgent-8B v2.0 & NusaAgent-4B v1.0 — Indonesian MCP & Enterprise Agent Playground

Interactive head-to-head evaluation showcasing:
- **NusaAgent-8B v2.0 (`Qwen/Qwen3-8B` LoRA & `Q4_K_M` GGUF)** on `ridloabelian/nusatool-v2-bench` (`n = 450` disjoint trajectories across 5 suites, `38.22% -> 95.56%` overall: casual/regional code-switching across 11 NusaStack MCP tools + CoreTax/OSS-RBA/BI-SNAP/SATUSEHAT/PHT Agri + `16jt`/`2.5M` IDR normalization, 2–3 step sequential MCP orchestration & error recovery, grounded multi-doc RAG synthesis, missing-arg abstention, and indirect prompt-injection defense + pure Indonesian `<think>` reasoning).
- **NusaAgent-4B v1.0 (`Qwen/Qwen3-4B-Instruct-2507` LoRA)** preserved cleanly on `ridloabelian/nusatool-bench` (`n = 420`, `49.52% -> 99.76%` overall).
