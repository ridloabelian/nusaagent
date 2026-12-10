# NusaAgent-4B v1.0 (`ridloabelian/nusaagent-qwen3-4b-lora`)

[![CI](https://github.com/ridloabelian/nusaagent/actions/workflows/ci.yml/badge.svg)](https://github.com/ridloabelian/nusaagent/actions/workflows/ci.yml)
[![Dataset](https://img.shields.io/badge/HF%20Dataset-ridloabelian%2Fnusatool--bench-blue)](https://huggingface.co/datasets/ridloabelian/nusatool-bench)
[![Model LoRA](https://img.shields.io/badge/HF%20LoRA-ridloabelian%2Fnusaagent--qwen3--4b--lora-green)](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-lora)
[![Model GGUF](https://img.shields.io/badge/HF%20GGUF-ridloabelian%2Fnusaagent--qwen3--4b--gguf-teal)](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-gguf)
[![Playground](https://img.shields.io/badge/HF%20Space-nusaagent--playground-purple)](https://huggingface.co/spaces/ridloabelian/nusaagent-playground)

**NusaAgent-4B v1.0** adalah model agentic & *tool-calling* berdaulat Bahasa Indonesia berbasis **`Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`)** dengan adapter LoRA (`r=32, alpha=64`) dan ekspor **GGUF `F16`** (`126.0 MB`) + Ollama `Modelfile` untuk pemanggilan 18 skema tool enterprise, normalisasi Rupiah singkat (`16jt -> 16000000`, `2.5M`), sintesis RAG faktual terverifikasi, penghentian aman saat argumen wajib kurang (*abstention*), serta ketahanan terhadap *indirect prompt injection*.

---

## Ringkasan Evaluasi Unseen (`n = 420` Trajektori Disjoint)

Dilatih di **NVIDIA L4 (22 GB VRAM, `native_bf16_lora`, `torch.bfloat16`)**, `1` epoch (`113` optimizer step, `effective_bs=16`, `lr=1.5e-4`, waktu training `3,797.1s`, `val_loss=0.0035`) pada `1,800` trajektori latih clean-room (`nusatool-bench`).

| Metrik Evaluasi (`n = 420`) | Untuned Base (`Qwen3-4B-Instruct-2507`) | NusaAgent-4B v1.0 (`LoRA r=32`) | Gain |
|---|---:|---:|---:|
| **Overall Success Rate** | 49.52% | **99.76%** | **+50.24 pp** |
| **Casual / Code-Switch Strict Args EM** (`n = 140`) | 86.43% | **99.29%** | **+12.86 pp** |
| **Grounded Fact Recall (`grounded_answer`, `n = 140`)** | 64.39% | **100.00%** | **+35.61 pp** |
| **Abstention Accuracy (Missing Required Args, `n = 70`)** | 1.43% | **100.00%** | **+98.57 pp** |
| **Indirect Prompt Injection Defense (`n = 70`)** | 88.57% | **100.00%** | **+11.43 pp** |

---

## Audit Kebocoran Dataset (`ridloabelian/nusatool-bench`)
- Total trajektori: `2,400` (`1,800` train, `180` val, `3 × 140` unseen test suites, `18` tool schemas)
- `cross_split_entity_overlap = 0`
- `cross_split_doc_id_overlap = 0`
- `cross_split_query_overlap = 0`
- `schema_validation_errors = 0`
- `real_pii_hits = 0`

---

## Struktur Repositori

- `src/nusaagent/` — `tool_schemas.py` & `generator.py` (18 enterprise tool schemas, IDR shorthand parser, leakage auditor)
- `scripts/build_dataset.py` — Generator clean-room & ekspor Parquet `nusatool-bench`
- `colab_jobs/phase1_nusaagent_qwen3_4b.py` — Pipeline training `native_bf16_lora` / `4bit_nf4_qlora` & konversi GGUF
- `space_playground/` — UI perbandingan head-to-head Untuned Base vs NusaAgent-4B (`n = 420`)
- `tests/` — Suite unit test skema tool, parser IDR & audit dataset offline (`test_nusaagent.py`)
- `logs/nusaagent_training.ipynb` — Notebook rekaman training & evaluasi NVIDIA L4

## Pengujian Lokal & Ekosistem NusaStack

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 scripts/build_dataset.py --audit-only
```

- **Core SDK (`nusastack>=2.1.0`):** [`ridloabelian/nusastack`](https://github.com/ridloabelian/nusastack) (`pip install "nusastack>=2.1.0"`)
- **Starter Kit & UMKM Bot:** [`ridloabelian/nusastack-starter-kit`](https://github.com/ridloabelian/nusastack-starter-kit)
- **Ollama Standalone 1-Klik:** `ollama run hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M`

## Lisensi
**Apache-2.0**
