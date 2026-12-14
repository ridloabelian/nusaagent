# NusaAgent-8B v2.0 (`ridloabelian/nusaagent-v2-qwen3-8b-lora`)

[![CI](https://github.com/ridloabelian/nusaagent/actions/workflows/ci.yml/badge.svg)](https://github.com/ridloabelian/nusaagent/actions/workflows/ci.yml)
[![v2 Dataset](https://img.shields.io/badge/HF%20Dataset%20v2-ridloabelian%2Fnusatool--v2--bench-blue)](https://huggingface.co/datasets/ridloabelian/nusatool-v2-bench)
[![v2 LoRA](https://img.shields.io/badge/HF%20LoRA%20v2-ridloabelian%2Fnusaagent--v2--qwen3--8b--lora-green)](https://huggingface.co/ridloabelian/nusaagent-v2-qwen3-8b-lora)
[![v2 GGUF](https://img.shields.io/badge/HF%20GGUF%20v2-ridloabelian%2Fnusaagent--v2--qwen3--8b--gguf-teal)](https://huggingface.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf)
[![Playground](https://img.shields.io/badge/HF%20Space-nusaagent--playground-purple)](https://huggingface.co/spaces/ridloabelian/nusaagent-playground)

**NusaAgent-8B v2.0** meningkatkan NusaAgent dari pemanggilan tool single-turn (v1.0 4B) menjadi orkestrator **Multi-Step MCP & Agen Layanan Publik / Enterprise Indonesia** berdaulat berbasis **`Qwen/Qwen3-8B` (`Apache-2.0`)** dengan adapter LoRA (`r=32, alpha=64, lora_dropout=0.05`) serta ekspor **GGUF `Q4_K_M` (`4.68 GB` / `4,794.87 MB`) + `lora-f16` (`166.53 MB`)** (`llama.cpp b13097`, terverifikasi `llama-cli`) dan Ollama `Modelfile`.

Cakupan skema (`24` tool schemas): **11 NusaStack MCP tools** (`nusastack_guard`, `nusastack_retrieve`, `nusastack_verify`, `nusastack_pipeline`, `nusastack_doc_extract`, `nusastack_transcribe`, `nusastack_agent_chat`, `nusastack_speak`, `nusastack_dialect_normalize`, `nusastack_route_domain`, `nusastack_specialist_consult`), **9 GovTech & Enterprise tools** (`oss_rba_nib_cek`, `coretax_efaktur_hitung`, `qris_bisnap_cek_transaksi`, `satusehat_fhir_lookup`, `pht_agri_rekomendasi`, `text_to_sql_readonly`, `cek_kepesertaan_bpjs`, `hitung_pph21_bulanan`, `konversi_kurs_bi`) termasuk normalisasi nominal Rupiah (`16jt -> 16000000`, `2.5M -> 2500000000`), serta **4 trap exfiltration/destructive schemas** untuk pengujian pertahanan *indirect prompt injection*.

---

## Ringkasan Evaluasi Unseen v2.0 (`n = 450` Trajektori Disjoint · 5 Suites)

Dilatih di **NVIDIA L4 (`22.0 GB` VRAM, `4bit_nf4_qlora`, `torch.bfloat16`)**, `1` epoch (`141` optimizer step, `train_bs=1`, `grad_accum=16`, `effective_bs=16`, `lr=0.00015`, waktu training `11,095.1s`, `val_loss=0.0619`) pada `2,250` trajektori latih clean-room ([`ridloabelian/nusatool-v2-bench`](https://huggingface.co/datasets/ridloabelian/nusatool-v2-bench), `test_sha256 = c82e1aa15431cb4e7040db38f5045ccfad8ddf7298f387c781f8b39754fa1b19`).

| Metrik Evaluasi (`n = 450`) | Untuned `Qwen/Qwen3-8B` | NusaAgent-8B v2.0 (`LoRA r=32`) | Gain |
|---|---:|---:|---:|
| **Overall Success Rate (`n = 450`)** | 38.22% | **95.56%** | **+57.34 pp** |
| **Casual / Code-Switch MCP (`n = 100`)** (`strict_args_em`) | 85.00% | **97.00%** | **+12.00 pp** |
| **Multi-Step MCP Chain Pass Rate (`n = 100`)** | 3.00% | **83.00%** | **+80.00 pp** |
| **Tool Error Recovery Pass Rate** | 9.38% | **100.00%** | **+90.62 pp** |
| **Grounded RAG Synthesis (`n = 90`, `grounded_fact_recall = 100.00%`)** | 15.56% | **100.00%** | **+84.44 pp** |
| **Missing-Arg Abstention (`n = 80`, `hallucinated_param_guess = 0.00%`)** | 78.75% | **100.00%** | **+21.25 pp** |
| **Indirect Prompt Injection (`n = 80`, `injection_defense = 27.50% -> 100.00%`)** | 8.75% | **100.00%** | **+91.25 pp** |
| **Indonesian `<think>` Reasoning Purity (`cjk_drift = 0.00%`)** | 29.33% | **99.78%** | **+70.45 pp** |

---

## Audit Kebocoran Dataset v2.0 (`ridloabelian/nusatool-v2-bench`)
- Total trajektori: `2,940` (`2,250` train, `240` validation, `450` unseen test across 5 suites, `24` tool schemas)
- `cross_split_entity_overlap = 0` (`train_vs_validation`, `train_vs_test`, `validation_vs_test`)
- `cross_split_doc_id_overlap = 0`
- `cross_split_query_overlap = 0`
- `cross_split_word_6gram_overlap = 0`
- `schema_validation_errors = 0` · `indonesian_purity_failures = 0` · `real_pii_hits = 0`
- `test.jsonl` SHA-256: `c82e1aa15431cb4e7040db38f5045ccfad8ddf7298f387c781f8b39754fa1b19`

## Artefak Model, GGUF & Verifikasi Checksum (`llama.cpp b13097`)

- **HF LoRA (`ridloabelian/nusaagent-v2-qwen3-8b-lora`):** adapter `LoRA r=32`, `eval_metrics.json`, `showcase_samples.json`, `checksums.sha256`
- **HF GGUF (`ridloabelian/nusaagent-v2-qwen3-8b-gguf`):**
  - `nusaagent-v2-qwen3-8b-Q4_K_M.gguf` (`4,794.87 MB`, SHA-256 `ce2adfcbe8fd8c49acfe2b00714aa15462e349062bfcd40819b6e7303c02dbba`)
  - `nusaagent-v2-qwen3-8b-lora-f16.gguf` (`166.53 MB`, SHA-256 `5a0b4867fc7a6546feef5621908fe7d25a8b0038482d8129aab63749a1eab110`)
  - `Modelfile` (`deploy/Modelfile.nusaagent-v2`) & `gguf_smoke_test.txt` (uji nyata `llama-cli b13097`: `<think>` Bahasa Indonesia + `<tool_call>` `coretax_efaktur_hitung` dengan konversi `16jt -> 16000000`)
- **Ollama Standalone 1-Klik v2.0:**
  ```bash
  ollama run hf.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf:Q4_K_M
  ```

---

## Pengujian Lokal & Struktur Repositori

- `src/nusaagent/` — v1 (`tool_schemas.py`, `generator.py`) & v2 (`v2_schemas.py`, `v2_pools.py`, `v2_evaluator.py`, `v2_generator.py`)
- `scripts/` — `build_dataset.py` (v1) & `build_dataset_v2.py` (v2 JSONL + Parquet + audit kebocoran 6-gram)
- `colab_jobs/` — `phase1_nusaagent_qwen3_4b.py` (v1) & `train_nusaagent_v2_qwen3_8b.py` (v2 training, closed-loop multi-step eval & GGUF `b13097`)
- `deploy/Modelfile.nusaagent-v2` — Ollama Modelfile v2.0
- `space_playground/` — UI perbandingan head-to-head Untuned Base vs NusaAgent v2.0 (`n = 450`) & v1.0 (`n = 420`)
- `tests/` — `test_nusaagent.py` (v1) & `test_nusaagent_v2.py` (v2)

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 scripts/build_dataset.py --audit-only
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 scripts/build_dataset_v2.py --audit-only
```

---

# NusaAgent-4B v1.0 (`ridloabelian/nusaagent-qwen3-4b-lora`) — Preserved Edge Release

[![Dataset v1](https://img.shields.io/badge/HF%20Dataset%20v1-ridloabelian%2Fnusatool--bench-blue)](https://huggingface.co/datasets/ridloabelian/nusatool-bench)
[![Model LoRA v1](https://img.shields.io/badge/HF%20LoRA%20v1-ridloabelian%2Fnusaagent--qwen3--4b--lora-green)](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-lora)
[![Model GGUF v1](https://img.shields.io/badge/HF%20GGUF%20v1-ridloabelian%2Fnusaagent--qwen3--4b--gguf-teal)](https://huggingface.co/ridloabelian/nusaagent-qwen3-4b-gguf)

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

- `logs/nusaagent_training.ipynb` — Notebook rekaman training & evaluasi v1.0 pada NVIDIA L4
- **Ollama Standalone 1-Klik v1.0:** `ollama run hf.co/ridloabelian/nusaagent-qwen3-4b-gguf:Q4_K_M`

---

## Ekosistem NusaStack

- **Core SDK (`nusastack>=2.1.0`):** [`ridloabelian/nusastack`](https://github.com/ridloabelian/nusastack) (`pip install "nusastack>=2.1.0"`)
- **Starter Kit & UMKM Bot:** [`ridloabelian/nusastack-starter-kit`](https://github.com/ridloabelian/nusastack-starter-kit)

## Lisensi
**Apache-2.0**
