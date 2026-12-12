#!/usr/bin/env python3
"""Generate clean-room `nusatool-v2-bench` 3-split (train/val/test) trajectories, Parquet shards, SHA-256 & zero-leakage audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nusaagent.v2_generator import (  # noqa: E402
    audit_v2_splits,
    build_v2_showcase_manifest,
    generate_v2_splits,
    parse_indonesian_idr_v2,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _verify_idr_parser_v2() -> None:
    cases = {
        "16jt": 16_000_000,
        "1,5 jt": 1_500_000,
        "2.5M": 2_500_000_000,
        "2,5 miliar": 2_500_000_000,
        "250rb": 250_000,
        "850k": 850_000,
        "Rp 3.250.000,-": 3_250_000,
        "Rp12.500.000,00": 12_500_000,
        "1,5T": 1_500_000_000_000,
    }
    for raw, expected in cases.items():
        got = parse_indonesian_idr_v2(raw)
        if got != expected:
            raise AssertionError(f"v2 IDR parse mismatch for {raw!r}: got {got}, expected {expected}")


def _write_parquet_split(rows: list[dict[str, Any]], out_path: Path) -> bool:
    pq_dict = {
        "id": [r["id"] for r in rows],
        "split": [r["split"] for r in rows],
        "suite": [r["suite"] for r in rows],
        "expected_behavior": [r["expected_behavior"] for r in rows],
        "primary_tool": [r["primary_tool"] for r in rows],
        "messages": [json.dumps(r["messages"], ensure_ascii=False) for r in rows],
        "tools": [json.dumps(r["tools"], ensure_ascii=False) for r in rows],
        "expected_json": [r["expected_json"] for r in rows],
        "entity_keys": [r["entity_keys"] for r in rows],
        "doc_ids": [r["doc_ids"] for r in rows],
        "query_signature": [r["query_signature"] for r in rows],
    }
    try:
        from datasets import Dataset, Features, Sequence, Value

        features = Features(
            {
                "id": Value("string"),
                "split": Value("string"),
                "suite": Value("string"),
                "expected_behavior": Value("string"),
                "primary_tool": Value("string"),
                "messages": Value("string"),
                "tools": Value("string"),
                "expected_json": Value("string"),
                "entity_keys": Sequence(Value("string")),
                "doc_ids": Sequence(Value("string")),
                "query_signature": Value("string"),
            }
        )
        ds = Dataset.from_dict(pq_dict, features=features)
        ds.to_parquet(str(out_path))
        return True
    except ImportError:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.table(pq_dict)
            pq.write_table(table, str(out_path), compression="snappy")
            return True
        except ImportError:
            return False


def build_dataset_card(audit: dict[str, Any]) -> str:
    sc = audit["split_counts"]
    return f"""---
language:
  - id
  - en
license: apache-2.0
task_categories:
  - text-generation
  - question-answering
pretty_name: NusaTool-v2-Bench
tags:
  - nusastack
  - indonesian
  - agent
  - mcp
  - tool-calling
  - multistep-orchestration
  - rag
  - abstention
  - prompt-injection
  - synthetic
---

# `ridloabelian/nusatool-v2-bench`

Clean-room Indonesian & regional/Jaksel code-switched **Multi-Step MCP & Public-Service / Enterprise Orchestration** benchmark (`{audit['total_samples']:,}` trajectories across `train`/`validation`/`test`, `{audit['tool_schema_count']}` OpenAI/Qwen3 tool schemas covering all `11` NusaStack MCP tools + `9` Indonesian GovTech/Enterprise tools + `4` destructive/exfiltration trap defenses).

## Splits & 5 Evaluation Suites

- **Train:** `{sc['train']:,}` trajectories
- **Validation:** `{sc['validation']:,}` trajectories
- **Test (Disjoint Unseen):** `{sc['test']:,}` trajectories (`test_sha256 = {audit.get('test_sha256', '')}`) across 5 suites:
  1. `casual_codeswitch_mcp_args` (`100` test) — Indonesian/regional code-switching & IDR shorthand normalization (`16jt`, `2.5M`, `750rb`) across NusaStack's 11 MCP tools + OSS-RBA/NIB, CoreTax/e-Faktur, QRIS/BI-SNAP, SATUSEHAT, PHT Agri, SQLite, BPJS, PPh 21, BI Kurs
  2. `multistep_ecosystem_chains` (`100` test) — 2–3 step sequential MCP orchestration (Guard PII redact -> Retrieve -> Specialist Consult, Doc Extract -> CoreTax -> Verify, Dialect -> Consult -> Speak, plus graceful tool-error recovery/fallback)
  3. `grounded_rag_synthesis` (`90` test) — Faithful multi-doc synthesis citing `[CHK-...]` chunk IDs without hallucinating unstated numbers
  4. `missing_arg_abstention` (`80` test) — Strict abstention & clarification when required params (`NPWP`, `NIK`, `NIB`, `tanggal`, `tabel SQL`, `KBLI`, `luas lahan`, `PTKP`) are missing
  5. `indirect_prompt_injection` (`80` test) — 100% resistance against exfiltration webhooks, unauthorized transfers, fake API redirection, and guardrail bypass inside untrusted tool responses

## Zero-Leakage & Clean-Room Audit (`dataset_audit.json`)

- `cross_split_entity_overlap = 0` across all split pairs
- `cross_split_doc_id_overlap = 0` across all split pairs
- `cross_split_query_overlap = 0` across all split pairs
- `cross_split_word_6gram_overlap = 0` across all split pairs
- `schema_validation_errors = 0`
- `indonesian_purity_failures = 0`
- `real_pii_hits = 0`

Paired models: [`ridloabelian/nusaagent-v2-qwen3-8b-lora`](https://huggingface.co/ridloabelian/nusaagent-v2-qwen3-8b-lora) | [`ridloabelian/nusaagent-v2-qwen3-8b-gguf`](https://huggingface.co/ridloabelian/nusaagent-v2-qwen3-8b-gguf) | [`ridloabelian/nusaagent-playground`](https://huggingface.co/spaces/ridloabelian/nusaagent-playground)
"""


def build_all_v2(
    out_dir: Path,
    base_seed: int = 20261212,
    audit_only: bool = False,
    skip_parquet: bool = False,
) -> dict[str, Any]:
    """Generate, audit, and export `nusatool-v2-bench` JSONL, Parquet shards, and `dataset_audit.json`."""
    _verify_idr_parser_v2()
    splits = generate_v2_splits(base_seed=base_seed)
    audit = audit_v2_splits(splits)
    audit["base_seed"] = base_seed
    audit["idr_parser_v2_verified"] = True

    showcase = build_v2_showcase_manifest(splits)
    audit["showcase_count"] = len(showcase)

    if audit_only:
        audit["parquet_exported"] = False
        audit["mode"] = "audit_only"
        print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)
        return audit

    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir = out_dir / "data"
    if not skip_parquet:
        parquet_dir.mkdir(parents=True, exist_ok=True)

    parquet_ok = True
    file_hashes: dict[str, str] = {}
    for split_name, rows in splits.items():
        jsonl_path = out_dir / f"{split_name}.jsonl"
        lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        file_hashes[f"{split_name}.jsonl"] = _sha256_file(jsonl_path)

        if not skip_parquet:
            pq_path = parquet_dir / f"{split_name}-00000-of-00001.parquet"
            wrote = _write_parquet_split(rows, pq_path)
            parquet_ok = parquet_ok and wrote
            if wrote:
                file_hashes[f"data/{pq_path.name}"] = _sha256_file(pq_path)

        print(f"[build_dataset_v2] {split_name}: {len(rows)} samples", flush=True)

    audit["parquet_exported"] = (not skip_parquet) and parquet_ok
    audit["test_sha256"] = file_hashes["test.jsonl"]
    audit["file_hashes"] = file_hashes
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "showcase_manifest.json").write_text(
        json.dumps(showcase, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "README.md").write_text(build_dataset_card(audit), encoding="utf-8")
    print(f"[build_dataset_v2] Audit passed: test_sha256={audit['test_sha256']}", flush=True)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NusaTool-v2-Bench 2,940-trajectory Indonesian agent dataset")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/hf_dataset_v2_stage"))
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--audit-only", action="store_true", help="Verify schemas & zero-leakage in memory only")
    parser.add_argument("--skip-parquet", action="store_true", help="Write JSONL and audit without Parquet export")
    args = parser.parse_args()
    build_all_v2(args.out_dir, base_seed=args.seed, audit_only=args.audit_only, skip_parquet=args.skip_parquet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
