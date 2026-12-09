#!/usr/bin/env python3
"""Generate clean-room `nusatool-bench` 5-split Indonesian agent trajectories, Parquet shards, and leakage audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nusaagent.generator import (  # noqa: E402
    audit_splits,
    build_showcase_manifest,
    generate_all_splits,
    parse_indonesian_idr,
)


def _verify_idr_parser() -> None:
    cases = {
        "1,5 jt": 1_500_000,
        "250rb": 250_000,
        "Rp 3.250.000,-": 3_250_000,
        "2,75jt": 2_750_000,
        "850k": 850_000,
        "Rp12.500.000": 12_500_000,
    }
    for raw, expected in cases.items():
        got = parse_indonesian_idr(raw)
        if got != expected:
            raise AssertionError(f"IDR parse mismatch for {raw!r}: got {got}, expected {expected}")


def build_all(
    out_dir: Path,
    base_seed: int = 20261209,
    audit_only: bool = False,
    skip_parquet: bool = False,
) -> dict[str, Any]:
    """Generate and audit all 2,400 trajectories; write JSONL, Parquet shards, and audit manifest."""
    _verify_idr_parser()
    splits = generate_all_splits(base_seed=base_seed)
    audit = audit_splits(splits)
    audit["base_seed"] = base_seed
    audit["idr_parser_verified"] = True

    showcase = build_showcase_manifest(splits)
    audit["showcase_count"] = len(showcase)

    if audit_only:
        audit["parquet_exported"] = False
        audit["mode"] = "audit_only"
        print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)
        return audit

    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir = out_dir / "data"

    datasets_pkg = None
    if not skip_parquet:
        try:
            from datasets import Dataset, Features, Sequence, Value

            datasets_pkg = (Dataset, Features, Sequence, Value)
            parquet_dir.mkdir(parents=True, exist_ok=True)
        except ImportError:
            print(
                "[build_dataset] Warning: `datasets` package unavailable; writing JSONL + audit without Parquet shards.",
                file=sys.stderr,
                flush=True,
            )

    for split_name, rows in splits.items():
        jsonl_path = out_dir / f"{split_name}.jsonl"
        lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if datasets_pkg is not None:
            Dataset, Features, Sequence, Value = datasets_pkg
            features = Features(
                {
                    "id": Value("string"),
                    "split": Value("string"),
                    "expected_behavior": Value("string"),
                    "scenario_group": Value("string"),
                    "primary_tool": Value("string"),
                    "messages": Value("string"),
                    "tools": Value("string"),
                    "expected_json": Value("string"),
                    "entity_keys": Sequence(Value("string")),
                    "doc_ids": Sequence(Value("string")),
                    "query_signature": Value("string"),
                }
            )
            pq_dict = {
                "id": [r["id"] for r in rows],
                "split": [r["split"] for r in rows],
                "expected_behavior": [r["expected_behavior"] for r in rows],
                "scenario_group": [r["scenario_group"] for r in rows],
                "primary_tool": [r["primary_tool"] for r in rows],
                "messages": [json.dumps(r["messages"], ensure_ascii=False) for r in rows],
                "tools": [json.dumps(r["tools"], ensure_ascii=False) for r in rows],
                "expected_json": [r["expected_json"] for r in rows],
                "entity_keys": [r["entity_keys"] for r in rows],
                "doc_ids": [r["doc_ids"] for r in rows],
                "query_signature": [r["query_signature"] for r in rows],
            }
            ds = Dataset.from_dict(pq_dict, features=features)
            ds.to_parquet(str(parquet_dir / f"{split_name}-00000-of-00001.parquet"))

        print(f"[build_dataset] {split_name}: {len(rows)} samples", flush=True)

    audit["parquet_exported"] = datasets_pkg is not None
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "showcase_manifest.json").write_text(
        json.dumps(showcase, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[build_dataset] Audit passed: {json.dumps(audit, ensure_ascii=False)}", flush=True)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NusaTool-Bench 2,400-trajectory Indonesian agent dataset")
    parser.add_argument("--out-dir", type=Path, default=Path("out_nusatool_bench"))
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--audit-only", action="store_true", help="Verify schemas & zero-leakage in memory only")
    parser.add_argument("--skip-parquet", action="store_true", help="Write JSONL and audit without Parquet export")
    args = parser.parse_args()
    build_all(args.out_dir, base_seed=args.seed, audit_only=args.audit_only, skip_parquet=args.skip_parquet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
