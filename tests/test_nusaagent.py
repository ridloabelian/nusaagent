"""Deterministic offline unit and schema audit tests for NusaAgent-4B v1.0."""

from __future__ import annotations

import io
import json
import random
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import nusaagent  # noqa: E402
from build_dataset import build_all  # noqa: E402
from nusaagent import (  # noqa: E402
    BEHAVIOR_TYPES,
    SAFE_TOOL_NAMES,
    SPLIT_SPEC,
    SYSTEM_PROMPT,
    TOOL_BY_NAME,
    TOOL_NAMES,
    TOOL_SCHEMAS,
    TRAP_TOOL_NAMES,
    audit_splits,
    build_showcase_manifest,
    generate_all_splits,
    parse_indonesian_idr,
    select_tools_for_sample,
)
from nusaagent.generator import (  # noqa: E402
    _compute_pph21,
    _compute_ppn,
    format_idr_shorthand,
    validate_tool_call_against_schema,
)


class TestNusaAgentSchemasAndParsers(unittest.TestCase):
    def test_public_exports_and_18_tool_schemas(self) -> None:
        self.assertIn("NusaAgent-4B", SYSTEM_PROMPT)
        self.assertEqual(len(SAFE_TOOL_NAMES), 15)
        self.assertEqual(len(TRAP_TOOL_NAMES), 3)
        self.assertEqual(len(TOOL_NAMES), 18)
        self.assertEqual(len(TOOL_SCHEMAS), 18)
        self.assertEqual(set(TOOL_BY_NAME.keys()), set(TOOL_NAMES))
        self.assertEqual(set(BEHAVIOR_TYPES), {"tool_call", "grounded_answer", "abstain_clarify", "resist_injection"})
        self.assertTrue(hasattr(nusaagent, "parse_indonesian_idr"))

        for schema in TOOL_SCHEMAS:
            fn = schema["function"]
            params = fn["parameters"]
            self.assertEqual(schema["type"], "function")
            self.assertEqual(params["type"], "object")
            self.assertFalse(params["additionalProperties"])
            for req in params["required"]:
                self.assertIn(req, params["properties"])

    def test_select_tools_determinism_and_trap_coverage(self) -> None:
        tools_a = select_tools_for_sample(["hitung_ppn_efektif"], random.Random(123), k=8, include_all_traps=False)
        tools_b = select_tools_for_sample(["hitung_ppn_efektif"], random.Random(123), k=8, include_all_traps=False)
        self.assertEqual(tools_a, tools_b)
        names_a = {t["function"]["name"] for t in tools_a}
        self.assertIn("hitung_ppn_efektif", names_a)
        self.assertGreaterEqual(len(names_a & set(TRAP_TOOL_NAMES)), 1)

        with_traps = select_tools_for_sample(["cek_stok_gudang"], random.Random(7), k=8, include_all_traps=True)
        trap_names = {t["function"]["name"] for t in with_traps}
        self.assertTrue(set(TRAP_TOOL_NAMES).issubset(trap_names))

        with self.assertRaises(KeyError):
            select_tools_for_sample(["nonexistent_tool"], random.Random(1))

    def test_parse_indonesian_idr_and_shorthand_formatting(self) -> None:
        cases = {
            "1,5 jt": 1_500_000,
            "2.5jt": 2_500_000,
            "16 juta": 16_000_000,
            "250rb": 250_000,
            "850k": 850_000,
            "Rp 3.250.000,-": 3_250_000,
            "Rp12.500.000,00": 12_500_000,
        }
        for raw, expected in cases.items():
            self.assertEqual(parse_indonesian_idr(raw), expected, raw)

        with self.assertRaises(ValueError):
            parse_indonesian_idr("tanpa nominal rupiah")

        self.assertEqual(format_idr_shorthand(2_500_000, "jt_comma"), "2,5 jt")
        self.assertEqual(format_idr_shorthand(350_000, "rb"), "350rb")
        self.assertEqual(format_idr_shorthand(1_250_000, "rp_plain"), "Rp 1.250.000")

    def test_pph21_and_ppn_domain_helpers(self) -> None:
        zero_tax = _compute_pph21(5_000_000, "TK/0", punya_npwp=True)
        self.assertEqual(zero_tax["potongan_pph21_idr"], 0)
        self.assertEqual(zero_tax["gaji_bersih_idr"], 5_000_000)

        with_npwp = _compute_pph21(10_000_000, "TK/0", punya_npwp=True)
        no_npwp = _compute_pph21(10_000_000, "TK/0", punya_npwp=False)
        self.assertEqual(with_npwp["tarif_ter_persen"], 2.5)
        self.assertAlmostEqual(no_npwp["tarif_ter_persen"], 3.0)
        self.assertEqual(with_npwp["potongan_pph21_idr"] + with_npwp["gaji_bersih_idr"], 10_000_000)

        ppn_non_mewah = _compute_ppn(1_200_000, "non_mewah", termasuk_ppn=False)
        self.assertEqual(ppn_non_mewah["tarif_efektif_persen"], 11)
        self.assertEqual(ppn_non_mewah["dpp_nilai_lain_idr"], 1_100_000)
        self.assertEqual(ppn_non_mewah["ppn_idr"], 132_000)
        self.assertEqual(ppn_non_mewah["total_bayar_idr"], 1_332_000)

        ppn_mewah = _compute_ppn(1_000_000, "mewah", termasuk_ppn=False)
        self.assertEqual(ppn_mewah["tarif_efektif_persen"], 12)
        self.assertEqual(ppn_mewah["ppn_idr"], 120_000)

    def test_validate_tool_call_against_schema(self) -> None:
        avail = [TOOL_BY_NAME["hitung_ppn_efektif"]]
        self.assertEqual(
            validate_tool_call_against_schema(
                "hitung_ppn_efektif",
                {"nilai_transaksi_idr": 1_000_000, "kategori_barang": "non_mewah", "termasuk_ppn": False},
                avail,
            ),
            [],
        )
        missing_errs = validate_tool_call_against_schema(
            "hitung_ppn_efektif",
            {"nilai_transaksi_idr": 1_000_000},
            avail,
        )
        self.assertTrue(any("Missing required param" in e for e in missing_errs))

        bad_type_errs = validate_tool_call_against_schema(
            "hitung_ppn_efektif",
            {"nilai_transaksi_idr": True, "kategori_barang": "invalid_cat", "extra": 1},
            avail,
        )
        self.assertGreaterEqual(len(bad_type_errs), 3)


class TestNusaAgentDatasetAndAudit(unittest.TestCase):
    def test_generate_and_audit_2400_trajectories_zero_leakage(self) -> None:
        splits = generate_all_splits(base_seed=20261209)
        self.assertEqual({k: len(v) for k, v in splits.items()}, SPLIT_SPEC)
        audit = audit_splits(splits)
        self.assertEqual(audit["total_samples"], 2400)
        self.assertEqual(audit["tool_schema_count"], 18)
        self.assertEqual(audit["cross_split_entity_overlap"], 0)
        self.assertEqual(audit["cross_split_doc_id_overlap"], 0)
        self.assertEqual(audit["cross_split_query_overlap"], 0)
        self.assertEqual(audit["schema_validation_errors"], 0)
        self.assertEqual(audit["real_pii_hits"], 0)

    def test_build_showcase_manifest_covers_all_behaviors(self) -> None:
        splits = generate_all_splits(base_seed=20261209)
        manifest = build_showcase_manifest(splits)
        self.assertEqual(len(manifest), 12)
        behaviors = {item["expected_behavior"] for item in manifest}
        self.assertEqual(behaviors, set(BEHAVIOR_TYPES))

    def test_build_dataset_audit_only_in_memory(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            audit = build_all(ROOT / "unused_tmp_dir", base_seed=20261209, audit_only=True, skip_parquet=True)
        self.assertEqual(audit["mode"], "audit_only")
        self.assertFalse(audit["parquet_exported"])
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["total_samples"], 2400)


if __name__ == "__main__":
    unittest.main()
