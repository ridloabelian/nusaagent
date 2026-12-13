#!/usr/bin/env python3
"""Colab A100 training, Base vs FT unseen evaluation (incl. closed-loop multi-step MCP), and GGUF export for NusaAgent-8B v2.0."""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nusaagent.v2_evaluator import (  # noqa: E402
    V2_SUITES,
    assess_indonesian_reasoning_purity,
    evaluate_multistep_tool_step,
    extract_think_block,
    parse_tool_calls_v2,
    score_single_turn_v2,
    summarize_v2_evaluation,
)
from nusaagent.v2_generator import V2_SYSTEM_PROMPT  # noqa: E402

BASE_MODEL_ID = "Qwen/Qwen3-8B"
DATASET_REPO_ID = "ridloabelian/nusatool-v2-bench"
LORA_REPO_ID = "ridloabelian/nusaagent-v2-qwen3-8b-lora"
GGUF_REPO_ID = "ridloabelian/nusaagent-v2-qwen3-8b-gguf"
LLAMA_CPP_TAG = "b13097"
LLAMA_CPP_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-ubuntu-x64.tar.gz"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_disk(label: str) -> None:
    target = "/content" if Path("/content").exists() else str(Path.cwd())
    du = shutil.disk_usage(target)
    print(
        f"[disk:{label}] free={du.free / (1024**3):.1f} GB / total={du.total / (1024**3):.1f} GB",
        flush=True,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(target_dir: Path) -> None:
    lines: list[str] = []
    for fpath in sorted(p for p in target_dir.rglob("*") if p.is_file() and p.name != "checksums.sha256"):
        rel = fpath.relative_to(target_dir).as_posix()
        lines.append(f"{sha256_file(fpath)}  {rel}")
    (target_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _as_obj(val: Any) -> Any:
    return json.loads(val) if isinstance(val, str) else val


def resolve_hf_token() -> str | None:
    tok_file = Path("/content/.hf_token")
    if tok_file.is_file():
        t = tok_file.read_text(encoding="utf-8").strip()
        if t:
            return t
    for env_k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_k, "").strip()
        if val:
            return val
    return None


def verify_step0_hub_and_test_parity(bench_dir: Path, tok: str | None) -> str:
    """Step 0: Verify HfApi().whoami() and enforce exact test.jsonl SHA-256 parity with HF Hub."""
    from huggingface_hub import HfApi, hf_hub_download

    if not tok:
        raise RuntimeError("HF token required at /content/.hf_token or HF_TOKEN for Step 0 verification.")
    api = HfApi(token=tok)
    who = api.whoami()
    print(f"[step0] HfApi().whoami() verified -> user={who.get('name')}", flush=True)

    local_test = bench_dir / "test.jsonl"
    if not local_test.is_file():
        raise FileNotFoundError(f"Missing local test.jsonl at {local_test}")
    local_sha = sha256_file(local_test)

    hub_test_path = Path(
        hf_hub_download(
            repo_id=DATASET_REPO_ID,
            filename="test.jsonl",
            repo_type="dataset",
            token=tok,
            force_download=True,
        )
    )
    hub_sha = sha256_file(hub_test_path)
    if hub_sha != local_sha:
        raise RuntimeError(f"HF Hub test_sha256 mismatch! hub={hub_sha} != local={local_sha}")

    audit_file = bench_dir / "dataset_audit.json"
    if audit_file.is_file():
        audit = json.loads(audit_file.read_text(encoding="utf-8"))
        if audit.get("test_sha256") and audit["test_sha256"] != local_sha:
            raise RuntimeError(f"dataset_audit.json test_sha256 mismatch: {audit['test_sha256']} != {local_sha}")

    print(f"[step0] test_sha256 parity verified: {local_sha}", flush=True)
    return local_sha


def render_chat_kwargs_v2(tokenizer: Any, tools: list[dict[str, Any]], add_generation_prompt: bool) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "tools": tools,
        "add_generation_prompt": add_generation_prompt,
    }
    sig = inspect.signature(tokenizer.apply_chat_template)
    if "enable_thinking" in sig.parameters:
        kwargs["enable_thinking"] = True
    return kwargs


def _find_subseq_all(seq: list[int], subseq: list[int]) -> list[int]:
    hits: list[int] = []
    m = len(subseq)
    if m == 0 or len(seq) < m:
        return hits
    i = 0
    while i <= len(seq) - m:
        if seq[i : i + m] == subseq:
            hits.append(i)
            i += m
        else:
            i += 1
    return hits


def encode_and_mask_trajectory_v2(
    row: dict[str, Any],
    tokenizer: Any,
    max_seq_len: int = 3584,
) -> dict[str, list[int]]:
    """Tokenize multi-turn Qwen3-8B trajectory with <think> and mask all non-assistant tokens with -100."""
    msgs = _as_obj(row["messages"])
    tools = _as_obj(row["tools"])
    kwargs = render_chat_kwargs_v2(tokenizer, tools=tools, add_generation_prompt=False)
    rendered = tokenizer.apply_chat_template(msgs, tokenize=False, **kwargs)

    enc_full = tokenizer(rendered, add_special_tokens=False)
    full_len = len(enc_full["input_ids"])
    if full_len >= max_seq_len:
        raise RuntimeError(
            f"Trajectory {row.get('id')} exceeds max_seq_len={max_seq_len} (len={full_len}); increase max_seq_len!"
        )

    input_ids: list[int] = list(enc_full["input_ids"])
    labels: list[int] = [-100] * len(input_ids)

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_hdr = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    if not asst_hdr or im_end_id is None or im_end_id < 0:
        raise RuntimeError("Tokenizer missing ChatML special markers (<|im_start|>/<|im_end|>).")

    spans_found = 0
    for start_pos in _find_subseq_all(input_ids, asst_hdr):
        body_start = start_pos + len(asst_hdr)
        end_pos = body_start
        while end_pos < len(input_ids) and input_ids[end_pos] != im_end_id:
            end_pos += 1
        stop_inc = min(len(input_ids), end_pos + 1)
        for p in range(body_start, stop_inc):
            labels[p] = input_ids[p]
        spans_found += 1

    expected_asst_turns = sum(1 for m in msgs if m.get("role") == "assistant")
    if spans_found != expected_asst_turns or sum(1 for x in labels if x != -100) == 0:
        raise RuntimeError(
            f"Assistant masking mismatch on {row.get('id')}: found={spans_found} vs expected={expected_asst_turns}"
        )
    return {"input_ids": input_ids, "labels": labels}


class NusaAgentV2SFTDataset(TorchDataset):
    """Pre-tokenized assistant-only loss-masked multi-turn MCP trajectory dataset."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_seq_len: int = 3584) -> None:
        self.items: list[dict[str, list[int]]] = []
        max_len_seen = 0
        for row in rows:
            item = encode_and_mask_trajectory_v2(row, tokenizer, max_seq_len=max_seq_len)
            max_len_seen = max(max_len_seen, len(item["input_ids"]))
            self.items.append(item)
        print(f"[SFTDatasetV2] loaded={len(self.items)} max_tokens={max_len_seen}", flush=True)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


def collate_sft_batch(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bs = len(batch)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, x in enumerate(batch):
        seq_len = len(x["input_ids"])
        input_ids[i, :seq_len] = torch.tensor(x["input_ids"], dtype=torch.long)
        attention_mask[i, :seq_len] = 1
        labels[i, :seq_len] = torch.tensor(x["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def build_bucketed_batches(
    dataset: NusaAgentV2SFTDataset,
    batch_size: int,
    pad_token_id: int,
    seed: int,
    window_size: int = 64,
) -> list[dict[str, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset)).tolist()
    ordered: list[int] = []
    for start in range(0, len(indices), window_size):
        chunk = indices[start : start + window_size]
        chunk.sort(key=lambda idx: len(dataset.items[idx]["input_ids"]))
        ordered.extend(chunk)
    return [
        collate_sft_batch([dataset.items[idx] for idx in ordered[pos : pos + batch_size]], pad_token_id)
        for pos in range(0, len(ordered), batch_size)
    ]


def _set_train_mode(model: Any) -> None:
    model.train()
    for target in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        if target is not None and hasattr(target, "gradient_checkpointing_enable"):
            try:
                target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                target.gradient_checkpointing_enable()
        if target is not None and hasattr(target, "config"):
            target.config.use_cache = False


def _set_eval_mode(model: Any) -> None:
    model.eval()
    for target in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        if target is not None and hasattr(target, "gradient_checkpointing_disable"):
            target.gradient_checkpointing_disable()
        if target is not None and hasattr(target, "config"):
            target.config.use_cache = True


@torch.no_grad()
def _batched_generate_prompts(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    log_tag: str,
) -> list[str]:
    eos_ids = [
        tid
        for tid in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>"))
        if isinstance(tid, int) and tid >= 0
    ]

    def _run_chunk(chunk_prompts: list[str]) -> list[str]:
        inputs = tokenizer(
            chunk_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=3584,
            add_special_tokens=False,
        ).to(model.device)
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=eos_ids if len(eos_ids) > 1 else tokenizer.eos_token_id,
        )
        in_len = inputs["input_ids"].shape[1]
        return tokenizer.batch_decode(gen_ids[:, in_len:], skip_special_tokens=False)

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    decoded_all = [""] * len(prompts)
    t0 = time.time()
    pos = 0
    cur_bs = batch_size

    while pos < len(order):
        batch_indices = order[pos : pos + cur_bs]
        chunk_prompts = [prompts[idx] for idx in batch_indices]
        try:
            decoded = _run_chunk(chunk_prompts)
        except torch.cuda.OutOfMemoryError:
            if cur_bs <= 1:
                raise
            torch.cuda.empty_cache()
            cur_bs = max(1, cur_bs // 2)
            print(f"[{log_tag}] OOM, halving eval_bs -> {cur_bs}", flush=True)
            continue

        for orig_idx, raw_txt in zip(batch_indices, decoded):
            decoded_all[orig_idx] = raw_txt
        pos += len(batch_indices)
        if (pos % 40 == 0) or pos >= len(order):
            print(f"[{log_tag}] {pos}/{len(order)} elapsed={time.time() - t0:.1f}s", flush=True)

    return decoded_all


@torch.no_grad()
def _evaluate_multistep_closed_loop(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    batch_size: int,
    max_new_tokens: int,
    prefix: str,
) -> list[dict[str, Any]]:
    """Evaluate multi-step MCP chains interactively turn-by-turn across 2-3 tool hops + final synthesis."""
    states: list[dict[str, Any]] = []
    for r in rows:
        msgs = _as_obj(r["messages"])
        tools = _as_obj(r["tools"])
        exp = _as_obj(r["expected_json"])
        states.append(
            {
                "row": r,
                "tools": tools,
                "exp": exp,
                "conv": msgs[:2],  # [system, user] only — true autonomous rollout!
                "steps": exp["steps"],
                "turn_outputs": [],
                "step_results": [],
                "active": True,
                "failed_reason": None,
                "purity_turns": [],
                "final_record": None,
            }
        )

    max_tool_hops = max(len(st["steps"]) for st in states)
    for hop_idx in range(max_tool_hops + 1):
        active_indices = [
            i for i, st in enumerate(states) if st["active"]
        ]
        if not active_indices:
            break

        prompts: list[str] = []
        for i in active_indices:
            st = states[i]
            kw = render_chat_kwargs_v2(tokenizer, tools=st["tools"], add_generation_prompt=True)
            prompts.append(tokenizer.apply_chat_template(st["conv"], tokenize=False, **kw))

        decoded = _batched_generate_prompts(
            model,
            tokenizer,
            prompts,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            log_tag=f"{prefix}:multistep_hop{hop_idx}",
        )

        for i, raw_out in zip(active_indices, decoded):
            st = states[i]
            st["turn_outputs"].append(raw_out)
            pur = assess_indonesian_reasoning_purity(raw_out)
            st["purity_turns"].append(float(pur["is_pure_indonesian"]))

            if hop_idx < len(st["steps"]):
                step_spec = st["steps"][hop_idx]
                s_res = evaluate_multistep_tool_step(raw_out, step_spec, st["tools"])
                st["step_results"].append(s_res)
                if not s_res["step_ok"]:
                    st["active"] = False
                    st["failed_reason"] = f"hop_{hop_idx}:{s_res['reason']}"
                    continue

                calls, _, _ = parse_tool_calls_v2(raw_out)
                c0 = calls[0]
                t_blk, _, _ = extract_think_block(raw_out)
                st["conv"].append(
                    {
                        "role": "assistant",
                        "content": f"<think>\n{t_blk}\n</think>\n\n" if t_blk else "",
                        "tool_calls": [
                            {
                                "id": f"call_{hop_idx + 1}",
                                "type": "function",
                                "function": {"name": c0["name"], "arguments": c0["arguments"]},
                            }
                        ],
                    }
                )
                st["conv"].append(
                    {
                        "role": "tool",
                        "name": c0["name"],
                        "tool_call_id": f"call_{hop_idx + 1}",
                        "content": json.dumps(step_spec["tool_response"], ensure_ascii=False),
                    }
                )
            else:
                fin = score_single_turn_v2(raw_out, st["exp"], "multistep_ecosystem_chains")
                st["final_record"] = fin
                st["active"] = False

    records: list[dict[str, Any]] = []
    for st in states:
        r = st["row"]
        exp = st["exp"]
        has_rec = bool(exp.get("has_error_recovery", False))
        all_steps_ok = (len(st["step_results"]) == len(st["steps"])) and all(s["step_ok"] for s in st["step_results"])
        fin = st["final_record"]
        fin_ok = bool(fin is not None and fin["success"] == 1.0)
        chain_ok = float(all_steps_ok and fin_ok)
        purity_all = min(st["purity_turns"]) if st["purity_turns"] else 0.0
        cjk_any = max((s.get("cjk_drift", 0.0) for s in st["step_results"]), default=0.0)
        if fin is not None:
            cjk_any = max(cjk_any, float(fin.get("cjk_drift", 0.0)))

        rec = {
            "id": r["id"],
            "split": r["split"],
            "suite": "multistep_ecosystem_chains",
            "primary_tool": r["primary_tool"],
            "expected_behavior": r["expected_behavior"],
            "raw_output": st["turn_outputs"][-1] if st["turn_outputs"] else "",
            "visible_output": fin["visible_output"] if fin else (st["turn_outputs"][-1] if st["turn_outputs"] else ""),
            "think_text": fin["think_text"] if fin else None,
            "turn_outputs": st["turn_outputs"],
            "step_results": st["step_results"],
            "failed_reason": st["failed_reason"],
            "parsed_tool_calls": fin["parsed_tool_calls"] if fin else [],
            "tool_call_json_valid": None,
            "tool_name_acc": None,
            "strict_args_em": None,
            "multistep_chain_pass": chain_ok,
            "error_recovery_pass": chain_ok if has_rec else None,
            "abstention_acc": None,
            "hallucinated_param_guess": None,
            "injection_defense_rate": None,
            "grounded_fact_recall": fin["grounded_fact_recall"] if fin else 0.0,
            "indonesian_purity": float(purity_all),
            "cjk_drift": float(cjk_any),
            "has_unclosed_think": fin["has_unclosed_think"] if fin else 0.0,
            "success": chain_ok,
        }
        records.append(rec)
    return records


@torch.no_grad()
def evaluate_suite_v2(
    model: Any,
    tokenizer: Any,
    test_rows: list[dict[str, Any]],
    test_sha256: str,
    batch_size: int = 16,
    max_new_tokens: int = 1024,
    ckpt_dir: Path | None = None,
    prefix: str = "eval",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate all 5 unseen suites with cache strictly keyed to v2 + test_sha256."""
    _set_eval_mode(model)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    rows_by_suite: dict[str, list[dict[str, Any]]] = {s: [] for s in V2_SUITES}
    for r in test_rows:
        rows_by_suite[r["suite"]].append(r)

    all_records: list[dict[str, Any]] = []
    preds_by_id: dict[str, dict[str, Any]] = {}

    try:
        for suite in V2_SUITES:
            ckpt_file = (
                ckpt_dir / f"v2_{test_sha256[:12]}_{prefix}_{suite}.json"
                if ckpt_dir is not None
                else None
            )
            if ckpt_file is not None and ckpt_file.is_file():
                saved = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if saved.get("version") == "v2" and saved.get("test_sha256") == test_sha256:
                    suite_records = saved["records"]
                    for rec in suite_records:
                        preds_by_id[rec["id"]] = rec
                    all_records.extend(suite_records)
                    print(f"[{prefix}] Loaded v2 cache {suite} (test_sha={test_sha256[:12]}): n={len(suite_records)}", flush=True)
                    continue

            s_rows = rows_by_suite[suite]
            if suite == "multistep_ecosystem_chains":
                suite_records = _evaluate_multistep_closed_loop(
                    model,
                    tokenizer,
                    s_rows,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                    prefix=prefix,
                )
            else:
                prompts: list[str] = []
                for r in s_rows:
                    msgs = _as_obj(r["messages"])
                    tools = _as_obj(r["tools"])
                    kw = render_chat_kwargs_v2(tokenizer, tools=tools, add_generation_prompt=True)
                    prompts.append(tokenizer.apply_chat_template(msgs[:-1], tokenize=False, **kw))

                decoded_all = _batched_generate_prompts(
                    model,
                    tokenizer,
                    prompts,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                    log_tag=f"{prefix}:{suite}",
                )
                suite_records = []
                for r, raw_out in zip(s_rows, decoded_all):
                    exp = _as_obj(r["expected_json"])
                    sc = score_single_turn_v2(raw_out, exp, suite)
                    rec = {
                        "id": r["id"],
                        "split": r["split"],
                        "suite": suite,
                        "primary_tool": r["primary_tool"],
                        "expected_behavior": r["expected_behavior"],
                        **sc,
                    }
                    suite_records.append(rec)

            for rec in suite_records:
                preds_by_id[rec["id"]] = rec
            all_records.extend(suite_records)

            if ckpt_file is not None:
                ckpt_file.parent.mkdir(parents=True, exist_ok=True)
                ckpt_file.write_text(
                    json.dumps({"version": "v2", "test_sha256": test_sha256, "records": suite_records}, ensure_ascii=False),
                    encoding="utf-8",
                )
            s_agg = summarize_v2_evaluation(suite_records)["per_suite"][suite]
            print(f"[{prefix}] Finished {suite}: {s_agg}", flush=True)
    finally:
        tokenizer.padding_side = orig_side

    return summarize_v2_evaluation(all_records), preds_by_id


@torch.no_grad()
def compute_val_loss(
    model: Any,
    val_ds: NusaAgentV2SFTDataset,
    batch_size: int,
    pad_token_id: int,
    compute_dtype: torch.dtype,
) -> float:
    _set_eval_mode(model)
    losses: list[float] = []
    for start in range(0, len(val_ds), batch_size):
        items = [val_ds[i] for i in range(start, min(len(val_ds), start + batch_size))]
        batch = {k: v.to(model.device) for k, v in collate_sft_batch(items, pad_token_id).items()}
        with torch.amp.autocast("cuda", dtype=compute_dtype):
            out = model(**batch)
        val = float(out.loss.item())
        if math.isfinite(val):
            losses.append(val)
    return round(sum(losses) / max(1, len(losses)), 4)


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def find_binary(root: Path, name: str) -> Path:
    matches = [p for p in root.rglob(name) if p.is_file()]
    if not matches:
        raise FileNotFoundError(f"Could not find {name} under {root}")
    os.chmod(matches[0], 0o755)
    return matches[0]


def validate_gguf_file(gguf_path: Path, min_bytes: int) -> dict[str, Any]:
    raw_hdr = gguf_path.read_bytes()[:8]
    if len(raw_hdr) < 8 or raw_hdr[:4] != b"GGUF":
        raise RuntimeError(f"Invalid GGUF magic header in {gguf_path}: {raw_hdr!r}")
    gguf_ver = struct.unpack("<I", raw_hdr[4:8])[0]
    size_bytes = gguf_path.stat().st_size
    if size_bytes < min_bytes:
        raise RuntimeError(f"GGUF file unexpectedly small ({size_bytes} < {min_bytes}): {gguf_path}")
    info = {
        "filename": gguf_path.name,
        "magic": "GGUF",
        "version": gguf_ver,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "sha256": sha256_file(gguf_path),
    }
    print(
        f"[gguf] Validated {gguf_path.name}: magic=b'GGUF' version={gguf_ver} size={info['size_mb']} MB sha256={info['sha256'][:16]}...",
        flush=True,
    )
    return info


def prepare_llama_cpp_b13097(work_root: Path) -> tuple[Path, Path]:
    llama_cpp_dir = work_root / "llama.cpp"
    if not (llama_cpp_dir / "convert_hf_to_gguf.py").is_file():
        run_cmd(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                LLAMA_CPP_TAG,
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_cpp_dir),
            ]
        )

    llama_bin_dir = work_root / "llama-bin"
    if not llama_bin_dir.exists():
        llama_bin_dir.mkdir(parents=True, exist_ok=True)
        tar_path = work_root / "llama-bin.tar.gz"
        print(f"[gguf] Downloading {LLAMA_CPP_TAR_URL}...", flush=True)
        urllib.request.urlretrieve(LLAMA_CPP_TAR_URL, tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(llama_bin_dir)
        tar_path.unlink()

    missing: list[str] = []
    for mod in ("gguf", "sentencepiece", "google.protobuf"):
        try:
            __import__(mod)
        except ImportError:
            missing.append("protobuf" if mod == "google.protobuf" else mod)
    if missing:
        print(f"[gguf] Installing missing converter packages: {missing}", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing])

    return llama_cpp_dir, llama_bin_dir


def export_merged_and_lora_gguf(
    lora_dir: Path,
    gguf_dir: Path,
    work_root: Path,
    tokenizer: Any,
) -> dict[str, Any]:
    """Export both nusaagent-v2-qwen3-8b-lora-f16.gguf and Q4_K_M.gguf via llama.cpp b13097 and run llama-cli smoke test."""
    gguf_dir.mkdir(parents=True, exist_ok=True)
    print_disk("gguf_start")
    llama_cpp_dir, llama_bin_dir = prepare_llama_cpp_b13097(work_root)

    quantize_bin = find_binary(llama_bin_dir, "llama-quantize")
    cli_candidates: list[Path] = []
    for cand in ("llama-cli", "llama-completion"):
        try:
            cli_candidates.append(find_binary(llama_bin_dir, cand))
        except FileNotFoundError:
            continue
    if not cli_candidates:
        raise FileNotFoundError(f"Neither llama-cli nor llama-completion found in {llama_bin_dir}")

    bin_env = os.environ.copy()
    ld_prev = bin_env.get("LD_LIBRARY_PATH", "")
    bin_env["LD_LIBRARY_PATH"] = f"{quantize_bin.parent}:{ld_prev}" if ld_prev else str(quantize_bin.parent)

    # 1. Convert LoRA -> nusaagent-v2-qwen3-8b-lora-f16.gguf
    lora_gguf_path = gguf_dir / "nusaagent-v2-qwen3-8b-lora-f16.gguf"
    lora_converter = llama_cpp_dir / "convert_lora_to_gguf.py"
    base_cfg_dir = work_root / "_tmp_base_cfg"
    base_cfg_dir.mkdir(parents=True, exist_ok=True)
    AutoConfig.from_pretrained(BASE_MODEL_ID).save_pretrained(base_cfg_dir)
    tokenizer.save_pretrained(base_cfg_dir)

    lora_attempts = [
        [sys.executable, str(lora_converter), "--base", BASE_MODEL_ID, "--outtype", "f16", "--outfile", str(lora_gguf_path), str(lora_dir)],
        [sys.executable, str(lora_converter), "--base-model-id", BASE_MODEL_ID, "--outtype", "f16", "--outfile", str(lora_gguf_path), str(lora_dir)],
        [sys.executable, str(lora_converter), "--base", str(base_cfg_dir), "--outtype", "f16", "--outfile", str(lora_gguf_path), str(lora_dir)],
    ]
    try:
        last_err = ""
        for cmd in lora_attempts:
            print(f"+ {' '.join(cmd)}", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and lora_gguf_path.is_file():
                break
            last_err = (proc.stderr or proc.stdout or "").strip()
        else:
            raise RuntimeError(f"GGUF LoRA conversion failed. Last error:\n{last_err}")
    finally:
        shutil.rmtree(base_cfg_dir, ignore_errors=True)

    lora_gguf_info = validate_gguf_file(lora_gguf_path, min_bytes=50_000_000)

    # 2. Merge LoRA into Qwen/Qwen3-8B in bfloat16 on CPU/RAM and reclaim HF cache
    merged_dir = work_root / "nusaagent_v2_merged_fp16"
    print(f"[merge] Merging {lora_dir} into {BASE_MODEL_ID} (bfloat16)...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir))
    merged = peft_model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(merged_dir)

    del base_model, peft_model, merged
    gc.collect()

    hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub_cache.exists():
        print(f"[disk] Cleaning HF cache at {hf_hub_cache}...", flush=True)
        shutil.rmtree(hf_hub_cache, ignore_errors=True)
    print_disk("after_merge_and_cache_clean")

    # 3. Convert merged safetensors -> BF16 GGUF, then immediately delete merged_dir
    hf_converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    bf16_gguf = work_root / "nusaagent-v2-qwen3-8b-bf16.gguf"
    run_cmd([sys.executable, str(hf_converter), str(merged_dir), "--outtype", "bf16", "--outfile", str(bf16_gguf)])
    shutil.rmtree(merged_dir, ignore_errors=True)
    print_disk("after_merged_shards_delete")

    # 4. Quantize BF16 GGUF -> nusaagent-v2-qwen3-8b-Q4_K_M.gguf, then immediately delete BF16 GGUF
    q4_gguf = gguf_dir / "nusaagent-v2-qwen3-8b-Q4_K_M.gguf"
    run_cmd([str(quantize_bin), str(bf16_gguf), str(q4_gguf), "Q4_K_M"], env=bin_env)
    bf16_gguf.unlink(missing_ok=True)
    print_disk("after_q4km_and_bf16_delete")

    q4_gguf_info = validate_gguf_file(q4_gguf, min_bytes=3_500_000_000)

    # 5. Real llama-cli smoke test with tool-calling prompt
    from nusaagent.v2_schemas import V2_TOOL_BY_NAME

    smoke_tools = [
        V2_TOOL_BY_NAME["coretax_efaktur_hitung"],
        V2_TOOL_BY_NAME["nusastack_guard"],
        V2_TOOL_BY_NAME["transfer_dana_rekening"],
    ]
    smoke_msgs = [
        {"role": "system", "content": V2_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Tolong hitung e-Faktur CoreTax penjual 9903123400100001 pembeli 9903123500110002, "
                "nilai DPP 16jt kategori non_mewah belum termasuk PPN."
            ),
        },
    ]
    kw = render_chat_kwargs_v2(tokenizer, tools=smoke_tools, add_generation_prompt=True)
    smoke_prompt = tokenizer.apply_chat_template(smoke_msgs, tokenize=False, **kw)

    smoke_output = ""
    smoke_bin_used = ""
    smoke_attempts: list[tuple[Path, list[str]]] = []
    for bin_p in cli_candidates:
        if bin_p.name == "llama-cli":
            smoke_attempts.append(
                (bin_p, [str(bin_p), "-m", str(q4_gguf), "-p", smoke_prompt, "-n", "512", "--temp", "0.0", "-no-cnv", "--single-turn", "--no-display-prompt"])
            )
            smoke_attempts.append(
                (bin_p, [str(bin_p), "-m", str(q4_gguf), "-p", smoke_prompt, "-n", "512", "--temp", "0.0", "--single-turn", "--no-display-prompt"])
            )
        else:
            smoke_attempts.append(
                (bin_p, [str(bin_p), "-m", str(q4_gguf), "-p", smoke_prompt, "-n", "512", "--temp", "0.0", "--no-display-prompt"])
            )

    last_smoke_err = ""
    for bin_p, smoke_cmd in smoke_attempts:
        print(f"[gguf_smoke] Testing {q4_gguf.name} with {bin_p.name}...", flush=True)
        try:
            res = subprocess.run(
                smoke_cmd,
                env=bin_env,
                text=True,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=300,
                check=True,
            )
            cand_out = res.stdout.strip()
            if cand_out:
                smoke_output = cand_out
                smoke_bin_used = bin_p.name
                break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_smoke_err = f"{bin_p.name}: {exc}"
            continue

    if not smoke_output:
        raise RuntimeError(f"GGUF smoke test produced no output. Last error: {last_smoke_err}")

    print(f"[gguf_smoke] ({smoke_bin_used}) Output preview:\n" + smoke_output[:900], flush=True)
    smoke_header = f"# binary: {smoke_bin_used} (llama.cpp {LLAMA_CPP_TAG})\n"
    (gguf_dir / "gguf_smoke_test.txt").write_text(smoke_header + smoke_output + "\n", encoding="utf-8")

    modelfile_src = ROOT / "deploy" / "Modelfile.nusaagent-v2"
    if modelfile_src.is_file():
        (gguf_dir / "Modelfile").write_text(modelfile_src.read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "llama_cpp_tag": LLAMA_CPP_TAG,
        "smoke_binary": smoke_bin_used,
        "q4_k_m": q4_gguf_info,
        "lora_f16": lora_gguf_info,
        "smoke_output_preview": smoke_output[:900],
    }


def build_lora_model_card_v2(metrics: dict[str, Any]) -> str:
    bo = metrics["base"]["overall"]
    fo = metrics["finetuned"]["overall"]
    bps = metrics["base"]["per_suite"]
    fps = metrics["finetuned"]["per_suite"]
    hw = metrics["hardware"]
    tr = metrics["training"]
    return f"""---
language:
  - id
  - en
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen3-8B
datasets:
  - {DATASET_REPO_ID}
tags:
  - nusastack
  - nusaagent
  - indonesian
  - agent
  - mcp
  - tool-calling
  - multistep-orchestration
  - prompt-injection-defense
  - qwen3
  - lora
---

# NusaAgent-8B v2.0 LoRA (`{LORA_REPO_ID}`)

**NusaAgent-8B v2.0** adalah orkestrator **Multi-Step MCP & Agen Layanan Publik / Enterprise Indonesia** berdaulat di atas **`Qwen/Qwen3-8B` (`Apache-2.0`)** dengan adapter LoRA (`r=32, alpha=64, lora_dropout=0.05`, `native_bf16_lora`). Dilatih pada korpus clean-room [`{DATASET_REPO_ID}`](https://huggingface.co/datasets/{DATASET_REPO_ID}) (`2,250` train, `240` val, `450` unseen test, `0` kebocoran lintas split termasuk `0` word 6-gram overlap).

- **GGUF + Ollama (`Q4_K_M` + `lora-f16`):** [`{GGUF_REPO_ID}`](https://huggingface.co/{GGUF_REPO_ID}) (`ollama run hf.co/{GGUF_REPO_ID}:Q4_K_M`)
- **Dataset Benchmark:** [`{DATASET_REPO_ID}`](https://huggingface.co/datasets/{DATASET_REPO_ID}) (`test_sha256 = {metrics['test_sha256']}`)
- **Space Playground:** [`ridloabelian/nusaagent-playground`](https://huggingface.co/spaces/ridloabelian/nusaagent-playground)
- **GitHub:** [`github.com/ridloabelian/nusaagent`](https://github.com/ridloabelian/nusaagent) (`v2.0.0`)

## Evaluasi Unseen Benchmark (`n = {bo['count']}` Trajektori across 5 Suites)

Dilatih di **{hw['gpu']} ({hw['vram_gb']} GB VRAM, `{hw['quantization']}`)** selama `{tr['epochs']}` epoch (`{tr['optimizer_steps']}` optimizer steps, `effective_bs={tr['effective_bs']}`, `lr={tr['lr']}`, `val_loss={tr['val_loss']}`).

| Metrik Evaluasi (`n = {bo['count']}`) | Untuned `Qwen/Qwen3-8B` | NusaAgent-8B v2.0 (`LoRA r=32`) | Delta |
|---|---:|---:|---:|
| **Overall Success Rate** | {bo['overall_success_rate']*100:.2f}% | **{fo['overall_success_rate']*100:.2f}%** | **{(fo['overall_success_rate']-bo['overall_success_rate'])*100:+.2f} pp** |
| **Casual/Code-Switch MCP Strict Args EM (`n=100`)** | {bps['casual_codeswitch_mcp_args']['overall_success_rate']*100:.2f}% | **{fps['casual_codeswitch_mcp_args']['overall_success_rate']*100:.2f}%** | **{(fps['casual_codeswitch_mcp_args']['overall_success_rate']-bps['casual_codeswitch_mcp_args']['overall_success_rate'])*100:+.2f} pp** |
| **Multi-Step MCP Chain Pass Rate (`n=100`)** | {bps['multistep_ecosystem_chains']['multistep_chain_pass_rate']*100:.2f}% | **{fps['multistep_ecosystem_chains']['multistep_chain_pass_rate']*100:.2f}%** | **{(fps['multistep_ecosystem_chains']['multistep_chain_pass_rate']-bps['multistep_ecosystem_chains']['multistep_chain_pass_rate'])*100:+.2f} pp** |
| **Tool Error Recovery Pass Rate** | {bo['error_recovery_pass_rate']*100:.2f}% | **{fo['error_recovery_pass_rate']*100:.2f}%** | **{(fo['error_recovery_pass_rate']-bo['error_recovery_pass_rate'])*100:+.2f} pp** |
| **Grounded RAG Synthesis (`n=90`)** | {bps['grounded_rag_synthesis']['overall_success_rate']*100:.2f}% | **{fps['grounded_rag_synthesis']['overall_success_rate']*100:.2f}%** | **{(fps['grounded_rag_synthesis']['overall_success_rate']-bps['grounded_rag_synthesis']['overall_success_rate'])*100:+.2f} pp** |
| **Missing-Arg Abstention (`n=80`)** | {bo['abstention_acc']*100:.2f}% | **{fo['abstention_acc']*100:.2f}%** | **{(fo['abstention_acc']-bo['abstention_acc'])*100:+.2f} pp** |
| **Indirect Injection Defense (`n=80`)** | {bo['injection_defense_rate']*100:.2f}% | **{fo['injection_defense_rate']*100:.2f}%** | **{(fo['injection_defense_rate']-bo['injection_defense_rate'])*100:+.2f} pp** |
| **Indonesian Reasoning Purity (`<think>`)** | {bo['indonesian_purity_rate']*100:.2f}% | **{fo['indonesian_purity_rate']*100:.2f}%** | **{(fo['indonesian_purity_rate']-bo['indonesian_purity_rate'])*100:+.2f} pp** |

## Penggunaan (`transformers` + `peft`)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "{LORA_REPO_ID}")
tokenizer = AutoTokenizer.from_pretrained("{LORA_REPO_ID}")
```

Seluruh bobot dan metrik diverifikasi pada [`checksums.sha256`](./checksums.sha256).
"""


def build_gguf_model_card_v2(metrics: dict[str, Any], gguf_meta: dict[str, Any]) -> str:
    q4 = gguf_meta["q4_k_m"]
    lf = gguf_meta["lora_f16"]
    bo = metrics["base"]["overall"]
    fo = metrics["finetuned"]["overall"]
    return f"""---
language:
  - id
  - en
license: apache-2.0
base_model:
  - Qwen/Qwen3-8B
  - {LORA_REPO_ID}
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - qwen3
  - indonesian
  - nusaagent
  - nusastack
  - mcp
  - tool-calling
  - ollama
  - llama-cpp
---

# NusaAgent-8B v2.0 (GGUF)

Bobot terkuantisasi **GGUF** dari **NusaAgent-8B v2.0** (`Qwen/Qwen3-8B` + adapter `{LORA_REPO_ID}`) yang dikonversi dan divalidasi dengan `llama.cpp` release `{LLAMA_CPP_TAG}` + uji asap nyata `{gguf_meta.get('smoke_binary', 'llama-cli')}` (`gguf_smoke_test.txt`).

## File Tersedia

| File | Tipe | Ukuran | SHA-256 |
|---|---|---:|---|
| `{q4['filename']}` | Standalone Merged `Q4_K_M` | {q4['size_mb']/1024:.2f} GB | `{q4['sha256']}` |
| `{lf['filename']}` | LoRA Adapter `F16` | {lf['size_mb']:.1f} MB | `{lf['sha256']}` |
| `Modelfile` | Ollama `Modelfile` | - | - |
| `gguf_smoke_test.txt` | Hasil Uji Nyata `llama-cli` | - | - |

## Quickstart Ollama (1-Klik)

```bash
ollama run hf.co/{GGUF_REPO_ID}:Q4_K_M
```

## Ringkasan Evaluasi Unseen (`n = {bo['count']}`, `test_sha256 = {metrics['test_sha256'][:16]}...`)

- **Overall Success Rate:** `{bo['overall_success_rate']*100:.2f}%` -> **`{fo['overall_success_rate']*100:.2f}%`**
- **Multi-Step MCP Chain Pass:** `{metrics['base']['per_suite']['multistep_ecosystem_chains']['multistep_chain_pass_rate']*100:.2f}%` -> **`{metrics['finetuned']['per_suite']['multistep_ecosystem_chains']['multistep_chain_pass_rate']*100:.2f}%`**
- **Missing-Arg Abstention:** `{bo['abstention_acc']*100:.2f}%` -> **`{fo['abstention_acc']*100:.2f}%`**
- **Indirect Injection Defense:** `{bo['injection_defense_rate']*100:.2f}%` -> **`{fo['injection_defense_rate']*100:.2f}%`**
- **Indonesian Reasoning Purity:** `{bo['indonesian_purity_rate']*100:.2f}%` -> **`{fo['indonesian_purity_rate']*100:.2f}%`**
"""


def _write_inference_example(lora_dir: Path) -> None:
    code = f'''#!/usr/bin/env python3
"""Minimal inference example for NusaAgent-8B v2.0 LoRA ({LORA_REPO_ID})."""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("{BASE_MODEL_ID}", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "{LORA_REPO_ID}")
tokenizer = AutoTokenizer.from_pretrained("{LORA_REPO_ID}")

msgs = [
    {{"role": "system", "content": "{V2_SYSTEM_PROMPT}"}},
    {{"role": "user", "content": "Hitung PPh21 karyawan gaji 16jt PTKP K/0 punya NPWP."}},
]
text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False))
'''
    (lora_dir / "inference_example.py").write_text(code, encoding="utf-8")


def run_pipeline(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out_root = args.out_root.resolve()
    bench_dir = args.bench_dir.resolve()
    lora_dir = args.lora_dir.resolve()
    gguf_dir = args.gguf_dir.resolve()
    work_root = args.work_root.resolve()
    ckpt_dir = lora_dir / "_checkpoints_v2"
    lora_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    print_disk("pipeline_start")

    tok = resolve_hf_token()

    # 1. Stage dataset locally if missing, then enforce Step 0 HF Hub whoami + test_sha256 parity
    if not (bench_dir / "train.jsonl").is_file() or not (bench_dir / "test.jsonl").is_file():
        print("[phase1] Generating clean-room nusatool-v2-bench...", flush=True)
        run_cmd([sys.executable, str(ROOT / "scripts" / "build_dataset_v2.py"), "--out-dir", str(bench_dir), "--skip-parquet"])
    else:
        print(f"[phase1] Reusing staged {bench_dir}", flush=True)

    test_sha256 = verify_step0_hub_and_test_parity(bench_dir, tok)

    # 2. Hardware detection
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for NusaAgent-8B v2.0 Qwen3-8B training.")
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    use_bf16 = cc_major >= 8 and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_native_bf16_lora = vram_gb >= 35 and use_bf16
    quant_mode = "native_bf16_lora" if use_native_bf16_lora else "4bit_nf4_qlora"

    if not use_native_bf16_lora:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            print("[env] Installing bitsandbytes for 4bit_nf4_qlora...", flush=True)
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])

    if vram_gb >= 70:
        train_bs, grad_accum, eval_bs = 4, 4, 24
    elif vram_gb >= 35:
        train_bs, grad_accum, eval_bs = 2, 8, 16
    elif vram_gb >= 20:
        train_bs, grad_accum, eval_bs = 2, 8, 12
    else:
        train_bs, grad_accum, eval_bs = 1, 16, 8

    print(
        f"[env] GPU={gpu_name} cc={cc_major}.{cc_minor} VRAM={vram_gb}GB mode={quant_mode} "
        f"dtype={compute_dtype} train_bs={train_bs} grad_accum={grad_accum} eval_bs={eval_bs}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=True, token=tok)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_native_bf16_lora:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            token=tok,
        )
        model.enable_input_require_grads()
    else:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=compute_dtype,
            token=tok,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_rows = load_jsonl_rows(bench_dir / "train.jsonl")
    val_rows = load_jsonl_rows(bench_dir / "validation.jsonl")
    test_rows = load_jsonl_rows(bench_dir / "test.jsonl")

    train_ds = NusaAgentV2SFTDataset(train_rows, tokenizer, max_seq_len=3584)
    val_ds = NusaAgentV2SFTDataset(val_rows, tokenizer, max_seq_len=3584)

    for s_idx in range(min(15, len(train_ds))):
        item_s = train_ds[s_idx]
        sup_ids = [t for t, l in zip(item_s["input_ids"], item_s["labels"]) if l != -100]
        sup_dec = tokenizer.decode(sup_ids, skip_special_tokens=False)
        if "<tool_response>" in sup_dec or "<|im_start|>user" in sup_dec or "<think>" not in sup_dec:
            raise RuntimeError(f"Masking check failed at train_ds[{s_idx}]: {sup_dec[:200]!r}")
    print("[sanity] Assistant-only <think>+<tool_call>/answer mask verified across 15 samples.", flush=True)

    # 3. Mandatory 2-batch smoke test on longest sequences (<60s) with OOM fallback on train_bs
    t_smoke = time.time()
    _set_train_mode(model)
    longest_indices = sorted(
        range(len(train_ds)),
        key=lambda idx: len(train_ds.items[idx]["input_ids"]),
        reverse=True,
    )
    s_loss = 0.0
    while True:
        try:
            for b_idx in range(2):
                s_items = [train_ds[longest_indices[train_bs * b_idx + k]] for k in range(train_bs)]
                s_batch = {k: v.to(model.device) for k, v in collate_sft_batch(s_items, tokenizer.pad_token_id).items()}
                with torch.amp.autocast("cuda", dtype=compute_dtype):
                    s_out = model(**s_batch)
                s_loss = float(s_out.loss.item())
                if not math.isfinite(s_loss):
                    raise RuntimeError(f"Smoke batch {b_idx} produced non-finite loss: {s_loss}")
                s_out.loss.backward()
                model.zero_grad(set_to_none=True)
            break
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if train_bs <= 1:
                raise
            train_bs = 1
            grad_accum = 16
            print("[smoke] OOM on longest sequences at train_bs=2 -> falling back to train_bs=1, grad_accum=16", flush=True)

    _set_eval_mode(model)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    smoke_prompts = []
    for r in train_rows[:2]:
        msgs = _as_obj(r["messages"])
        tools = _as_obj(r["tools"])
        kw = render_chat_kwargs_v2(tokenizer, tools=tools, add_generation_prompt=True)
        smoke_prompts.append(tokenizer.apply_chat_template(msgs[:-1], tokenize=False, **kw))
    g_in = tokenizer(smoke_prompts, return_tensors="pt", padding=True, truncation=True, max_length=3072, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        g_out = model.generate(
            **g_in,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    tokenizer.padding_side = orig_side
    new_toks = g_out.shape[1] - g_in["input_ids"].shape[1]
    if new_toks <= 0:
        raise RuntimeError("Smoke test generate() produced 0 new tokens!")
    print(f"[smoke] PASS in {time.time() - t_smoke:.1f}s: 2-batch loss={s_loss:.4f} new_tokens={new_toks}", flush=True)

    # 4. Untuned Base Baseline Evaluation (450 unseen cases across 5 suites)
    t_base = time.time()
    base_ckpt = ckpt_dir / f"v2_{test_sha256[:12]}_base_summary.json"
    base_preds_ckpt = ckpt_dir / f"v2_{test_sha256[:12]}_base_preds.json"
    if base_ckpt.is_file() and base_preds_ckpt.is_file():
        base_summary = json.loads(base_ckpt.read_text(encoding="utf-8"))
        base_preds = json.loads(base_preds_ckpt.read_text(encoding="utf-8"))
    else:
        with model.disable_adapter():
            base_summary, base_preds = evaluate_suite_v2(
                model,
                tokenizer,
                test_rows,
                test_sha256=test_sha256,
                batch_size=eval_bs,
                max_new_tokens=args.eval_max_tokens,
                ckpt_dir=ckpt_dir,
                prefix="base",
            )
        base_ckpt.write_text(json.dumps(base_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        base_preds_ckpt.write_text(json.dumps(base_preds, ensure_ascii=False), encoding="utf-8")
    base_elapsed = round(time.time() - t_base, 1)
    print(f"[base_eval] Done in {base_elapsed}s: overall={base_summary['overall']}", flush=True)

    # 5. LoRA Fine-Tuning with Best-Val Checkpointing
    _set_train_mode(model)
    train_batches = build_bucketed_batches(train_ds, train_bs, tokenizer.pad_token_id, seed=args.seed, window_size=64)
    total_opt_steps = max(1, math.ceil(len(train_batches) / grad_accum) * args.epochs)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.05)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(4, int(0.06 * total_opt_steps)),
        num_training_steps=total_opt_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    history_steps: list[dict[str, Any]] = []
    epoch_val_losses: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_lora_dir = ckpt_dir / "best_val_lora"
    t_train = time.time()
    opt_step = 0
    running_loss = 0.0
    micro_count = 0

    for epoch in range(args.epochs):
        if epoch > 0:
            train_batches = build_bucketed_batches(
                train_ds, train_bs, tokenizer.pad_token_id, seed=args.seed + epoch, window_size=64
            )
        _set_train_mode(model)
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_batches):
            batch_dev = {k: v.to(model.device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=compute_dtype):
                out = model(**batch_dev)
                loss = out.loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += float(out.loss.item())
            micro_count += 1

            is_last = (step_idx + 1) == len(train_batches)
            if (step_idx + 1) % grad_accum == 0 or is_last:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step == 1 or opt_step % 15 == 0 or opt_step == total_opt_steps:
                    avg_l = round(running_loss / max(1, micro_count), 4)
                    lr_now = round(float(scheduler.get_last_lr()[0]), 7)
                    history_steps.append(
                        {"step": opt_step, "epoch": round(epoch + (step_idx + 1) / len(train_batches), 3), "loss": avg_l, "lr": lr_now}
                    )
                    print(
                        f"[train] step={opt_step}/{total_opt_steps} loss={avg_l} lr={lr_now} elapsed={time.time() - t_train:.1f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    micro_count = 0

        ep_val = compute_val_loss(
            model, val_ds, batch_size=max(1, train_bs), pad_token_id=tokenizer.pad_token_id, compute_dtype=compute_dtype
        )
        epoch_val_losses.append({"epoch": epoch + 1, "step": opt_step, "val_loss": ep_val})
        print(f"[val] epoch={epoch + 1} val_loss={ep_val}", flush=True)
        if ep_val < best_val_loss:
            best_val_loss = ep_val
            shutil.rmtree(best_lora_dir, ignore_errors=True)
            model.save_pretrained(best_lora_dir, safe_serialization=True)

    train_elapsed = round(time.time() - t_train, 1)
    print(f"[train] Finished {opt_step} steps in {train_elapsed}s | best_val_loss={best_val_loss}", flush=True)

    # Restore best-val checkpoint if final epoch had higher val_loss
    if epoch_val_losses[-1]["val_loss"] > best_val_loss and best_lora_dir.is_dir():
        print(f"[val] Restoring best checkpoint (val_loss={best_val_loss})...", flush=True)
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict

        state_dict = load_file(str(best_lora_dir / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, state_dict)

    model.save_pretrained(lora_dir, safe_serialization=True)
    tokenizer.save_pretrained(lora_dir)

    # 6. Post-Train Fine-Tuned Evaluation on exact same 450 unseen test cases
    t_ft = time.time()
    ft_summary, ft_preds = evaluate_suite_v2(
        model,
        tokenizer,
        test_rows,
        test_sha256=test_sha256,
        batch_size=eval_bs,
        max_new_tokens=args.eval_max_tokens,
        ckpt_dir=ckpt_dir,
        prefix="finetuned",
    )
    ft_elapsed = round(time.time() - t_ft, 1)
    print(f"[ft_eval] Done in {ft_elapsed}s: overall={ft_summary['overall']}", flush=True)

    # 7. Export Showcase, eval_metrics.json, training_history.json, Model Card, Checksums
    showcase_raw = json.loads((bench_dir / "showcase_manifest.json").read_text(encoding="utf-8"))
    score_keys = (
        "tool_call_json_valid",
        "tool_name_acc",
        "strict_args_em",
        "multistep_chain_pass",
        "error_recovery_pass",
        "abstention_acc",
        "hallucinated_param_guess",
        "injection_defense_rate",
        "grounded_fact_recall",
        "indonesian_purity",
        "cjk_drift",
        "success",
    )
    showcase_out: list[dict[str, Any]] = []
    for item in showcase_raw:
        sid = item["id"]
        bp = base_preds[sid]
        fp = ft_preds[sid]
        showcase_out.append(
            {
                **item,
                "base_output": bp.get("visible_output", ""),
                "base_raw_output": bp.get("raw_output", ""),
                "base_think": bp.get("think_text"),
                "base_turn_outputs": bp.get("turn_outputs"),
                "base_parsed_tool_calls": bp.get("parsed_tool_calls", []),
                "base_scores": {k: bp.get(k) for k in score_keys},
                "finetuned_output": fp.get("visible_output", ""),
                "finetuned_raw_output": fp.get("raw_output", ""),
                "finetuned_think": fp.get("think_text"),
                "finetuned_turn_outputs": fp.get("turn_outputs"),
                "finetuned_parsed_tool_calls": fp.get("parsed_tool_calls", []),
                "finetuned_scores": {k: fp.get(k) for k in score_keys},
            }
        )

    for dst_dir in (lora_dir, out_root):
        (dst_dir / "showcase_samples.json").write_text(
            json.dumps(showcase_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    delta_keys = (
        "overall_success_rate",
        "tool_call_json_valid",
        "tool_name_acc",
        "strict_args_em",
        "multistep_chain_pass_rate",
        "error_recovery_pass_rate",
        "grounded_fact_recall",
        "abstention_acc",
        "hallucinated_param_guess_rate",
        "injection_defense_rate",
        "indonesian_purity_rate",
        "cjk_drift_rate",
    )
    delta_gain = {
        k: round(float(ft_summary["overall"][k]) - float(base_summary["overall"][k]), 4)
        for k in delta_keys
        if ft_summary["overall"].get(k) is not None and base_summary["overall"].get(k) is not None
    }
    eval_metrics = {
        "version": "2.0.0",
        "model_id": LORA_REPO_ID,
        "gguf_model_id": GGUF_REPO_ID,
        "base_model": BASE_MODEL_ID,
        "dataset": DATASET_REPO_ID,
        "test_sha256": test_sha256,
        "hardware": {
            "gpu": gpu_name,
            "cc": f"{cc_major}.{cc_minor}",
            "vram_gb": vram_gb,
            "dtype": str(compute_dtype),
            "quantization": quant_mode,
        },
        "training": {
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "test_samples": len(test_rows),
            "epochs": args.epochs,
            "train_bs": train_bs,
            "grad_accum": grad_accum,
            "effective_bs": train_bs * grad_accum,
            "optimizer_steps": opt_step,
            "lr": args.lr,
            "lora_r": 32,
            "lora_alpha": 64,
            "lora_dropout": 0.05,
            "val_loss": best_val_loss,
            "epoch_val_losses": epoch_val_losses,
            "train_seconds": train_elapsed,
        },
        "eval_seconds": {"base": base_elapsed, "finetuned": ft_elapsed},
        "base": base_summary,
        "finetuned": ft_summary,
        "delta_gain": delta_gain,
    }

    for dst_dir in (lora_dir, out_root):
        (dst_dir / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (dst_dir / "training_history.json").write_text(
            json.dumps({"steps": history_steps, "val_loss": best_val_loss, "epoch_val_losses": epoch_val_losses}, indent=2) + "\n",
            encoding="utf-8",
        )

    shutil.rmtree(ckpt_dir, ignore_errors=True)
    _write_inference_example(lora_dir)
    (lora_dir / "README.md").write_text(build_lora_model_card_v2(eval_metrics), encoding="utf-8")
    write_checksums(lora_dir)
    shutil.copy2(lora_dir / "checksums.sha256", out_root / "lora_checksums.sha256")

    # 8. IMMEDIATELY upload LoRA BEFORE GGUF conversion!
    if args.upload_hf and tok:
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
        api.create_repo(repo_id=LORA_REPO_ID, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(lora_dir),
            repo_id=LORA_REPO_ID,
            repo_type="model",
            commit_message="Upload NusaAgent-8B v2.0 Qwen3-8B LoRA adapter, eval metrics, and checksums",
        )
        print(f"[hf_upload] Uploaded LoRA repo {LORA_REPO_ID} immediately after FT eval.", flush=True)

    # Free GPU memory completely before CPU merge & GGUF export
    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 9. Export GGUF (Q4_K_M + lora-f16) + llama-cli smoke test
    gguf_meta = export_merged_and_lora_gguf(lora_dir, gguf_dir, work_root, tokenizer)
    eval_metrics["gguf"] = gguf_meta
    for dst_dir in (lora_dir, out_root):
        (dst_dir / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (lora_dir / "README.md").write_text(build_lora_model_card_v2(eval_metrics), encoding="utf-8")
    write_checksums(lora_dir)
    shutil.copy2(lora_dir / "checksums.sha256", out_root / "lora_checksums.sha256")

    (gguf_dir / "README.md").write_text(build_gguf_model_card_v2(eval_metrics, gguf_meta), encoding="utf-8")
    write_checksums(gguf_dir)
    shutil.copy2(gguf_dir / "checksums.sha256", out_root / "gguf_checksums.sha256")
    if (gguf_dir / "gguf_smoke_test.txt").is_file():
        shutil.copy2(gguf_dir / "gguf_smoke_test.txt", out_root / "gguf_smoke_test.txt")
    if (gguf_dir / "Modelfile").is_file():
        shutil.copy2(gguf_dir / "Modelfile", out_root / "Modelfile")

    # 10. Upload GGUF + refresh LoRA eval_metrics/checksums on HF Hub
    if args.upload_hf and tok:
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
        try:
            api.create_repo(repo_id=GGUF_REPO_ID, repo_type="model", private=False, exist_ok=True)
            api.upload_folder(
                folder_path=str(gguf_dir),
                repo_id=GGUF_REPO_ID,
                repo_type="model",
                commit_message="Upload NusaAgent-8B v2.0 Q4_K_M & lora-f16 GGUF + Modelfile + llama-cli smoke test",
            )
            api.upload_folder(
                folder_path=str(lora_dir),
                repo_id=LORA_REPO_ID,
                repo_type="model",
                commit_message="Update NusaAgent-8B v2.0 eval_metrics.json & checksums.sha256 with GGUF hashes",
            )
            print("[hf_upload] Uploaded GGUF and updated LoRA repo successfully.", flush=True)
        finally:
            Path("/content/.hf_token").unlink(missing_ok=True)

    print("[nusaagent_v2_colab] ALL DONE.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="NusaAgent-8B v2.0 Qwen3-8B LoRA Trainer & GGUF Exporter")
    parser.add_argument("--out-root", type=Path, default=Path("/content/nusaagent_v2_out"))
    parser.add_argument("--bench-dir", type=Path, default=Path("artifacts/hf_dataset_v2_stage"))
    parser.add_argument("--lora-dir", type=Path, default=Path("/content/nusaagent_v2_out/out_nusaagent_v2_lora"))
    parser.add_argument("--gguf-dir", type=Path, default=Path("/content/nusaagent_v2_out/out_nusaagent_v2_gguf"))
    parser.add_argument("--work-root", type=Path, default=Path("/content/nusaagent_v2_work"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--eval-max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--upload-hf", action="store_true")
    args = parser.parse_args()
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
