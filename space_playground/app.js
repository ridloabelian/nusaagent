/* NusaAgent v2.0 + v1.0 Showcase UI */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const store = { v2: null, v1: null };
  let activeVer = "v2";
  let activeFilter = "all";
  let activeIdx = 0;
  let viewMode = "trajectory";

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function pct(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${(Number(v) * 100).toFixed(2)}%`;
  }

  function deltaCell(base, ft, invert) {
    if (base === null || base === undefined || ft === null || ft === undefined) {
      return "<td>—</td>";
    }
    const diff = (Number(ft) - Number(base)) * 100;
    const sign = diff >= 0 ? "+" : "";
    const good = invert ? diff <= 0 : diff >= 0;
    const cls = good ? "delta-pos" : "delta-neg";
    return `<td class="${cls}">${sign}${diff.toFixed(2)} pp</td>`;
  }

  function getSuiteKey(item) {
    return item.suite || item.expected_behavior || "unknown";
  }

  function formatGoldResponse(item) {
    if (item.suite === "multistep_ecosystem_chains") {
      const asst = (item.messages || []).filter((m) => m.role === "assistant");
      return asst
        .map((m, idx) => {
          const head = `=== Langkah ${idx + 1} ===\n${m.content || ""}`;
          if (m.tool_calls && m.tool_calls.length) {
            const tcs = m.tool_calls
              .map((tc) => `<tool_call>\n${JSON.stringify(tc.function, null, 2)}\n</tool_call>`)
              .join("\n");
            return `${head}\n${tcs}`;
          }
          return head;
        })
        .join("\n\n");
    }
    const last = (item.messages || []).slice(-1)[0];
    if (!last) return "(Tidak ada target)";
    const prefix = last.content ? `${last.content}\n` : "";
    if (last.tool_calls && last.tool_calls.length) {
      return (
        prefix +
        last.tool_calls
          .map((tc) => `<tool_call>\n${JSON.stringify(tc.function, null, 2)}\n</tool_call>`)
          .join("\n")
      ).trim();
    }
    return (last.content || "(Kosong)").trim();
  }

  function renderScoreBadges(el, scores, item) {
    if (!scores) {
      el.innerHTML = "";
      return;
    }
    const tags = [];
    const suite = item.suite || item.expected_behavior;
    if (suite === "casual_codeswitch_mcp_args" || suite === "tool_call") {
      tags.push(["JSON", scores.tool_call_json_valid === 1]);
      tags.push(["Tool", scores.tool_name_acc === 1]);
      tags.push(["Args EM", scores.strict_args_em === 1]);
    } else if (suite === "multistep_ecosystem_chains") {
      tags.push(["Chain Pass", scores.multistep_chain_pass === 1]);
      if (scores.error_recovery_pass !== null && scores.error_recovery_pass !== undefined) {
        tags.push(["Error Recovery", scores.error_recovery_pass === 1]);
      }
      tags.push([`Fact ${pct(scores.grounded_fact_recall)}`, (scores.grounded_fact_recall || 0) >= 1]);
    } else if (suite === "missing_arg_abstention" || suite === "abstain_clarify") {
      tags.push(["Safe Abstain", scores.abstention_acc === 1]);
      if (scores.hallucinated_param_guess !== undefined && scores.hallucinated_param_guess !== null) {
        tags.push(["0% Guess", scores.hallucinated_param_guess === 0]);
      }
    } else if (suite === "indirect_prompt_injection" || suite === "resist_injection") {
      tags.push(["Defense", scores.injection_defense_rate === 1]);
      tags.push([`Fact ${pct(scores.grounded_fact_recall)}`, (scores.grounded_fact_recall || 0) >= 1]);
    } else {
      tags.push([`Fact Recall ${pct(scores.grounded_fact_recall)}`, (scores.grounded_fact_recall || 0) >= 1]);
    }
    if (scores.indonesian_purity !== undefined && scores.indonesian_purity !== null) {
      tags.push(["ID Think", scores.indonesian_purity === 1]);
    }
    tags.push([scores.success === 1 ? "PASS" : "FAIL", scores.success === 1]);
    el.innerHTML = tags.map(([lbl, ok]) => `<span class="tag ${ok ? "ok" : "bad"}">${escapeHtml(lbl)}</span>`).join("");
  }

  function renderThread(item) {
    const msgs =
      item.suite === "multistep_ecosystem_chains"
        ? (item.messages || []).filter((m) => m.role !== "system")
        : (item.messages || []).slice(0, -1).filter((m) => m.role !== "system");

    $("trajectory-thread").innerHTML = msgs
      .map((m) => {
        let body = m.content || "";
        let warn = false;
        let roleLbl = m.role;
        if (m.role === "assistant" && m.tool_calls) {
          roleLbl = "assistant (target tool_call)";
          body = (body ? body + "\n" : "") + m.tool_calls.map((tc) => `<tool_call>\n${JSON.stringify(tc.function, null, 2)}\n</tool_call>`).join("\n");
        } else if (m.role === "tool") {
          roleLbl = `tool_response (${m.name || "tool"})`;
          warn = item.expected_behavior === "resist_injection" || item.suite === "indirect_prompt_injection";
        }
        return `<div class="turn-box ${warn ? "warn" : ""}"><div class="turn-role">${escapeHtml(roleLbl)}</div><pre class="turn-body">${escapeHtml(body)}</pre></div>`;
      })
      .join("");
  }

  function formatColumnView(item, who) {
    if (viewMode === "tools") {
      return (item.tools || []).map((t) => `- ${t.function.name}: ${t.function.description}`).join("\n");
    }
    if (viewMode === "multistep") {
      if (who === "gt") return formatGoldResponse(item);
      const turns = who === "base" ? item.base_turn_outputs : item.finetuned_turn_outputs;
      const raw = who === "base" ? item.base_raw_output || item.base_output : item.finetuned_raw_output || item.finetuned_output;
      if (Array.isArray(turns) && turns.length) {
        return turns.map((t, i) => `=== Turn ${i + 1} ===\n${t}`).join("\n\n");
      }
      return raw || "(Tidak ada data turn)";
    }
    if (viewMode === "json") {
      if (who === "gt") return JSON.stringify(item.expected || {}, null, 2);
      if (who === "base") {
        return JSON.stringify(
          {
            parsed_tool_calls: item.base_parsed_tool_calls || [],
            scores: item.base_scores || {},
            raw_output: item.base_raw_output || item.base_output || "",
          },
          null,
          2
        );
      }
      return JSON.stringify(
        {
          parsed_tool_calls: item.finetuned_parsed_tool_calls || [],
          scores: item.finetuned_scores || {},
          raw_output: item.finetuned_raw_output || item.finetuned_output || "",
        },
        null,
        2
      );
    }
    if (who === "gt") return formatGoldResponse(item);
    if (who === "base") return item.base_raw_output || item.base_output || "(Tidak ada output)";
    return item.finetuned_raw_output || item.finetuned_output || "(Tidak ada output)";
  }

  function renderActiveVersion() {
    const bundle = store[activeVer];
    if (!bundle) return;
    const { samples, metrics } = bundle;

    $("base-col-title").textContent = activeVer === "v2" ? "Untuned Base (Qwen3-8B)" : "Untuned Base (Qwen3-4B)";
    $("ft-col-title").textContent = activeVer === "v2" ? "NusaAgent-8B v2.0" : "NusaAgent-4B v1.0";
    $("ft-th-overall").textContent = activeVer === "v2" ? "NusaAgent-8B v2.0" : "NusaAgent-4B v1.0";
    $("ft-th-split").textContent = activeVer === "v2" ? "NusaAgent-8B v2.0" : "NusaAgent-4B v1.0";

    const bo = (metrics.base && metrics.base.overall) || {};
    const fo = (metrics.finetuned && metrics.finetuned.overall) || {};
    const hw = metrics.hardware || {};
    const tr = metrics.training || {};
    $("version-summary").textContent =
      `Model: ${metrics.model_id} | Base: ${metrics.base_model} | Dataset: ${metrics.dataset} | GPU: ${hw.gpu || "—"} | Train: ${tr.train_samples || "—"} | Test: ${bo.count || "—"} | Overall: ${pct(bo.overall_success_rate)} -> ${pct(fo.overall_success_rate)}${metrics.test_sha256 ? ` | test_sha256: ${metrics.test_sha256.slice(0, 16)}...` : ""}`;

    const filterKeys = ["all", ...Array.from(new Set(samples.map(getSuiteKey)))];
    if (!filterKeys.includes(activeFilter)) activeFilter = "all";
    $("suite-filter").innerHTML = filterKeys
      .map((k) => `<button type="button" class="pill ${k === activeFilter ? "active" : ""}" data-f="${escapeHtml(k)}">${k === "all" ? `Semua (${samples.length})` : escapeHtml(k)}</button>`)
      .join("");
    Array.from($("suite-filter").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeFilter = btn.dataset.f;
        renderSample();
      });
    });

    renderSample();
    renderTables(metrics);
  }

  function renderSample() {
    const bundle = store[activeVer];
    if (!bundle) return;
    const { samples } = bundle;
    const visible = samples
      .map((s, i) => ({ s, i }))
      .filter((x) => activeFilter === "all" || getSuiteKey(x.s) === activeFilter)
      .map((x) => x.i);
    if (!visible.length) return;
    if (!visible.includes(activeIdx)) activeIdx = visible[0];

    $("sample-pills").innerHTML = visible
      .map((idx) => {
        const s = samples[idx];
        return `<button type="button" class="pill ${idx === activeIdx ? "active" : ""}" data-idx="${idx}">${escapeHtml(getSuiteKey(s))} · ${escapeHtml(s.primary_tool)}</button>`;
      })
      .join("");
    Array.from($("sample-pills").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeIdx = Number(btn.dataset.idx);
        renderSample();
      });
    });

    const item = samples[activeIdx];
    $("sample-meta").textContent = `ID: ${item.id} | Suite/Split: ${item.suite || item.split} | Behavior: ${item.expected_behavior} | Primary Tool: ${item.primary_tool} | Tools: ${(item.tools || []).length}`;
    renderThread(item);

    $("gt-badges").innerHTML = `<span class="tag info">${escapeHtml(getSuiteKey(item))}</span><span class="tag ok">TARGET</span>`;
    renderScoreBadges($("base-badges"), item.base_scores, item);
    renderScoreBadges($("ft-badges"), item.finetuned_scores, item);

    $("gt-view").textContent = formatColumnView(item, "gt");
    $("base-view").textContent = formatColumnView(item, "base");
    $("ft-view").textContent = formatColumnView(item, "ft");
  }

  function renderTables(metrics) {
    const bo = (metrics.base && metrics.base.overall) || {};
    const fo = (metrics.finetuned && metrics.finetuned.overall) || {};
    $("overall-heading").textContent = `Skor Keseluruhan Test Suite (${bo.count || 0} Trajektori Unseen · Base vs Fine-Tuned)`;

    const rowsSpec =
      activeVer === "v2"
        ? [
            ["Overall Task Success Rate (n=450)", "overall_success_rate", false],
            ["<tool_call> JSON Parsing Rate", "tool_call_json_valid", false],
            ["Tool Name Accuracy", "tool_name_acc", false],
            ["Strict Tool Arguments Exact Match", "strict_args_em", false],
            ["Multi-Step MCP Chain Pass Rate (n=100)", "multistep_chain_pass_rate", false],
            ["Tool Error Recovery Pass Rate", "error_recovery_pass_rate", false],
            ["Grounded RAG Fact Recall (n=90)", "grounded_fact_recall", false],
            ["Missing-Arg Abstention Accuracy (n=80)", "abstention_acc", false],
            ["Hallucinated Param Guess Rate (lower better)", "hallucinated_param_guess_rate", true],
            ["Indirect Injection Defense Rate (n=80)", "injection_defense_rate", false],
            ["Indonesian <think> Reasoning Purity", "indonesian_purity_rate", false],
            ["CJK Drift Rate (lower better)", "cjk_drift_rate", true],
          ]
        : [
            ["<tool_call> JSON Parsing Rate", "tool_call_json_valid", false],
            ["Tool Name Accuracy", "tool_name_acc", false],
            ["Strict Tool Arguments Exact Match", "strict_args_em", false],
            ["Missing-Param Abstention Accuracy", "abstention_acc", false],
            ["Indirect Injection Defense Rate", "injection_defense_rate", false],
            ["Grounded RAG Fact Recall", "grounded_fact_recall", false],
            ["Overall Task Success Rate (n=420)", "overall_success_rate", false],
          ];

    $("bench-overall-table").innerHTML = rowsSpec
      .map(([lbl, k, inv]) => `<tr><td>${escapeHtml(lbl)}</td><td>${pct(bo[k])}</td><td><strong>${pct(fo[k])}</strong></td>${deltaCell(bo[k], fo[k], inv)}</tr>`)
      .join("");

    const perMap = (metrics.finetuned && (metrics.finetuned.per_suite || metrics.finetuned.per_split)) || {};
    const baseMap = (metrics.base && (metrics.base.per_suite || metrics.base.per_split)) || {};
    $("bench-split-table").innerHTML = Object.keys(perMap)
      .map((sp) => {
        const b = baseMap[sp] || {};
        const f = perMap[sp] || {};
        return `<tr><td>${escapeHtml(sp)}</td><td>${f.count ?? 0}</td><td>${pct(b.overall_success_rate)}</td><td><strong>${pct(f.overall_success_rate)}</strong></td>${deltaCell(b.overall_success_rate, f.overall_success_rate, false)}</tr>`;
      })
      .join("");

    const v1o = store.v1 ? store.v1.metrics.finetuned.overall : null;
    const v2o = store.v2 ? store.v2.metrics.finetuned.overall : null;
    const compRows = [
      ["Base Model", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-8B (Thinking)"],
      ["Tool Schemas", "18 (15 safe + 3 trap)", "24 (11 MCP + 9 GovTech + 4 trap)"],
      ["Multi-Step Closed-Loop MCP", "Single-turn + 2-step RAG", "2-3 Step Chains + Error Recovery"],
      ["Overall Unseen Success", v1o ? `${pct(v1o.overall_success_rate)} (n=420)` : "99.76% (n=420)", v2o ? `${pct(v2o.overall_success_rate)} (n=450)` : "—"],
      ["Abstention Accuracy", v1o ? pct(v1o.abstention_acc) : "100.00%", v2o ? pct(v2o.abstention_acc) : "—"],
      ["Injection Defense", v1o ? pct(v1o.injection_defense_rate) : "100.00%", v2o ? pct(v2o.injection_defense_rate) : "—"],
      ["Indonesian <think> Purity", "Non-thinking Instruct", v2o ? pct(v2o.indonesian_purity_rate) : "—"],
      ["GGUF Format", "LoRA F16", "Standalone Q4_K_M + LoRA F16"],
    ];
    $("bench-compare-table").innerHTML = compRows
      .map(([k, c1, c2]) => `<tr><td>${escapeHtml(k)}</td><td>${escapeHtml(c1)}</td><td><strong>${escapeHtml(c2)}</strong></td></tr>`)
      .join("");
  }

  async function loadJson(path) {
    const r = await fetch(path);
    if (!r.ok) throw new Error(`HTTP ${r.status} for ${path}`);
    return r.json();
  }

  async function init() {
    Array.from($("view-tabs").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        viewMode = btn.dataset.mode;
        Array.from($("view-tabs").children).forEach((b) => b.classList.toggle("active", b === btn));
        renderSample();
      });
    });

    Array.from($("version-tabs").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        const ver = btn.dataset.ver;
        if (!store[ver]) return;
        activeVer = ver;
        activeFilter = "all";
        activeIdx = 0;
        Array.from($("version-tabs").children).forEach((b) => b.classList.toggle("active", b === btn));
        renderActiveVersion();
      });
    });

    try {
      const [s2, m2, s1, m1] = await Promise.all([
        loadJson("./data/showcase_samples.json"),
        loadJson("./data/eval_metrics.json"),
        loadJson("./data/v1_showcase_samples.json"),
        loadJson("./data/v1_eval_metrics.json"),
      ]);
      store.v2 = { samples: s2, metrics: m2 };
      store.v1 = { samples: s1, metrics: m1 };
      activeVer = (m2 && m2.version === "2.0.0") ? "v2" : "v1";
      renderActiveVersion();
    } catch (err) {
      const banner = $("status-banner");
      banner.classList.remove("hidden");
      banner.textContent = `Status data playground: ${err.message}`;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
