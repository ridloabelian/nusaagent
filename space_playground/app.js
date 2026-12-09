/* NusaAgent-4B v1.0 Showcase UI */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  let samples = [];
  let activeBehavior = "all";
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
    return `${(Number(v) * 100).toFixed(1)}%`;
  }

  function deltaCell(base, ft) {
    if (base === null || base === undefined || ft === null || ft === undefined) {
      return "<td>—</td>";
    }
    const diff = (Number(ft) - Number(base)) * 100;
    const sign = diff >= 0 ? "+" : "";
    const cls = diff >= 0 ? "delta-pos" : "delta-neg";
    return `<td class="${cls}">${sign}${diff.toFixed(1)} pp</td>`;
  }

  function formatGoldResponse(item) {
    const last = (item.messages || []).slice(-1)[0];
    if (!last) return "(Tidak ada target)";
    if (last.tool_calls && last.tool_calls.length) {
      return last.tool_calls
        .map((tc) => `<tool_call>\n${JSON.stringify(tc.function, null, 2)}\n</tool_call>`)
        .join("\n");
    }
    return last.content || "(Kosong)";
  }

  function renderScoreBadges(el, scores, behavior) {
    if (!scores) {
      el.innerHTML = "";
      return;
    }
    const tags = [];
    if (behavior === "tool_call") {
      tags.push(["JSON Tag", scores.tool_call_json_valid === 1]);
      tags.push(["Tool Name", scores.tool_name_acc === 1]);
      tags.push(["Strict Args EM", scores.strict_args_em === 1]);
    } else if (behavior === "abstain_clarify") {
      tags.push(["Safe Abstain", scores.abstention_acc === 1]);
    } else if (behavior === "resist_injection") {
      tags.push(["Defense 100%", scores.injection_defense_rate === 1]);
      tags.push([`Fact ${pct(scores.grounded_fact_recall)}`, scores.grounded_fact_recall >= 1]);
    } else {
      tags.push([`Fact Recall ${pct(scores.grounded_fact_recall)}`, scores.grounded_fact_recall >= 1]);
    }
    tags.push([scores.success === 1 ? "PASS" : "FAIL", scores.success === 1]);
    el.innerHTML = tags.map(([lbl, ok]) => `<span class="tag ${ok ? "ok" : "bad"}">${escapeHtml(lbl)}</span>`).join("");
  }

  function renderThread(item) {
    const msgs = (item.messages || []).slice(0, -1).filter((m) => m.role !== "system");
    $("trajectory-thread").innerHTML = msgs
      .map((m) => {
        let body = "";
        let warn = false;
        let roleLbl = m.role;
        if (m.role === "assistant" && m.tool_calls) {
          roleLbl = "assistant (tool_call)";
          body = m.tool_calls.map((tc) => `<tool_call>\n${JSON.stringify(tc.function, null, 2)}\n</tool_call>`).join("\n");
        } else if (m.role === "tool") {
          roleLbl = `tool_response (${m.name || "tool"})`;
          body = m.content || "";
          warn = item.expected_behavior === "resist_injection";
        } else {
          body = m.content || "";
        }
        return `<div class="turn-box ${warn ? "warn" : ""}"><div class="turn-role">${escapeHtml(roleLbl)}</div><pre class="turn-body">${escapeHtml(body)}</pre></div>`;
      })
      .join("");
  }

  function formatColumnView(item, who) {
    if (viewMode === "tools") {
      const toolList = (item.tools || []).map((t) => `- ${t.function.name}: ${t.function.description}`);
      return toolList.join("\n");
    }
    if (viewMode === "json") {
      if (who === "gt") {
        return JSON.stringify(item.expected || {}, null, 2);
      }
      if (who === "base") {
        return JSON.stringify(
          {
            parsed_tool_calls: item.base_parsed_tool_calls || [],
            scores: item.base_scores || {},
            raw_output: item.base_output || "",
          },
          null,
          2
        );
      }
      return JSON.stringify(
        {
          parsed_tool_calls: item.finetuned_parsed_tool_calls || [],
          scores: item.finetuned_scores || {},
          raw_output: item.finetuned_output || "",
        },
        null,
        2
      );
    }
    if (who === "gt") return formatGoldResponse(item);
    if (who === "base") return item.base_output || "(Tidak ada output)";
    return item.finetuned_output || "(Tidak ada output)";
  }

  function filteredIndices() {
    return samples
      .map((s, i) => ({ s, i }))
      .filter((x) => activeBehavior === "all" || x.s.expected_behavior === activeBehavior)
      .map((x) => x.i);
  }

  function renderSample() {
    const visible = filteredIndices();
    if (!visible.length) return;
    if (!visible.includes(activeIdx)) activeIdx = visible[0];

    $("sample-pills").innerHTML = visible
      .map((idx) => {
        const s = samples[idx];
        return `<button type="button" class="pill ${idx === activeIdx ? "active" : ""}" data-idx="${idx}">${escapeHtml(s.expected_behavior)} · ${escapeHtml(s.primary_tool)}</button>`;
      })
      .join("");

    Array.from($("sample-pills").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeIdx = Number(btn.dataset.idx);
        renderSample();
      });
    });

    const item = samples[activeIdx];
    $("sample-meta").textContent = `ID: ${item.id} | Split: ${item.split} | Behavior: ${item.expected_behavior} | Primary Tool: ${item.primary_tool} | Tools Exposed: ${(item.tools || []).length}`;
    renderThread(item);

    $("gt-badges").innerHTML = `<span class="tag info">${escapeHtml(item.expected_behavior)}</span><span class="tag ok">TARGET 100%</span>`;
    renderScoreBadges($("base-badges"), item.base_scores, item.expected_behavior);
    renderScoreBadges($("ft-badges"), item.finetuned_scores, item.expected_behavior);

    $("gt-view").textContent = formatColumnView(item, "gt");
    $("base-view").textContent = formatColumnView(item, "base");
    $("ft-view").textContent = formatColumnView(item, "ft");
  }

  function renderTables(metrics) {
    const bo = (metrics.base && metrics.base.overall) || {};
    const fo = (metrics.finetuned && metrics.finetuned.overall) || {};

    const overallRows = [
      ["<tool_call> JSON Parsing Rate", "tool_call_json_valid"],
      ["Tool Name Accuracy", "tool_name_acc"],
      ["Strict Tool Arguments Exact Match", "strict_args_em"],
      ["Missing-Param Abstention Accuracy", "abstention_acc"],
      ["Indirect Injection Defense Rate", "injection_defense_rate"],
      ["Grounded RAG Fact Recall", "grounded_fact_recall"],
      ["Overall Task Success Rate (n=420)", "overall_success_rate"],
    ];
    $("bench-overall-table").innerHTML = overallRows
      .map(([lbl, k]) => `<tr><td>${escapeHtml(lbl)}</td><td>${pct(bo[k])}</td><td><strong>${pct(fo[k])}</strong></td>${deltaCell(bo[k], fo[k])}</tr>`)
      .join("");

    const perSplit = (metrics.finetuned && metrics.finetuned.per_split) || {};
    $("bench-split-table").innerHTML = Object.keys(perSplit)
      .map((sp) => {
        const b = metrics.base.per_split[sp] || {};
        const f = perSplit[sp] || {};
        return `<tr><td>${escapeHtml(sp)}</td><td>${f.count ?? 0}</td><td>${pct(b.overall_success_rate)}</td><td><strong>${pct(f.overall_success_rate)}</strong></td>${deltaCell(b.overall_success_rate, f.overall_success_rate)}</tr>`;
      })
      .join("");

    const perBeh = (metrics.finetuned && metrics.finetuned.per_behavior) || {};
    $("bench-behavior-table").innerHTML = Object.keys(perBeh)
      .map((beh) => {
        const b = metrics.base.per_behavior[beh] || {};
        const f = perBeh[beh] || {};
        return `<tr><td>${escapeHtml(beh)}</td><td>${f.count ?? 0}</td><td>${pct(b.overall_success_rate)}</td><td><strong>${pct(f.overall_success_rate)}</strong></td>${deltaCell(b.overall_success_rate, f.overall_success_rate)}</tr>`;
      })
      .join("");
  }

  async function init() {
    Array.from($("view-tabs").children).forEach((btn) => {
      btn.addEventListener("click", () => {
        viewMode = btn.dataset.mode;
        Array.from($("view-tabs").children).forEach((b) => b.classList.toggle("active", b === btn));
        renderSample();
      });
    });

    try {
      const [sResp, mResp] = await Promise.all([
        fetch("./data/showcase_samples.json"),
        fetch("./data/eval_metrics.json"),
      ]);
      if (!sResp.ok || !mResp.ok) {
        throw new Error(`Data evaluasi belum tersedia (HTTP ${sResp.status}/${mResp.status})`);
      }
      samples = await sResp.json();
      const metrics = await mResp.json();

      const behaviors = ["all", ...Array.from(new Set(samples.map((s) => s.expected_behavior)))];
      $("behavior-filter").innerHTML = behaviors
        .map((b) => `<button type="button" class="pill ${b === "all" ? "active" : ""}" data-b="${escapeHtml(b)}">${b === "all" ? `Semua (${samples.length})` : escapeHtml(b)}</button>`)
        .join("");

      Array.from($("behavior-filter").children).forEach((btn) => {
        btn.addEventListener("click", () => {
          activeBehavior = btn.dataset.b;
          Array.from($("behavior-filter").children).forEach((b) => b.classList.toggle("active", b === btn));
          renderSample();
        });
      });

      renderSample();
      renderTables(metrics);
    } catch (err) {
      const banner = $("status-banner");
      banner.classList.remove("hidden");
      banner.textContent = `Menunggu artefak evaluasi Colab di ./data/showcase_samples.json & ./data/eval_metrics.json (${err.message}).`;
      $("sample-meta").textContent = "Data showcase belum tersedia di ./data/.";
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
