/**
 * Interactive SVG analytics for the PHISHGUARD Research page (/research).
 * Loads held-out test metrics, error counts, confusion matrices, and fitted
 * feature importances strictly from GET /api/results (backed by outputs/).
 * Avoids inline style attributes on HTML nodes to satisfy strict style-src 'self' CSP.
 */
(function () {
  "use strict";

  const METRICS = [
    { key: "Accuracy", label: "Accuracy", color: "var(--chart-1)", swatchClass: "swatch-1" },
    { key: "Precision", label: "Precision", color: "var(--chart-2)", swatchClass: "swatch-2" },
    { key: "Recall", label: "Recall", color: "var(--chart-3)", swatchClass: "swatch-3" },
    { key: "F1-score", label: "F1-score", color: "var(--chart-4)", swatchClass: "swatch-4" },
  ];

  const state = {
    data: null,
    selectedMetric: "all", // "all" or metric key
    comparisonScale: "full", // "full" (0-100%) or "zoom" (98.5-100%)
    fprMode: "fpr", // "fpr" | "auc-full" | "auc-zoom"
    fiModel: "both", // "both" | "random_forest" | "xgboost"
  };

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (k === "className") node.className = v;
        else node.setAttribute(k, v);
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function formatInt(n) {
    return Number(n).toLocaleString("en-US");
  }

  function showTooltip(tooltipEl, containerEl, targetEl, text) {
    if (!tooltipEl || !containerEl || !targetEl) return;
    tooltipEl.textContent = text;
    tooltipEl.hidden = false;

    const cRect = containerEl.getBoundingClientRect();
    const tRect = targetEl.getBoundingClientRect();
    const tipRect = tooltipEl.getBoundingClientRect();

    let left = tRect.left - cRect.left + tRect.width / 2 - tipRect.width / 2;
    left = Math.max(6, Math.min(left, cRect.width - tipRect.width - 6));

    let top = tRect.top - cRect.top - tipRect.height - 8;
    if (top < 4) {
      top = 6;
    }

    tooltipEl.style.left = left + "px";
    tooltipEl.style.top = top + "px";
  }

  function hideTooltip(tooltipEl) {
    if (tooltipEl) tooltipEl.hidden = true;
  }

  function attachTipEvents(targetEl, tooltipEl, containerEl, text) {
    targetEl.addEventListener("mouseenter", () =>
      showTooltip(tooltipEl, containerEl, targetEl, text)
    );
    targetEl.addEventListener("focus", () =>
      showTooltip(tooltipEl, containerEl, targetEl, text)
    );
    targetEl.addEventListener("mouseleave", () => hideTooltip(tooltipEl));
    targetEl.addEventListener("blur", () => hideTooltip(tooltipEl));
  }

  function renderComparisonCard(data) {
    const wrap = document.getElementById("comparison-chart-wrap");
    const subtitle = document.getElementById("comparison-subtitle");
    const legend = document.getElementById("comparison-legend");
    const tooltip = document.getElementById("comparison-tooltip");
    if (!wrap || !data.comparison_rows || !data.comparison_rows.length) return;

    const rows = data.comparison_rows;
    const isZoom = state.comparisonScale === "zoom";
    const minY = isZoom ? 98.5 : 0.0;
    const maxY = 100.0;

    if (subtitle) {
      subtitle.textContent = isZoom
        ? "Accuracy, precision, recall, and F1-score (zoomed Y-axis: 98.5%–100% to compare close scores)."
        : "Accuracy, precision, recall, and F1-score on the held-out test set (full 0%–100% scale).";
    }

    document.querySelectorAll("[data-metric-btn]").forEach((btn) => {
      const active = btn.getAttribute("data-metric-btn") === state.selectedMetric;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });

    const scaleBtn = document.getElementById("toggle-scale-btn");
    if (scaleBtn) {
      scaleBtn.textContent = isZoom
        ? "Switch to Full 0–100% Scale"
        : "Zoom 98.5–100%";
      scaleBtn.setAttribute("aria-pressed", String(isZoom));
    }

    if (legend) {
      legend.innerHTML = "";
      METRICS.forEach((m) => {
        const active =
          state.selectedMetric === "all" || state.selectedMetric === m.key;
        const btn = el("button", {
          type: "button",
          className: "legend-btn" + (active ? "" : " is-dimmed"),
          "aria-pressed": String(state.selectedMetric === m.key),
        });
        btn.appendChild(el("i", { className: `swatch ${m.swatchClass}` }));
        btn.appendChild(document.createTextNode(m.label));
        btn.addEventListener("click", () => {
          state.selectedMetric =
            state.selectedMetric === m.key ? "all" : m.key;
          renderComparisonCard(data);
        });
        legend.appendChild(btn);
      });
    }

    const activeMetrics =
      state.selectedMetric === "all"
        ? METRICS
        : METRICS.filter((m) => m.key === state.selectedMetric);

    const oldSvg = wrap.querySelector("svg");
    if (oldSvg) oldSvg.remove();

    const width = 620;
    const height = 240;
    const padLeft = 56;
    const padRight = 18;
    const padTop = 22;
    const padBottom = 38;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    const svg = svgEl("svg", {
      class: "chart-svg",
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": "Held-out model metric comparison bar chart",
    });

    const ticks = isZoom ? [98.5, 99.0, 99.5, 100.0] : [0, 25, 50, 75, 100];
    ticks.forEach((tickVal) => {
      const frac = (tickVal - minY) / (maxY - minY);
      const y = padTop + plotH * (1 - frac);
      svg.appendChild(
        svgEl("line", {
          x1: padLeft,
          y1: y.toFixed(1),
          x2: width - padRight,
          y2: y.toFixed(1),
          class: tickVal === minY ? "grid-line grid-baseline" : "grid-line",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: padLeft - 8,
            y: (y + 4).toFixed(1),
            "text-anchor": "end",
            class: "axis-label",
          },
          tickVal.toFixed(isZoom ? 1 : 0) + "%"
        )
      );
    });

    const groupSlot = plotW / rows.length;
    const barGap = 5;
    const barW =
      activeMetrics.length === 1
        ? 46
        : Math.min(24, (groupSlot - 32) / activeMetrics.length - barGap);

    rows.forEach((row, idx) => {
      const groupCenter = padLeft + groupSlot * (idx + 0.5);
      const totalBarsW =
        activeMetrics.length * barW + (activeMetrics.length - 1) * barGap;
      const startX = groupCenter - totalBarsW / 2;

      activeMetrics.forEach((m, mIdx) => {
        const pct = Number(row[m.key]) * 100.0;
        const clamped = Math.max(minY, Math.min(maxY, pct));
        const barH = Math.max(2, ((clamped - minY) / (maxY - minY)) * plotH);
        const x = startX + mIdx * (barW + barGap);
        const y = padTop + plotH - barH;

        const rect = svgEl("rect", {
          x: x.toFixed(1),
          y: y.toFixed(1),
          width: barW.toFixed(1),
          height: barH.toFixed(1),
          rx: 2,
          fill: m.color,
          class: "svg-bar",
          tabindex: "0",
          role: "graphics-symbol",
          "aria-label": `${row.Model} ${m.label}: ${pct.toFixed(4)}%`,
        });

        attachTipEvents(
          rect,
          tooltip,
          wrap,
          `${row.Model} · ${m.label}: ${pct.toFixed(4)}%`
        );
        svg.appendChild(rect);

        if (activeMetrics.length === 1) {
          svg.appendChild(
            svgEl(
              "text",
              {
                x: (x + barW / 2).toFixed(1),
                y: Math.max(12, y - 5).toFixed(1),
                "text-anchor": "middle",
                class: "bar-value-label",
              },
              pct.toFixed(2) + "%"
            )
          );
        }
      });

      svg.appendChild(
        svgEl(
          "text",
          {
            x: groupCenter.toFixed(1),
            y: height - 12,
            "text-anchor": "middle",
            class: "axis-cat",
          },
          row.Model
        )
      );
    });

    wrap.insertBefore(svg, tooltip);
  }

  function renderErrorCountsCard(data) {
    const wrap = document.getElementById("error-counts-wrap");
    const tooltip = document.getElementById("error-counts-tooltip");
    const footer = document.getElementById("error-counts-footer");
    if (!wrap || !data.comparison_rows || !data.comparison_rows.length) return;

    const rows = data.comparison_rows;
    const oldSvg = wrap.querySelector("svg");
    if (oldSvg) oldSvg.remove();

    const width = 460;
    const height = 215;
    const padLeft = 44;
    const padRight = 14;
    const padTop = 22;
    const padBottom = 36;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    const maxCount = Math.max(
      1,
      ...rows.map((r) => Math.max(Number(r.FP), Number(r.FN)))
    );
    const maxY = Math.ceil(maxCount / 50) * 50;

    const svg = svgEl("svg", {
      class: "chart-svg",
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": "Misclassified test URL counts (FP vs FN) starting at zero",
    });

    const tickCount = 4;
    for (let i = 0; i <= tickCount; i += 1) {
      const val = Math.round((maxY * i) / tickCount);
      const y = padTop + plotH * (1 - val / maxY);
      svg.appendChild(
        svgEl("line", {
          x1: padLeft,
          y1: y.toFixed(1),
          x2: width - padRight,
          y2: y.toFixed(1),
          class: val === 0 ? "grid-line grid-baseline" : "grid-line",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: padLeft - 6,
            y: (y + 4).toFixed(1),
            "text-anchor": "end",
            class: "axis-label",
          },
          String(val)
        )
      );
    }

    const slot = plotW / rows.length;
    const barW = 28;
    const gap = 8;

    rows.forEach((row, idx) => {
      const center = padLeft + slot * (idx + 0.5);
      const startX = center - (barW * 2 + gap) / 2;

      const pairs = [
        { key: "FP", label: "False positives", val: Number(row.FP), color: "var(--chart-fp)" },
        { key: "FN", label: "False negatives", val: Number(row.FN), color: "var(--chart-fn)" },
      ];

      pairs.forEach((p, pIdx) => {
        const barH = Math.max(2, (p.val / maxY) * plotH);
        const x = startX + pIdx * (barW + gap);
        const y = padTop + plotH - barH;
        const rect = svgEl("rect", {
          x: x.toFixed(1),
          y: y.toFixed(1),
          width: barW,
          height: barH.toFixed(1),
          rx: 2,
          fill: p.color,
          class: "svg-bar",
          tabindex: "0",
          role: "graphics-symbol",
          "aria-label": `${row.Model} ${p.label}: ${formatInt(p.val)}`,
        });
        attachTipEvents(
          rect,
          tooltip,
          wrap,
          `${row.Model} · ${p.label}: ${formatInt(p.val)}`
        );
        svg.appendChild(rect);

        svg.appendChild(
          svgEl(
            "text",
            {
              x: (x + barW / 2).toFixed(1),
              y: Math.max(12, y - 5).toFixed(1),
              "text-anchor": "middle",
              class: "bar-value-label",
            },
            formatInt(p.val)
          )
        );
      });

      svg.appendChild(
        svgEl(
          "text",
          {
            x: center.toFixed(1),
            y: height - 10,
            "text-anchor": "middle",
            class: "axis-cat",
          },
          row.Model
        )
      );
    });

    wrap.insertBefore(svg, tooltip);

    if (footer && data.summary_stats) {
      footer.textContent = `Total misclassified: ${data.summary_stats.misclassified_summary}`;
    }
  }

  function renderFprAucCard(data) {
    const wrap = document.getElementById("fpr-chart-wrap");
    const subtitle = document.getElementById("fpr-subtitle");
    const footer = document.getElementById("fpr-footer");
    const tooltip = document.getElementById("fpr-tooltip");
    if (!wrap || !data.comparison_rows || !data.comparison_rows.length) return;

    const rows = data.comparison_rows;
    const mode = state.fprMode;

    document.querySelectorAll("[data-fpr-btn]").forEach((btn) => {
      const active = btn.getAttribute("data-fpr-btn") === mode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });

    if (subtitle) {
      if (mode === "fpr") {
        subtitle.textContent =
          "Share of legitimate test URLs flagged as phishing (starts at 0%; lower is better).";
      } else if (mode === "auc-full") {
        subtitle.textContent =
          "Held-out ROC-AUC across classification thresholds (full 0.00–1.00 scale).";
      } else {
        subtitle.textContent =
          "Held-out ROC-AUC comparison (zoomed 0.990–1.000 axis to show small differences).";
      }
    }

    const oldSvg = wrap.querySelector("svg");
    if (oldSvg) oldSvg.remove();

    const width = 460;
    const height = 195;
    const padLeft = 108;
    const padRight = 84;
    const padTop = 18;
    const padBottom = 30;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    const svg = svgEl("svg", {
      class: "chart-svg",
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": "False-positive rate and ROC-AUC horizontal bar chart",
    });

    let minX = 0;
    let maxX = 0.15;
    let ticks = [0, 0.05, 0.1, 0.15];
    if (mode === "fpr") {
      const observedMax = Math.max(
        ...rows.map((r) => Number(r["False Positive Rate"]) * 100.0)
      );
      maxX = Math.max(0.15, Math.ceil(observedMax * 20) / 20);
      ticks = [0, maxX / 3, (2 * maxX) / 3, maxX];
    } else if (mode === "auc-full") {
      minX = 0;
      maxX = 1.0;
      ticks = [0, 0.25, 0.5, 0.75, 1.0];
    } else {
      minX = 0.99;
      maxX = 1.0;
      ticks = [0.99, 0.995, 1.0];
    }

    ticks.forEach((t) => {
      const frac = (t - minX) / (maxX - minX);
      const x = padLeft + frac * plotW;
      svg.appendChild(
        svgEl("line", {
          x1: x.toFixed(1),
          y1: padTop,
          x2: x.toFixed(1),
          y2: padTop + plotH,
          class: t === minX ? "grid-line grid-baseline" : "grid-line",
        })
      );
      const label =
        mode === "fpr"
          ? t.toFixed(2) + "%"
          : t.toFixed(mode === "auc-full" ? 2 : 3);
      svg.appendChild(
        svgEl(
          "text",
          {
            x: x.toFixed(1),
            y: height - 8,
            "text-anchor": "middle",
            class: "axis-label",
          },
          label
        )
      );
    });

    const rowSlot = plotH / rows.length;
    const barH = Math.min(24, rowSlot - 14);

    rows.forEach((row, idx) => {
      const centerY = padTop + rowSlot * (idx + 0.5);
      const y = centerY - barH / 2;

      svg.appendChild(
        svgEl(
          "text",
          {
            x: padLeft - 10,
            y: (centerY + 4).toFixed(1),
            "text-anchor": "end",
            class: "axis-cat",
          },
          row.Model
        )
      );

      const fprPct = Number(row["False Positive Rate"]) * 100.0;
      const auc = Number(row["ROC-AUC"]);
      const rawVal = mode === "fpr" ? fprPct : auc;
      const clamped = Math.max(minX, Math.min(maxX, rawVal));
      const barW = Math.max(3, ((clamped - minX) / (maxX - minX)) * plotW);

      const rect = svgEl("rect", {
        x: padLeft,
        y: y.toFixed(1),
        width: barW.toFixed(1),
        height: barH.toFixed(1),
        rx: 3,
        fill: mode === "fpr" ? "var(--chart-1)" : "var(--chart-2)",
        class: "svg-bar",
        tabindex: "0",
        role: "graphics-symbol",
        "aria-label": `${row.Model}: FPR ${fprPct.toFixed(4)}%, ROC-AUC ${auc.toFixed(6)}`,
      });

      const legitTotal = Number(row.TN) + Number(row.FP);
      const tipText =
        mode === "fpr"
          ? `${row.Model} · FPR: ${fprPct.toFixed(4)}% (${formatInt(row.FP)} / ${formatInt(legitTotal)} legit) · AUC ${auc.toFixed(6)}`
          : `${row.Model} · ROC-AUC: ${auc.toFixed(6)} · FPR ${fprPct.toFixed(4)}%`;

      attachTipEvents(rect, tooltip, wrap, tipText);
      svg.appendChild(rect);

      const valText =
        mode === "fpr" ? `${fprPct.toFixed(4)}%` : auc.toFixed(6);
      svg.appendChild(
        svgEl(
          "text",
          {
            x: (padLeft + barW + 8).toFixed(1),
            y: (centerY + 4).toFixed(1),
            class: "bar-value-label",
          },
          valText
        )
      );
    });

    wrap.insertBefore(svg, tooltip);

    if (footer && data.summary_stats) {
      const s = data.summary_stats;
      footer.innerHTML = "";
      const leftSpan = el("span");
      leftSpan.appendChild(document.createTextNode("Lowest FPR: "));
      leftSpan.appendChild(
        el(
          "strong",
          null,
          `${s.lowest_fpr_model} (${Number(s.lowest_fpr_pct).toFixed(4)}%, ${formatInt(s.lowest_fpr_fp)}/${formatInt(s.lowest_fpr_legit)})`
        )
      );
      const rightSpan = el("span");
      rightSpan.appendChild(document.createTextNode("Highest ROC-AUC: "));
      rightSpan.appendChild(
        el("strong", null, `${s.best_auc_model} (${Number(s.best_auc).toFixed(6)})`)
      );
      footer.appendChild(leftSpan);
      footer.appendChild(rightSpan);
    }
  }

  function renderConfusionMatricesCard(data) {
    const grid = document.getElementById("cm-grid");
    const readout = document.getElementById("cm-readout");
    if (!grid || !data.comparison_rows) return;

    grid.innerHTML = "";
    data.comparison_rows.forEach((row) => {
      const card = el("div", { className: "cm-card" });
      card.appendChild(el("div", { className: "cm-title" }, row.Model));
      const sub = el("div", { className: "cm-sub" });
      sub.appendChild(document.createTextNode("FP: "));
      sub.appendChild(el("strong", null, formatInt(row.FP)));
      sub.appendChild(document.createTextNode(" · FN: "));
      sub.appendChild(el("strong", null, formatInt(row.FN)));
      card.appendChild(sub);

      card.appendChild(el("div", { className: "cm-axis-top" }, "Predicted"));

      const table = el("table", {
        className: "cm-table",
        "aria-label": `Confusion matrix for ${row.Model}`,
      });
      const thead = el("thead");
      const headTr = el("tr");
      headTr.appendChild(el("th", { scope: "col" }, "Actual"));
      headTr.appendChild(el("th", { scope: "col" }, "Legitimate"));
      headTr.appendChild(el("th", { scope: "col" }, "Phishing"));
      thead.appendChild(headTr);
      table.appendChild(thead);

      const tbody = el("tbody");
      const legitTotal = Number(row.TN) + Number(row.FP);
      const phishTotal = Number(row.FN) + Number(row.TP);

      const cells = [
        [
          "Legitimate",
          {
            val: row.TN,
            cls: "cm-good",
            desc: `True Negative (Actual Legitimate → Predicted Legitimate): ${formatInt(row.TN)} of ${formatInt(legitTotal)} (${((Number(row.TN) / legitTotal) * 100).toFixed(4)}%)`,
          },
          {
            val: row.FP,
            cls: "cm-err",
            desc: `False Positive (Actual Legitimate → Predicted Phishing): ${formatInt(row.FP)} of ${formatInt(legitTotal)} (${((Number(row.FP) / legitTotal) * 100).toFixed(4)}%)`,
          },
        ],
        [
          "Phishing",
          {
            val: row.FN,
            cls: "cm-err",
            desc: `False Negative (Actual Phishing → Predicted Legitimate): ${formatInt(row.FN)} of ${formatInt(phishTotal)} (${((Number(row.FN) / phishTotal) * 100).toFixed(4)}%)`,
          },
          {
            val: row.TP,
            cls: "cm-good",
            desc: `True Positive (Actual Phishing → Predicted Phishing): ${formatInt(row.TP)} of ${formatInt(phishTotal)} (${((Number(row.TP) / phishTotal) * 100).toFixed(4)}%)`,
          },
        ],
      ];

      cells.forEach(([rowLabel, c1, c2]) => {
        const tr = el("tr");
        tr.appendChild(el("th", { scope: "row" }, rowLabel));
        [c1, c2].forEach((c) => {
          const td = el(
            "td",
            {
              className: `${c.cls} cm-interactive`,
              tabindex: "0",
              "aria-label": `${row.Model} ${c.desc}`,
            },
            formatInt(c.val)
          );
          const updateReadout = () => {
            if (readout) readout.textContent = `${row.Model} · ${c.desc}`;
          };
          td.addEventListener("mouseenter", updateReadout);
          td.addEventListener("focus", updateReadout);
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });

      table.appendChild(tbody);
      card.appendChild(table);
      grid.appendChild(card);
    });
  }

  function renderFeatureImportanceCard(data) {
    const wrap = document.getElementById("fi-chart-wrap");
    const tooltip = document.getElementById("fi-tooltip");
    const emptyEl = document.getElementById("fi-empty");
    const tableWrap = document.getElementById("fi-table-wrap");
    const tbody = document.getElementById("fi-tbody");
    const importances = data.feature_importances || {};
    const labels = data.model_labels || {};

    document.querySelectorAll("[data-fi-btn]").forEach((btn) => {
      const active = btn.getAttribute("data-fi-btn") === state.fiModel;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });

    const keys =
      state.fiModel === "both"
        ? ["random_forest", "xgboost"].filter((k) => importances[k])
        : [state.fiModel].filter((k) => importances[k]);

    if (!wrap) return;
    const oldSvg = wrap.querySelector("svg");
    if (oldSvg) oldSvg.remove();

    if (!keys.length) {
      if (emptyEl) emptyEl.hidden = false;
      if (tableWrap) tableWrap.hidden = true;
      return;
    }

    if (emptyEl) emptyEl.hidden = true;
    if (tableWrap) tableWrap.hidden = false;

    const perModelLimit = 6;
    const entries = [];
    keys.forEach((mKey) => {
      (importances[mKey] || []).slice(0, perModelLimit).forEach((item, rank) => {
        entries.push({
          modelKey: mKey,
          modelLabel: labels[mKey] || mKey,
          rank: rank + 1,
          name: item.name,
          importance: Number(item.importance),
        });
      });
    });

    const maxImp = Math.max(0.1, ...entries.map((e) => e.importance));
    const axisMax = Math.ceil(maxImp * 10) / 10;

    const width = 660;
    const rowH = 26;
    const padLeft = 195;
    const padRight = 64;
    const padTop = 14;
    const padBottom = 30;
    const plotW = width - padLeft - padRight;
    const plotH = entries.length * rowH;
    const height = padTop + plotH + padBottom;

    const svg = svgEl("svg", {
      class: "chart-svg",
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": "Top fitted feature importances bar chart starting at zero",
    });

    const tickSteps = 4;
    for (let i = 0; i <= tickSteps; i += 1) {
      const val = (axisMax * i) / tickSteps;
      const x = padLeft + (val / axisMax) * plotW;
      svg.appendChild(
        svgEl("line", {
          x1: x.toFixed(1),
          y1: padTop,
          x2: x.toFixed(1),
          y2: padTop + plotH,
          class: i === 0 ? "grid-line grid-baseline" : "grid-line",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: x.toFixed(1),
            y: height - 8,
            "text-anchor": "middle",
            class: "axis-label",
          },
          val.toFixed(2)
        )
      );
    }

    entries.forEach((entry, idx) => {
      const cy = padTop + idx * rowH + rowH / 2;
      const barH = 16;
      const barW = Math.max(2, (entry.importance / axisMax) * plotW);
      const prefix = keys.length > 1 ? (entry.modelKey === "random_forest" ? "RF: " : "XGB: ") : "";

      svg.appendChild(
        svgEl(
          "text",
          {
            x: padLeft - 8,
            y: (cy + 4).toFixed(1),
            "text-anchor": "end",
            class: "axis-label",
          },
          `${prefix}${entry.name}`
        )
      );

      const rect = svgEl("rect", {
        x: padLeft,
        y: (cy - barH / 2).toFixed(1),
        width: barW.toFixed(1),
        height: barH,
        rx: 2,
        fill: entry.modelKey === "random_forest" ? "var(--chart-1)" : "var(--chart-3)",
        class: "svg-bar",
        tabindex: "0",
        role: "graphics-symbol",
        "aria-label": `${entry.modelLabel} rank ${entry.rank} ${entry.name}: ${entry.importance.toFixed(4)}`,
      });
      attachTipEvents(
        rect,
        tooltip,
        wrap,
        `${entry.modelLabel} · #${entry.rank} ${entry.name}: ${entry.importance.toFixed(4)}`
      );
      svg.appendChild(rect);

      svg.appendChild(
        svgEl(
          "text",
          {
            x: (padLeft + barW + 6).toFixed(1),
            y: (cy + 4).toFixed(1),
            class: "bar-value-label",
          },
          entry.importance.toFixed(4)
        )
      );
    });

    wrap.insertBefore(svg, tooltip);

    if (tbody) {
      tbody.innerHTML = "";
      keys.forEach((mKey) => {
        (importances[mKey] || []).slice(0, 8).forEach((item, rank) => {
          const tr = el("tr");
          tr.appendChild(el("th", { scope: "row" }, labels[mKey] || mKey));
          tr.appendChild(el("td", null, String(rank + 1)));
          const featTd = el("td");
          featTd.appendChild(el("code", null, item.name));
          tr.appendChild(featTd);
          tr.appendChild(el("td", null, Number(item.importance).toFixed(4)));
          tbody.appendChild(tr);
        });
      });
    }
  }

  function renderExactMetricsTable(data) {
    const tbody = document.getElementById("exact-metrics-tbody");
    if (!tbody || !data.comparison_rows) return;
    tbody.innerHTML = "";
    data.comparison_rows.forEach((row) => {
      const tr = el("tr");
      tr.appendChild(el("th", { scope: "row" }, row.Model));
      tr.appendChild(el("td", null, Number(row.Accuracy).toFixed(6)));
      tr.appendChild(el("td", null, Number(row.Precision).toFixed(6)));
      tr.appendChild(el("td", null, Number(row.Recall).toFixed(6)));
      tr.appendChild(el("td", null, Number(row["F1-score"]).toFixed(6)));
      tr.appendChild(el("td", null, Number(row["False Positive Rate"]).toFixed(6)));
      tr.appendChild(el("td", null, Number(row["ROC-AUC"]).toFixed(6)));
      tbody.appendChild(tr);
    });
  }

  function renderAll(data) {
    state.data = data;
    const sections = document.getElementById("research-sections");
    const emptyState = document.getElementById("results-empty-state");
    const sourceBadge = document.getElementById("results-source-note");

    if (!data || !data.has_comparison) {
      if (sections) sections.hidden = true;
      if (emptyState) emptyState.hidden = false;
      return;
    }

    if (emptyState) emptyState.hidden = true;
    if (sections) sections.hidden = false;
    if (sourceBadge && data.source_file) {
      sourceBadge.textContent = `Source: outputs/${data.source_file}`;
    }

    renderComparisonCard(data);
    renderErrorCountsCard(data);
    renderFprAucCard(data);
    renderConfusionMatricesCard(data);
    renderFeatureImportanceCard(data);
    renderExactMetricsTable(data);
  }

  function wireControls() {
    document.querySelectorAll("[data-metric-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedMetric = btn.getAttribute("data-metric-btn") || "all";
        if (state.data) renderComparisonCard(state.data);
      });
    });

    const scaleBtn = document.getElementById("toggle-scale-btn");
    if (scaleBtn) {
      scaleBtn.addEventListener("click", () => {
        state.comparisonScale =
          state.comparisonScale === "full" ? "zoom" : "full";
        if (state.data) renderComparisonCard(state.data);
      });
    }

    document.querySelectorAll("[data-fpr-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.fprMode = btn.getAttribute("data-fpr-btn") || "fpr";
        if (state.data) renderFprAucCard(state.data);
      });
    });

    document.querySelectorAll("[data-fi-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.fiModel = btn.getAttribute("data-fi-btn") || "both";
        if (state.data) renderFeatureImportanceCard(state.data);
      });
    });

    window.addEventListener("resize", () => {
      hideTooltip(document.getElementById("comparison-tooltip"));
      hideTooltip(document.getElementById("error-counts-tooltip"));
      hideTooltip(document.getElementById("fpr-tooltip"));
      hideTooltip(document.getElementById("fi-tooltip"));
    });
  }

  async function loadResultsFromApi() {
    const loadingBox = document.getElementById("results-loading-state");
    const errorBox = document.getElementById("results-error-state");
    const section = document.getElementById("results");
    if (loadingBox && !state.data) loadingBox.hidden = false;
    if (section) section.setAttribute("aria-busy", "true");

    try {
      const resp = await fetch("/api/results", {
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const payload = await resp.json();
      if (errorBox) errorBox.hidden = true;
      renderAll(payload);
    } catch (err) {
      if (errorBox) {
        errorBox.textContent = `Unable to load research metrics from /api/results (${err.message}).`;
        errorBox.hidden = false;
      }
    } finally {
      if (loadingBox) loadingBox.hidden = true;
      if (section) section.setAttribute("aria-busy", "false");
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    wireControls();
    if (document.getElementById("research-sections")) {
      loadResultsFromApi();
    }
  });
})();
