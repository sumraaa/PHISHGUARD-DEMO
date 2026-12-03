/**
 * In-page model switching and Scanner URL retention sync for the PHISHGUARD
 * Analysis page. Updates verdict, probability graphic, signals, and 22 features
 * directly from the backend POST /analysis JSON response.
 */
(function () {
  "use strict";

  const STORAGE_KEY = "phishguard:scanner";
  const SVG_NS = "http://www.w3.org/2000/svg";

  function syncStoredScan(urlVal, modelKey) {
    try {
      window.sessionStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          url: typeof urlVal === "string" ? urlVal : "",
          model: typeof modelKey === "string" ? modelKey : "",
        })
      );
    } catch (_) {
      // Ignore storage access errors.
    }
  }

  function createVerdictIcon(isPhishing) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("width", "22");
    svg.setAttribute("height", "22");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");

    if (isPhishing) {
      const tri = document.createElementNS(SVG_NS, "path");
      tri.setAttribute("d", "M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z");
      const l1 = document.createElementNS(SVG_NS, "line");
      l1.setAttribute("x1", "12");
      l1.setAttribute("y1", "9");
      l1.setAttribute("x2", "12");
      l1.setAttribute("y2", "13");
      const l2 = document.createElementNS(SVG_NS, "line");
      l2.setAttribute("x1", "12");
      l2.setAttribute("y1", "17");
      l2.setAttribute("x2", "12.01");
      l2.setAttribute("y2", "17");
      svg.append(tri, l1, l2);
    } else {
      const shield = document.createElementNS(SVG_NS, "path");
      shield.setAttribute("d", "M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z");
      const check = document.createElementNS(SVG_NS, "polyline");
      check.setAttribute("points", "9 12 11 14 15 10");
      svg.append(shield, check);
    }
    return svg;
  }

  function formatPct(value) {
    return `${(Number(value) * 100).toFixed(2)}%`;
  }

  function updateResultDom(result) {
    const isPhishing = Boolean(result.is_phishing);
    const modelName = result.model_name || result.model_key || "";

    const verdictPanel = document.getElementById("verdict-panel");
    const verdictIcon = document.getElementById("verdict-icon");
    const verdictKicker = document.getElementById("verdict-model-kicker");
    const verdictHeading = document.getElementById("verdict-heading");
    const verdictGuidance = document.getElementById("verdict-guidance");
    const urlHidden = document.getElementById("analysis-url-hidden");
    const submittedUrlText = document.getElementById("submitted-url-text");
    const selectedModelText = document.getElementById("selected-model-text");
    const probModelName = document.getElementById("prob-model-name");
    const signalsModelName = document.getElementById("signals-model-name");

    if (verdictPanel) {
      verdictPanel.classList.toggle("verdict-phishing", isPhishing);
      verdictPanel.classList.toggle("verdict-legitimate", !isPhishing);
    }
    if (verdictIcon) {
      verdictIcon.replaceChildren(createVerdictIcon(isPhishing));
    }
    if (verdictKicker) {
      verdictKicker.textContent = `URL check result · ${modelName}`;
    }
    if (verdictHeading) {
      verdictHeading.textContent = isPhishing ? "Likely phishing" : "Likely legitimate";
    }
    if (verdictGuidance) {
      verdictGuidance.textContent = isPhishing
        ? "Do not enter passwords, personal details, or card numbers. If you need this service, open a new tab and type the organisation's address yourself."
        : "This checks the URL text only and cannot confirm a site is safe. Always check the domain carefully before signing in or entering sensitive details.";
    }
    const rawSubmitted = typeof result.submitted_url === "string" ? result.submitted_url : result.url;
    if (urlHidden && typeof rawSubmitted === "string") {
      urlHidden.value = rawSubmitted;
    }
    if (submittedUrlText && typeof rawSubmitted === "string") {
      submittedUrlText.textContent = rawSubmitted;
    }
    if (selectedModelText) {
      selectedModelText.textContent = modelName;
    }
    if (probModelName) {
      probModelName.textContent = modelName;
    }
    if (signalsModelName) {
      signalsModelName.textContent = modelName;
    }

    const probVisual = document.getElementById("prob-visual-container");
    const probUnavailable = document.getElementById("prob-unavailable");
    if (result.probabilities && typeof result.probabilities === "object") {
      const phishPct = Number(result.probabilities.phishing || 0) * 100;
      const legitPct = Number(result.probabilities.legitimate || 0) * 100;
      const phishStr = `${phishPct.toFixed(2)}%`;
      const legitStr = `${legitPct.toFixed(2)}%`;
      const phishWidth = (phishPct * 4).toFixed(2);
      const legitWidth = (legitPct * 4).toFixed(2);

      if (probVisual) probVisual.hidden = false;
      if (probUnavailable) probUnavailable.hidden = true;

      const probSvg = document.getElementById("prob-svg");
      const svgPhish = document.getElementById("prob-svg-phish");
      const svgLegit = document.getElementById("prob-svg-legit");
      if (probSvg) {
        probSvg.setAttribute(
          "aria-label",
          `Model output probabilities: Phishing ${phishStr}, Legitimate ${legitStr}`
        );
      }
      if (svgPhish) {
        svgPhish.setAttribute("width", phishWidth);
      }
      if (svgLegit) {
        svgLegit.setAttribute("x", phishWidth);
        svgLegit.setAttribute("width", legitWidth);
      }

      const legendPhish = document.getElementById("prob-legend-phish");
      const legendLegit = document.getElementById("prob-legend-legit");
      const textPhish = document.getElementById("prob-phish-text");
      const textLegit = document.getElementById("prob-legit-text");
      const meterPhish = document.getElementById("prob-meter-phish");
      const meterLegit = document.getElementById("prob-meter-legit");

      if (legendPhish) legendPhish.textContent = phishStr;
      if (legendLegit) legendLegit.textContent = legitStr;
      if (textPhish) textPhish.textContent = phishStr;
      if (textLegit) textLegit.textContent = legitStr;
      if (meterPhish) {
        meterPhish.value = Number(phishPct.toFixed(2));
        meterPhish.setAttribute("aria-label", `Phishing probability ${phishPct.toFixed(2)} percent`);
      }
      if (meterLegit) {
        meterLegit.value = Number(legitPct.toFixed(2));
        meterLegit.setAttribute("aria-label", `Legitimate probability ${legitPct.toFixed(2)} percent`);
      }
    } else {
      if (probVisual) probVisual.hidden = true;
      if (probUnavailable) probUnavailable.hidden = false;
    }

    const highlightsGrid = document.getElementById("signal-highlights-grid");
    if (highlightsGrid && Array.isArray(result.signal_highlights)) {
      highlightsGrid.replaceChildren(
        ...result.signal_highlights.map((item) => {
          const card = document.createElement("div");
          card.className = "signal-item";
          const label = document.createElement("span");
          label.className = "signal-item-label";
          label.textContent = item.label || "";
          const val = document.createElement("strong");
          val.className = "signal-item-value";
          val.textContent = item.value || "";
          card.append(label, val);
          return card;
        })
      );
    }

    const signalsList = document.getElementById("signals-list");
    if (signalsList && Array.isArray(result.explanation)) {
      signalsList.replaceChildren(
        ...result.explanation.map((note) => {
          const li = document.createElement("li");
          li.textContent = note;
          return li;
        })
      );
    }

    const featuresGrid = document.getElementById("features-grid");
    if (featuresGrid && result.features && typeof result.features === "object") {
      featuresGrid.replaceChildren(
        ...Object.entries(result.features).map(([fname, fval]) => {
          const cell = document.createElement("div");
          cell.className = "feature-cell";
          const nameSpan = document.createElement("span");
          nameSpan.className = "feature-name";
          nameSpan.textContent = fname;
          const valSpan = document.createElement("span");
          valSpan.className = "feature-val";
          valSpan.textContent = String(fval);
          cell.append(nameSpan, valSpan);
          return cell;
        })
      );
    }

    if (result.url_profile && typeof result.url_profile === "object") {
      const p = result.url_profile;
      const normEl = document.getElementById("profile-normalized-url");
      const schemeEl = document.getElementById("profile-scheme");
      const hostEl = document.getElementById("profile-hostname");
      const pathEl = document.getElementById("profile-path");
      const qCountEl = document.getElementById("profile-query-count");
      const lenEl = document.getElementById("profile-url-length");

      if (normEl) normEl.textContent = p.normalized_url || "";
      if (schemeEl) schemeEl.textContent = p.scheme || "";
      if (hostEl) hostEl.textContent = p.hostname || "";
      if (pathEl) pathEl.textContent = p.path ? p.path : "(none)";
      if (qCountEl) qCountEl.textContent = String(p.query_parameter_count ?? "");
      if (lenEl) lenEl.textContent = `${p.url_length ?? 0} chars`;
    }

    if (result.feature_stats && typeof result.feature_stats === "object") {
      const stats = result.feature_stats;
      const urlLenEl = document.getElementById("stats-url-length");
      if (urlLenEl) urlLenEl.textContent = stats.url_length_display || "";

      if (stats.segments) {
        const seg = stats.segments;
        const segSvg = document.getElementById("stats-seg-svg");
        const hostRect = document.getElementById("stats-seg-host-rect");
        const pathRect = document.getElementById("stats-seg-path-rect");
        const queryRect = document.getElementById("stats-seg-query-rect");
        const hostTxt = document.getElementById("stats-seg-host-text");
        const pathTxt = document.getElementById("stats-seg-path-text");
        const queryTxt = document.getElementById("stats-seg-query-text");

        if (segSvg) {
          segSvg.setAttribute(
            "aria-label",
            `URL length ${stats.url_length_display}: host ${seg.host_len} chars, path ${seg.path_len} chars, query ${seg.query_len} chars`
          );
        }
        if (hostRect) {
          hostRect.setAttribute("x", String(seg.host_x_svg));
          hostRect.setAttribute("width", String(seg.host_w_svg));
        }
        if (pathRect) {
          pathRect.setAttribute("x", String(seg.path_x_svg));
          pathRect.setAttribute("width", String(seg.path_w_svg));
        }
        if (queryRect) {
          queryRect.setAttribute("x", String(seg.query_x_svg));
          queryRect.setAttribute("width", String(seg.query_w_svg));
        }
        if (hostTxt) hostTxt.textContent = `${seg.host_len} chars`;
        if (pathTxt) pathTxt.textContent = `${seg.path_len} chars`;
        if (queryTxt) queryTxt.textContent = `${seg.query_len} chars`;
      }

      const ratiosList = document.getElementById("stats-ratios-list");
      if (ratiosList && Array.isArray(stats.ratio_items)) {
        ratiosList.replaceChildren(
          ...stats.ratio_items.map((item) => {
            const row = document.createElement("div");
            row.className = "stat-bar-row";
            const head = document.createElement("div");
            head.className = "stat-bar-head";
            const labelSpan = document.createElement("span");
            labelSpan.textContent = `${item.label} `;
            const srcSpan = document.createElement("span");
            srcSpan.className = "stat-source";
            srcSpan.textContent = `(${item.feature_source})`;
            labelSpan.append(srcSpan);
            const valStrong = document.createElement("strong");
            valStrong.textContent = item.display_value;
            head.append(labelSpan, valStrong);

            const meter = document.createElement("progress");
            meter.className = "prob-meter stat-meter-ratio";
            meter.max = 100;
            meter.value = Number(item.bar_pct);
            meter.setAttribute("aria-label", `${item.label} ${item.display_value}`);
            row.append(head, meter);
            return row;
          })
        );
      }

      const countsList = document.getElementById("stats-counts-list");
      if (countsList && Array.isArray(stats.count_items)) {
        countsList.replaceChildren(
          ...stats.count_items.map((item) => {
            const row = document.createElement("div");
            row.className = "stat-bar-row";
            const head = document.createElement("div");
            head.className = "stat-bar-head";
            const labelSpan = document.createElement("span");
            labelSpan.textContent = `${item.label} `;
            const srcSpan = document.createElement("span");
            srcSpan.className = "stat-source";
            srcSpan.textContent = `(${item.feature_name})`;
            labelSpan.append(srcSpan);
            const valStrong = document.createElement("strong");
            valStrong.textContent = item.display_value;
            head.append(labelSpan, valStrong);

            const meter = document.createElement("progress");
            meter.className = "prob-meter stat-meter-count";
            meter.max = Number(stats.max_count_scale || 1);
            meter.value = Number(item.value);
            meter.setAttribute("aria-label", `${item.label} ${item.display_value}`);
            row.append(head, meter);
            return row;
          })
        );
      }

      const scaleNote = document.getElementById("stats-scale-note");
      if (scaleNote) {
        scaleNote.textContent =
          `Ratio bars use 0%–100% of total URL characters. Count bars are scaled to the maximum shown count (${stats.max_count_scale}) in this URL.`;
      }
    }
  }

  function initAnalysis() {
    const form = document.getElementById("model-switch-form");
    const urlHidden = document.getElementById("analysis-url-hidden");
    const modelSelect = document.getElementById("analysis-model-select");
    const rerunBtn = document.getElementById("rerun-model-btn");
    const statusEl = document.getElementById("analysis-switch-status");
    const errorEl = document.getElementById("analysis-switch-error");
    const card = document.getElementById("analysis-card");
    if (!form || !urlHidden || !modelSelect) return;

    syncStoredScan(urlHidden.value, modelSelect.value);

    let lastConfirmedModel = modelSelect.value;
    let activeController = null;

    async function switchModel(targetModel) {
      if (!targetModel || targetModel === lastConfirmedModel) return;
      if (activeController) {
        activeController.abort();
      }
      activeController = new AbortController();

      const selectedOption = modelSelect.options[modelSelect.selectedIndex];
      const optionLabel = selectedOption ? selectedOption.text.trim() : targetModel;

      if (errorEl) {
        errorEl.textContent = "";
        errorEl.hidden = true;
      }
      if (statusEl) {
        statusEl.textContent = `Running ${optionLabel} on this URL…`;
        statusEl.hidden = false;
      }
      if (card) {
        card.classList.remove("is-updated");
        card.classList.add("is-switching");
      }
      modelSelect.disabled = true;
      if (rerunBtn) {
        rerunBtn.disabled = true;
        rerunBtn.setAttribute("aria-busy", "true");
      }

      try {
        const resp = await fetch("/analysis", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "application/json",
          },
          body: JSON.stringify({
            url: urlHidden.value,
            model: targetModel,
          }),
          signal: activeController.signal,
        });

        const payload = await resp.json().catch(() => null);
        if (!resp.ok || !payload || payload.error) {
          const message =
            (payload && payload.error) ||
            "Could not update result with the selected model.";
          throw new Error(message);
        }

        lastConfirmedModel = payload.model_key || targetModel;
        modelSelect.value = lastConfirmedModel;
        updateResultDom(payload);
        syncStoredScan(payload.submitted_url || urlHidden.value, lastConfirmedModel);

        if (statusEl) {
          statusEl.textContent = `Updated with ${payload.model_name || optionLabel}.`;
          statusEl.hidden = false;
        }
        if (card) {
          card.classList.remove("is-switching");
          card.classList.add("is-updated");
          window.setTimeout(() => card.classList.remove("is-updated"), 260);
        }
      } catch (err) {
        if (err && err.name === "AbortError") {
          return;
        }
        modelSelect.value = lastConfirmedModel;
        if (card) {
          card.classList.remove("is-switching");
        }
        if (statusEl) {
          statusEl.textContent = "";
          statusEl.hidden = true;
        }
        if (errorEl) {
          errorEl.textContent =
            (err && err.message) || "Model switch failed. Previous result retained.";
          errorEl.hidden = false;
        }
      } finally {
        modelSelect.disabled = false;
        if (rerunBtn) {
          rerunBtn.disabled = false;
          rerunBtn.removeAttribute("aria-busy");
        }
      }
    }

    modelSelect.addEventListener("change", () => {
      switchModel(modelSelect.value);
    });

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      switchModel(modelSelect.value);
    });

    const checkAnother = document.getElementById("check-another-link");
    if (checkAnother) {
      checkAnother.addEventListener("click", () => {
        syncStoredScan(urlHidden.value, modelSelect.value);
      });
    }
  }

  document.addEventListener("DOMContentLoaded", initAnalysis);
})();
