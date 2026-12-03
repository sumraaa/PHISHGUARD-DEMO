/**
 * Tab-scoped URL retention and Scanner form controls for PHISHGUARD.
 * Preserves the exact raw URL text entered by the user across navigation,
 * page reloads, and browser Back/Forward (pageshow / bfcache).
 */
(function () {
  "use strict";

  const STORAGE_KEY = "phishguard:scanner";

  function readStored() {
    try {
      const raw = window.sessionStorage.getItem(STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : null;
    } catch (_) {
      return null;
    }
  }

  function writeStored(urlVal, modelVal) {
    try {
      window.sessionStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          url: typeof urlVal === "string" ? urlVal : "",
          model: typeof modelVal === "string" ? modelVal : "",
        })
      );
    } catch (_) {
      // Ignore storage quota or private-mode access errors.
    }
  }

  function clearStored() {
    try {
      window.sessionStorage.removeItem(STORAGE_KEY);
    } catch (_) {
      // Ignore storage access errors.
    }
  }

  function updateClearVisibility(urlInput, clearBtn) {
    if (!urlInput || !clearBtn) return;
    clearBtn.hidden = urlInput.value.length === 0;
  }

  function restoreFromSession(urlInput, modelSelect, clearBtn, hasServerError) {
    const stored = readStored();
    if (stored) {
      if (typeof stored.url === "string" && !hasServerError) {
        urlInput.value = stored.url;
      }
      if (
        typeof stored.model === "string" &&
        stored.model &&
        modelSelect &&
        Array.from(modelSelect.options).some((opt) => opt.value === stored.model)
      ) {
        modelSelect.value = stored.model;
      }
    }
    updateClearVisibility(urlInput, clearBtn);
  }

  function initScanner() {
    const form = document.getElementById("scanner-form");
    const urlInput = document.getElementById("url-input");
    const modelSelect = document.getElementById("model-select");
    const clearBtn = document.getElementById("clear-btn");
    if (!form || !urlInput) return;

    const hasServerError = form.getAttribute("data-has-error") === "true";

    restoreFromSession(urlInput, modelSelect, clearBtn, hasServerError);

    if (hasServerError) {
      writeStored(urlInput.value, modelSelect ? modelSelect.value : "");
      urlInput.focus();
    }

    urlInput.addEventListener("input", () => {
      writeStored(urlInput.value, modelSelect ? modelSelect.value : "");
      updateClearVisibility(urlInput, clearBtn);
    });

    if (modelSelect) {
      modelSelect.addEventListener("change", () => {
        writeStored(urlInput.value, modelSelect.value);
      });
    }

    form.addEventListener("submit", () => {
      writeStored(urlInput.value, modelSelect ? modelSelect.value : "");
    });

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        urlInput.value = "";
        clearStored();
        updateClearVisibility(urlInput, clearBtn);
        urlInput.focus();
      });
    }

    document.querySelectorAll("[data-example-url]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const example = btn.getAttribute("data-example-url");
        if (!urlInput.disabled && example !== null) {
          urlInput.value = example;
          writeStored(urlInput.value, modelSelect ? modelSelect.value : "");
          updateClearVisibility(urlInput, clearBtn);
          urlInput.focus();
        }
      });
    });

    window.addEventListener("pageshow", () => {
      restoreFromSession(urlInput, modelSelect, clearBtn, false);
    });
  }

  document.addEventListener("DOMContentLoaded", initScanner);
})();
