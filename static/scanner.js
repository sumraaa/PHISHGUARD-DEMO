/**
 * Client-side http/https URL syntax validation, tab-scoped URL retention,
 * and Scanner form interaction controls for PHISHGUARD.
 * Never fetches, resolves, or renders submitted URLs.
 */
(function () {
  "use strict";

  const STORAGE_KEY = "phishguard:scanner";
  const MAX_URL_LENGTH = 4096;
  const ALLOWED_SCHEMES = new Set(["http", "https"]);
  const SCHEME_WITH_SLASHES_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*):\/\/(.*)$/;
  const KNOWN_OTHER_SCHEME_RE = /^(javascript|data|vbscript|file|mailto|ftp|about|blob|tel|ws|wss):/i;
  const NUMERIC_DOTTED_RE = /^\d+(?:\.\d+)*$/;
  const HOSTNAME_LABEL_RE = /^[\p{L}\p{N}-]+$/u;

  function hasControlOrDelChar(value) {
    for (let i = 0; i < value.length; i += 1) {
      const code = value.charCodeAt(i);
      if (code < 32 || code === 127) {
        return true;
      }
    }
    return false;
  }

  function isValidIpv4(host) {
    const parts = host.split(".");
    if (parts.length !== 4) return false;
    return parts.every((part) => {
      if (!/^\d{1,3}$/.test(part)) return false;
      const num = Number(part);
      return Number.isInteger(num) && num >= 0 && num <= 255;
    });
  }

  function validateHostPort(hostport, requireDomainTld) {
    if (!hostport) {
      return "URL is missing a hostname.";
    }

    if (hostport.startsWith("[")) {
      const endBracket = hostport.indexOf("]");
      if (endBracket === -1) {
        return "URL has a malformed IPv6 host (missing closing bracket).";
      }
      const ipLiteral = hostport.slice(1, endBracket);
      const tail = hostport.slice(endBracket + 1);
      if (!ipLiteral) {
        return "URL is missing an IPv6 hostname inside brackets.";
      }
      if (tail) {
        if (!tail.startsWith(":") || tail.length < 2) {
          return "URL contains a malformed port after the IPv6 host.";
        }
        const portStr = tail.slice(1);
        if (!/^\d+$/.test(portStr)) {
          return "URL port must be a number between 1 and 65535.";
        }
        const portNum = Number(portStr);
        if (portNum < 1 || portNum > 65535) {
          return "URL port must be between 1 and 65535.";
        }
      }
      return null;
    }

    if (hostport.includes("[") || hostport.includes("]")) {
      return "URL contains malformed brackets in the hostname.";
    }

    let host = hostport;
    if (hostport.includes(":")) {
      const firstColon = hostport.indexOf(":");
      const lastColon = hostport.lastIndexOf(":");
      if (firstColon !== lastColon) {
        return "URL contains a malformed host or port.";
      }
      host = hostport.slice(0, firstColon);
      const portStr = hostport.slice(firstColon + 1);
      if (!host) {
        return "URL is missing a hostname before the port.";
      }
      if (!/^\d+$/.test(portStr)) {
        return "URL port must be a number between 1 and 65535.";
      }
      const portNum = Number(portStr);
      if (portNum < 1 || portNum > 65535) {
        return "URL port must be between 1 and 65535.";
      }
    }

    if (
      host.length > 253 ||
      host.startsWith(".") ||
      host.endsWith(".") ||
      host.includes("..")
    ) {
      return "URL contains a malformed hostname.";
    }

    if (NUMERIC_DOTTED_RE.test(host)) {
      if (!isValidIpv4(host)) {
        return "URL contains an out-of-range or malformed IPv4 address.";
      }
      return null;
    }

    const labels = host.split(".");
    if (labels.length > 1 && /^\d+$/.test(labels[labels.length - 1])) {
      return "URL hostname has an invalid numeric top-level label.";
    }

    for (const label of labels) {
      if (
        !label ||
        label.length > 63 ||
        label.startsWith("-") ||
        label.endsWith("-") ||
        !HOSTNAME_LABEL_RE.test(label)
      ) {
        return "URL contains an invalid character or empty label in the hostname.";
      }
    }

    if (requireDomainTld) {
      if (labels.length < 2) {
        return "Incomplete URL or hostname. Enter a full domain like example.com or a complete http:// or https:// URL.";
      }
      const tld = labels[labels.length - 1];
      if (tld.length < 2 || !/\p{L}/u.test(tld)) {
        return "URL hostname has an incomplete top-level domain.";
      }
    }

    return null;
  }

  function validateUrlInput(rawUrl) {
    if (typeof rawUrl !== "string") {
      return "Please enter a URL or domain name (for example, example.com or https://example.com).";
    }
    if (hasControlOrDelChar(rawUrl)) {
      return "URL contains invalid control or newline characters.";
    }

    const cleaned = rawUrl.trim();
    if (!cleaned) {
      return "Please enter a non-empty URL or domain name.";
    }
    if (/\s/.test(cleaned)) {
      return "URL cannot contain spaces or whitespace characters.";
    }
    if (cleaned.length > MAX_URL_LENGTH) {
      return `URL exceeds maximum supported length of ${MAX_URL_LENGTH} characters.`;
    }

    const schemeMatch = SCHEME_WITH_SLASHES_RE.exec(cleaned);
    let afterScheme = cleaned;
    let normalized = cleaned;
    let requireDomainTld = false;

    if (schemeMatch) {
      const scheme = schemeMatch[1].toLowerCase();
      if (!ALLOWED_SCHEMES.has(scheme)) {
        return `Unsupported scheme '${scheme}://'. Only http:// and https:// URLs are supported.`;
      }
      afterScheme = schemeMatch[2];
    } else {
      if (
        KNOWN_OTHER_SCHEME_RE.test(cleaned) ||
        /^https?:\//i.test(cleaned) ||
        cleaned.startsWith("://") ||
        cleaned.startsWith("//")
      ) {
        return "Unsupported or malformed URL scheme. Only http:// and https:// URLs or bare hostnames are supported.";
      }
      const candidateAuthority = cleaned.split(/[/?#]/, 1)[0];
      if (candidateAuthority.includes(":") && !candidateAuthority.startsWith("[")) {
        const colonIdx = candidateAuthority.indexOf(":");
        const maybePort = candidateAuthority.slice(colonIdx + 1);
        if (!/^\d+$/.test(maybePort)) {
          return "Unsupported or malformed URL scheme or port.";
        }
      }
      normalized = `https://${cleaned}`;
      if (normalized.length > MAX_URL_LENGTH) {
        return `URL exceeds maximum supported length of ${MAX_URL_LENGTH} characters.`;
      }
      requireDomainTld = true;
    }

    const authority = afterScheme.split(/[/?#]/, 1)[0];
    if (authority.includes("\\")) {
      return "URL contains an invalid backslash in the hostname.";
    }
    if (!authority) {
      return "URL is missing a hostname.";
    }

    let hostport = authority;
    if (authority.includes("@")) {
      if (!schemeMatch) {
        return "Include http:// or https:// explicitly when specifying '@' in the authority, or enter a domain name.";
      }
      const atIdx = authority.lastIndexOf("@");
      const userinfo = authority.slice(0, atIdx);
      hostport = authority.slice(atIdx + 1);
      if (userinfo.includes("@") || !hostport) {
        return "URL contains a malformed authority or missing hostname.";
      }
    }

    const hostErr = validateHostPort(hostport, requireDomainTld);
    if (hostErr) {
      return hostErr;
    }

    try {
      const parsed = new URL(normalized);
      const parsedScheme = parsed.protocol.replace(/:$/, "").toLowerCase();
      if (!ALLOWED_SCHEMES.has(parsedScheme) || !parsed.hostname) {
        return "URL must resolve to http:// or https:// with a valid hostname.";
      }
    } catch (_) {
      return "URL has a malformed host or port.";
    }

    return null;
  }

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

  function showInlineError(urlInput, errorBox, message) {
    if (!urlInput || !errorBox) return;
    errorBox.textContent = message;
    errorBox.hidden = false;
    urlInput.setAttribute("aria-invalid", "true");
    urlInput.setAttribute("aria-describedby", "url-error");
  }

  function clearInlineError(urlInput, errorBox) {
    if (!urlInput || !errorBox) return;
    errorBox.textContent = "";
    errorBox.hidden = true;
    urlInput.removeAttribute("aria-invalid");
    urlInput.removeAttribute("aria-describedby");
  }

  function setLoadingState(analyzeBtn, isLoading) {
    if (!analyzeBtn) return;
    if (isLoading) {
      analyzeBtn.classList.add("is-loading");
      analyzeBtn.setAttribute("aria-busy", "true");
      analyzeBtn.textContent = "Analyzing…";
    } else {
      analyzeBtn.classList.remove("is-loading");
      analyzeBtn.removeAttribute("aria-busy");
      analyzeBtn.textContent = "Analyze";
    }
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
    const errorBox = document.getElementById("url-error");
    const analyzeBtn = document.getElementById("analyze-btn");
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
      clearInlineError(urlInput, errorBox);
    });

    if (modelSelect) {
      modelSelect.addEventListener("change", () => {
        writeStored(urlInput.value, modelSelect.value);
      });
    }

    form.addEventListener("submit", (event) => {
      writeStored(urlInput.value, modelSelect ? modelSelect.value : "");
      const validationMessage = validateUrlInput(urlInput.value);
      if (validationMessage) {
        event.preventDefault();
        showInlineError(urlInput, errorBox, validationMessage);
        updateClearVisibility(urlInput, clearBtn);
        setLoadingState(analyzeBtn, false);
        urlInput.focus();
        return;
      }
      clearInlineError(urlInput, errorBox);
      setLoadingState(analyzeBtn, true);
    });

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        urlInput.value = "";
        clearStored();
        clearInlineError(urlInput, errorBox);
        updateClearVisibility(urlInput, clearBtn);
        setLoadingState(analyzeBtn, false);
        urlInput.focus();
      });
    }

    document.querySelectorAll("[data-example-url]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const example = btn.getAttribute("data-example-url");
        if (!urlInput.disabled && example !== null) {
          urlInput.value = example;
          writeStored(urlInput.value, modelSelect ? modelSelect.value : "");
          clearInlineError(urlInput, errorBox);
          updateClearVisibility(urlInput, clearBtn);
          urlInput.focus();
        }
      });
    });

    window.addEventListener("pageshow", () => {
      setLoadingState(analyzeBtn, false);
      restoreFromSession(urlInput, modelSelect, clearBtn, false);
    });
  }

  document.addEventListener("DOMContentLoaded", initScanner);
})();
