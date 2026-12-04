/* PhishGuard client behaviour: tab-scoped URL/model retention, syntax validation, and Clear control. */
(function () {
  var KEY = "pg.url";
  var MKEY = "pg.model";
  var MAX_URL_LENGTH = 4096;

  var store = {
    get: function (k) {
      try {
        return sessionStorage.getItem(k);
      } catch (e) {
        return null;
      }
    },
    set: function (k, v) {
      try {
        sessionStorage.setItem(k, v);
      } catch (e) {}
    },
    del: function (k) {
      try {
        sessionStorage.removeItem(k);
      } catch (e) {}
    }
  };

  function validateUrlClient(rawUrl) {
    if (typeof rawUrl !== "string") {
      return "Please enter a link or domain name (for example, example.com or https://example.com).";
    }
    for (var i = 0; i < rawUrl.length; i++) {
      var code = rawUrl.charCodeAt(i);
      if (code < 32 || code === 127) {
        return "URL contains invalid control or newline characters.";
      }
    }
    var cleaned = rawUrl.trim();
    if (!cleaned) {
      return "Paste a link or a domain name to check.";
    }
    if (/\s/.test(cleaned)) {
      return "That contains spaces. Paste one link or domain name.";
    }
    if (cleaned.length > MAX_URL_LENGTH) {
      return "URL exceeds maximum supported length of " + MAX_URL_LENGTH + " characters.";
    }

    var schemeMatch = /^([a-zA-Z][a-zA-Z0-9+.-]*):\/\/(.*)$/.exec(cleaned);
    var afterScheme = cleaned;
    var requireDomainTld = false;

    if (schemeMatch) {
      var scheme = schemeMatch[1].toLowerCase();
      if (scheme !== "http" && scheme !== "https") {
        return "Unsupported scheme '" + scheme + "://'. Only http:// and https:// URLs are supported.";
      }
      afterScheme = schemeMatch[2];
    } else {
      if (
        /^(javascript|data|vbscript|file|mailto|ftp|about|blob|tel|ws|wss):/i.test(cleaned) ||
        /^(https?:\/|\/\/|:\/\/)/i.test(cleaned)
      ) {
        return "Unsupported or malformed URL scheme. Only http:// and https:// URLs or domain names are supported.";
      }
      var candAuth = cleaned.split(/[/?#]/, 1)[0];
      if (candAuth.indexOf(":") !== -1 && candAuth.charAt(0) !== "[") {
        var colonIdx = candAuth.indexOf(":");
        var maybePort = candAuth.slice(colonIdx + 1);
        if (!/^\d+$/.test(maybePort)) {
          return "Unsupported or malformed URL scheme or port.";
        }
      }
      if (cleaned.length + 8 > MAX_URL_LENGTH) {
        return "URL exceeds maximum supported length of " + MAX_URL_LENGTH + " characters.";
      }
      requireDomainTld = true;
    }

    var authority = afterScheme.split(/[/?#]/, 1)[0];
    if (authority.indexOf("\\") !== -1) {
      return "URL contains an invalid backslash in the hostname.";
    }
    if (!authority) {
      return "URL is missing a hostname.";
    }

    var hostport = authority;
    if (authority.indexOf("@") !== -1) {
      if (!schemeMatch) {
        return "Include http:// or https:// explicitly when specifying '@' in the authority, or enter a domain name.";
      }
      var atIdx = authority.lastIndexOf("@");
      var userinfo = authority.slice(0, atIdx);
      hostport = authority.slice(atIdx + 1);
      if (userinfo.indexOf("@") !== -1 || !hostport) {
        return "URL contains a malformed authority or missing hostname.";
      }
    }

    if (hostport.charAt(0) === "[") {
      var endBracket = hostport.indexOf("]");
      if (endBracket === -1) {
        return "URL has a malformed IPv6 host (missing closing bracket).";
      }
      var ipLiteral = hostport.slice(1, endBracket);
      var tail = hostport.slice(endBracket + 1);
      if (!ipLiteral) {
        return "URL is missing an IPv6 hostname inside brackets.";
      }
      if (tail) {
        if (tail.charAt(0) !== ":" || tail.length < 2) {
          return "URL contains a malformed port after the IPv6 host.";
        }
        var v6PortStr = tail.slice(1);
        if (!/^\d+$/.test(v6PortStr)) {
          return "URL port must be a number between 1 and 65535.";
        }
        var v6Port = Number(v6PortStr);
        if (v6Port < 1 || v6Port > 65535) {
          return "URL port must be between 1 and 65535.";
        }
      }
      return null;
    }

    if (hostport.indexOf("[") !== -1 || hostport.indexOf("]") !== -1) {
      return "URL contains malformed brackets in the hostname.";
    }

    var host = hostport;
    if (hostport.indexOf(":") !== -1) {
      var parts = hostport.split(":");
      if (parts.length > 2) {
        return "URL contains a malformed host or port.";
      }
      host = parts[0];
      var portStr = parts[1];
      if (!host) {
        return "URL is missing a hostname before the port.";
      }
      if (!/^\d+$/.test(portStr)) {
        return "URL port must be a number between 1 and 65535.";
      }
      var portNum = Number(portStr);
      if (portNum < 1 || portNum > 65535) {
        return "URL port must be between 1 and 65535.";
      }
    }

    if (host.length > 253 || host.charAt(0) === "." || host.charAt(host.length - 1) === "." || host.indexOf("..") !== -1) {
      return "URL contains a malformed hostname.";
    }

    if (/^\d+(?:\.\d+)*$/.test(host)) {
      var octets = host.split(".");
      if (octets.length !== 4) {
        return "URL contains an incomplete or malformed IPv4 address.";
      }
      for (var o = 0; o < 4; o++) {
        var octet = Number(octets[o]);
        if (octets[o] === "" || (octets[o].length > 1 && octets[o].charAt(0) === "0") || octet < 0 || octet > 255) {
          return "URL contains an out-of-range or malformed IPv4 address.";
        }
      }
      return null;
    }

    var labels = host.split(".");
    if (labels.length > 1 && /^\d+$/.test(labels[labels.length - 1])) {
      return "URL hostname has an invalid numeric top-level label.";
    }
    for (var l = 0; l < labels.length; l++) {
      var lbl = labels[l];
      if (!lbl || lbl.length > 63 || lbl.charAt(0) === "-" || lbl.charAt(lbl.length - 1) === "-") {
        return "URL contains an invalid character or empty label in the hostname.";
      }
      if (/[^\p{L}\p{N}-]/u.test(lbl)) {
        return "URL contains an invalid character in the hostname.";
      }
    }

    if (requireDomainTld) {
      if (labels.length < 2) {
        return "That doesn\u2019t look like a link or domain name, such as example.com.";
      }
      var tld = labels[labels.length - 1];
      if (tld.length < 2 || !/\p{L}/u.test(tld)) {
        return "URL hostname has an incomplete top-level domain.";
      }
    }

    return null;
  }

  /* ---------- Scanner ---------- */
  var form = document.querySelector("#scan");
  if (form) {
    var input = document.querySelector("#url");
    var clear = document.querySelector("#clear");
    var err = document.querySelector("#err");
    var hasServerError = form.dataset.serverError === "true";

    var sync = function () {
      if (clear && input) {
        clear.hidden = !input.value;
      }
    };

    var restore = function () {
      if (!input) {
        return;
      }
      var savedUrl = store.get(KEY);
      if (savedUrl !== null && input.value === "") {
        input.value = savedUrl;
      }
      if (!hasServerError) {
        var savedModel = store.get(MKEY);
        if (savedModel) {
          var radio = form.querySelector('input[name="model"][value="' + CSS.escape(savedModel) + '"]');
          if (radio && !radio.disabled) {
            radio.checked = true;
          }
        }
      }
      sync();
    };

    restore();
    window.addEventListener("pageshow", function () {
      hasServerError = false;
      restore();
    });

    if (input) {
      input.addEventListener("input", function () {
        store.set(KEY, input.value);
        sync();
        if (err) {
          err.hidden = true;
          err.textContent = "";
        }
        input.removeAttribute("aria-invalid");
      });
    }

    form.addEventListener("change", function (e) {
      if (e.target && e.target.name === "model") {
        store.set(MKEY, e.target.value);
      }
    });

    if (clear && input) {
      clear.addEventListener("click", function () {
        input.value = "";
        store.del(KEY);
        sync();
        if (err) {
          err.hidden = true;
          err.textContent = "";
        }
        input.removeAttribute("aria-invalid");
        input.focus();
      });
    }

    document.querySelectorAll("[data-example]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        if (!input || input.disabled) {
          return;
        }
        input.value = btn.dataset.example || "";
        store.set(KEY, input.value);
        sync();
        if (err) {
          err.hidden = true;
          err.textContent = "";
        }
        input.removeAttribute("aria-invalid");
        input.focus();
      });
    });

    var fail = function (msg) {
      if (err) {
        err.textContent = msg;
        err.hidden = false;
      }
      if (input) {
        input.setAttribute("aria-invalid", "true");
        input.focus();
      }
    };

    form.addEventListener("submit", function (e) {
      if (!input || input.disabled) {
        e.preventDefault();
        return;
      }
      var raw = input.value;
      store.set(KEY, raw);
      var checked = form.querySelector('input[name="model"]:checked');
      if (checked) {
        store.set(MKEY, checked.value);
      }

      var clientErr = validateUrlClient(raw);
      if (clientErr) {
        e.preventDefault();
        fail(clientErr);
      }
    });
  }

  /* ---------- Result ---------- */
  var resultRoot = document.querySelector("#result");
  if (resultRoot) {
    resultRoot.querySelectorAll("form.row-form").forEach(function (modelForm) {
      modelForm.addEventListener("submit", function () {
        var hiddenModel = modelForm.querySelector('input[name="model"]');
        if (hiddenModel && hiddenModel.value) {
          store.set(MKEY, hiddenModel.value);
        }
      });
    });
  }
})();
