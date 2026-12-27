/* Lightweight React 18 WebRTC Voice Gateway client (zero build step, strict CSP). */
(function () {
  "use strict";

  const rootEl = document.getElementById("root");
  if (typeof React === "undefined" || typeof ReactDOM === "undefined") {
    if (rootEl) {
      const box = document.createElement("div");
      box.className = "noscript-banner";
      box.setAttribute("role", "alert");
      box.textContent =
        "Failed to load required UI runtime assets. Please refresh the page or check gateway static files.";
      rootEl.appendChild(box);
    }
    return;
  }

  const { useState, useEffect, useRef, createElement: h } = React;

  function computeRms(analyser, buf) {
    analyser.getFloatTimeDomainData(buf);
    let sum = 0;
    for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
    return Math.sqrt(sum / buf.length);
  }

  function formatApiError(data, fallback) {
    if (typeof data === "string" && data.trim()) return data.trim();
    if (data && typeof data.detail === "string" && data.detail.trim()) {
      return data.detail.trim();
    }
    if (data && Array.isArray(data.detail)) {
      const parts = data.detail
        .map((item) => {
          if (typeof item === "string") return item;
          if (item && typeof item === "object") {
            const msg = item.msg || item.message || "";
            const loc = Array.isArray(item.loc)
              ? item.loc.filter((seg) => seg !== "body").join(".")
              : "";
            if (loc && msg) return loc + ": " + msg;
            if (msg) return msg;
          }
          return "";
        })
        .filter(Boolean);
      if (parts.length > 0) return parts.join("; ");
    }
    if (data && data.detail && typeof data.detail === "object") {
      if (typeof data.detail.message === "string" && data.detail.message.trim()) {
        return data.detail.message.trim();
      }
      if (typeof data.detail.error === "string" && data.detail.error.trim()) {
        return data.detail.error.trim();
      }
    }
    if (data && typeof data.message === "string" && data.message.trim()) {
      return data.message.trim();
    }
    return fallback || "Request failed";
  }

  function getOrCreateClientId() {
    try {
      const existing = window.localStorage.getItem("vg_cid");
      if (existing) return existing;
      const id = Math.random().toString(36).slice(2, 10);
      window.localStorage.setItem("vg_cid", id);
      return id;
    } catch (_) {
      return Math.random().toString(36).slice(2, 10);
    }
  }

  function clearClientId() {
    try {
      window.localStorage.removeItem("vg_cid");
    } catch (_) {}
  }

  function detachPcHandlers(pc) {
    if (!pc) return;
    pc.onicecandidate = null;
    pc.ontrack = null;
    pc.onconnectionstatechange = null;
    pc.oniceconnectionstatechange = null;
    pc.onicegatheringstatechange = null;
    pc.ondatachannel = null;
  }

  function scopeLabel(scope) {
    return scope === "agent_ws" ? "agent_ws" : "session";
  }

  function scopeClassName(scope) {
    return scope === "agent_ws" ? "status-pill scope-agent-ws" : "status-pill scope-session";
  }

  /* Isolated mic-level meter so rAF updates never re-render App or the transcript tree. */
  function MicMeter({ isLive, muted, setterRef }) {
    const [level, setLevel] = useState(0);

    useEffect(() => {
      setterRef.current = setLevel;
      return () => {
        if (setterRef.current === setLevel) {
          setterRef.current = null;
        }
      };
    }, [setterRef]);

    useEffect(() => {
      if (!isLive) setLevel(0);
    }, [isLive]);

    const displayLevel = isLive ? Math.max(0, Math.min(100, Math.round(level))) : 0;
    const widthBucket = Math.round(displayLevel / 5) * 5;

    return h(
      "div",
      { className: "mic" + (muted ? " muted" : "") },
      h(
        "div",
        { className: "mic-head" },
        h(
          "span",
          { className: "mic-label", id: "mic-label" },
          muted ? "Mic level (muted)" : "Mic level"
        ),
        h("span", { className: "mic-value" }, isLive ? displayLevel + "%" : "—")
      ),
      h(
        "div",
        {
          className: "meter",
          role: "meter",
          "aria-labelledby": "mic-label",
          "aria-valuemin": 0,
          "aria-valuemax": 100,
          "aria-valuenow": displayLevel,
        },
        h("div", { className: "meter-fill w-" + widthBucket })
      )
    );
  }

  class ErrorBoundary extends React.Component {
    constructor(props) {
      super(props);
      this.state = { hasError: false, message: "" };
    }

    static getDerivedStateFromError(error) {
      return {
        hasError: true,
        message: error && error.message ? error.message : "Unexpected UI error",
      };
    }

    render() {
      if (this.state.hasError) {
        return h(
          "div",
          { className: "app" },
          h(
            "header",
            { className: "rail" },
            h(
              "div",
              { className: "brand" },
              h("h1", { className: "brand-name" }, "Voice Gateway"),
              h("span", { className: "brand-sub" }, "WebRTC console")
            )
          ),
          h(
            "main",
            { className: "auth-wrap" },
            h(
              "section",
              { className: "auth-card", role: "alert" },
              h(
                "div",
                { className: "auth-head" },
                h("h2", null, "Something went wrong"),
                h("p", null, "The console encountered an unexpected rendering error.")
              ),
              h("div", { className: "error-banner" }, this.state.message),
              h(
                "button",
                {
                  type: "button",
                  className: "btn-accent",
                  onClick: () => window.location.reload(),
                },
                "Reload console"
              )
            )
          )
        );
      }
      return this.props.children;
    }
  }

  function App() {
    const [authLoading, setAuthLoading] = useState(true);
    const [user, setUser] = useState(null);
    const [authMode, setAuthMode] = useState("login"); // login | signup
    const [authEmail, setAuthEmail] = useState("");
    const [authPassword, setAuthPassword] = useState("");
    const [authError, setAuthError] = useState("");
    const [authBusy, setAuthBusy] = useState(false);

    const [activeTab, setActiveTab] = useState("console"); // console | keys
    const [keys, setKeys] = useState([]);
    const [keysLoading, setKeysLoading] = useState(false);
    const [keysError, setKeysError] = useState("");
    const [newKeyAgent, setNewKeyAgent] = useState("interview");
    const [newKeyLabel, setNewKeyLabel] = useState("");
    const [creatingKey, setCreatingKey] = useState(false);
    const [mutatingKeyId, setMutatingKeyId] = useState(null);
    const [confirmAction, setConfirmAction] = useState(null); // { keyId, action: "rotate"|"revoke" }
    const [revealedKey, setRevealedKey] = useState(null);
    const [copied, setCopied] = useState(false);

    // Admin Agent Bridge Keys (agent_ws) state — kept in React memory only (never localStorage)
    const [adminKeyInput, setAdminKeyInput] = useState("");
    const [adminKey, setAdminKey] = useState("");
    const [adminUnlocked, setAdminUnlocked] = useState(false);
    const [adminKeys, setAdminKeys] = useState([]);
    const [adminLoading, setAdminLoading] = useState(false);
    const [adminError, setAdminError] = useState("");
    const [adminNewAgent, setAdminNewAgent] = useState("interview");
    const [adminNewLabel, setAdminNewLabel] = useState("");
    const [adminCreatingKey, setAdminCreatingKey] = useState(false);
    const [adminMutatingId, setAdminMutatingId] = useState(null);
    const [adminConfirmAction, setAdminConfirmAction] = useState(null); // { rowKey, agentId, action: "rotate"|"revoke" }
    const [adminRevealedKey, setAdminRevealedKey] = useState(null);
    const [adminCopied, setAdminCopied] = useState(false);

    // Quickstart snippets state
    const [quickstartOpen, setQuickstartOpen] = useState(true);
    const [copiedSnippetId, setCopiedSnippetId] = useState(null);
    const [snippetCopyError, setSnippetCopyError] = useState("");

    const [agents, setAgents] = useState([]);
    const [health, setHealth] = useState(null);
    const [selectedAgent, setSelectedAgent] = useState("echo");
    const [voiceMode, setVoiceMode] = useState("cascade");
    const [status, setStatus] = useState("idle"); // idle | connecting | connected | error
    const [errorMsg, setErrorMsg] = useState("");
    const [pollError, setPollError] = useState("");
    const [sessionInfo, setSessionInfo] = useState(null);
    const [messages, setMessages] = useState([]);
    const [partialUser, setPartialUser] = useState("");
    const [muted, setMuted] = useState(false);
    const [lastE2EMs, setLastE2EMs] = useState(null);
    const [lastInterruptMs, setLastInterruptMs] = useState(null);

    const userRef = useRef(null);
    const pcRef = useRef(null);
    const dcRef = useRef(null);
    const streamRef = useRef(null);
    const audioElRef = useRef(null);
    const audioCtxRef = useRef(null);
    const meterRafRef = useRef(null);
    const setMicLevelRef = useRef(null);
    const sessionRef = useRef(null);
    const pingIntervalRef = useRef(null);
    const disconnectDebounceRef = useRef(null);
    const sessionEndTimerRef = useRef(null);
    const copyTimerRef = useRef(null);
    const adminCopyTimerRef = useRef(null);
    const snippetCopyTimerRef = useRef(null);
    const connectAttemptRef = useRef(0);
    const connectAbortRef = useRef(null);
    const transcriptRef = useRef(null);
    const isNearBottomRef = useRef(true);
    const expiringSessionRef = useRef(false);

    useEffect(() => {
      userRef.current = user;
    }, [user]);

    function stopAudioMeters() {
      if (meterRafRef.current !== null) {
        cancelAnimationFrame(meterRafRef.current);
        meterRafRef.current = null;
      }
      const ctx = audioCtxRef.current;
      audioCtxRef.current = null;
      if (ctx) {
        try {
          ctx.close().catch(() => {});
        } catch (_) {}
      }
      if (setMicLevelRef.current) {
        setMicLevelRef.current(0);
      }
    }

    function deleteSessionRemote(sess, keepalive) {
      if (!sess || !sess.session_id || sess._deleted) return Promise.resolve();
      sess._deleted = true;
      const headers = { "X-Requested-With": "fetch" };
      if (sess.session_token) {
        headers["X-Session-Token"] = sess.session_token;
      }
      return fetch("/api/sessions/" + encodeURIComponent(sess.session_id), {
        method: "DELETE",
        keepalive: Boolean(keepalive),
        credentials: "same-origin",
        headers,
      }).catch(() => {});
    }

    function teardownMediaAndFireDelete(options) {
      const keepalive = Boolean(options && options.keepalive);

      connectAttemptRef.current += 1;
      if (connectAbortRef.current) {
        try {
          connectAbortRef.current.abort();
        } catch (_) {}
        connectAbortRef.current = null;
      }

      if (pingIntervalRef.current !== null) {
        clearInterval(pingIntervalRef.current);
        pingIntervalRef.current = null;
      }
      if (disconnectDebounceRef.current !== null) {
        clearTimeout(disconnectDebounceRef.current);
        disconnectDebounceRef.current = null;
      }
      if (sessionEndTimerRef.current !== null) {
        clearTimeout(sessionEndTimerRef.current);
        sessionEndTimerRef.current = null;
      }

      stopAudioMeters();

      const dc = dcRef.current;
      dcRef.current = null;
      if (dc) {
        dc.onopen = null;
        dc.onclose = null;
        dc.onmessage = null;
        dc.onerror = null;
        try {
          dc.close();
        } catch (_) {}
      }

      const pc = pcRef.current;
      pcRef.current = null;
      if (pc) {
        detachPcHandlers(pc);
        try {
          pc.close();
        } catch (_) {}
      }

      if (audioElRef.current) {
        try {
          audioElRef.current.pause();
          audioElRef.current.srcObject = null;
        } catch (_) {}
      }

      const stream = streamRef.current;
      streamRef.current = null;
      if (stream) {
        stream.getTracks().forEach((t) => {
          try {
            t.stop();
          } catch (_) {}
        });
      }

      const s = sessionRef.current;
      sessionRef.current = null;
      if (s) {
        return deleteSessionRemote(s, keepalive);
      }
      return Promise.resolve();
    }

    async function disconnect(options) {
      const opts = options || {};
      const preserveError = Boolean(opts.preserveError);
      const keepalive = Boolean(opts.keepalive);

      await teardownMediaAndFireDelete({ keepalive });

      setSessionInfo(null);
      setMuted(false);
      if (preserveError) {
        setStatus("error");
      } else {
        setErrorMsg("");
        setStatus("idle");
      }
    }

    function clearAdminState(errorMessage) {
      if (adminCopyTimerRef.current !== null) {
        clearTimeout(adminCopyTimerRef.current);
        adminCopyTimerRef.current = null;
      }
      setAdminKeyInput("");
      setAdminKey("");
      setAdminUnlocked(false);
      setAdminKeys([]);
      setAdminLoading(false);
      setAdminError(errorMessage || "");
      setAdminNewAgent("interview");
      setAdminNewLabel("");
      setAdminCreatingKey(false);
      setAdminMutatingId(null);
      setAdminConfirmAction(null);
      setAdminRevealedKey(null);
      setAdminCopied(false);
    }

    function resetAllUserState(authErrorMessage) {
      if (copyTimerRef.current !== null) {
        clearTimeout(copyTimerRef.current);
        copyTimerRef.current = null;
      }
      if (snippetCopyTimerRef.current !== null) {
        clearTimeout(snippetCopyTimerRef.current);
        snippetCopyTimerRef.current = null;
      }
      clearClientId();
      clearAdminState("");

      userRef.current = null;
      setUser(null);
      setActiveTab("console");
      setKeys([]);
      setKeysLoading(false);
      setKeysError("");
      setNewKeyAgent("interview");
      setNewKeyLabel("");
      setCreatingKey(false);
      setMutatingKeyId(null);
      setConfirmAction(null);
      setRevealedKey(null);
      setCopied(false);
      setCopiedSnippetId(null);
      setSnippetCopyError("");

      setAgents([]);
      setHealth(null);
      setSelectedAgent("echo");
      setVoiceMode("cascade");
      setStatus("idle");
      setErrorMsg("");
      setPollError("");
      setSessionInfo(null);
      setMessages([]);
      setPartialUser("");
      setMuted(false);
      setLastE2EMs(null);
      setLastInterruptMs(null);

      setAuthMode("login");
      setAuthEmail("");
      setAuthPassword("");
      setAuthError(authErrorMessage || "");
    }

    function handleSessionExpired() {
      if (expiringSessionRef.current) return;
      expiringSessionRef.current = true;
      teardownMediaAndFireDelete({ keepalive: false });
      resetAllUserState("Session expired. Please sign in again.");
      setTimeout(() => {
        expiringSessionRef.current = false;
      }, 0);
    }

    async function apiFetch(url, options) {
      const opts = Object.assign({}, options || {});
      const skipAuthReset = Boolean(opts.skipAuthReset);
      delete opts.skipAuthReset;

      const method = (opts.method || "GET").toUpperCase();
      const headers = Object.assign({}, opts.headers || {});
      if (method === "POST" || method === "PUT" || method === "PATCH" || method === "DELETE") {
        headers["X-Requested-With"] = "fetch";
      }

      opts.credentials = "same-origin";
      opts.headers = headers;

      const res = await fetch(url, opts);
      if (res.status === 401 && !skipAuthReset && userRef.current !== null) {
        handleSessionExpired();
        const err = new Error("Session expired. Please sign in again.");
        err.isAuthExpired = true;
        throw err;
      }
      return res;
    }

    async function refreshAuth() {
      try {
        const res = await apiFetch("/api/auth/me", { skipAuthReset: true });
        if (res.ok) {
          const data = await res.json();
          setUser(data.authenticated ? { user_id: data.user_id, email: data.email } : null);
        } else {
          setUser(null);
        }
      } catch (_) {
        setUser(null);
      } finally {
        setAuthLoading(false);
      }
    }

    async function refreshKeys() {
      setKeysLoading(true);
      setKeysError("");
      try {
        const res = await apiFetch("/api/keys");
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(formatApiError(data, res.statusText || "Could not load API keys"));
        }
        setKeys(Array.isArray(data.keys) ? data.keys : []);
        setConfirmAction(null);
      } catch (err) {
        if (err && err.isAuthExpired) return;
        setKeysError(err && err.message ? err.message : String(err));
      } finally {
        setKeysLoading(false);
      }
    }

    async function submitAuth(ev) {
      ev.preventDefault();
      if (authBusy) return;
      setAuthError("");
      setAuthBusy(true);
      try {
        const endpoint = authMode === "signup" ? "/api/auth/signup" : "/api/auth/login";
        const res = await apiFetch(endpoint, {
          method: "POST",
          skipAuthReset: true,
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: authEmail.trim(), password: authPassword }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(formatApiError(data, "Authentication failed"));
        }
        setUser({ user_id: data.user_id, email: data.email });
        setAuthPassword("");
        setAuthError("");
      } catch (err) {
        setAuthError(err && err.message ? err.message : String(err));
      } finally {
        setAuthBusy(false);
      }
    }

    async function handleLogout() {
      if (sessionRef.current || pcRef.current || streamRef.current) {
        await disconnect();
      }
      try {
        await apiFetch("/api/auth/logout", { method: "POST", skipAuthReset: true });
      } catch (_) {}
      resetAllUserState("");
    }

    async function handleCreateKey(ev) {
      ev.preventDefault();
      if (creatingKey) return;
      const agentId = newKeyAgent.trim();
      if (!agentId) {
        setKeysError("Agent ID is required");
        return;
      }
      setCreatingKey(true);
      setKeysError("");
      setCopied(false);
      setConfirmAction(null);
      try {
        const res = await apiFetch("/api/keys", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ agent_id: agentId, label: newKeyLabel.trim() }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(formatApiError(data, "Could not create API key"));
        }
        setRevealedKey(data);
        setNewKeyLabel("");
        await refreshKeys();
      } catch (err) {
        if (err && err.isAuthExpired) return;
        setKeysError(err && err.message ? err.message : String(err));
      } finally {
        setCreatingKey(false);
      }
    }

    async function executeRotateKey(keyId) {
      if (mutatingKeyId) return;
      setMutatingKeyId(keyId);
      setKeysError("");
      setCopied(false);
      try {
        const res = await apiFetch("/api/keys/" + encodeURIComponent(keyId) + "/rotate", {
          method: "POST",
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(formatApiError(data, "Could not rotate API key"));
        }
        setConfirmAction(null);
        setRevealedKey(data);
        await refreshKeys();
      } catch (err) {
        if (err && err.isAuthExpired) return;
        setKeysError(err && err.message ? err.message : String(err));
      } finally {
        setMutatingKeyId(null);
      }
    }

    async function executeRevokeKey(keyId) {
      if (mutatingKeyId) return;
      setMutatingKeyId(keyId);
      setKeysError("");
      try {
        const res = await apiFetch("/api/keys/" + encodeURIComponent(keyId), {
          method: "DELETE",
        });
        if (!res.ok) {
          const data = await res.json().catch(() => ({}));
          throw new Error(formatApiError(data, "Could not revoke API key"));
        }
        setConfirmAction(null);
        setRevealedKey((prev) => (prev && prev.key_id === keyId ? null : prev));
        await refreshKeys();
      } catch (err) {
        if (err && err.isAuthExpired) return;
        setKeysError(err && err.message ? err.message : String(err));
      } finally {
        setMutatingKeyId(null);
      }
    }

    async function copyRevealedKey() {
      if (!revealedKey || !revealedKey.api_key) return;
      try {
        await navigator.clipboard.writeText(revealedKey.api_key);
        setCopied(true);
        if (copyTimerRef.current !== null) {
          clearTimeout(copyTimerRef.current);
        }
        copyTimerRef.current = setTimeout(() => {
          copyTimerRef.current = null;
          setCopied(false);
        }, 2000);
      } catch (_) {
        setKeysError("Clipboard copy blocked by browser; please select and copy manually.");
      }
    }

    async function fetchAdminKeys(keyToUse) {
      const secret = (keyToUse !== undefined ? keyToUse : adminKey).trim();
      if (!secret) {
        setAdminError("Admin key is required");
        return false;
      }
      setAdminLoading(true);
      setAdminError("");
      try {
        const res = await apiFetch("/api/admin/keys", {
          skipAuthReset: true,
          headers: { "X-Admin-Key": secret },
        });
        const data = await res.json().catch(() => ({}));
        if (res.status === 401 || res.status === 403) {
          clearAdminState(formatApiError(data, "Invalid X-Admin-Key"));
          return false;
        }
        if (!res.ok) {
          throw new Error(formatApiError(data, res.statusText || "Could not load admin keys"));
        }
        const rawList = Array.isArray(data.keys) ? data.keys : [];
        // Keep agent_ws keys (or untyped legacy admin keys) in the Agent Bridge Keys table.
        const bridgeKeys = rawList.filter((k) => !k.scope || k.scope === "agent_ws");
        setAdminKey(secret);
        setAdminKeyInput("");
        setAdminUnlocked(true);
        setAdminKeys(bridgeKeys);
        setAdminConfirmAction(null);
        return true;
      } catch (err) {
        setAdminError(err && err.message ? err.message : String(err));
        return false;
      } finally {
        setAdminLoading(false);
      }
    }

    async function handleUnlockAdmin(ev) {
      ev.preventDefault();
      if (adminLoading) return;
      await fetchAdminKeys(adminKeyInput);
    }

    async function handleCreateAdminKey(ev) {
      ev.preventDefault();
      if (adminCreatingKey || !adminUnlocked || !adminKey) return;
      const agentId = adminNewAgent.trim();
      if (!agentId) {
        setAdminError("Agent ID is required");
        return;
      }
      setAdminCreatingKey(true);
      setAdminError("");
      setAdminCopied(false);
      setAdminConfirmAction(null);
      try {
        const res = await apiFetch("/api/admin/keys", {
          method: "POST",
          skipAuthReset: true,
          headers: {
            "Content-Type": "application/json",
            "X-Admin-Key": adminKey,
          },
          body: JSON.stringify({ agent_id: agentId, label: adminNewLabel.trim() }),
        });
        const data = await res.json().catch(() => ({}));
        if (res.status === 401 || res.status === 403) {
          clearAdminState(formatApiError(data, "Admin key rejected. Please unlock again."));
          return;
        }
        if (!res.ok) {
          throw new Error(formatApiError(data, "Could not issue agent bridge key"));
        }
        setAdminRevealedKey(Object.assign({ scope: "agent_ws" }, data));
        setAdminNewLabel("");
        await fetchAdminKeys(adminKey);
      } catch (err) {
        setAdminError(err && err.message ? err.message : String(err));
      } finally {
        setAdminCreatingKey(false);
      }
    }

    async function executeRotateAdminKey(rowKey, agentId) {
      if (adminMutatingId || !adminUnlocked || !adminKey) return;
      setAdminMutatingId(rowKey);
      setAdminError("");
      setAdminCopied(false);
      try {
        const res = await apiFetch(
          "/api/admin/keys/" + encodeURIComponent(agentId) + "/rotate",
          {
            method: "POST",
            skipAuthReset: true,
            headers: { "X-Admin-Key": adminKey },
          }
        );
        const data = await res.json().catch(() => ({}));
        if (res.status === 401 || res.status === 403) {
          clearAdminState(formatApiError(data, "Admin key rejected. Please unlock again."));
          return;
        }
        if (!res.ok) {
          throw new Error(formatApiError(data, "Could not rotate agent bridge key"));
        }
        setAdminConfirmAction(null);
        setAdminRevealedKey(Object.assign({ scope: "agent_ws" }, data));
        await fetchAdminKeys(adminKey);
      } catch (err) {
        setAdminError(err && err.message ? err.message : String(err));
      } finally {
        setAdminMutatingId(null);
      }
    }

    async function executeRevokeAdminKey(rowKey, agentId) {
      if (adminMutatingId || !adminUnlocked || !adminKey) return;
      setAdminMutatingId(rowKey);
      setAdminError("");
      try {
        const res = await apiFetch("/api/admin/keys/" + encodeURIComponent(agentId), {
          method: "DELETE",
          skipAuthReset: true,
          headers: { "X-Admin-Key": adminKey },
        });
        if (res.status === 401 || res.status === 403) {
          const data = await res.json().catch(() => ({}));
          clearAdminState(formatApiError(data, "Admin key rejected. Please unlock again."));
          return;
        }
        if (!res.ok) {
          const data = await res.json().catch(() => ({}));
          throw new Error(formatApiError(data, "Could not revoke agent bridge key"));
        }
        setAdminConfirmAction(null);
        setAdminRevealedKey((prev) => (prev && prev.agent_id === agentId ? null : prev));
        await fetchAdminKeys(adminKey);
      } catch (err) {
        setAdminError(err && err.message ? err.message : String(err));
      } finally {
        setAdminMutatingId(null);
      }
    }

    async function copyAdminRevealedKey() {
      if (!adminRevealedKey || !adminRevealedKey.api_key) return;
      try {
        await navigator.clipboard.writeText(adminRevealedKey.api_key);
        setAdminCopied(true);
        if (adminCopyTimerRef.current !== null) {
          clearTimeout(adminCopyTimerRef.current);
        }
        adminCopyTimerRef.current = setTimeout(() => {
          adminCopyTimerRef.current = null;
          setAdminCopied(false);
        }, 2000);
      } catch (_) {
        setAdminError("Clipboard copy blocked by browser; please select and copy manually.");
      }
    }

    async function copySnippet(snippetId, text) {
      setSnippetCopyError("");
      try {
        await navigator.clipboard.writeText(text);
        setCopiedSnippetId(snippetId);
        if (snippetCopyTimerRef.current !== null) {
          clearTimeout(snippetCopyTimerRef.current);
        }
        snippetCopyTimerRef.current = setTimeout(() => {
          snippetCopyTimerRef.current = null;
          setCopiedSnippetId(null);
        }, 2000);
      } catch (_) {
        setSnippetCopyError("Clipboard copy blocked by browser; please select and copy manually.");
      }
    }

    useEffect(() => {
      refreshAuth();
    }, []);

    // Poll /api/agents and /api/health ONLY when authenticated and tab is visible.
    useEffect(() => {
      if (!user) return undefined;

      let active = true;
      let inFlight = false;

      async function refreshMeta() {
        if (!active || inFlight || document.hidden || userRef.current === null) return;
        inFlight = true;
        try {
          const [aRes, hRes] = await Promise.all([
            apiFetch("/api/agents"),
            apiFetch("/api/health"),
          ]);
          if (!active) return;

          if (aRes.ok) {
            const aData = await aRes.json().catch(() => ({}));
            if (!active) return;
            const list = Array.isArray(aData.agents) ? aData.agents : [];
            setAgents(list);
            setSelectedAgent((prev) => {
              if (list.length === 0) return prev;
              return list.some((a) => a.agent_id === prev) ? prev : list[0].agent_id;
            });
          }

          if (hRes.ok) {
            const hData = await hRes.json().catch(() => null);
            if (!active) return;
            if (hData) {
              setHealth(hData);
              const availModes =
                hData.voice_modes && Array.isArray(hData.voice_modes.available)
                  ? hData.voice_modes.available
                  : null;
              if (availModes && availModes.length > 0) {
                setVoiceMode((prev) => (availModes.includes(prev) ? prev : availModes[0]));
              }
            }
          }

          if (aRes.ok && hRes.ok) {
            setPollError("");
          }
        } catch (err) {
          if (!active || (err && err.isAuthExpired)) return;
          setPollError("Failed to reach gateway: " + (err && err.message ? err.message : String(err)));
        } finally {
          inFlight = false;
        }
      }

      refreshMeta();
      const timer = setInterval(() => {
        if (!document.hidden) {
          refreshMeta();
        }
      }, 5000);

      const onVisibilityChange = () => {
        if (!document.hidden) {
          refreshMeta();
        }
      };
      document.addEventListener("visibilitychange", onVisibilityChange);

      return () => {
        active = false;
        clearInterval(timer);
        document.removeEventListener("visibilitychange", onVisibilityChange);
      };
    }, [user]);

    useEffect(() => {
      if (user && activeTab === "keys") {
        refreshKeys();
      } else {
        setConfirmAction(null);
        setAdminConfirmAction(null);
      }
    }, [user, activeTab]);

    // Release mic, RTCPeerConnection, timers, and server session on pagehide & unmount.
    useEffect(() => {
      const onPageHide = () => {
        if (sessionRef.current || pcRef.current || streamRef.current) {
          teardownMediaAndFireDelete({ keepalive: true });
        }
      };
      window.addEventListener("pagehide", onPageHide);
      return () => {
        window.removeEventListener("pagehide", onPageHide);
        if (copyTimerRef.current !== null) {
          clearTimeout(copyTimerRef.current);
          copyTimerRef.current = null;
        }
        if (adminCopyTimerRef.current !== null) {
          clearTimeout(adminCopyTimerRef.current);
          adminCopyTimerRef.current = null;
        }
        if (snippetCopyTimerRef.current !== null) {
          clearTimeout(snippetCopyTimerRef.current);
          snippetCopyTimerRef.current = null;
        }
        teardownMediaAndFireDelete({ keepalive: true });
      };
    }, []);

    // Auto-scroll transcript to latest messages unless the user scrolled up to read history.
    useEffect(() => {
      const el = transcriptRef.current;
      if (!el || !isNearBottomRef.current) return;
      el.scrollTop = el.scrollHeight;
    }, [messages, partialUser]);

    function handleTranscriptScroll() {
      const el = transcriptRef.current;
      if (!el) return;
      isNearBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 96;
    }

    async function postClientTiming(metric, valueMs) {
      const s = sessionRef.current;
      if (!s || !s.session_id) return;
      try {
        const headers = { "Content-Type": "application/json" };
        if (s.session_token) {
          headers["X-Session-Token"] = s.session_token;
        }
        await apiFetch("/api/client-timings", {
          method: "POST",
          skipAuthReset: true,
          headers,
          body: JSON.stringify({
            session_id: s.session_id,
            agent_id: s.agent_id,
            metric,
            value_ms: Math.round(valueMs * 100) / 100,
          }),
        });
      } catch (_) {
        // non-fatal telemetry
      }
    }

    function startAudioMeters(micStream, remoteStream) {
      // Tear down any existing AudioContext / rAF loop first so multiple tracks never leak loops.
      stopAudioMeters();

      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return;
        const ctx = new AudioCtx();
        audioCtxRef.current = ctx;

        const micSrc = ctx.createMediaStreamSource(micStream);
        const micAnalyser = ctx.createAnalyser();
        micAnalyser.fftSize = 512;
        micSrc.connect(micAnalyser);

        const remoteSrc = ctx.createMediaStreamSource(remoteStream);
        const remoteAnalyser = ctx.createAnalyser();
        remoteAnalyser.fftSize = 512;
        remoteSrc.connect(remoteAnalyser);

        const micBuf = new Float32Array(micAnalyser.fftSize);
        const remBuf = new Float32Array(remoteAnalyser.fftSize);

        let userSpeaking = false;
        let userSpeechEndAt = null;
        let botSpeaking = false;
        let interruptStartAt = null;
        let lastMeterUpdateAt = 0;
        let lastMeterValue = -1;

        function tick() {
          if (audioCtxRef.current !== ctx) return;

          const micRms = computeRms(micAnalyser, micBuf);
          const remRms = computeRms(remoteAnalyser, remBuf);
          const now = performance.now();

          // Throttle UI meter updates to ~12fps inside isolated MicMeter component.
          if (now - lastMeterUpdateAt >= 80) {
            const nextLevel = Math.min(100, Math.round(micRms * 500));
            lastMeterUpdateAt = now;
            if (nextLevel !== lastMeterValue) {
              lastMeterValue = nextLevel;
              if (setMicLevelRef.current) {
                setMicLevelRef.current(nextLevel);
              }
            }
          }

          const micActive = micRms > 0.025;
          const remActive = remRms > 0.015;

          // Detect user speech end -> first remote audio (true client E2E)
          if (micActive && !userSpeaking) {
            userSpeaking = true;
            if (botSpeaking && interruptStartAt === null) {
              interruptStartAt = now;
            }
          } else if (!micActive && userSpeaking) {
            userSpeaking = false;
            userSpeechEndAt = now;
          }

          if (remActive && !botSpeaking) {
            botSpeaking = true;
            if (userSpeechEndAt !== null) {
              const e2e = now - userSpeechEndAt;
              if (e2e > 50 && e2e < 20000) {
                setLastE2EMs(Math.round(e2e));
                postClientTiming("e2e_ms", e2e);
              }
              userSpeechEndAt = null;
            }
          } else if (!remActive && botSpeaking) {
            botSpeaking = false;
            if (interruptStartAt !== null) {
              const delta = now - interruptStartAt;
              if (delta >= 0 && delta < 5000) {
                setLastInterruptMs(Math.round(delta));
                postClientTiming("interruption_to_silence_ms", delta);
              }
              interruptStartAt = null;
            }
          }

          meterRafRef.current = requestAnimationFrame(tick);
        }

        meterRafRef.current = requestAnimationFrame(tick);
      } catch (_) {
        // AudioContext optional
      }
    }

    function handleDataChannelMessage(raw, forSessionId) {
      if (typeof raw === "string" && raw.startsWith("pong")) {
        return;
      }
      let msg;
      try {
        msg = JSON.parse(raw);
      } catch {
        return;
      }
      if (!msg || typeof msg !== "object") return;

      if (msg.type === "caption.user") {
        if (!msg.final) {
          setPartialUser(msg.text || "");
        } else {
          setPartialUser("");
          setMessages((prev) => [
            ...prev,
            { role: "user", text: msg.text, turn_id: msg.turn_id, id: Date.now() + Math.random() },
          ]);
        }
      } else if (msg.type === "caption.assistant") {
        setMessages((prev) => {
          const last = prev[prev.length - 1];
          if (last && last.role === "assistant" && last.turn_id === msg.turn_id) {
            const updated = [...prev];
            updated[updated.length - 1] = {
              ...last,
              text: (last.text + " " + (msg.text || "")).trim(),
            };
            return updated;
          }
          return [
            ...prev,
            {
              role: "assistant",
              text: msg.text || "",
              turn_id: msg.turn_id,
              id: Date.now() + Math.random(),
            },
          ];
        });
      } else if (msg.type === "caption.system") {
        setMessages((prev) => [
          ...prev,
          { role: "system", text: msg.text, id: Date.now() + Math.random() },
        ]);
      } else if (msg.type === "turn.interrupted") {
        setMessages((prev) => [
          ...prev,
          {
            role: "system",
            text: "Interrupted (heard: " + (msg.heard_text || "nothing yet") + ")",
            id: Date.now() + Math.random(),
          },
        ]);
      } else if (msg.type === "session.ended") {
        const endingSessionId =
          forSessionId || (sessionRef.current ? sessionRef.current.session_id : null);
        setMessages((prev) => [
          ...prev,
          {
            role: "system",
            text: "Session ended (" + (msg.reason || "completed") + ").",
            id: Date.now() + Math.random(),
          },
        ]);
        if (sessionEndTimerRef.current !== null) {
          clearTimeout(sessionEndTimerRef.current);
          sessionEndTimerRef.current = null;
        }
        // Allow brief moment for final audio drain, then release mic and peer connection.
        sessionEndTimerRef.current = setTimeout(() => {
          sessionEndTimerRef.current = null;
          if (
            sessionRef.current &&
            (!endingSessionId || sessionRef.current.session_id === endingSessionId)
          ) {
            disconnect();
          }
        }, 1500);
      }
    }

    async function connect() {
      const attemptId = ++connectAttemptRef.current;
      if (connectAbortRef.current) {
        try {
          connectAbortRef.current.abort();
        } catch (_) {}
      }
      const abortCtrl = new AbortController();
      connectAbortRef.current = abortCtrl;
      const signal = abortCtrl.signal;

      const isStale = () => attemptId !== connectAttemptRef.current || signal.aborted;

      let localSess = null;
      let localStream = null;
      let localPc = null;
      let localDc = null;

      function cleanupStaleAttempt() {
        if (localDc) {
          localDc.onopen = null;
          localDc.onclose = null;
          localDc.onmessage = null;
          localDc.onerror = null;
          try {
            localDc.close();
          } catch (_) {}
          if (dcRef.current === localDc) dcRef.current = null;
        }
        if (localPc) {
          detachPcHandlers(localPc);
          try {
            localPc.close();
          } catch (_) {}
          if (pcRef.current === localPc) pcRef.current = null;
        }
        if (localStream) {
          localStream.getTracks().forEach((t) => {
            try {
              t.stop();
            } catch (_) {}
          });
          if (streamRef.current === localStream) streamRef.current = null;
        }
        if (localSess) {
          if (sessionRef.current && sessionRef.current.session_id === localSess.session_id) {
            sessionRef.current = null;
          }
          deleteSessionRemote(localSess, false);
          localSess = null;
        }
      }

      setErrorMsg("");
      setStatus("connecting");
      setMessages([]);
      setPartialUser("");
      isNearBottomRef.current = true;

      try {
        // 1. Create gateway session (authenticated via HttpOnly console session cookie).
        // Do not abort POST /api/sessions on cancel so if the server minted a session
        // we receive its session_id/token and immediately issue a compensating DELETE.
        const sRes = await apiFetch("/api/sessions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            agent_id: selectedAgent,
            voice_mode: voiceMode,
            client_id: "browser-" + getOrCreateClientId(),
          }),
        });
        const sData = await sRes.json().catch(() => ({}));
        if (!sRes.ok) {
          if (isStale()) return;
          throw new Error(formatApiError(sData, sRes.statusText || "Could not create session"));
        }
        localSess = sData;
        if (isStale()) {
          cleanupStaleAttempt();
          return;
        }
        sessionRef.current = localSess;
        setSessionInfo(localSess);

        // 2. Capture microphone with browser echo cancellation & noise suppression
        localStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
          video: false,
        });
        if (isStale()) {
          cleanupStaleAttempt();
          return;
        }
        streamRef.current = localStream;

        // 3. Fetch ICE servers (authenticated via session token + console cookie)
        let iceServers = [{ urls: "stun:stun.l.google.com:19302" }];
        try {
          const iceRes = await apiFetch("/api/ice-servers", {
            signal,
            headers: { "X-Session-Token": localSess.session_token },
          });
          if (isStale()) {
            cleanupStaleAttempt();
            return;
          }
          if (iceRes.ok) {
            const iceData = await iceRes.json().catch(() => ({}));
            if (isStale()) {
              cleanupStaleAttempt();
              return;
            }
            if (Array.isArray(iceData.ice_servers) && iceData.ice_servers.length > 0) {
              iceServers = iceData.ice_servers;
            }
          }
        } catch (iceErr) {
          if (iceErr && iceErr.isAuthExpired) {
            cleanupStaleAttempt();
            return;
          }
          if (isStale()) {
            cleanupStaleAttempt();
            return;
          }
        }

        // 4. Create WebRTC PeerConnection + DataChannel (captions + 1s "ping" heartbeat)
        localPc = new RTCPeerConnection({ iceServers });
        pcRef.current = localPc;

        localDc = localPc.createDataChannel("chat");
        dcRef.current = localDc;

        localDc.onopen = () => {
          if (dcRef.current !== localDc || isStale()) return;
          if (pingIntervalRef.current !== null) {
            clearInterval(pingIntervalRef.current);
          }
          pingIntervalRef.current = setInterval(() => {
            if (dcRef.current !== localDc || localDc.readyState !== "open") return;
            try {
              localDc.send("ping");
            } catch (_) {}
          }, 1000);
        };

        localDc.onclose = () => {
          if (dcRef.current === localDc && pingIntervalRef.current !== null) {
            clearInterval(pingIntervalRef.current);
            pingIntervalRef.current = null;
          }
        };

        localDc.onmessage = (ev) => {
          if (dcRef.current !== localDc) return;
          handleDataChannelMessage(ev.data, localSess ? localSess.session_id : null);
        };

        localStream.getTracks().forEach((track) => localPc.addTrack(track, localStream));

        let pcId = null;
        let offerSent = false;
        const pendingCandidates = [];
        let endOfCandidatesPending = false;
        let endOfCandidatesSent = false;
        let flushing = false;

        async function flushTrickleCandidates() {
          if (flushing || !pcId || isStale() || !localSess) return;
          flushing = true;
          try {
            while (pendingCandidates.length > 0 && !isStale()) {
              const batch = pendingCandidates.splice(0, 64);
              await apiFetch("/api/offer", {
                method: "PATCH",
                signal,
                skipAuthReset: true,
                headers: {
                  "Content-Type": "application/json",
                  "X-Session-Token": localSess.session_token,
                },
                body: JSON.stringify({ pc_id: pcId, candidates: batch }),
              });
            }
            if (endOfCandidatesPending && !endOfCandidatesSent && !isStale()) {
              endOfCandidatesPending = false;
              endOfCandidatesSent = true;
              try {
                await apiFetch("/api/offer", {
                  method: "PATCH",
                  signal,
                  skipAuthReset: true,
                  headers: {
                    "Content-Type": "application/json",
                    "X-Session-Token": localSess.session_token,
                  },
                  body: JSON.stringify({
                    pc_id: pcId,
                    candidates: [{ candidate: "", sdp_mid: "0", sdp_mline_index: 0 }],
                  }),
                });
              } catch (_) {
                // Best-effort RFC 8840 end-of-candidates
              }
            }
          } catch (_) {
            // Non-fatal trickle failure
          } finally {
            flushing = false;
          }
        }

        localPc.onicecandidate = (ev) => {
          if (!offerSent || isStale()) return;
          if (!ev.candidate || !ev.candidate.candidate) {
            if (!endOfCandidatesSent) {
              endOfCandidatesPending = true;
              flushTrickleCandidates();
            }
            return;
          }
          pendingCandidates.push({
            candidate: ev.candidate.candidate,
            sdp_mid: ev.candidate.sdpMid || "0",
            sdp_mline_index: ev.candidate.sdpMLineIndex ?? 0,
          });
          flushTrickleCandidates();
        };

        localPc.ontrack = (ev) => {
          if (pcRef.current !== localPc || isStale()) return;
          const remoteStream = ev.streams[0] || new MediaStream([ev.track]);
          if (audioElRef.current) {
            audioElRef.current.srcObject = remoteStream;
            audioElRef.current.play().catch(() => {});
          }
          startAudioMeters(localStream, remoteStream);
        };

        const handleConnState = () => {
          if (pcRef.current !== localPc) return;
          const cState = localPc.connectionState;
          const iState = localPc.iceConnectionState;

          if (cState === "connected" || iState === "connected" || iState === "completed") {
            if (disconnectDebounceRef.current !== null) {
              clearTimeout(disconnectDebounceRef.current);
              disconnectDebounceRef.current = null;
            }
            setStatus("connected");
          } else if (cState === "failed" || iState === "failed") {
            setErrorMsg(
              "WebRTC media failed to connect (ICE failed). Check network/TURN settings."
            );
            setStatus("error");
            disconnect({ preserveError: true });
          } else if (cState === "disconnected" || iState === "disconnected") {
            if (disconnectDebounceRef.current === null) {
              disconnectDebounceRef.current = setTimeout(() => {
                disconnectDebounceRef.current = null;
                if (pcRef.current !== localPc) return;
                const cs = localPc.connectionState;
                const is = localPc.iceConnectionState;
                if (cs === "disconnected" || is === "disconnected" || cs === "failed" || is === "failed") {
                  setErrorMsg("WebRTC connection lost.");
                  setStatus("error");
                  disconnect({ preserveError: true });
                }
              }, 5000);
            }
          } else if (cState === "closed") {
            if (pcRef.current === localPc) {
              disconnect();
            }
          }
        };

        localPc.onconnectionstatechange = handleConnState;
        localPc.oniceconnectionstatechange = handleConnState;

        const offer = await localPc.createOffer();
        if (isStale()) {
          cleanupStaleAttempt();
          return;
        }
        await localPc.setLocalDescription(offer);
        if (isStale()) {
          cleanupStaleAttempt();
          return;
        }

        // Wait briefly for initial ICE + TURN relay gathering; late candidates trickle via PATCH
        await new Promise((resolve) => {
          if (localPc.iceGatheringState === "complete" || isStale()) return resolve();
          let settled = false;
          const finish = () => {
            if (settled) return;
            settled = true;
            clearTimeout(timeout);
            localPc.onicegatheringstatechange = null;
            signal.removeEventListener("abort", finish);
            resolve();
          };
          const timeout = setTimeout(finish, 2500);
          signal.addEventListener("abort", finish, { once: true });
          localPc.onicegatheringstatechange = () => {
            if (localPc.iceGatheringState === "complete") {
              finish();
            }
          };
        });
        if (isStale()) {
          cleanupStaleAttempt();
          return;
        }

        offerSent = true;
        const offerRes = await apiFetch("/api/offer", {
          method: "POST",
          signal,
          skipAuthReset: true,
          headers: {
            "Content-Type": "application/json",
            "X-Session-Token": localSess.session_token,
          },
          body: JSON.stringify({
            sdp: localPc.localDescription.sdp,
            type: localPc.localDescription.type,
            session_id: localSess.session_id,
          }),
        });
        const answer = await offerRes.json().catch(() => ({}));
        if (isStale()) {
          cleanupStaleAttempt();
          return;
        }
        if (!offerRes.ok) {
          throw new Error(formatApiError(answer, offerRes.statusText || "WebRTC offer failed"));
        }

        pcId = answer.pc_id || null;
        await localPc.setRemoteDescription(
          new RTCSessionDescription({ sdp: answer.sdp, type: answer.type })
        );
        if (isStale()) {
          cleanupStaleAttempt();
          return;
        }
        await flushTrickleCandidates();
        if (isStale()) {
          cleanupStaleAttempt();
          return;
        }
        handleConnState();
      } catch (err) {
        if (err && err.isAuthExpired) {
          cleanupStaleAttempt();
          return;
        }
        if (isStale() || (err && err.name === "AbortError")) {
          cleanupStaleAttempt();
          return;
        }
        setErrorMsg(err && err.message ? err.message : String(err));
        setStatus("error");
        await disconnect({ preserveError: true });
      }
    }

    function toggleMute() {
      if (!streamRef.current) return;
      const next = !muted;
      streamRef.current.getAudioTracks().forEach((t) => {
        t.enabled = !next;
      });
      setMuted(next);
    }

    const isLive = status === "connected";
    const busy = status === "connecting";
    const statusLabel = { idle: "Idle", connecting: "Connecting", connected: "Live", error: "Error" }[
      status
    ];
    const primaryStateClass =
      status === "connected"
        ? "live"
        : status === "connecting"
        ? "connecting"
        : status === "error"
        ? "is-error"
        : "idle";
    const activeSessions =
      health &&
      health.active_sessions != null &&
      health.max_concurrent_sessions != null
        ? health.active_sessions + " / " + health.max_concurrent_sessions
        : null;
    const authStoreLabel = health?.auth?.store || "memory";
    const sttSummary =
      health?.stt?.provider && health?.stt?.model
        ? health.stt.provider + " · " + health.stt.model
        : health?.stt?.provider || "—";
    const ttsSummary =
      health?.tts?.provider && health?.tts?.model
        ? health.tts.provider + " · " + health.tts.model
        : health?.tts?.provider || "—";
    const s2sAvailable = !health || Boolean(health?.voice_modes?.available?.includes("s2s"));
    const displayError = errorMsg || pollError;

    const gatewayOrigin =
      typeof window !== "undefined" && window.location && window.location.origin
        ? window.location.origin
        : "https://your-gateway.example";
    const gatewayWsUrl =
      typeof window !== "undefined" && window.location && window.location.host
        ? (window.location.protocol === "https:" ? "wss://" : "ws://") +
          window.location.host +
          "/ws/agent"
        : "wss://your-gateway.example/ws/agent";
    const quickstartSessionAgent = (newKeyAgent || "interview").trim() || "interview";
    const quickstartBridgeAgent = (adminNewAgent || "interview").trim() || "interview";

    const curlSessionSnippet =
      "curl -X POST " +
      gatewayOrigin +
      "/api/sessions \\\n" +
      '  -H "Authorization: Bearer <SESSION_API_KEY>" \\\n' +
      '  -H "Content-Type: application/json" \\\n' +
      "  -d '" +
      JSON.stringify({
        agent_id: quickstartSessionAgent,
        voice_mode: "cascade",
        client_id: "my-app",
      }) +
      "'";

    const runAgentSnippet =
      "uv run python scripts/run_agent.py " +
      quickstartBridgeAgent +
      " \\\n" +
      "  --gateway-url " +
      gatewayWsUrl +
      " \\\n" +
      "  --key <AGENT_WS_API_KEY>";

    const pythonSdkSnippet =
      "import asyncio\n" +
      "from voice_gateway.agents import InterviewPanelAgent\n" +
      "from voice_gateway.sdk import AgentClient\n\n" +
      "async def main() -> None:\n" +
      "    client = AgentClient(\n" +
      '        gateway_url="' +
      gatewayWsUrl +
      '",\n' +
      '        api_key="<AGENT_WS_API_KEY>",\n' +
      "        handler=InterviewPanelAgent(),\n" +
      "    )\n" +
      "    await client.run_forever()\n\n" +
      "asyncio.run(main())";

    if (authLoading) {
      return h(
        "div",
        { className: "app" },
        h(
          "header",
          { className: "rail" },
          h(
            "div",
            { className: "brand" },
            h("h1", { className: "brand-name" }, "Voice Gateway"),
            h("span", { className: "brand-sub" }, "WebRTC console")
          )
        ),
        h("main", { className: "auth-wrap" }, h("p", { className: "empty" }, "Checking session..."))
      );
    }

    if (!user) {
      return h(
        "div",
        { className: "app" },
        h(
          "header",
          { className: "rail" },
          h(
            "div",
            { className: "brand" },
            h("h1", { className: "brand-name" }, "Voice Gateway"),
            h("span", { className: "brand-sub" }, "WebRTC console")
          )
        ),
        h(
          "main",
          { className: "auth-wrap" },
          h(
            "section",
            { className: "auth-card", "aria-label": "Console authentication" },
            h(
              "div",
              { className: "auth-head" },
              h("h2", null, authMode === "signup" ? "Create console account" : "Sign in to console"),
              h(
                "p",
                null,
                authMode === "signup"
                  ? "Create an account to launch voice sessions and manage scoped API keys."
                  : "Sign in to access the WebRTC voice console and your agent API keys."
              )
            ),
            h(
              "form",
              { className: "auth-form", onSubmit: submitAuth },
              h(
                "div",
                { className: "auth-field" },
                h("label", { htmlFor: "auth-email" }, "Email"),
                h("input", {
                  id: "auth-email",
                  type: "email",
                  required: true,
                  autoComplete: "email",
                  placeholder: "you@company.com",
                  value: authEmail,
                  onChange: (e) => setAuthEmail(e.target.value),
                })
              ),
              h(
                "div",
                { className: "auth-field" },
                h("label", { htmlFor: "auth-password" }, "Password"),
                h("input", {
                  id: "auth-password",
                  type: "password",
                  required: true,
                  minLength: authMode === "signup" ? 8 : 1,
                  autoComplete: authMode === "signup" ? "new-password" : "current-password",
                  placeholder: authMode === "signup" ? "At least 8 characters" : "Your password",
                  value: authPassword,
                  onChange: (e) => setAuthPassword(e.target.value),
                })
              ),
              authError && h("div", { className: "error-banner", role: "alert" }, authError),
              h(
                "button",
                {
                  className: "btn-accent",
                  type: "submit",
                  disabled: authBusy,
                  "aria-busy": authBusy,
                },
                authBusy
                  ? "Please wait..."
                  : authMode === "signup"
                  ? "Create account"
                  : "Sign in"
              )
            ),
            h(
              "div",
              { className: "auth-switch" },
              h(
                "span",
                null,
                authMode === "signup" ? "Already have an account?" : "Need an account?"
              ),
              h(
                "button",
                {
                  type: "button",
                  className: "link-btn",
                  onClick: () => {
                    setAuthError("");
                    setAuthMode(authMode === "signup" ? "login" : "signup");
                  },
                },
                authMode === "signup" ? "Sign in" : "Create account"
              )
            )
          )
        )
      );
    }

    return h(
      "div",
      { className: "app" },

      // sticky top rail: brand, nav tabs, live selects, user & status
      h(
        "header",
        { className: "rail" },
        h(
          "div",
          { className: "brand" },
          h("h1", { className: "brand-name" }, "Voice Gateway"),
          h("span", { className: "brand-sub" }, "WebRTC console")
        ),
        h(
          "nav",
          { className: "nav-tabs", "aria-label": "Console views" },
          h(
            "button",
            {
              type: "button",
              className: "nav-tab" + (activeTab === "console" ? " active" : ""),
              "aria-current": activeTab === "console" ? "page" : undefined,
              onClick: () => setActiveTab("console"),
            },
            "Console"
          ),
          h(
            "button",
            {
              type: "button",
              className: "nav-tab" + (activeTab === "keys" ? " active" : ""),
              "aria-current": activeTab === "keys" ? "page" : undefined,
              onClick: () => setActiveTab("keys"),
            },
            "API Keys"
          )
        ),
        activeTab === "console" &&
          h(
            "div",
            { className: "rail-fields" },
            h(
              "div",
              { className: "field" },
              h("label", { className: "field-label", htmlFor: "agent-select" }, "Agent"),
              h(
                "select",
                {
                  id: "agent-select",
                  value: selectedAgent,
                  disabled: isLive || busy,
                  onChange: (e) => setSelectedAgent(e.target.value),
                },
                agents.length > 0
                  ? agents.map((a) =>
                      h(
                        "option",
                        { key: a.agent_id, value: a.agent_id },
                        a.agent_id + " (" + a.transport + ")"
                      )
                    )
                  : h("option", { value: selectedAgent || "echo" }, selectedAgent || "echo")
              )
            ),
            h(
              "div",
              { className: "field" },
              h("label", { className: "field-label", htmlFor: "mode-select" }, "Voice mode"),
              h(
                "select",
                {
                  id: "mode-select",
                  value: voiceMode,
                  disabled: isLive || busy,
                  onChange: (e) => setVoiceMode(e.target.value),
                },
                h("option", { value: "cascade" }, "Cascade (STT + TTS)"),
                s2sAvailable && h("option", { value: "s2s" }, "Speech-to-speech (Gemini Live)")
              )
            )
          ),
        h(
          "div",
          { className: "rail-right" },
          h("a", { className: "rail-link", href: "/loopback" }, "Loopback test"),
          h(
            "span",
            { className: "badge", "aria-live": "polite" },
            h("span", {
              className: "dot " + (isLive ? "live" : status === "error" ? "error" : ""),
            }),
            statusLabel
          ),
          h("span", { className: "user-pill", title: user.email }, user.email),
          h("button", { type: "button", className: "rail-btn", onClick: handleLogout }, "Sign out")
        )
      ),

      activeTab === "keys"
        ? h(
            "main",
            { className: "keys-stage" },
            h(
              "section",
              { className: "keys-card" },
              h(
                "div",
                { className: "keys-head" },
                h("h2", null, "Create session API key"),
                h(
                  "span",
                  { className: "badge" },
                  "Storage: " + (authStoreLabel === "postgres" ? "Postgres" : "In-memory")
                )
              ),
              h(
                "p",
                { className: "keys-sub" },
                "Console keys are scoped to one agent_id with scope 'session' and authorize POST /api/sessions (WebSocket agent connections on /ws/agent require admin-issued 'agent_ws' keys). Only SHA-256 hashes are stored."
              ),
              h(
                "form",
                { className: "keys-form", onSubmit: handleCreateKey },
                h(
                  "div",
                  { className: "auth-field" },
                  h("label", { htmlFor: "new-key-agent" }, "Agent ID"),
                  h("input", {
                    id: "new-key-agent",
                    list: "known-agents",
                    required: true,
                    maxLength: 64,
                    placeholder: "interview",
                    value: newKeyAgent,
                    disabled: creatingKey,
                    onChange: (e) => setNewKeyAgent(e.target.value),
                  }),
                  h(
                    "datalist",
                    { id: "known-agents" },
                    agents.map((a) => h("option", { key: a.agent_id, value: a.agent_id }))
                  )
                ),
                h(
                  "div",
                  { className: "auth-field" },
                  h("label", { htmlFor: "new-key-label" }, "Label (optional)"),
                  h("input", {
                    id: "new-key-label",
                    maxLength: 80,
                    placeholder: "e.g. prod-interview-panel",
                    value: newKeyLabel,
                    disabled: creatingKey,
                    onChange: (e) => setNewKeyLabel(e.target.value),
                  })
                ),
                h(
                  "button",
                  {
                    type: "submit",
                    className: "btn-accent",
                    disabled: creatingKey,
                    "aria-busy": creatingKey,
                  },
                  creatingKey ? "Creating..." : "Create key"
                )
              ),
              keysError && h("div", { className: "error-banner", role: "alert" }, keysError),
              revealedKey &&
                h(
                  "div",
                  { className: "secret-banner", role: "status" },
                  h(
                    "div",
                    { className: "secret-banner-head" },
                    h(
                      "div",
                      { className: "secret-meta" },
                      h(
                        "strong",
                        null,
                        "New API key for " + revealedKey.agent_id + " — copy now (shown once)"
                      ),
                      h(
                        "span",
                        { className: scopeClassName(revealedKey.scope) },
                        scopeLabel(revealedKey.scope)
                      )
                    ),
                    h(
                      "button",
                      {
                        type: "button",
                        className: "link-btn",
                        onClick: () => setRevealedKey(null),
                      },
                      "Dismiss"
                    )
                  ),
                  h(
                    "div",
                    { className: "secret-row" },
                    h("code", { className: "secret-code" }, revealedKey.api_key),
                    h(
                      "button",
                      { type: "button", className: "btn-accent", onClick: copyRevealedKey },
                      copied ? "Copied!" : "Copy key"
                    )
                  ),
                  h(
                    "p",
                    { className: "keys-sub" },
                    revealedKey.scope === "agent_ws"
                      ? "Use header Authorization: Bearer <key> on /ws/agent and POST /api/sessions."
                      : "Use header Authorization: Bearer <key> on POST /api/sessions."
                  )
                )
            ),
            h(
              "section",
              { className: "keys-card" },
              h(
                "div",
                { className: "keys-head" },
                h("h2", null, "Your API keys"),
                h(
                  "button",
                  {
                    type: "button",
                    className: "btn-sm",
                    onClick: refreshKeys,
                    disabled: keysLoading,
                    "aria-busy": keysLoading,
                  },
                  keysLoading ? "Refreshing..." : "Refresh"
                )
              ),
              keys.length === 0
                ? h(
                    "p",
                    { className: "empty" },
                    keysLoading
                      ? "Loading keys..."
                      : "No keys yet. Create an API key above to authorize POST /api/sessions."
                  )
                : h(
                    "div",
                    { className: "keys-table-wrap" },
                    h(
                      "table",
                      { className: "keys-table" },
                      h(
                        "thead",
                        null,
                        h(
                          "tr",
                          null,
                          h("th", null, "Agent"),
                          h("th", null, "Scope"),
                          h("th", null, "Label"),
                          h("th", null, "Key prefix"),
                          h("th", null, "Created"),
                          h("th", null, "Status"),
                          h("th", null, "Actions")
                        )
                      ),
                      h(
                        "tbody",
                        null,
                        keys.map((k) => {
                          const isConfirming =
                            confirmAction && confirmAction.keyId === k.key_id;
                          const isMutating = mutatingKeyId === k.key_id;
                          const anyMutating = mutatingKeyId !== null;
                          return h(
                            "tr",
                            { key: k.key_id },
                            h("td", { className: "mono-cell" }, k.agent_id),
                            h(
                              "td",
                              null,
                              h(
                                "span",
                                { className: scopeClassName(k.scope) },
                                scopeLabel(k.scope)
                              )
                            ),
                            h("td", null, k.label || "—"),
                            h("td", { className: "mono-cell" }, k.key_prefix || k.key_id),
                            h(
                              "td",
                              { className: "mono-cell" },
                              k.created_at ? new Date(k.created_at).toLocaleString() : "—"
                            ),
                            h(
                              "td",
                              null,
                              h(
                                "span",
                                {
                                  className: "status-pill " + (k.revoked ? "revoked" : "active"),
                                },
                                k.revoked ? "Revoked" : "Active"
                              )
                            ),
                            h(
                              "td",
                              null,
                              isConfirming
                                ? h(
                                    "div",
                                    { className: "key-actions" },
                                    h(
                                      "span",
                                      { className: "confirm-label" },
                                      confirmAction.action === "revoke"
                                        ? "Confirm revoke?"
                                        : "Confirm rotate?"
                                    ),
                                    h(
                                      "button",
                                      {
                                        type: "button",
                                        className:
                                          "btn-sm " +
                                          (confirmAction.action === "revoke"
                                            ? "danger btn-confirm-danger"
                                            : "btn-confirm"),
                                        disabled: isMutating,
                                        "aria-busy": isMutating,
                                        onClick: () =>
                                          confirmAction.action === "revoke"
                                            ? executeRevokeKey(k.key_id)
                                            : executeRotateKey(k.key_id),
                                      },
                                      isMutating
                                        ? confirmAction.action === "revoke"
                                          ? "Revoking..."
                                          : "Rotating..."
                                        : "Confirm"
                                    ),
                                    h(
                                      "button",
                                      {
                                        type: "button",
                                        className: "btn-sm",
                                        disabled: isMutating,
                                        onClick: () => setConfirmAction(null),
                                      },
                                      "Cancel"
                                    )
                                  )
                                : h(
                                    "div",
                                    { className: "key-actions" },
                                    h(
                                      "button",
                                      {
                                        type: "button",
                                        className: "btn-sm",
                                        disabled: k.revoked || anyMutating,
                                        onClick: () =>
                                          setConfirmAction({
                                            keyId: k.key_id,
                                            action: "rotate",
                                          }),
                                      },
                                      "Rotate"
                                    ),
                                    h(
                                      "button",
                                      {
                                        type: "button",
                                        className: "btn-sm danger",
                                        disabled: k.revoked || anyMutating,
                                        onClick: () =>
                                          setConfirmAction({
                                            keyId: k.key_id,
                                            action: "revoke",
                                          }),
                                      },
                                      "Revoke"
                                    )
                                  )
                            )
                          );
                        })
                      )
                    )
                  )
            ),
            h(
              "section",
              { className: "keys-card", "aria-label": "Agent Bridge Keys (Admin)" },
              h(
                "div",
                { className: "keys-head" },
                h(
                  "div",
                  { className: "keys-head-title" },
                  h("h2", null, "Agent Bridge Keys (Admin)"),
                  h("span", { className: "status-pill scope-agent-ws" }, "agent_ws")
                ),
                adminUnlocked &&
                  h(
                    "div",
                    { className: "keys-head-actions" },
                    h(
                      "button",
                      {
                        type: "button",
                        className: "btn-sm",
                        disabled: adminLoading,
                        "aria-busy": adminLoading,
                        onClick: () => fetchAdminKeys(adminKey),
                      },
                      adminLoading ? "Refreshing..." : "Refresh"
                    ),
                    h(
                      "button",
                      {
                        type: "button",
                        className: "btn-sm danger",
                        disabled: adminLoading || adminCreatingKey || adminMutatingId !== null,
                        onClick: () => clearAdminState(""),
                      },
                      "Lock"
                    )
                  )
              ),
              h(
                "p",
                { className: "keys-sub" },
                "Admin keys use scope 'agent_ws' and authenticate backend WebSocket agents on /ws/agent (as well as POST /api/sessions). Your X-Admin-Key is held in memory only and cleared when you lock or sign out."
              ),
              !adminUnlocked
                ? [
                    h(
                      "form",
                      {
                        key: "admin-unlock-form",
                        className: "admin-unlock-form",
                        onSubmit: handleUnlockAdmin,
                      },
                      h(
                        "div",
                        { className: "auth-field" },
                        h("label", { htmlFor: "admin-key-input" }, "X-Admin-Key"),
                        h("input", {
                          id: "admin-key-input",
                          type: "password",
                          required: true,
                          autoComplete: "off",
                          placeholder: "Enter gateway admin key",
                          value: adminKeyInput,
                          disabled: adminLoading,
                          onChange: (e) => setAdminKeyInput(e.target.value),
                        })
                      ),
                      h(
                        "button",
                        {
                          type: "submit",
                          className: "btn-accent",
                          disabled: adminLoading,
                          "aria-busy": adminLoading,
                        },
                        adminLoading ? "Unlocking..." : "Unlock admin keys"
                      )
                    ),
                    adminError &&
                      h(
                        "div",
                        { key: "admin-lock-err", className: "error-banner", role: "alert" },
                        adminError
                      ),
                  ]
                : [
                    h(
                      "form",
                      {
                        key: "admin-create-form",
                        className: "keys-form",
                        onSubmit: handleCreateAdminKey,
                      },
                      h(
                        "div",
                        { className: "auth-field" },
                        h("label", { htmlFor: "admin-key-agent" }, "Agent ID"),
                        h("input", {
                          id: "admin-key-agent",
                          list: "known-agents",
                          required: true,
                          maxLength: 64,
                          placeholder: "interview",
                          value: adminNewAgent,
                          disabled: adminCreatingKey,
                          onChange: (e) => setAdminNewAgent(e.target.value),
                        })
                      ),
                      h(
                        "div",
                        { className: "auth-field" },
                        h("label", { htmlFor: "admin-key-label" }, "Label (optional)"),
                        h("input", {
                          id: "admin-key-label",
                          maxLength: 80,
                          placeholder: "e.g. prod-interview-ws",
                          value: adminNewLabel,
                          disabled: adminCreatingKey,
                          onChange: (e) => setAdminNewLabel(e.target.value),
                        })
                      ),
                      h(
                        "button",
                        {
                          type: "submit",
                          className: "btn-accent",
                          disabled: adminCreatingKey,
                          "aria-busy": adminCreatingKey,
                        },
                        adminCreatingKey ? "Issuing..." : "Issue agent_ws key"
                      )
                    ),
                    adminError &&
                      h(
                        "div",
                        { key: "admin-unlocked-err", className: "error-banner", role: "alert" },
                        adminError
                      ),
                    adminRevealedKey &&
                      h(
                        "div",
                        {
                          key: "admin-secret-banner",
                          className: "secret-banner",
                          role: "status",
                        },
                        h(
                          "div",
                          { className: "secret-banner-head" },
                          h(
                            "div",
                            { className: "secret-meta" },
                            h(
                              "strong",
                              null,
                              "New agent_ws key for " +
                                adminRevealedKey.agent_id +
                                " — copy now (shown once)"
                            ),
                            h(
                              "span",
                              { className: scopeClassName(adminRevealedKey.scope || "agent_ws") },
                              scopeLabel(adminRevealedKey.scope || "agent_ws")
                            )
                          ),
                          h(
                            "button",
                            {
                              type: "button",
                              className: "link-btn",
                              onClick: () => setAdminRevealedKey(null),
                            },
                            "Dismiss"
                          )
                        ),
                        h(
                          "div",
                          { className: "secret-row" },
                          h("code", { className: "secret-code" }, adminRevealedKey.api_key),
                          h(
                            "button",
                            {
                              type: "button",
                              className: "btn-accent",
                              onClick: copyAdminRevealedKey,
                            },
                            adminCopied ? "Copied!" : "Copy key"
                          )
                        ),
                        h(
                          "p",
                          { className: "keys-sub" },
                          "Use header Authorization: Bearer <key> on /ws/agent (and POST /api/sessions)."
                        )
                      ),
                    h("hr", { key: "admin-divider", className: "admin-divider" }),
                    adminKeys.length === 0
                      ? h(
                          "p",
                          { key: "admin-empty", className: "empty" },
                          adminLoading
                            ? "Loading agent bridge keys..."
                            : "No agent_ws keys yet. Issue one above to connect a backend agent over /ws/agent."
                        )
                      : h(
                          "div",
                          { key: "admin-table-wrap", className: "keys-table-wrap" },
                          h(
                            "table",
                            { className: "keys-table" },
                            h(
                              "thead",
                              null,
                              h(
                                "tr",
                                null,
                                h("th", null, "Agent"),
                                h("th", null, "Scope"),
                                h("th", null, "Label"),
                                h("th", null, "Key prefix"),
                                h("th", null, "Created"),
                                h("th", null, "Status"),
                                h("th", null, "Actions")
                              )
                            ),
                            h(
                              "tbody",
                              null,
                              adminKeys.map((k) => {
                                const rowKey = k.key_id || k.agent_id;
                                const isConfirming =
                                  adminConfirmAction && adminConfirmAction.rowKey === rowKey;
                                const isMutating = adminMutatingId === rowKey;
                                const anyMutating = adminMutatingId !== null;
                                return h(
                                  "tr",
                                  { key: rowKey },
                                  h("td", { className: "mono-cell" }, k.agent_id),
                                  h(
                                    "td",
                                    null,
                                    h(
                                      "span",
                                      { className: scopeClassName(k.scope || "agent_ws") },
                                      scopeLabel(k.scope || "agent_ws")
                                    )
                                  ),
                                  h("td", null, k.label || "—"),
                                  h("td", { className: "mono-cell" }, k.key_prefix || k.key_id),
                                  h(
                                    "td",
                                    { className: "mono-cell" },
                                    k.created_at ? new Date(k.created_at).toLocaleString() : "—"
                                  ),
                                  h(
                                    "td",
                                    null,
                                    h(
                                      "span",
                                      {
                                        className:
                                          "status-pill " + (k.revoked ? "revoked" : "active"),
                                      },
                                      k.revoked ? "Revoked" : "Active"
                                    )
                                  ),
                                  h(
                                    "td",
                                    null,
                                    isConfirming
                                      ? h(
                                          "div",
                                          { className: "key-actions" },
                                          h(
                                            "span",
                                            { className: "confirm-label" },
                                            adminConfirmAction.action === "revoke"
                                              ? "Confirm revoke?"
                                              : "Confirm rotate?"
                                          ),
                                          h(
                                            "button",
                                            {
                                              type: "button",
                                              className:
                                                "btn-sm " +
                                                (adminConfirmAction.action === "revoke"
                                                  ? "danger btn-confirm-danger"
                                                  : "btn-confirm"),
                                              disabled: isMutating,
                                              "aria-busy": isMutating,
                                              onClick: () =>
                                                adminConfirmAction.action === "revoke"
                                                  ? executeRevokeAdminKey(rowKey, k.agent_id)
                                                  : executeRotateAdminKey(rowKey, k.agent_id),
                                            },
                                            isMutating
                                              ? adminConfirmAction.action === "revoke"
                                                ? "Revoking..."
                                                : "Rotating..."
                                              : "Confirm"
                                          ),
                                          h(
                                            "button",
                                            {
                                              type: "button",
                                              className: "btn-sm",
                                              disabled: isMutating,
                                              onClick: () => setAdminConfirmAction(null),
                                            },
                                            "Cancel"
                                          )
                                        )
                                      : h(
                                          "div",
                                          { className: "key-actions" },
                                          h(
                                            "button",
                                            {
                                              type: "button",
                                              className: "btn-sm",
                                              disabled: k.revoked || anyMutating,
                                              onClick: () =>
                                                setAdminConfirmAction({
                                                  rowKey,
                                                  agentId: k.agent_id,
                                                  action: "rotate",
                                                }),
                                            },
                                            "Rotate"
                                          ),
                                          h(
                                            "button",
                                            {
                                              type: "button",
                                              className: "btn-sm danger",
                                              disabled: k.revoked || anyMutating,
                                              onClick: () =>
                                                setAdminConfirmAction({
                                                  rowKey,
                                                  agentId: k.agent_id,
                                                  action: "revoke",
                                                }),
                                            },
                                            "Revoke"
                                          )
                                        )
                                  )
                                );
                              })
                            )
                          )
                        ),
                  ]
            ),
            h(
              "section",
              { className: "keys-card", "aria-label": "API Quickstart snippets" },
              h(
                "div",
                { className: "keys-head" },
                h("h2", null, "Quickstart"),
                h(
                  "button",
                  {
                    type: "button",
                    className: "btn-sm",
                    "aria-expanded": quickstartOpen,
                    onClick: () => setQuickstartOpen((prev) => !prev),
                  },
                  quickstartOpen ? "Hide snippets" : "Show snippets"
                )
              ),
              h(
                "p",
                { className: "keys-sub" },
                "Copy-paste examples for creating voice sessions with a session key and connecting remote agents with an admin agent_ws key."
              ),
              snippetCopyError &&
                h("div", { className: "error-banner", role: "alert" }, snippetCopyError),
              quickstartOpen &&
                h(
                  "div",
                  { className: "quickstart-grid" },
                  h(
                    "div",
                    { className: "snippet-card" },
                    h(
                      "div",
                      { className: "snippet-head" },
                      h(
                        "div",
                        { className: "snippet-title-wrap" },
                        h("h3", { className: "snippet-title" }, "Create session (curl)"),
                        h("span", { className: "status-pill scope-session" }, "session")
                      ),
                      h(
                        "button",
                        {
                          type: "button",
                          className: "btn-sm",
                          onClick: () => copySnippet("curl-session", curlSessionSnippet),
                        },
                        copiedSnippetId === "curl-session" ? "Copied!" : "Copy"
                      )
                    ),
                    h("pre", { className: "code-block" }, h("code", null, curlSessionSnippet))
                  ),
                  h(
                    "div",
                    { className: "snippet-card" },
                    h(
                      "div",
                      { className: "snippet-head" },
                      h(
                        "div",
                        { className: "snippet-title-wrap" },
                        h("h3", { className: "snippet-title" }, "Connect agent CLI (run_agent.py)"),
                        h("span", { className: "status-pill scope-agent-ws" }, "agent_ws")
                      ),
                      h(
                        "button",
                        {
                          type: "button",
                          className: "btn-sm",
                          onClick: () => copySnippet("cli-agent", runAgentSnippet),
                        },
                        copiedSnippetId === "cli-agent" ? "Copied!" : "Copy"
                      )
                    ),
                    h("pre", { className: "code-block" }, h("code", null, runAgentSnippet))
                  ),
                  h(
                    "div",
                    { className: "snippet-card" },
                    h(
                      "div",
                      { className: "snippet-head" },
                      h(
                        "div",
                        { className: "snippet-title-wrap" },
                        h("h3", { className: "snippet-title" }, "Python SDK (AgentClient)"),
                        h("span", { className: "status-pill scope-agent-ws" }, "agent_ws")
                      ),
                      h(
                        "button",
                        {
                          type: "button",
                          className: "btn-sm",
                          onClick: () => copySnippet("sdk-agent", pythonSdkSnippet),
                        },
                        copiedSnippetId === "sdk-agent" ? "Copied!" : "Copy"
                      )
                    ),
                    h("pre", { className: "code-block" }, h("code", null, pythonSdkSnippet))
                  )
                )
            )
          )
        : h(
            "main",
            { className: "stage" },

            // one primary control with the real state, isolated mic level inside it
            h(
              "section",
              { className: "console", "aria-label": "Session control" },
              h("div", { className: "console-label" }, "Session"),
              h(
                "button",
                {
                  type: "button",
                  className: "primary " + primaryStateClass,
                  "aria-busy": busy,
                  onClick: isLive || busy ? () => disconnect() : connect,
                },
                h("span", { className: "primary-state" }, statusLabel),
                h(
                  "span",
                  { className: "primary-action" },
                  isLive ? "End session" : busy ? "Cancel connecting" : "Start voice session"
                )
              ),
              h(MicMeter, { isLive, muted, setterRef: setMicLevelRef }),
              isLive &&
                h(
                  "button",
                  {
                    type: "button",
                    className: "ghost",
                    "aria-pressed": muted,
                    onClick: toggleMute,
                  },
                  muted ? "Unmute mic" : "Mute mic"
                ),
              displayError &&
                h("div", { className: "error-banner", role: "alert" }, "Error: " + displayError),
              health &&
                h(
                  "div",
                  { className: "console-meta" },
                  voiceMode === "s2s"
                    ? h(
                        "div",
                        { className: "kv" },
                        h("span", null, "S2S"),
                        h("span", null, health?.voice_modes?.s2s_model || "models/gemini-3.8-live")
                      )
                    : [
                        h(
                          "div",
                          { key: "stt", className: "kv" },
                          h("span", null, "STT"),
                          h("span", null, sttSummary)
                        ),
                        h(
                          "div",
                          { key: "tts", className: "kv" },
                          h("span", null, "TTS"),
                          h("span", null, ttsSummary)
                        ),
                      ],
                  h(
                    "div",
                    { className: "kv" },
                    h("span", null, "Barge-in"),
                    h("span", null, health?.interruption_strategy || "—")
                  ),
                  sessionInfo &&
                    h(
                      "div",
                      { className: "kv" },
                      h("span", null, "Session"),
                      h("span", null, sessionInfo.session_id)
                    )
                ),
              h(
                "p",
                { className: "notice" },
                h("strong", null, "Notice: you are talking to an AI. "),
                "Microphone audio streams live over WebRTC and is never saved to disk."
              )
            ),

            // transcript is the main surface
            h(
              "section",
              { className: "surface" },
              h(
                "div",
                { className: "surface-head" },
                h("h2", { className: "surface-title" }, "Live transcript"),
                h(
                  "span",
                  { className: "surface-count" },
                  messages.length + (messages.length === 1 ? " line" : " lines")
                )
              ),
              h(
                "div",
                {
                  ref: transcriptRef,
                  className: "transcript",
                  "aria-label": "Transcript",
                  onScroll: handleTranscriptScroll,
                },
                messages.length === 0 && !partialUser
                  ? h(
                      "p",
                      { className: "empty" },
                      "The transcript appears here. Start a session, then speak into your microphone."
                    )
                  : null,
                h(
                  "div",
                  {
                    className: "transcript-committed",
                    "aria-live": "polite",
                    "aria-relevant": "additions text",
                  },
                  messages.map((m) =>
                    h(
                      "div",
                      { key: m.id, className: "msg " + m.role },
                      h("div", { className: "meta" }, m.role),
                      m.text
                    )
                  )
                ),
                partialUser &&
                  h(
                    "div",
                    { className: "partial", "aria-live": "off" },
                    h("span", { className: "partial-tag" }, "Live"),
                    partialUser
                  )
              )
            )
          ),

      // mono readout strip
      h(
        "footer",
        { className: "readout" },
        h(
          "div",
          { className: "readout-item" },
          h("span", { className: "readout-key" }, "Client E2E"),
          h(
            "span",
            { className: "readout-val" + (lastE2EMs !== null ? " accent" : "") },
            lastE2EMs !== null ? lastE2EMs + " ms" : "—"
          )
        ),
        h(
          "div",
          { className: "readout-item" },
          h("span", { className: "readout-key" }, "Speech end to silence"),
          h(
            "span",
            { className: "readout-val" + (lastInterruptMs !== null ? " accent" : "") },
            lastInterruptMs !== null ? lastInterruptMs + " ms" : "—"
          )
        ),
        h(
          "div",
          { className: "readout-item" },
          h("span", { className: "readout-key" }, "Sessions"),
          h("span", { className: "readout-val" }, activeSessions || "—")
        ),
        h(
          "div",
          { className: "readout-item" },
          h("span", { className: "readout-key" }, "Session id"),
          h(
            "span",
            { className: "readout-val" },
            sessionInfo && sessionInfo.session_id ? sessionInfo.session_id.slice(0, 8) : "—"
          )
        )
      ),

      h("audio", { ref: audioElRef, autoPlay: true, playsInline: true })
    );
  }

  ReactDOM.createRoot(rootEl).render(h(ErrorBoundary, null, h(App)));
})();
