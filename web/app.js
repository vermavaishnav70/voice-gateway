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

  function BrandMark() {
    return h(
      "svg",
      {
        className: "brand-mark",
        viewBox: "0 0 24 24",
        fill: "none",
        "aria-hidden": "true",
      },
      h("rect", {
        x: "1",
        y: "1",
        width: "22",
        height: "22",
        rx: "5",
        fill: "#111114",
        stroke: "#3F3F46",
        strokeWidth: "1.5",
      }),
      h("path", {
        d: "M6.5 14V10M9.5 16.5V7.5M12.5 18V6M15.5 15.5V8.5M18.5 13.5V10.5",
        stroke: "#FAFAFA",
        strokeWidth: "1.75",
        strokeLinecap: "round",
      }),
      h("circle", { cx: "18.5", cy: "6.5", r: "2", fill: "#10B981" })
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
    const [githubOAuthEnabled, setGithubOAuthEnabled] = useState(false);
    const [authEmail, setAuthEmail] = useState("");
    const [authPassword, setAuthPassword] = useState("");
    const [authError, setAuthError] = useState("");
    const [authBusy, setAuthBusy] = useState(false);

    const [activeTab, setActiveTab] = useState("console"); // console | keys
    const [keys, setKeys] = useState([]);
    const [keysLoading, setKeysLoading] = useState(false);
    const [keysError, setKeysError] = useState("");
    const [newKeyName, setNewKeyName] = useState("");
    const [creatingKey, setCreatingKey] = useState(false);
    const [mutatingKeyId, setMutatingKeyId] = useState(null);
    const [confirmAction, setConfirmAction] = useState(null); // { keyId, action: "rotate"|"revoke" }
    const [revealedKey, setRevealedKey] = useState(null);
    const [copied, setCopied] = useState(false);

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

      userRef.current = null;
      setUser(null);
      setActiveTab("console");
      setKeys([]);
      setKeysLoading(false);
      setKeysError("");
      setNewKeyName("");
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
        // Handle Supabase OAuth redirect fragment (#access_token=... or #error_description=...)
        const rawHash = window.location.hash ? window.location.hash.slice(1) : "";
        if (rawHash && (rawHash.includes("access_token=") || rawHash.includes("error="))) {
          const params = new URLSearchParams(rawHash);
          window.history.replaceState(null, "", window.location.pathname + window.location.search);
          const oauthErr = params.get("error_description") || params.get("error");
          const accessToken = params.get("access_token");
          if (oauthErr) {
            setAuthError(oauthErr);
          } else if (accessToken) {
            const cbRes = await apiFetch("/api/auth/oauth/callback", {
              method: "POST",
              skipAuthReset: true,
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ access_token: accessToken }),
            });
            const cbData = await cbRes.json().catch(() => ({}));
            if (cbRes.ok && cbData.authenticated) {
              setGithubOAuthEnabled(true);
              setUser({ user_id: cbData.user_id, email: cbData.email });
              return;
            }
            setAuthError(formatApiError(cbData, "GitHub sign-in failed"));
          }
        }
        const res = await apiFetch("/api/auth/me", { skipAuthReset: true });
        if (res.ok) {
          const data = await res.json();
          setGithubOAuthEnabled(Boolean(data.github_oauth_enabled));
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
      const keyName = newKeyName.trim();
      if (!keyName) {
        setKeysError("Key name is required");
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
          body: JSON.stringify({ name: keyName }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(formatApiError(data, "Could not create API key"));
        }
        setRevealedKey(data);
        setNewKeyName("");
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
        let bargeInSpeechStartAt = null;
        let localBargeInMutedAt = null;
        let lastMeterUpdateAt = 0;
        let lastMeterValue = -1;

        function setRemoteMuted(muted) {
          if (audioElRef.current) {
            audioElRef.current.muted = muted;
          }
        }
        setRemoteMuted(false);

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
          const bargeInActive = micRms > 0.035;
          const remActive = remRms > 0.015;

          // Client-side local barge-in mute: mute remote <audio> immediately after
          // 150ms of sustained user speech while bot is talking (cuts audible barge-in
          // from ~150-250ms down to <30ms once speech onset confirms).
          if (botSpeaking && bargeInActive) {
            if (bargeInSpeechStartAt === null) {
              bargeInSpeechStartAt = now;
            } else if (localBargeInMutedAt === null && now - bargeInSpeechStartAt >= 150) {
              localBargeInMutedAt = now;
              setRemoteMuted(true);
            }
          } else {
            bargeInSpeechStartAt = null;
          }

          // Unmute cleanly once server stops bot audio, or after safety fallback if
          // server backchannel filter kept the bot speaking.
          if (localBargeInMutedAt !== null) {
            if (!remActive || (!micActive && now - localBargeInMutedAt >= 1200)) {
              localBargeInMutedAt = null;
              setRemoteMuted(false);
            }
          }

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
            if (localBargeInMutedAt !== null) {
              localBargeInMutedAt = null;
              setRemoteMuted(false);
            }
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
            if (localBargeInMutedAt !== null) {
              localBargeInMutedAt = null;
              setRemoteMuted(false);
            }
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
          const timeout = setTimeout(finish, 250);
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

    const pythonSdkSnippet =
      "import asyncio\n" +
      "from voice_gateway.sdk import AgentClient, AgentHandler\n\n" +
      "class MyAgent(AgentHandler):\n" +
      '    agent_id = "my-agent"\n\n' +
      "    async def on_turn(self, ctx, event):\n" +
      '        yield f"You said: {event.text}"\n\n' +
      "async def main() -> None:\n" +
      "    client = AgentClient(\n" +
      '        gateway_url="' +
      gatewayWsUrl +
      '",\n' +
      '        api_key="<YOUR_API_KEY>",\n' +
      "        handler=MyAgent(),\n" +
      "    )\n" +
      "    await client.run_forever()\n\n" +
      "asyncio.run(main())";

    const curlSessionSnippet =
      "curl -X POST " +
      gatewayOrigin +
      "/api/sessions \\\n" +
      '  -H "Authorization: Bearer <YOUR_API_KEY>" \\\n' +
      '  -H "Content-Type: application/json" \\\n' +
      "  -d '" +
      JSON.stringify({
        agent_id: "my-agent",
        voice_mode: "cascade",
        client_id: "my-app",
      }) +
      "'";

    if (authLoading) {
      return h(
        "div",
        { className: "app app-grid-bg" },
        h(
          "header",
          { className: "rail" },
          h(
            "div",
            { className: "rail-left" },
            h(
              "a",
              { className: "brand", href: "/", "aria-label": "Voice Gateway Home" },
              h(BrandMark),
              h("h1", { className: "brand-name" }, "Voice Gateway"),
              h("span", { className: "brand-sep", "aria-hidden": "true" }, "/"),
              h("span", { className: "brand-sub" }, "Console")
            )
          )
        ),
        h("main", { className: "auth-wrap" }, h("p", { className: "empty" }, "Checking session..."))
      );
    }

    if (!user) {
      return h(
        "div",
        { className: "app app-grid-bg" },
        h(
          "header",
          { className: "rail" },
          h(
            "div",
            { className: "rail-left" },
            h(
              "a",
              { className: "brand", href: "/", "aria-label": "Voice Gateway Home" },
              h(BrandMark),
              h("h1", { className: "brand-name" }, "Voice Gateway"),
              h("span", { className: "brand-sep", "aria-hidden": "true" }, "/"),
              h("span", { className: "brand-sub" }, "Console")
            )
          ),
          h(
            "div",
            { className: "rail-right" },
            h("a", { className: "rail-link", href: "/" }, "← Home")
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
              h("span", { className: "auth-kicker" }, "WEBRTC WORKBENCH"),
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
            githubOAuthEnabled && [
              h("div", { key: "div", className: "auth-divider" }, h("span", null, "or")),
              h(
                "a",
                {
                  key: "gh",
                  className: "btn-oauth",
                  href: "/api/auth/oauth/github",
                },
                "Continue with GitHub"
              ),
            ],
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

    const badgeToneClass = isLive
      ? " is-live"
      : busy
      ? " is-busy"
      : status === "error"
      ? " is-error"
      : "";
    const dotToneClass = isLive
      ? "live"
      : busy
      ? "busy"
      : status === "error"
      ? "error"
      : "";

    return h(
      "div",
      { className: "app" },

      // sticky top rail: brand, segmented tabs, status & account
      h(
        "header",
        { className: "rail" },
        h(
          "div",
          { className: "rail-left" },
          h(
            "a",
            { className: "brand", href: "/", "aria-label": "Voice Gateway Home" },
            h(BrandMark),
            h("h1", { className: "brand-name" }, "Voice Gateway"),
            h("span", { className: "brand-sep", "aria-hidden": "true" }, "/"),
            h("span", { className: "brand-sub" }, "Console")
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
              "Voice Session"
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
          )
        ),
        h(
          "div",
          { className: "rail-right" },
          h("a", { className: "rail-link", href: "/loopback" }, "Loopback"),
          h(
            "span",
            { className: "badge" + badgeToneClass, "aria-live": "polite" },
            h("span", { className: "dot " + dotToneClass }),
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
                h("h2", null, "API Keys"),
                h(
                  "span",
                  { className: "badge" },
                  "Storage: " + (authStoreLabel === "postgres" ? "Postgres" : "In-memory")
                )
              ),
              h(
                "p",
                { className: "keys-sub" },
                "Create API keys for your account. Use any key to connect your agents over /ws/agent and start voice sessions via POST /api/sessions. Rate limits apply per account; only SHA-256 hashes are stored."
              ),
              h(
                "form",
                { className: "keys-form", onSubmit: handleCreateKey },
                h(
                  "div",
                  { className: "auth-field" },
                  h("label", { htmlFor: "new-key-name" }, "Key name"),
                  h("input", {
                    id: "new-key-name",
                    required: true,
                    maxLength: 80,
                    placeholder: "e.g. Production backend",
                    value: newKeyName,
                    disabled: creatingKey,
                    onChange: (e) => setNewKeyName(e.target.value),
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
                      "strong",
                      null,
                      "New API key" +
                        (revealedKey.name || revealedKey.label
                          ? " (" + (revealedKey.name || revealedKey.label) + ")"
                          : "") +
                        " — copy now (shown once)"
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
                    "Pass Authorization: Bearer <key> when connecting your agent to /ws/agent and when calling POST /api/sessions."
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
                      : "No keys yet. Give a key a name above to connect your agents and start sessions."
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
                          h("th", null, "Name"),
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
                          const displayName =
                            k.name ||
                            k.label ||
                            (k.agent_id && k.agent_id !== "*" ? k.agent_id : "Untitled key");
                          return h(
                            "tr",
                            { key: k.key_id },
                            h("td", null, displayName),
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
                "Built-in agent (echo) is for the Demo Console tab only. Use your API key to plug in your own agent over /ws/agent and start voice sessions privately under your account."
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
                      h("h3", { className: "snippet-title" }, "1. Connect your agent (Python SDK)"),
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
                  ),
                  h(
                    "div",
                    { className: "snippet-card" },
                    h(
                      "div",
                      { className: "snippet-head" },
                      h("h3", { className: "snippet-title" }, "2. Start a voice session (curl)"),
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
                  )
                )
            )
          )
        : h(
            "main",
            { className: "stage" },

            // Left column: session controls, agent/mode config, mic meter, telemetry
            h(
              "aside",
              { className: "workbench-sidebar", "aria-label": "Session workbench" },
              h(
                "section",
                { className: "wb-card", "aria-label": "Session control" },
                h(
                  "div",
                  { className: "wb-card-head" },
                  h("h2", { className: "wb-card-title" }, "Session Control"),
                  h(
                    "span",
                    { className: "badge" + badgeToneClass },
                    h("span", { className: "dot " + dotToneClass }),
                    statusLabel
                  )
                ),
                h(
                  "div",
                  { className: "wb-card-body" },
                  h(
                    "div",
                    { className: "wb-fields" },
                    h(
                      "div",
                      { className: "field" },
                      h("label", { className: "field-label", htmlFor: "agent-select" }, "Agent"),
                      h(
                        "select",
                        {
                          id: "agent-select",
                          className: "wb-select",
                          value: selectedAgent,
                          disabled: isLive || busy,
                          onChange: (e) => setSelectedAgent(e.target.value),
                        },
                        agents.length > 0
                          ? agents.map((a) =>
                              h(
                                "option",
                                { key: a.agent_id, value: a.agent_id },
                                a.agent_id +
                                  (a.private
                                    ? " (your agent)"
                                    : a.demo
                                    ? " (demo)"
                                    : " (" + a.transport + ")")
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
                          className: "wb-select",
                          value: voiceMode,
                          disabled: isLive || busy,
                          onChange: (e) => setVoiceMode(e.target.value),
                        },
                        h("option", { value: "cascade" }, "Cascade (STT + TTS)"),
                        s2sAvailable &&
                          h("option", { value: "s2s" }, "Speech-to-speech (Gemini Live)")
                      )
                    )
                  ),
                  h(
                    "div",
                    { className: "session-actions" },
                    h(
                      "button",
                      {
                        type: "button",
                        className: "primary " + primaryStateClass,
                        "aria-busy": busy,
                        onClick: isLive || busy ? () => disconnect() : connect,
                      },
                      h(
                        "span",
                        { className: "primary-action" },
                        isLive
                          ? "End voice session"
                          : busy
                          ? "Cancel connecting"
                          : "Start voice session"
                      ),
                      h("span", { className: "primary-state" }, statusLabel)
                    ),
                    isLive &&
                      h(
                        "button",
                        {
                          type: "button",
                          className: "ghost",
                          "aria-pressed": muted,
                          onClick: toggleMute,
                        },
                        muted ? "Unmute microphone" : "Mute microphone"
                      )
                  ),
                  h(MicMeter, { isLive, muted, setterRef: setMicLevelRef }),
                  displayError &&
                    h(
                      "div",
                      { className: "error-banner", role: "alert" },
                      "Error: " + displayError
                    )
                )
              ),

              h(
                "section",
                { className: "wb-card", "aria-label": "Runtime telemetry" },
                h(
                  "div",
                  { className: "wb-card-head" },
                  h("h2", { className: "wb-card-title" }, "Runtime Telemetry")
                ),
                h(
                  "div",
                  { className: "wb-card-body" },
                  h(
                    "div",
                    { className: "metrics-grid" },
                    h(
                      "div",
                      { className: "metric-box" },
                      h("span", { className: "metric-key" }, "Client E2E"),
                      h(
                        "span",
                        { className: "metric-val" + (lastE2EMs !== null ? " accent" : "") },
                        lastE2EMs !== null ? lastE2EMs + " ms" : "—"
                      )
                    ),
                    h(
                      "div",
                      { className: "metric-box" },
                      h("span", { className: "metric-key" }, "Interrupt"),
                      h(
                        "span",
                        { className: "metric-val" + (lastInterruptMs !== null ? " accent" : "") },
                        lastInterruptMs !== null ? lastInterruptMs + " ms" : "—"
                      )
                    ),
                    h(
                      "div",
                      { className: "metric-box" },
                      h("span", { className: "metric-key" }, "Sessions"),
                      h("span", { className: "metric-val" }, activeSessions || "—")
                    ),
                    h(
                      "div",
                      { className: "metric-box" },
                      h("span", { className: "metric-key" }, "Session ID"),
                      h(
                        "span",
                        { className: "metric-val" },
                        sessionInfo && sessionInfo.session_id
                          ? sessionInfo.session_id.slice(0, 8)
                          : "—"
                      )
                    )
                  ),
                  health &&
                    h(
                      "div",
                      { className: "console-meta" },
                      voiceMode === "s2s"
                        ? h(
                            "div",
                            { className: "kv" },
                            h("span", null, "S2S"),
                            h(
                              "span",
                              null,
                              health?.voice_modes?.s2s_model || "models/gemini-3.8-live"
                            )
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
                      )
                    ),
                  h(
                    "p",
                    { className: "notice" },
                    h("strong", null, "Notice: you are talking to an AI. "),
                    "Microphone audio streams live over WebRTC and is never saved to disk."
                  )
                )
              )
            ),

            // Right column: full-height live transcript surface
            h(
              "section",
              { className: "surface" },
              h(
                "div",
                { className: "surface-head" },
                h(
                  "div",
                  { className: "surface-head-left" },
                  h("span", { className: "dot " + dotToneClass, "aria-hidden": "true" }),
                  h("h2", { className: "surface-title" }, "Live Transcript")
                ),
                h(
                  "div",
                  { className: "surface-meta-right" },
                  h("span", { className: "surface-count" }, selectedAgent || "echo"),
                  h(
                    "span",
                    { className: "surface-count" },
                    messages.length + (messages.length === 1 ? " line" : " lines")
                  )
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
                      "Ready to listen. Choose an agent and voice mode on the left, then start a voice session to stream live transcripts."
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

      h("audio", { ref: audioElRef, autoPlay: true, playsInline: true })
    );
  }

  ReactDOM.createRoot(rootEl).render(h(ErrorBoundary, null, h(App)));
})();
