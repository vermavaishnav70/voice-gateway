/* Lightweight React 18 WebRTC Voice Gateway client (zero build step). */
(function () {
  const { useState, useEffect, useRef, createElement: h } = React;

  function computeRms(analyser, buf) {
    analyser.getFloatTimeDomainData(buf);
    let sum = 0;
    for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
    return Math.sqrt(sum / buf.length);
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
    const [revealedKey, setRevealedKey] = useState(null);
    const [copied, setCopied] = useState(false);

    const [agents, setAgents] = useState([]);
    const [health, setHealth] = useState(null);
    const [selectedAgent, setSelectedAgent] = useState("echo");
    const [voiceMode, setVoiceMode] = useState("cascade");
    const [status, setStatus] = useState("idle"); // idle | connecting | connected | error
    const [errorMsg, setErrorMsg] = useState("");
    const [sessionInfo, setSessionInfo] = useState(null);
    const [messages, setMessages] = useState([]);
    const [partialUser, setPartialUser] = useState("");
    const [muted, setMuted] = useState(false);
    const [micLevel, setMicLevel] = useState(0);
    const [lastE2EMs, setLastE2EMs] = useState(null);
    const [lastInterruptMs, setLastInterruptMs] = useState(null);

    const pcRef = useRef(null);
    const streamRef = useRef(null);
    const audioElRef = useRef(null);
    const audioCtxRef = useRef(null);
    const meterRafRef = useRef(null);
    const sessionRef = useRef(null);

    async function refreshAuth() {
      try {
        const res = await fetch("/api/auth/me", { credentials: "same-origin" });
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
        const res = await fetch("/api/keys", { credentials: "same-origin" });
        if (!res.ok) {
          if (res.status === 401) {
            setUser(null);
            return;
          }
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(err.detail || "Could not load API keys");
        }
        const data = await res.json();
        setKeys(data.keys || []);
      } catch (err) {
        setKeysError(err.message || String(err));
      } finally {
        setKeysLoading(false);
      }
    }

    async function submitAuth(ev) {
      ev.preventDefault();
      setAuthError("");
      setAuthBusy(true);
      try {
        const endpoint = authMode === "signup" ? "/api/auth/signup" : "/api/auth/login";
        const res = await fetch(endpoint, {
          method: "POST",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: authEmail.trim(), password: authPassword }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || "Authentication failed");
        }
        setUser({ user_id: data.user_id, email: data.email });
        setAuthPassword("");
        setAuthError("");
      } catch (err) {
        setAuthError(err.message || String(err));
      } finally {
        setAuthBusy(false);
      }
    }

    async function handleLogout() {
      if (sessionRef.current || pcRef.current) {
        await disconnect();
      }
      try {
        await fetch("/api/auth/logout", { method: "POST", credentials: "same-origin" });
      } catch (_) {}
      setUser(null);
      setKeys([]);
      setRevealedKey(null);
      setActiveTab("console");
    }

    async function handleCreateKey(ev) {
      ev.preventDefault();
      const agentId = newKeyAgent.trim();
      if (!agentId) {
        setKeysError("Agent ID is required");
        return;
      }
      setKeysError("");
      setCopied(false);
      try {
        const res = await fetch("/api/keys", {
          method: "POST",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ agent_id: agentId, label: newKeyLabel.trim() }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || "Could not create API key");
        setRevealedKey(data);
        setNewKeyLabel("");
        await refreshKeys();
      } catch (err) {
        setKeysError(err.message || String(err));
      }
    }

    async function handleRotateKey(keyId) {
      setKeysError("");
      setCopied(false);
      try {
        const res = await fetch("/api/keys/" + encodeURIComponent(keyId) + "/rotate", {
          method: "POST",
          credentials: "same-origin",
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || "Could not rotate API key");
        setRevealedKey(data);
        await refreshKeys();
      } catch (err) {
        setKeysError(err.message || String(err));
      }
    }

    async function handleRevokeKey(keyId) {
      setKeysError("");
      try {
        const res = await fetch("/api/keys/" + encodeURIComponent(keyId), {
          method: "DELETE",
          credentials: "same-origin",
        });
        if (!res.ok) {
          const data = await res.json().catch(() => ({}));
          throw new Error(data.detail || "Could not revoke API key");
        }
        if (revealedKey && revealedKey.key_id === keyId) setRevealedKey(null);
        await refreshKeys();
      } catch (err) {
        setKeysError(err.message || String(err));
      }
    }

    async function copyRevealedKey() {
      if (!revealedKey || !revealedKey.api_key) return;
      try {
        await navigator.clipboard.writeText(revealedKey.api_key);
        setCopied(true);
        setTimeout(() => setCopied(false), 2000);
      } catch (_) {
        setKeysError("Clipboard copy blocked by browser; please select and copy manually.");
      }
    }

    async function refreshMeta() {
      try {
        const [aRes, hRes] = await Promise.all([fetch("/api/agents"), fetch("/api/health")]);
        if (aRes.ok) {
          const aData = await aRes.json();
          const list = aData.agents || [];
          setAgents(list);
          if (list.length > 0 && !list.some((a) => a.agent_id === selectedAgent)) {
            setSelectedAgent(list[0].agent_id);
          }
        }
        if (hRes.ok) setHealth(await hRes.json());
      } catch (err) {
        setErrorMsg("Failed to reach gateway: " + err.message);
      }
    }

    useEffect(() => {
      refreshAuth();
      refreshMeta();
      const timer = setInterval(refreshMeta, 5000);
      return () => clearInterval(timer);
    }, []);

    useEffect(() => {
      if (user && activeTab === "keys") {
        refreshKeys();
      }
    }, [user, activeTab]);

    async function postClientTiming(metric, valueMs) {
      const s = sessionRef.current;
      if (!s) return;
      try {
        await fetch("/api/client-timings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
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
      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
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

        function tick() {
          const micRms = computeRms(micAnalyser, micBuf);
          const remRms = computeRms(remoteAnalyser, remBuf);
          const now = performance.now();
          setMicLevel(Math.min(100, Math.round(micRms * 500)));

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

    function handleDataChannelMessage(raw) {
      let msg;
      try {
        msg = JSON.parse(raw);
      } catch {
        return;
      }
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
        setMessages((prev) => [
          ...prev,
          {
            role: "system",
            text: "Session ended (" + (msg.reason || "completed") + ").",
            id: Date.now() + Math.random(),
          },
        ]);
        // Allow brief moment for final audio drain, then release mic and peer connection.
        setTimeout(() => {
          if (sessionRef.current) disconnect();
        }, 1500);
      }
    }

    async function connect() {
      setErrorMsg("");
      setStatus("connecting");
      setMessages([]);
      setPartialUser("");

      try {
        // 1. Create gateway session (authenticated via HttpOnly console session cookie)
        const sRes = await fetch("/api/sessions", {
          method: "POST",
          credentials: "same-origin",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            agent_id: selectedAgent,
            voice_mode: voiceMode,
            client_id: "browser-" + (window.localStorage.getItem("vg_cid") || (() => {
              const id = Math.random().toString(36).slice(2, 10);
              window.localStorage.setItem("vg_cid", id);
              return id;
            })()),
          }),
        });
        if (!sRes.ok) {
          const err = await sRes.json().catch(() => ({ detail: sRes.statusText }));
          throw new Error(err.detail || "Could not create session");
        }
        const sess = await sRes.json();
        setSessionInfo(sess);
        sessionRef.current = sess;

        // 2. Capture microphone with browser echo cancellation & noise suppression
        const micStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
          video: false,
        });
        streamRef.current = micStream;

        // 3. Create WebRTC PeerConnection + data channel for live captions
        let iceServers = [{ urls: "stun:stun.l.google.com:19302" }];
        try {
          const iceRes = await fetch("/api/ice-servers");
          if (iceRes.ok) {
            const iceData = await iceRes.json();
            if (Array.isArray(iceData.ice_servers) && iceData.ice_servers.length > 0) {
              iceServers = iceData.ice_servers;
            }
          }
        } catch (_) {}
        const pc = new RTCPeerConnection({ iceServers });
        pcRef.current = pc;

        const dc = pc.createDataChannel("chat");
        dc.onmessage = (ev) => handleDataChannelMessage(ev.data);

        micStream.getTracks().forEach((track) => pc.addTrack(track, micStream));

        let pcId = null;
        let offerSent = false;
        const pendingCandidates = [];

        async function flushTrickleCandidates() {
          if (!pcId || pendingCandidates.length === 0) return;
          const batch = pendingCandidates.splice(0, pendingCandidates.length);
          try {
            await fetch("/api/offer", {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ pc_id: pcId, candidates: batch }),
            });
          } catch (_) {
            // non-fatal trickle failure
          }
        }

        pc.onicecandidate = (ev) => {
          if (!ev.candidate || !ev.candidate.candidate) return;
          if (!offerSent) return;
          pendingCandidates.push({
            candidate: ev.candidate.candidate,
            sdp_mid: ev.candidate.sdpMid || "0",
            sdp_mline_index: ev.candidate.sdpMLineIndex ?? 0,
          });
          flushTrickleCandidates();
        };

        pc.ontrack = (ev) => {
          const remoteStream = ev.streams[0] || new MediaStream([ev.track]);
          if (audioElRef.current) {
            audioElRef.current.srcObject = remoteStream;
            audioElRef.current.play().catch(() => {});
          }
          startAudioMeters(micStream, remoteStream);
        };

        const handleConnState = () => {
          const cState = pc.connectionState;
          const iState = pc.iceConnectionState;
          if (cState === "connected" || iState === "connected" || iState === "completed") {
            setStatus("connected");
          } else if (cState === "failed" || iState === "failed") {
            setErrorMsg(
              "WebRTC media failed to connect (ICE failed). Check network/TURN settings."
            );
            setStatus("error");
          } else if (cState === "closed" || cState === "disconnected") {
            if (pcRef.current === pc) {
              disconnect();
            } else {
              setStatus((prev) => (prev === "error" ? "error" : "idle"));
            }
          }
        };
        pc.onconnectionstatechange = handleConnState;
        pc.oniceconnectionstatechange = handleConnState;

        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);

        // Wait briefly for initial ICE + TURN relay gathering; late candidates trickle via PATCH
        await new Promise((resolve) => {
          if (pc.iceGatheringState === "complete") return resolve();
          const timeout = setTimeout(resolve, 2500);
          pc.onicegatheringstatechange = () => {
            if (pc.iceGatheringState === "complete") {
              clearTimeout(timeout);
              resolve();
            }
          };
        });

        offerSent = true;
        const offerRes = await fetch("/api/offer", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Session-Token": sess.session_token,
          },
          body: JSON.stringify({
            sdp: pc.localDescription.sdp,
            type: pc.localDescription.type,
            session_id: sess.session_id,
          }),
        });
        if (!offerRes.ok) {
          const err = await offerRes.json().catch(() => ({ detail: offerRes.statusText }));
          throw new Error(err.detail || "WebRTC offer failed");
        }
        const answer = await offerRes.json();
        pcId = answer.pc_id || null;
        await pc.setRemoteDescription(new RTCSessionDescription({ sdp: answer.sdp, type: answer.type }));
        await flushTrickleCandidates();
        handleConnState();
      } catch (err) {
        setErrorMsg(err.message || String(err));
        setStatus("error");
        await disconnect();
      }
    }

    async function disconnect() {
      if (meterRafRef.current) cancelAnimationFrame(meterRafRef.current);
      if (audioCtxRef.current) {
        try {
          await audioCtxRef.current.close();
        } catch (_) {}
        audioCtxRef.current = null;
      }
      if (pcRef.current) {
        pcRef.current.close();
        pcRef.current = null;
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      const s = sessionRef.current;
      sessionRef.current = null;
      if (s) {
        try {
          await fetch("/api/sessions/" + s.session_id, {
            method: "DELETE",
            headers: { "X-Session-Token": s.session_token },
          });
        } catch (_) {}
      }
      setSessionInfo(null);
      setMuted(false);
      setMicLevel(0);
      setStatus((prev) => (prev === "error" ? "error" : "idle"));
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
    const statusLabel = { idle: "Idle", connecting: "Connecting", connected: "Live", error: "Error" }[status];
    const activeSessions = health ? health.active_sessions + " / " + health.max_concurrent_sessions : null;
    const authStoreLabel = health && health.auth ? health.auth.store : "memory";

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
          ),
          h(
            "div",
            { className: "rail-right", style: { marginLeft: "auto" } },
            h("a", { className: "rail-link", href: "/loopback" }, "Loopback test")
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
              authError && h("div", { className: "error", role: "alert" }, authError),
              h(
                "button",
                { className: "btn-accent", type: "submit", disabled: authBusy },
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

      // fixed top rail: brand, nav tabs, live selects, user & status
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
              onClick: () => setActiveTab("console"),
            },
            "Console"
          ),
          h(
            "button",
            {
              type: "button",
              className: "nav-tab" + (activeTab === "keys" ? " active" : ""),
              onClick: () => setActiveTab("keys"),
            },
            "API Keys"
          )
        ),
        activeTab === "console"
          ? h(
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
                    : h("option", { value: "echo" }, "echo")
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
                  (!health || (health.voice_modes && health.voice_modes.available.includes("s2s"))) &&
                    h("option", { value: "s2s" }, "Speech-to-speech (Gemini Live)")
                )
              )
            )
          : h("div", { className: "rail-fields" }),
        h(
          "div",
          { className: "rail-right" },
          h("a", { className: "rail-link", href: "/loopback" }, "Loopback test"),
          h(
            "span",
            { className: "badge", "aria-live": "polite" },
            h("span", { className: "dot " + (isLive ? "live" : status === "error" ? "error" : "") }),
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
                h("h2", null, "Create agent API key"),
                h(
                  "span",
                  { className: "badge" },
                  "Storage: " + (authStoreLabel === "postgres" ? "Postgres" : "In-memory")
                )
              ),
              h(
                "p",
                { className: "keys-sub" },
                "Keys are scoped to one agent_id and authenticate both WebSocket agents (/ws/agent) and POST /api/sessions. Only SHA-256 hashes are stored."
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
                    placeholder: "interview",
                    value: newKeyAgent,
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
                    placeholder: "e.g. prod-interview-panel",
                    value: newKeyLabel,
                    onChange: (e) => setNewKeyLabel(e.target.value),
                  })
                ),
                h("button", { type: "submit", className: "btn-accent" }, "Create key")
              ),
              keysError && h("div", { className: "error", role: "alert" }, keysError),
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
                      "New API key for " + revealedKey.agent_id + " — copy now (shown once)"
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
                    "Use header Authorization: Bearer <key> on /ws/agent and POST /api/sessions."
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
                  { type: "button", className: "btn-sm", onClick: refreshKeys, disabled: keysLoading },
                  keysLoading ? "Refreshing..." : "Refresh"
                )
              ),
              keys.length === 0
                ? h(
                    "p",
                    { className: "empty" },
                    keysLoading
                      ? "Loading keys..."
                      : "No keys yet. Create an API key above to connect an agent or call POST /api/sessions."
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
                        keys.map((k) =>
                          h(
                            "tr",
                            { key: k.key_id },
                            h("td", { className: "mono-cell" }, k.agent_id),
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
                                { className: "status-pill " + (k.revoked ? "revoked" : "active") },
                                k.revoked ? "Revoked" : "Active"
                              )
                            ),
                            h(
                              "td",
                              null,
                              h(
                                "div",
                                { className: "key-actions" },
                                h(
                                  "button",
                                  {
                                    type: "button",
                                    className: "btn-sm",
                                    disabled: k.revoked,
                                    onClick: () => handleRotateKey(k.key_id),
                                  },
                                  "Rotate"
                                ),
                                h(
                                  "button",
                                  {
                                    type: "button",
                                    className: "btn-sm danger",
                                    disabled: k.revoked,
                                    onClick: () => handleRevokeKey(k.key_id),
                                  },
                                  "Revoke"
                                )
                              )
                            )
                          )
                        )
                      )
                    )
                  )
            )
          )
        : h(
            "main",
            { className: "stage" },

        // one primary control with the real state, mic level inside it
        h(
          "section",
          { className: "console", "aria-label": "Session control" },
          h("div", { className: "console-label" }, "Session"),
          h(
            "button",
            {
              className: "primary " + status,
              onClick: isLive || busy ? disconnect : connect,
            },
            h("span", { className: "primary-state" }, statusLabel),
            h(
              "span",
              { className: "primary-action" },
              isLive ? "End session" : busy ? "Cancel connecting" : "Start voice session"
            )
          ),
          h(
            "div",
            { className: "mic" + (muted ? " muted" : "") },
            h(
              "div",
              { className: "mic-head" },
              h("span", { className: "mic-label", id: "mic-label" }, muted ? "Mic level (muted)" : "Mic level"),
              h("span", { className: "mic-value" }, isLive ? micLevel + "%" : "—")
            ),
            h(
              "div",
              {
                className: "meter",
                role: "meter",
                "aria-labelledby": "mic-label",
                "aria-valuemin": 0,
                "aria-valuemax": 100,
                "aria-valuenow": isLive ? micLevel : 0,
              },
              h("div", { className: "meter-fill", style: { width: (isLive ? micLevel : 0) + "%" } })
            )
          ),
          isLive &&
            h("button", { className: "ghost", onClick: toggleMute }, muted ? "Unmute mic" : "Mute mic"),
          errorMsg &&
            h("div", { className: "error", role: "alert" }, "Error: " + errorMsg),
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
                      (health.voice_modes && health.voice_modes.s2s_model) || "models/gemini-3.8-live"
                    )
                  )
                : [
                    h(
                      "div",
                      { key: "stt", className: "kv" },
                      h("span", null, "STT"),
                      h("span", null, health.stt.provider + " · " + health.stt.model)
                    ),
                    h(
                      "div",
                      { key: "tts", className: "kv" },
                      h("span", null, "TTS"),
                      h("span", null, health.tts.provider + " · " + health.tts.model)
                    ),
                  ],
              h(
                "div",
                { className: "kv" },
                h("span", null, "Barge-in"),
                h("span", null, health.interruption_strategy)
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
            { className: "transcript", "aria-live": "polite", "aria-label": "Transcript" },
            messages.length === 0 && !partialUser
              ? h(
                  "p",
                  { className: "empty" },
                  "The transcript appears here. Start a session, then speak into your microphone."
                )
              : null,
            messages.map((m) =>
              h(
                "div",
                { key: m.id, className: "msg " + m.role },
                h("div", { className: "meta" }, m.role),
                m.text
              )
            ),
            partialUser &&
              h(
                "div",
                { className: "partial" },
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
            sessionInfo ? sessionInfo.session_id.slice(0, 8) : "—"
          )
        )
      ),

      h("audio", { ref: audioElRef, autoPlay: true, playsInline: true })
    );
  }

  ReactDOM.createRoot(document.getElementById("root")).render(h(App));
})();
