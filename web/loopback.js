/* Bare WebRTC Audio Loopback client (Gate 1, strict CSP compliant). */
(function () {
  "use strict";

  const startBtn = document.getElementById("startBtn");
  const stopBtn = document.getElementById("stopBtn");
  const statusEl = document.getElementById("status");
  const statusDot = document.getElementById("statusDot");
  const errorBanner = document.getElementById("errorBanner");
  const authPrompt = document.getElementById("authPrompt");
  const authPromptText = document.getElementById("authPromptText");
  const audioEl = document.getElementById("remoteAudio");

  if (!startBtn || !stopBtn || !statusEl || !audioEl) {
    return;
  }

  let pc = null;
  let dc = null;
  let stream = null;
  let pingTimer = null;
  let disconnectDebounceTimer = null;
  let connectAttempt = 0;
  let activeAbortController = null;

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
    }
    if (data && typeof data.message === "string" && data.message.trim()) {
      return data.message.trim();
    }
    return fallback || "Request failed";
  }

  function setStatus(label, stateClass) {
    statusEl.textContent = label;
    if (statusDot) {
      statusDot.className = "dot" + (stateClass ? " " + stateClass : "");
    }
  }

  function showError(msg) {
    if (!errorBanner) return;
    if (msg) {
      errorBanner.textContent = msg;
      errorBanner.classList.remove("hidden");
    } else {
      errorBanner.textContent = "";
      errorBanner.classList.add("hidden");
    }
  }

  function showAuthPrompt(visible, message) {
    if (!authPrompt) return;
    if (visible) {
      if (authPromptText && message) {
        authPromptText.textContent = message;
      }
      authPrompt.classList.remove("hidden");
    } else {
      authPrompt.classList.add("hidden");
    }
  }

  function detachPcHandlers(peer) {
    if (!peer) return;
    peer.onicecandidate = null;
    peer.ontrack = null;
    peer.onconnectionstatechange = null;
    peer.oniceconnectionstatechange = null;
    peer.onicegatheringstatechange = null;
    peer.ondatachannel = null;
  }

  function clearTimers() {
    if (pingTimer !== null) {
      clearInterval(pingTimer);
      pingTimer = null;
    }
    if (disconnectDebounceTimer !== null) {
      clearTimeout(disconnectDebounceTimer);
      disconnectDebounceTimer = null;
    }
  }

  function cleanupLocal(localStream, localPc, localDc) {
    if (localDc) {
      localDc.onopen = null;
      localDc.onclose = null;
      localDc.onmessage = null;
      localDc.onerror = null;
      try {
        localDc.close();
      } catch (_) {}
      if (dc === localDc) dc = null;
    }
    if (localPc) {
      detachPcHandlers(localPc);
      try {
        localPc.close();
      } catch (_) {}
      if (pc === localPc) pc = null;
    }
    if (localStream) {
      localStream.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch (_) {}
      });
      if (stream === localStream) stream = null;
    }
  }

  function stop(options) {
    const opts = options || {};
    const preserveError = Boolean(opts.preserveError);
    const errorText = opts.errorText || "";
    const silent = Boolean(opts.silent);

    connectAttempt += 1;
    if (activeAbortController) {
      try {
        activeAbortController.abort();
      } catch (_) {}
      activeAbortController = null;
    }

    clearTimers();

    const currentDc = dc;
    dc = null;
    if (currentDc) {
      currentDc.onopen = null;
      currentDc.onclose = null;
      currentDc.onmessage = null;
      currentDc.onerror = null;
      try {
        currentDc.close();
      } catch (_) {}
    }

    const currentPc = pc;
    pc = null;
    if (currentPc) {
      detachPcHandlers(currentPc);
      try {
        currentPc.close();
      } catch (_) {}
    }

    try {
      audioEl.pause();
      audioEl.srcObject = null;
    } catch (_) {}

    const currentStream = stream;
    stream = null;
    if (currentStream) {
      currentStream.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch (_) {}
      });
    }

    if (silent) return;

    startBtn.disabled = false;
    startBtn.setAttribute("aria-busy", "false");
    stopBtn.disabled = true;

    if (preserveError) {
      setStatus("Error", "error");
      if (errorText) {
        showError(errorText);
      }
    } else {
      setStatus("Idle", "");
      showError("");
    }
  }

  async function checkAuthStatus() {
    try {
      const res = await fetch("/api/auth/me", { credentials: "same-origin" });
      if (res.status === 401) {
        showAuthPrompt(true, "Sign in to the console before starting an audio loopback session.");
        return;
      }
      if (res.ok) {
        const data = await res.json().catch(() => ({}));
        if (data.authenticated) {
          showAuthPrompt(false);
        } else {
          showAuthPrompt(true, "Sign in to the console before starting an audio loopback session.");
        }
      }
    } catch (_) {
      // Ignore transient check errors; start() will surface errors if clicked
    }
  }

  function makeAuthError(message) {
    const err = new Error(message || "Authentication required. Please sign in at the console.");
    err.isAuthError = true;
    return err;
  }

  async function start() {
    const myAttempt = ++connectAttempt;
    if (activeAbortController) {
      try {
        activeAbortController.abort();
      } catch (_) {}
    }
    const abortCtrl = new AbortController();
    activeAbortController = abortCtrl;
    const signal = abortCtrl.signal;

    const isStale = () => myAttempt !== connectAttempt || signal.aborted;

    showError("");
    setStatus("Connecting", "");
    startBtn.disabled = true;
    startBtn.setAttribute("aria-busy", "true");
    stopBtn.disabled = false;

    let localStream = null;
    let localPc = null;
    let localDc = null;

    try {
      // 1. Fetch ICE servers first (also validates console auth before requesting mic)
      let iceServers = [{ urls: "stun:stun.l.google.com:19302" }];
      const iceRes = await fetch("/api/ice-servers", {
        credentials: "same-origin",
        signal,
      });
      if (isStale()) return;
      if (iceRes.status === 401) {
        throw makeAuthError("Sign in required to access loopback audio.");
      }
      if (iceRes.ok) {
        const iceData = await iceRes.json().catch(() => ({}));
        if (isStale()) return;
        if (Array.isArray(iceData.ice_servers) && iceData.ice_servers.length > 0) {
          iceServers = iceData.ice_servers;
        }
      }

      // 2. Capture microphone
      localStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });
      if (isStale()) {
        cleanupLocal(localStream, null, null);
        return;
      }
      stream = localStream;

      // 3. Create PeerConnection + DataChannel for "ping" heartbeats
      localPc = new RTCPeerConnection({ iceServers });
      pc = localPc;

      localDc = localPc.createDataChannel("chat");
      dc = localDc;

      localDc.onopen = () => {
        if (dc !== localDc || isStale()) return;
        if (pingTimer !== null) clearInterval(pingTimer);
        pingTimer = setInterval(() => {
          if (dc !== localDc || localDc.readyState !== "open") return;
          try {
            localDc.send("ping");
          } catch (_) {}
        }, 1000);
      };

      localDc.onclose = () => {
        if (dc === localDc && pingTimer !== null) {
          clearInterval(pingTimer);
          pingTimer = null;
        }
      };

      let pcId = null;
      let offerSent = false;
      const pendingCandidates = [];
      let endOfCandidatesPending = false;
      let endOfCandidatesSent = false;
      let flushing = false;

      async function flushTrickle() {
        if (flushing || !pcId || isStale()) return;
        flushing = true;
        try {
          while (pendingCandidates.length > 0 && !isStale()) {
            const batch = pendingCandidates.splice(0, 64);
            const patchRes = await fetch("/api/loopback/offer", {
              method: "PATCH",
              credentials: "same-origin",
              signal,
              headers: {
                "Content-Type": "application/json",
                "X-Requested-With": "fetch",
              },
              body: JSON.stringify({ pc_id: pcId, candidates: batch }),
            });
            if (patchRes.status === 401 && !isStale()) {
              showAuthPrompt(true, "Your session expired. Sign in at the console to continue.");
              stop({ preserveError: true, errorText: "Sign in required (session expired)." });
              return;
            }
          }
          if (endOfCandidatesPending && !endOfCandidatesSent && !isStale()) {
            endOfCandidatesPending = false;
            endOfCandidatesSent = true;
            try {
              await fetch("/api/loopback/offer", {
                method: "PATCH",
                credentials: "same-origin",
                signal,
                headers: {
                  "Content-Type": "application/json",
                  "X-Requested-With": "fetch",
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
          // Non-fatal trickle error
        } finally {
          flushing = false;
        }
      }

      localPc.onicecandidate = (ev) => {
        if (!offerSent || isStale()) return;
        if (!ev.candidate || !ev.candidate.candidate) {
          if (!endOfCandidatesSent) {
            endOfCandidatesPending = true;
            flushTrickle();
          }
          return;
        }
        pendingCandidates.push({
          candidate: ev.candidate.candidate,
          sdp_mid: ev.candidate.sdpMid || "0",
          sdp_mline_index: ev.candidate.sdpMLineIndex ?? 0,
        });
        flushTrickle();
      };

      const updateState = () => {
        if (pc !== localPc) return;
        const cState = localPc.connectionState;
        const iState = localPc.iceConnectionState;

        if (cState === "connected" || iState === "connected" || iState === "completed") {
          if (disconnectDebounceTimer !== null) {
            clearTimeout(disconnectDebounceTimer);
            disconnectDebounceTimer = null;
          }
          showAuthPrompt(false);
          showError("");
          setStatus("Connected", "live");
          startBtn.setAttribute("aria-busy", "false");
          stopBtn.disabled = false;
        } else if (cState === "failed" || iState === "failed") {
          stop({
            preserveError: true,
            errorText: "WebRTC media failed to connect (ICE failed). Check network/TURN settings.",
          });
        } else if (cState === "disconnected" || iState === "disconnected") {
          if (disconnectDebounceTimer === null) {
            disconnectDebounceTimer = setTimeout(() => {
              disconnectDebounceTimer = null;
              if (pc !== localPc) return;
              const cs = localPc.connectionState;
              const is = localPc.iceConnectionState;
              if (cs === "disconnected" || is === "disconnected" || cs === "failed" || is === "failed") {
                stop({
                  preserveError: true,
                  errorText: "WebRTC loopback connection lost.",
                });
              }
            }, 5000);
          }
        } else if (cState === "closed") {
          if (pc === localPc) {
            stop();
          }
        }
      };

      localPc.onconnectionstatechange = updateState;
      localPc.oniceconnectionstatechange = updateState;

      localStream.getTracks().forEach((t) => localPc.addTrack(t, localStream));
      localPc.ontrack = (ev) => {
        if (pc !== localPc || isStale()) return;
        audioEl.srcObject = ev.streams[0] || new MediaStream([ev.track]);
        audioEl.play().catch(() => {});
      };

      const offer = await localPc.createOffer();
      if (isStale()) {
        cleanupLocal(localStream, localPc, localDc);
        return;
      }
      await localPc.setLocalDescription(offer);
      if (isStale()) {
        cleanupLocal(localStream, localPc, localDc);
        return;
      }

      await new Promise((resolve) => {
        if (localPc.iceGatheringState === "complete" || isStale()) return resolve();
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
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
        cleanupLocal(localStream, localPc, localDc);
        return;
      }

      offerSent = true;
      const res = await fetch("/api/loopback/offer", {
        method: "POST",
        credentials: "same-origin",
        signal,
        headers: {
          "Content-Type": "application/json",
          "X-Requested-With": "fetch",
        },
        body: JSON.stringify({
          sdp: localPc.localDescription.sdp,
          type: localPc.localDescription.type,
        }),
      });
      if (isStale()) {
        cleanupLocal(localStream, localPc, localDc);
        return;
      }
      if (res.status === 401) {
        throw makeAuthError("Sign in required to start a loopback session.");
      }
      const ans = await res.json().catch(() => ({}));
      if (isStale()) {
        cleanupLocal(localStream, localPc, localDc);
        return;
      }
      if (!res.ok) {
        throw new Error(formatApiError(ans, "Loopback offer failed (" + res.status + ")"));
      }

      pcId = ans.pc_id || null;
      await localPc.setRemoteDescription(
        new RTCSessionDescription({ sdp: ans.sdp, type: ans.type })
      );
      if (isStale()) {
        cleanupLocal(localStream, localPc, localDc);
        return;
      }

      await flushTrickle();
      if (isStale()) {
        cleanupLocal(localStream, localPc, localDc);
        return;
      }

      showAuthPrompt(false);
      stopBtn.disabled = false;
      updateState();
    } catch (err) {
      if (isStale() || (err && err.name === "AbortError")) {
        cleanupLocal(localStream, localPc, localDc);
        return;
      }
      if (err && err.isAuthError) {
        showAuthPrompt(true, err.message);
      }
      stop({
        preserveError: true,
        errorText: err && err.message ? err.message : String(err),
      });
    }
  }

  startBtn.addEventListener("click", start);
  stopBtn.addEventListener("click", () => stop());
  window.addEventListener("pagehide", () => stop({ silent: true }));
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !pc) {
      checkAuthStatus();
    }
  });

  checkAuthStatus();
})();
