/* Voice Gateway Developer Homepage interactions (strict CSP, zero inline scripts). */
(function () {
  "use strict";

  /* Forward OAuth implicit callback hashes to /console if Supabase redirects to /. */
  if (
    window.location.hash &&
    window.location.hash.indexOf("access_token=") !== -1
  ) {
    window.location.replace("/console" + window.location.hash);
    return;
  }

  /* --- 1. Mobile Navigation Drawer --- */
  const menuBtn = document.getElementById("mobile-menu-btn");
  const mobileDrawer = document.getElementById("mobile-drawer");

  function setDrawerOpen(open) {
    if (!menuBtn || !mobileDrawer) return;
    mobileDrawer.hidden = !open;
    menuBtn.setAttribute("aria-expanded", String(open));
    menuBtn.setAttribute(
      "aria-label",
      open ? "Close navigation menu" : "Open navigation menu"
    );
  }

  if (menuBtn) {
    menuBtn.addEventListener("click", () => {
      setDrawerOpen(mobileDrawer.hidden);
    });
  }

  document.querySelectorAll("[data-close-drawer]").forEach((el) => {
    el.addEventListener("click", () => setDrawerOpen(false));
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && mobileDrawer && !mobileDrawer.hidden) {
      setDrawerOpen(false);
      if (menuBtn) menuBtn.focus();
    }
  });

  /* --- 2. Interactive Architecture Inspector --- */
  const archDetails = {
    browser: {
      title: "Browser WebRTC — Encrypted Media Edge",
      desc: "Streams 48kHz Opus mic audio over ICE/DTLS and receives low-jitter synthesized speech. User barge-in immediately halts local audio playback.",
      frame: `{
  "transport": "webrtc",
  "codec": "opus/48000/2",
  "ice_state": "connected",
  "barge_in_abort_ms": 42
}`,
    },
    gateway: {
      title: "Voice Gateway — Audio & Turn Control",
      desc: "Terminates WebRTC media at the edge, detects end-of-turn with SmartTurn, enforces guardrails, and multiplexes versioned v1 text events to your agent over a single outbound WebSocket.",
      frame: `{
  "v": 1,
  "type": "transcript.final",
  "agent_id": "support",
  "session_id": "sess_01j9v8k",
  "turn_id": "turn_04",
  "seq": 3,
  "text": "Where is order 4821?"
}`,
    },
    agent: {
      title: "Your Text Agent — Pure Reasoning Over /ws/agent",
      desc: "Subscribes to finalized text transcripts and streams plain-text speak chunks back. Keeps your LLM routing, tools, and memory completely decoupled from audio.",
      frame: `{
  "v": 1,
  "type": "speak",
  "agent_id": "support",
  "session_id": "sess_01j9v8k",
  "turn_id": "turn_04",
  "seq": 1,
  "text": "Order 4821 is out for delivery tomorrow.",
  "final": true
}`,
    },
  };

  const archNodes = Array.from(document.querySelectorAll(".arch-node"));
  const inspectorTitle = document.getElementById("inspector-title");
  const inspectorDesc = document.getElementById("inspector-desc");
  const inspectorFrame = document.getElementById("inspector-frame");
  const trackWebrtc = document.getElementById("track-webrtc");
  const trackWs = document.getElementById("track-ws");
  const traceBtn = document.getElementById("simulate-trace-btn");

  function selectArchNode(key) {
    const info = archDetails[key];
    if (!info) return;
    archNodes.forEach((node) => {
      node.setAttribute("aria-pressed", String(node.dataset.node === key));
    });
    if (inspectorTitle) inspectorTitle.textContent = info.title;
    if (inspectorDesc) inspectorDesc.textContent = info.desc;
    if (inspectorFrame) inspectorFrame.textContent = info.frame;
  }

  archNodes.forEach((node) => {
    node.addEventListener("click", () => selectArchNode(node.dataset.node));
  });

  let traceTimers = [];
  function clearTraceTimers() {
    traceTimers.forEach((id) => clearTimeout(id));
    traceTimers = [];
    archNodes.forEach((n) => n.classList.remove("is-active-hop"));
    if (trackWebrtc) trackWebrtc.classList.remove("is-active");
    if (trackWs) trackWs.classList.remove("is-active");
  }

  if (traceBtn) {
    traceBtn.addEventListener("click", () => {
      clearTraceTimers();
      traceBtn.disabled = true;

      const sequence = [
        { delay: 0, node: "browser", track: trackWebrtc },
        { delay: 650, node: "gateway", track: trackWs },
        { delay: 1300, node: "agent", track: trackWs },
        { delay: 1950, node: "gateway", track: trackWebrtc },
        { delay: 2550, node: null, track: null },
      ];

      sequence.forEach((step) => {
        const id = setTimeout(() => {
          archNodes.forEach((n) => n.classList.remove("is-active-hop"));
          if (trackWebrtc) trackWebrtc.classList.remove("is-active");
          if (trackWs) trackWs.classList.remove("is-active");

          if (step.node) {
            const target = archNodes.find((n) => n.dataset.node === step.node);
            if (target) target.classList.add("is-active-hop");
            if (step.track) step.track.classList.add("is-active");
            selectArchNode(step.node);
          } else {
            traceBtn.disabled = false;
          }
        }, step.delay);
        traceTimers.push(id);
      });
    });
  }

  /* --- 3. Code Preview Tabs & Copy --- */
  const tabButtons = Array.from(document.querySelectorAll('[role="tab"]'));
  const rawCodeByTab = {
    "tab-python": `import asyncio
from collections.abc import AsyncIterator
from typing import ClassVar

from voice_gateway.contract.events import TranscriptFinal
from voice_gateway.sdk import AgentClient, AgentHandler, TurnContext


class SupportAgent(AgentHandler):
    agent_id: ClassVar[str] = "support"

    async def on_turn(
        self, ctx: TurnContext, event: TranscriptFinal
    ) -> AsyncIterator[str]:
        # Stream plain text from your existing LLM or tool pipeline
        async for chunk in my_text_agent.stream(
            session_id=ctx.session_id,
            prompt=event.text,
        ):
            if ctx.cancelled.is_set():
                return
            yield chunk


async def main() -> None:
    client = AgentClient(
        gateway_url="wss://gateway.example.com/ws/agent",
        api_key="vgk_support_...",
        handler=SupportAgent(),
    )
    await client.run_forever()


asyncio.run(main())`,
    "tab-json": `// 1. Gateway -> Agent over /ws/agent (SmartTurn finalized)
{
  "v": 1,
  "type": "transcript.final",
  "agent_id": "support",
  "session_id": "sess_01j9v8k",
  "turn_id": "turn_04",
  "seq": 3,
  "text": "Where is order 4821?"
}

// 2. Agent -> Gateway (streaming speak chunks)
{
  "v": 1,
  "type": "speak",
  "agent_id": "support",
  "session_id": "sess_01j9v8k",
  "turn_id": "turn_04",
  "seq": 1,
  "text": "Order 4821 left the hub this morning ",
  "final": false
}

{
  "v": 1,
  "type": "speak",
  "agent_id": "support",
  "session_id": "sess_01j9v8k",
  "turn_id": "turn_04",
  "seq": 2,
  "text": "and is scheduled for delivery tomorrow.",
  "final": true
}`,
  };

  let activeTabId = "tab-python";

  function activateTab(tab) {
    activeTabId = tab.id;
    tabButtons.forEach((btn) => {
      const isSelected = btn === tab;
      btn.setAttribute("aria-selected", String(isSelected));
      const panelId = btn.getAttribute("aria-controls");
      const panel = panelId ? document.getElementById(panelId) : null;
      if (panel) panel.hidden = !isSelected;
    });
  }

  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const nextIdx =
          (idx + (e.key === "ArrowRight" ? 1 : -1) + tabButtons.length) %
          tabButtons.length;
        tabButtons[nextIdx].focus();
        activateTab(tabButtons[nextIdx]);
      }
    });
  });

  async function copyTextWithFeedback(text, btn, labelEl) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      }
    } catch (_) {
      /* Clipboard API may be blocked in restricted contexts; still show UI feedback */
    }
    btn.classList.add("is-copied");
    const original = labelEl ? labelEl.textContent : btn.textContent;
    if (labelEl) {
      labelEl.textContent = "Copied";
    } else {
      btn.textContent = "Copied";
    }
    setTimeout(() => {
      btn.classList.remove("is-copied");
      if (labelEl) {
        labelEl.textContent = original;
      } else {
        btn.textContent = original;
      }
    }, 1600);
  }

  const copyCodeBtn = document.getElementById("copy-code-btn");
  const copyCodeLabel = document.getElementById("copy-code-label");
  if (copyCodeBtn) {
    copyCodeBtn.addEventListener("click", () => {
      copyTextWithFeedback(
        rawCodeByTab[activeTabId] || "",
        copyCodeBtn,
        copyCodeLabel
      );
    });
  }

  const copyInstallBtn = document.getElementById("copy-install-btn");
  if (copyInstallBtn) {
    copyInstallBtn.addEventListener("click", () => {
      copyTextWithFeedback(
        "uv run python scripts/run_gateway.py",
        copyInstallBtn,
        null
      );
    });
  }

  /* --- 4. Native Docs Dialog Management --- */
  const docsDialog = document.getElementById("docs-dialog");
  let lastTrigger = null;

  function openModal(dialog, trigger) {
    if (!dialog) return;
    lastTrigger = trigger || document.activeElement;
    if (!dialog.open) {
      dialog.showModal();
      const closeBtn = dialog.querySelector("[data-close-dialog]");
      if (closeBtn) closeBtn.focus();
    }
  }

  function closeModal(dialog) {
    if (!dialog || !dialog.open) return;
    dialog.close();
    if (lastTrigger && document.contains(lastTrigger)) {
      lastTrigger.focus();
    }
  }

  document.querySelectorAll("[data-open-docs]").forEach((btn) => {
    btn.addEventListener("click", () => openModal(docsDialog, btn));
  });

  document.querySelectorAll("[data-close-dialog]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const dlg = btn.closest("dialog");
      closeModal(dlg);
    });
  });

  if (docsDialog) {
    docsDialog.addEventListener("click", (e) => {
      if (e.target === docsDialog) closeModal(docsDialog);
    });
    docsDialog.addEventListener("cancel", () => {
      if (lastTrigger && document.contains(lastTrigger)) {
        setTimeout(() => lastTrigger.focus(), 0);
      }
    });
  }
})();
