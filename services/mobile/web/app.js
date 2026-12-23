(() => {
  const messages = document.getElementById("messages");
  const form = document.getElementById("composer");
  const input = document.getElementById("input");
  const sendBtn = document.getElementById("sendBtn");
  const statusEl = document.getElementById("status");
  const clearBtn = document.getElementById("clearBtn");
  const chips = document.getElementById("chips");
  const STORE_KEY = "skyfree-mobile-history-v1";
  let busy = false;

  function setStatus(text, ok = true) {
    statusEl.innerHTML = `<span class="dot ${ok ? "" : "off"}"></span>${text}`;
  }

  function addBubble(role, text, meta) {
    const el = document.createElement("div");
    el.className = `bubble ${role}`;
    el.textContent = text;
    if (meta) {
      const m = document.createElement("span");
      m.className = "meta";
      m.textContent = meta;
      el.appendChild(m);
    }
    messages.appendChild(el);
    messages.scrollTop = messages.scrollHeight;
    return el;
  }

  function addTyping() {
    const el = document.createElement("div");
    el.className = "bubble assistant";
    el.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';
    messages.appendChild(el);
    messages.scrollTop = messages.scrollHeight;
    return el;
  }

  function loadHistory() {
    try {
      const items = JSON.parse(localStorage.getItem(STORE_KEY) || "[]");
      if (Array.isArray(items) && items.length) {
        messages.innerHTML = "";
        for (const item of items.slice(-40)) {
          addBubble(item.role === "user" ? "user" : "assistant", item.text, item.meta);
        }
      }
    } catch (_) { /* ignore broken local history */ }
  }

  function saveHistory(role, text, meta) {
    try {
      const items = JSON.parse(localStorage.getItem(STORE_KEY) || "[]");
      items.push({ role, text, meta: meta || "" });
      localStorage.setItem(STORE_KEY, JSON.stringify(items.slice(-40)));
    } catch (_) { /* ignore quota errors */ }
  }

  async function send(text) {
    const message = (text || "").trim();
    if (!message || busy) return;
    busy = true;
    sendBtn.disabled = true;
    input.value = "";
    input.style.height = "auto";
    addBubble("user", message);
    saveHistory("user", message, "");
    const typing = addTyping();
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, session: "android" }),
      });
      const data = await resp.json().catch(() => ({}));
      typing.remove();
      if (!resp.ok || data.ok === false) {
        const err = data.error || `请求失败（HTTP ${resp.status}）`;
        addBubble("error", `出错了：${err}`);
        return;
      }
      const model = data.model ? `模型：${data.model}` : "";
      addBubble("assistant", data.reply || "（空回复）", model);
      saveHistory("assistant", data.reply || "", model);
      if (data.errors && data.errors.length && data.model === "canned") {
        setStatus("本地服务在线 · 已使用离线回复", true);
      } else {
        setStatus("本地服务在线", true);
      }
    } catch (err) {
      typing.remove();
      addBubble("error", `连不上本地服务：${err.message || err}`);
      setStatus("本地服务离线", false);
    } finally {
      busy = false;
      sendBtn.disabled = false;
      input.focus();
    }
  }

  async function checkHealth() {
    try {
      const resp = await fetch("/api/health", { cache: "no-store" });
      const data = await resp.json();
      const fim = data.fim && data.fim.checkpoint_ready ? " · FIM 已就绪" : "";
      setStatus(`本地服务在线${fim}`, true);
    } catch (_) {
      setStatus("本地服务离线", false);
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    send(input.value);
  });

  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 120) + "px";
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      send(input.value);
    }
  });

  chips.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-prompt]");
    if (btn) send(btn.dataset.prompt);
  });

  clearBtn.addEventListener("click", () => {
    localStorage.removeItem(STORE_KEY);
    messages.innerHTML = "";
    addBubble("assistant", "对话已清空。有什么可以帮你？");
  });

  loadHistory();
  checkHealth();
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => navigator.serviceWorker.register("/sw.js").catch(() => {}));
  }
})();