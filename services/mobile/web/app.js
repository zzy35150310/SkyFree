(() => {
  const messages = document.getElementById("messages");
  const form = document.getElementById("composer");
  const input = document.getElementById("input");
  const sendBtn = document.getElementById("sendBtn");
  const statusEl = document.getElementById("status");
  const clearBtn = document.getElementById("clearBtn");
  const chips = document.getElementById("chips");
  const serverBtn = document.getElementById("serverBtn");
  const serverPanel = document.getElementById("serverPanel");
  const serverInput = document.getElementById("serverInput");
  const saveServerBtn = document.getElementById("saveServerBtn");
  const cancelServerBtn = document.getElementById("cancelServerBtn");
  const serverHint = document.getElementById("serverHint");
  const STORE_KEY = "skyfree-mobile-history-v1";
  const SERVER_KEY = "skyfree-api-base-v1";
  const isNative = Boolean(
    window.Capacitor &&
    (typeof window.Capacitor.isNativePlatform === "function"
      ? window.Capacitor.isNativePlatform()
      : ["android", "ios"].includes(window.Capacitor.getPlatform && window.Capacitor.getPlatform()))
  );
  let apiBase = (localStorage.getItem(SERVER_KEY) || "").trim().replace(/\/+$/, "");
  let busy = false;

  function normalizeBase(raw) {
    let value = (raw || "").trim();
    if (!value) return "";
    if (!/^https?:\/\//i.test(value)) value = "http://" + value;
    try {
      const u = new URL(value);
      if (!u.hostname) return "";
      return u.origin;
    } catch (_) {
      return "";
    }
  }

  function apiUrl(path) {
    return apiBase ? apiBase + path : path;
  }

  function needsServer() {
    return isNative && !apiBase;
  }

  function setServerHint(text) {
    serverHint.textContent = text;
  }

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

  function showServerPanel() {
    serverPanel.hidden = false;
    serverInput.value = apiBase || "";
    setTimeout(() => serverInput.focus(), 30);
  }

  function hideServerPanel() {
    serverPanel.hidden = true;
  }

  async function send(text) {
    const message = (text || "").trim();
    if (!message || busy) return;
    if (needsServer()) {
      showServerPanel();
      setStatus("请设置 Mac 地址", false);
      return;
    }
    busy = true;
    sendBtn.disabled = true;
    input.value = "";
    input.style.height = "auto";
    addBubble("user", message);
    saveHistory("user", message, "");
    const typing = addTyping();
    try {
      const resp = await fetch(apiUrl("/api/chat"), {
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
      addBubble("error", `连不上本地服务：${err.message || err}。请检查 Mac 服务是否启动、手机和 Mac 是否同一 Wi-Fi、服务器地址是否正确。`);
      setStatus("本地服务离线", false);
    } finally {
      busy = false;
      sendBtn.disabled = false;
      input.focus();
    }
  }

  async function checkHealth() {
    if (needsServer()) {
      setStatus("请设置 Mac 地址", false);
      return;
    }
    try {
      const resp = await fetch(apiUrl("/api/health"), { cache: "no-store" });
      const data = await resp.json();
      const tier = data.fim && data.fim.tier
        ? String(data.fim.tier).toUpperCase()
        : "FIM";
      const fim = data.fim && data.fim.checkpoint_ready
        ? ` · ${tier} 已就绪`
        : "";
      setStatus(data.fim && data.fim.checkpoint_ready ? `${tier} 在线` : "在线", true);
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

  serverBtn.addEventListener("click", () => {
    if (serverPanel.hidden) showServerPanel(); else hideServerPanel();
  });

  cancelServerBtn.addEventListener("click", hideServerPanel);

  saveServerBtn.addEventListener("click", () => {
    const base = normalizeBase(serverInput.value);
    if (!base) {
      setServerHint("地址格式不对，例如：http://192.168.1.20:8765");
      return;
    }
    apiBase = base;
    try { localStorage.setItem(SERVER_KEY, base); } catch (_) { /* ignore quota */ }
    hideServerPanel();
    setServerHint("APK 里需要填写 Mac 的局域网地址；浏览器 PWA 直接访问时可不填。");
    checkHealth();
  });

  loadHistory();
  if (needsServer()) {
    setStatus("请设置 Mac 地址", false);
    showServerPanel();
  } else {
    checkHealth();
  }
  if (!isNative && "serviceWorker" in navigator) {
    window.addEventListener("load", () => navigator.serviceWorker.register("/sw.js").catch(() => {}));
  }
})();