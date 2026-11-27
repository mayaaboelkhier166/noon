const state = {
  lang: localStorage.getItem("noon.lang") || "en",
  manualLang: Boolean(localStorage.getItem("noon.lang")),
  theme: localStorage.getItem("noon.theme") || "light",
  messages: [],
  sessions: JSON.parse(localStorage.getItem("noon.sessions") || "[]"),
  sessionId: localStorage.getItem("noon.sessionId") || crypto.randomUUID(),
  isLoading: false,
  lastQuestion: "",
};

const els = {
  html: document.documentElement,
  chat: document.getElementById("chat-area"),
  input: document.getElementById("question-input"),
  form: document.getElementById("question-form"),
  send: document.getElementById("send-btn"),
  welcome: document.getElementById("welcome-screen"),
  suggestions: document.getElementById("suggestion-grid"),
  categories: document.getElementById("category-list"),
  sessions: document.getElementById("session-list"),
  sidebar: document.getElementById("sidebar"),
  scrim: document.getElementById("scrim"),
  toast: document.getElementById("toast"),
};

const AR_RE = /[\u0600-\u06FF]/g;

function t(key) {
  return window.NOON_I18N[state.lang][key] ?? window.NOON_I18N.en[key] ?? key;
}

function detectLang(text) {
  const chars = (text.match(AR_RE) || []).length;
  const words = (text.match(/[\u0600-\u06FF]+/g) || []).length;
  return words >= 1 && chars >= 2 && chars / Math.max(text.length, 1) >= 0.10 ? "ar" : "en";
}

function apiBase() {
  const params = new URLSearchParams(location.search);
  return params.get("api") || document.querySelector('meta[name="api-base"]')?.content || "";
}

function applyLanguage(lang, manual = false) {
  state.lang = lang;
  state.manualLang = manual;
  if (manual) localStorage.setItem("noon.lang", lang);
  els.html.lang = lang;
  els.html.dir = lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((el) => (el.textContent = t(el.dataset.i18n)));
  document.querySelectorAll("[data-i18n-html]").forEach((el) => (el.innerHTML = t(el.dataset.i18nHtml)));
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    el.placeholder = t(el.dataset.i18nPlaceholder);
  });
  document.getElementById("language-toggle").textContent = lang === "ar" ? "English" : "عربي";
  renderSuggestions();
  renderCategories();
  renderMessages();
}

function applyTheme(theme) {
  state.theme = theme;
  localStorage.setItem("noon.theme", theme);
  document.documentElement.dataset.theme = theme === "dark" ? "dark" : "light";
}

function renderSuggestions() {
  els.suggestions.innerHTML = "";
  t("suggestions").forEach(([label, question]) => {
    const btn = document.createElement("button");
    btn.className = "suggestion-card";
    btn.type = "button";
    btn.innerHTML = `<strong>${escapeHtml(label)}</strong><span>${escapeHtml(question)}</span>`;
    btn.addEventListener("click", () => ask(question));
    els.suggestions.appendChild(btn);
  });
}

function renderCategories() {
  els.categories.innerHTML = "";
  t("categoriesData").forEach(([label, question]) => {
    const btn = document.createElement("button");
    btn.className = "category-btn";
    btn.type = "button";
    btn.innerHTML = `<span>${escapeHtml(label)}</span><span aria-hidden="true">›</span>`;
    btn.addEventListener("click", () => {
      ask(question);
      closeMenu();
    });
    els.categories.appendChild(btn);
  });
}

function renderSessions() {
  els.sessions.innerHTML = "";
  if (!state.sessions.length) {
    els.sessions.innerHTML = `<p class="section-label">${escapeHtml(t("noHistory"))}</p>`;
    return;
  }
  state.sessions.slice(0, 12).forEach((session) => {
    const btn = document.createElement("button");
    btn.className = "session-btn";
    btn.type = "button";
    btn.textContent = session.title || session.id;
    btn.addEventListener("click", () => loadSession(session.id));
    els.sessions.appendChild(btn);
  });
}

function loadSession(id) {
  state.sessionId = id;
  localStorage.setItem("noon.sessionId", id);
  state.messages = JSON.parse(localStorage.getItem(`noon.chat.${id}`) || "[]");
  renderMessages();
  closeMenu();
}

function saveSession() {
  localStorage.setItem("noon.sessionId", state.sessionId);
  localStorage.setItem(`noon.chat.${state.sessionId}`, JSON.stringify(state.messages.slice(-50)));
  const first = state.messages.find((m) => m.role === "user")?.text || "New chat";
  state.sessions = [{ id: state.sessionId, title: first.slice(0, 48) }, ...state.sessions.filter((s) => s.id !== state.sessionId)].slice(0, 20);
  localStorage.setItem("noon.sessions", JSON.stringify(state.sessions));
  renderSessions();
}

function newChat() {
  state.sessionId = crypto.randomUUID();
  state.messages = [];
  saveSession();
  renderMessages();
  els.input.focus();
}

function clearConversation() {
  state.messages = [];
  localStorage.removeItem(`noon.chat.${state.sessionId}`);
  renderMessages();
}

function exportConversation() {
  const lines = state.messages.map((message) => {
    const label = message.role === "user" ? "User" : "Noon";
    return `## ${label}\n\n${message.text || message.answer || ""}`;
  }).join("\n\n");
  const blob = new Blob([lines || "# Noon chat\n"], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `noon-chat-${state.sessionId.slice(0, 8)}.md`;
  link.click();
  URL.revokeObjectURL(url);
}

function renderMessages() {
  els.chat.innerHTML = "";
  if (!state.messages.length) {
    els.chat.appendChild(els.welcome);
    els.welcome.style.display = "";
    return;
  }
  els.welcome.style.display = "none";
  state.messages.forEach(renderMessage);
  scrollToBottom(false);
}

function renderMessage(message) {
  const isUser = message.role === "user";
  const lang = message.lang || detectLang(message.text || message.answer || "");
  const isRefusal = !isUser && (message.mode === "fallback" || Number(message.confidence || 0) < 0.2);
  const row = document.createElement("article");
  row.className = `message ${isUser ? "user" : "ai"} ${isRefusal ? "refusal" : ""}`;
  row.dir = lang === "ar" ? "rtl" : "ltr";
  row.lang = lang;
  row.innerHTML = `
    <div class="avatar" aria-hidden="true">${isUser ? "U" : "n"}</div>
    <div class="bubble-wrap">
      <div class="bubble">${isUser ? escapeHtml(message.text) : renderMarkdown(message.answer || "")}</div>
      ${!isUser ? renderSources(message.sources) : ""}
      ${!isUser ? renderProducts(message.products) : ""}
      ${!isUser && isRefusal ? `<p><a class="refusal-link" href="https://www.noon.com/egypt-en/" target="_blank" rel="noreferrer">${escapeHtml(t("refusalCta"))}</a></p>` : ""}
      ${!isUser ? renderMeta(message) : ""}
      ${!isUser ? renderActions(message) : ""}
    </div>`;
  els.chat.appendChild(row);
}

function renderMarkdown(text) {
  const html = window.marked?.parse ? window.marked.parse(text || "") : escapeHtml(text || "").replace(/\n/g, "<br>");
  return window.DOMPurify?.sanitize ? window.DOMPurify.sanitize(html) : html;
}

function renderSources(sources = []) {
  if (!sources.length) return "";
  return `<div class="sources">${sources.map((s) => `<a class="source-chip" href="${escapeAttr(s.url)}" target="_blank" rel="noreferrer">${escapeHtml(s.section || s.title || "source")}</a>`).join("")}</div>`;
}

function renderProducts(products = []) {
  if (!products.length) return "";
  return `<div class="product-grid" aria-label="${escapeAttr(t("relatedProducts"))}">
    ${products.slice(0, 8).map((p) => {
      const price = typeof p.price === "number" ? `${p.price.toLocaleString()} EGP` : (p.price_raw ? `${escapeHtml(p.price_raw)} EGP` : t("priceMissing"));
      const img = p.image_url ? `<img class="product-img" src="${escapeAttr(p.image_url)}" alt="">` : `<div class="product-img-fallback" aria-hidden="true">n</div>`;
      let ratingHtml = "";
      if (typeof p.rating === "number" && p.rating > 0) {
        let countLabel = "";
        if (p.rating_count_raw) {
          countLabel = p.rating_count_approx ? `~${p.rating_count_raw}` : p.rating_count_raw;
        } else if (typeof p.rating_count === "number" && p.rating_count > 0) {
          countLabel = p.rating_count.toLocaleString();
        }
        ratingHtml = `<div class="rating" aria-label="rating ${p.rating} out of 5">★ ${p.rating.toFixed(1)}${countLabel ? ` <span class="rating-count">(${escapeHtml(countLabel)})</span>` : ""}</div>`;
      }
      const sellerHtml = p.sold_by_noon
        ? `<span class="seller-chip seller-noon" title="Sold by noon">Sold by noon</span>`
        : (p.seller ? `<span class="seller-chip" title="Sold by ${escapeAttr(p.seller)}">Sold by ${escapeHtml(p.seller)}</span>` : "");
      return `<div class="product-card">
        ${img}
        <div>
          <span class="brand-chip">${escapeHtml(p.brand || p.category || "noon")}</span>
          ${sellerHtml}
          <h3>${escapeHtml(p.title || "")}</h3>
          <div class="price">${price}</div>
          ${ratingHtml}
          ${p.url ? `<a href="${escapeAttr(p.url)}" target="_blank" rel="noreferrer">${escapeHtml(t("viewNoon"))}</a>` : ""}
        </div>
      </div>`;
    }).join("")}
  </div>`;
}

function renderMeta(message) {
  const confidence = Number(message.confidence || 0);
  const faith = message.faithfulness_score == null ? null : Number(message.faithfulness_score);
  return `<div class="meta-row">
    <span class="badge ${grade(confidence)}">${Math.round(confidence * 100)}% ${escapeHtml(t("confidence"))}</span>
    ${faith == null ? "" : `<span class="badge ${grade(faith)}">${Math.round(faith * 100)}% ${escapeHtml(t("faithfulness"))}</span>`}
    <span class="badge">${escapeHtml(message.mode || "answer")}</span>
    ${message.response_time_ms ? `<span class="badge">${Math.round(message.response_time_ms)}ms</span>` : ""}
  </div>`;
}

function renderActions(message) {
  return `<div class="message-actions">
    <button type="button" data-action="copy" data-id="${message.id}" aria-label="${escapeAttr(t("copy"))}">${escapeHtml(t("copy"))}</button>
    <button type="button" data-action="retry" data-id="${message.id}" aria-label="${escapeAttr(t("retry"))}">${escapeHtml(t("retry"))}</button>
    <button type="button" data-action="share" data-id="${message.id}" aria-label="${escapeAttr(t("share"))}">${escapeHtml(t("share"))}</button>
  </div>`;
}

function grade(value) {
  if (value >= 0.8) return "ok";
  if (value >= 0.5) return "warn";
  return "bad";
}

function renderTyping() {
  const row = document.createElement("article");
  row.className = "message ai";
  row.id = "typing";
  row.innerHTML = `<div class="avatar" aria-hidden="true">n</div><div class="bubble-wrap"><div class="bubble"><span class="typing"><span></span><span></span><span></span></span></div></div>`;
  els.chat.appendChild(row);
  scrollToBottom();
}

function removeTyping() {
  document.getElementById("typing")?.remove();
}

async function sendQuestion(text) {
  const question = (text ?? els.input.value).trim();
  if (!question || state.isLoading) return;
  state.lastQuestion = question;
  state.isLoading = true;
  els.chat.setAttribute("aria-busy", "true");
  els.send.disabled = true;
  els.input.value = "";
  autoresize();
  state.messages.push({ id: crypto.randomUUID(), role: "user", text: question, lang: detectLang(question) });
  renderMessages();
  renderTyping();

  try {
    const res = await fetch(`${apiBase()}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: 20 }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    removeTyping();
    state.messages.push({ ...data, id: crypto.randomUUID(), role: "assistant", lang: detectLang(data.answer || question) });
  } catch (err) {
    removeTyping();
    state.messages.push({
      id: crypto.randomUUID(),
      role: "assistant",
      answer: t("apiError"),
      confidence: 0,
      mode: "fallback",
      sources: [],
      products: [],
      lang: state.lang,
    });
    showToast(err.message || "API error");
  } finally {
    state.isLoading = false;
    els.chat.setAttribute("aria-busy", "false");
    els.send.disabled = false;
    saveSession();
    renderMessages();
    els.input.focus();
  }
}

function ask(text) {
  sendQuestion(text);
}

function autoresize() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 150)}px`;
}

function scrollToBottom(smooth = true) {
  els.chat.scrollTo({ top: els.chat.scrollHeight, behavior: smooth ? "smooth" : "auto" });
}

function showToast(text) {
  els.toast.textContent = text;
  els.toast.style.display = "block";
  setTimeout(() => (els.toast.style.display = "none"), 2200);
}

function openMenu() {
  els.sidebar.classList.add("open");
  els.scrim.hidden = false;
}

function closeMenu() {
  els.sidebar.classList.remove("open");
  els.scrim.hidden = true;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#039;");
}

function escapeAttr(value) {
  return escapeHtml(value).replace(/`/g, "&#096;");
}

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendQuestion();
});

els.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendQuestion();
  }
});

els.input.addEventListener("input", () => {
  autoresize();
  const detected = detectLang(els.input.value);
  els.input.dir = detected === "ar" ? "rtl" : "ltr";
  els.input.lang = detected;
  if (!state.manualLang && els.input.value.trim()) applyLanguage(detected);
});

document.getElementById("language-toggle").addEventListener("click", () => {
  applyLanguage(state.lang === "ar" ? "en" : "ar", true);
});

document.getElementById("theme-toggle").addEventListener("click", () => {
  applyTheme(state.theme === "dark" ? "light" : "dark");
});

document.getElementById("clear-btn").addEventListener("click", clearConversation);
document.getElementById("export-btn").addEventListener("click", exportConversation);
document.getElementById("new-chat-btn").addEventListener("click", newChat);
document.getElementById("menu-btn").addEventListener("click", openMenu);
els.scrim.addEventListener("click", closeMenu);

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn,.tab-panel").forEach((el) => el.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`${btn.dataset.tab}-panel`).classList.add("active");
  });
});

els.chat.addEventListener("click", async (event) => {
  const btn = event.target.closest("button[data-action]");
  if (!btn) return;
  const message = state.messages.find((m) => m.id === btn.dataset.id);
  if (!message) return;
  if (btn.dataset.action === "copy") {
    await navigator.clipboard.writeText(message.answer || "");
    showToast(t("copied"));
  }
  if (btn.dataset.action === "retry") {
    const idx = state.messages.findIndex((m) => m.id === message.id);
    const previousUser = state.messages.slice(0, idx).reverse().find((m) => m.role === "user");
    if (previousUser) sendQuestion(previousUser.text);
  }
  if (btn.dataset.action === "share") {
    const previousUser = [...state.messages].reverse().find((m) => m.role === "user");
    const url = `${location.origin}${location.pathname}?q=${encodeURIComponent(previousUser?.text || "")}`;
    await navigator.clipboard.writeText(url);
    showToast(t("copied"));
  }
});

function init() {
  applyTheme(state.theme);
  state.messages = JSON.parse(localStorage.getItem(`noon.chat.${state.sessionId}`) || "[]");
  applyLanguage(state.lang, state.manualLang);
  renderSessions();
  const q = new URLSearchParams(location.search).get("q");
  if (q) els.input.value = q;
  autoresize();
}

init();
