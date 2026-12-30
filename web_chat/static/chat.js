"use strict";

const form = document.querySelector("#composer");
const question = document.querySelector("#question");
const messages = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const reset = document.querySelector("#reset");
const send = document.querySelector("#send");
const status = document.querySelector("#status");
let busy = false;
const settingsPanel = document.querySelector("#settings");
let defaults;
const numeric = new Set(["candidate_depth", "top_k", "per_subquestion"]);

function readSettings() {
  return Object.fromEntries([...settingsPanel.querySelectorAll("select[name]")].map((el) =>
    [el.name, numeric.has(el.name) ? Number(el.value) : el.value]));
}

function applyDefaults() {
  if (!defaults) return;
  for (const el of settingsPanel.querySelectorAll("select[name]")) {
    el.value = String(defaults[el.name]);
  }
}

send.disabled = true;
fetch("/api/settings").then((response) => {
  if (!response.ok) throw new Error("settings");
  return response.json();
}).then((data) => {
  defaults = data.defaults;
  const model = document.querySelector("#model");
  for (const name of data.models) {
    const option = document.createElement("option");
    option.value = option.textContent = name;
    model.append(option);
  }
  applyDefaults();
  send.disabled = false;
}).catch(() => {
  status.textContent = "Не удалось загрузить настройки. Обновите страницу.";
});
document.querySelector("#defaults").addEventListener("click", applyDefaults);

function addMessage(kind, author, text, sources = []) {
  const message = document.createElement("article");
  message.classList.add("message", kind);

  const name = document.createElement("strong");
  name.textContent = author;
  const body = document.createElement("p");
  body.textContent = text;
  message.append(name, body);

  if (sources.length) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Источники (" + sources.length + ")";
    const list = document.createElement("ul");
    for (const source of sources) {
      const item = document.createElement("li");
      const pages = source.pages.length ? " · стр. " + source.pages.join(", ") : "";
      item.textContent = source.label + " " + source.source + pages;
      list.append(item);
    }
    details.open = true;
    details.append(summary, list);
    message.append(details);
  }

  messages.append(message);
  welcome.hidden = true;
  return message;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = question.value.trim();
  if (busy || !defaults || !text) return;

  busy = true;
  send.disabled = true;
  reset.disabled = true;
  question.value = "";
  addMessage("user", "Вы", text);
  status.textContent = "Ищу ответ в документах…";
  status.scrollIntoView({ block: "nearest" });

  let reply;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text, settings: readSettings() }),
    });
    const result = await response.json();
    if (!response.ok) {
      reply = addMessage("error", "Ошибка", result.error || "Не удалось получить ответ.");
      if (!question.value) question.value = text;
    } else {
      reply = addMessage("assistant", "Ассистент", result.text, result.sources);
    }
  } catch {
    reply = addMessage("error", "Ошибка", "Связь с веб-приложением прервалась. Попробуйте ещё раз.");
    if (!question.value) question.value = text;
  } finally {
    status.textContent = "";
    busy = false;
    send.disabled = false;
    reset.disabled = false;
    question.focus({ preventScroll: true });
    reply?.scrollIntoView({ block: "nearest" });
  }
});

question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!busy && question.value.trim()) form.requestSubmit();
  }
});

reset.addEventListener("click", () => {
  messages.replaceChildren();
  welcome.hidden = false;
  question.value = "";
  reset.disabled = true;
  question.focus();
});

for (const example of document.querySelectorAll("[data-example]")) {
  example.addEventListener("click", () => {
    question.value = example.textContent.trim();
    question.focus();
  });
}
