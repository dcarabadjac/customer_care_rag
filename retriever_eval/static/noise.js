"use strict";
const el = id => document.getElementById(id);
const modes = {clean: "Исходные", noisy: "С шумом", corrected: "После коррекции"};
const filters = ["type", "lang", "topic", "online", "variant"].map(el);
let rows = [], stopped = false;
function selected() {
  return rows.filter(r => (!el("lang").value || r.language === el("lang").value)
    && (!el("type").value || r.noise === el("type").value)
    && (!el("topic").value || (r.kind === "tariff") === (el("topic").value === "tariff")));
}
function render() {
  const items = selected();
  el("run").textContent = (el("online").checked ? "Сравнить (" : "Только кеш (") + items.length + ")";
  el("run").disabled = !items.length || !el("stop").disabled;
  el("pairs").replaceChildren();
  for (const r of items) {
    const tr = el("pairs").insertRow();
    tr.insertCell().textContent = [r.id, r.language, r.noise].join(" · ");
    for (const mode of Object.keys(modes)) {
      const cell = tr.insertCell(), value = r.results[mode];
      cell.textContent = value?.question ?? r[mode] ?? "—";
      if (value) {
        const info = document.createElement("small");
        info.textContent = value.route + " · " + (value.metrics.first_rank ?? "нет в Top-10");
        cell.append(info);
      }
    }
  }
  el("summary").replaceChildren();
  for (const [mode, label] of Object.entries(modes)) {
    const done = items.filter(r => r.results[mode]);
    const mean = (key, field) => done.reduce((s,r) => s + Number(r.results[key].metrics[field]), 0) / done.length;
    const tr = el("summary").insertRow();
    const paired = done.length && done.every(r => r.results.clean);
    for (const v of [label, done.length + " / " + items.length,
      done.length ? (100 * mean(mode, "hit")).toFixed(2) + "%" : "—",
      done.length ? mean(mode, "reciprocal_rank").toFixed(4) : "—",
      paired && mode !== "clean" ? (100 * (mean(mode, "hit") - mean("clean", "hit"))).toFixed(2) + " п.п." : "—"]) {
      tr.insertCell().textContent = v;
    }
  }
}
el("stop").onclick = () => { stopped = true; };
el("run").onclick = async () => {
  stopped = false;
  const items = selected();
  filters.forEach(f => f.disabled = true);
  el("run").disabled = true;
  el("stop").disabled = false;
  try {
    for (const mode of Object.keys(modes)) {
      for (let i = 0; i < items.length; i += 10) {
        if (stopped) { el("status").textContent = "Остановлено"; return; }
        const batch = items.slice(i, i + 10);
        el("status").textContent = modes[mode] + " · " + (i + 1) + "–" + (i + batch.length) + " из " + items.length;
        const response = await fetch("/api/noise", {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({mode, variant: el("variant").value, online: el("online").checked, ids: batch.map(r => r.id)})});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error);
        for (const r of batch) r.results[mode] = data[r.id];
        render();
      }
    }
    el("status").textContent = el("online").checked ? "Сравнение завершено" : "Кеш прочитан. Прочерк означает отсутствие результата.";
  } catch (e) { el("status").textContent = e.message; }
  finally { filters.forEach(f => f.disabled = false); el("stop").disabled = true; render(); }
};
filters.forEach(f => f.onchange = () => { el("status").textContent = ""; render(); });
const datasets = new Map();
function restoreFilters() {
  filters.forEach(f => f.disabled = false);
  el("lang").disabled = el("type").disabled = el("variant").value !== "base";
}
async function loadDataset() {
  const variant = el("variant").value;
  filters.forEach(f => f.disabled = true);
  el("run").disabled = true;
  el("lang").value = variant === "base" ? "" : "ro";
  el("online").checked = false;
  el("type").replaceChildren(new Option("Все виды", ""));
  el("status").textContent = "Загрузка…";
  rows = [];
  try {
    if (!datasets.has(variant)) {
      const response = await fetch("/api/noise?variant=" + variant);
      if (!response.ok) throw new Error("Не удалось загрузить набор");
      const data = await response.json();
      if (variant !== "base" && data.some(r => r.language !== "ro")) {
        throw new Error("Перезапустите сервер Retriever Eval для поддержки новых наборов.");
      }
      datasets.set(variant, data.map(r => ({...r, results: {}})));
    }
    rows = datasets.get(variant);
    for (const name of new Set(rows.map(r => r.noise))) el("type").add(new Option(name, name));
    if (variant !== "base") el("type").selectedIndex = 1;
    el("status").textContent = "";
  } catch (e) { el("status").textContent = e.message; }
  finally { restoreFilters(); render(); }
}
el("variant").onchange = loadDataset;
loadDataset();
