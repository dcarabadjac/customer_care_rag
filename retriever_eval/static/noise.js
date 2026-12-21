"use strict";
(() => {
const el = id => document.getElementById("noise-" + id);
const multiPage = location.pathname === "/multi" || location.pathname.startsWith("/multi/");
const employeePage = location.pathname.startsWith("/employee");
if (multiPage) {
  el("variant").replaceChildren(new Option("Усложнённый · 50", "multi"));
} else if (employeePage) {
  el("variant").replaceChildren(new Option("Сотрудники банка", "employee"), new Option("Основной набор", "base"));
} else {
  fetch("/api/cases").then(r => r.json()).then(data => {
    if (data.has_employee) el("variant").add(new Option("Сотрудники банка", "employee"), 1);
  }).catch(() => {});
}
function noiseUrl() {
  return (el("variant").value === "employee" ? "/employee" : el("variant").value === "multi" ? "/multi" : "") + "/api/noise";
}
function apiVariant() {
  return ["employee", "multi"].includes(el("variant").value) ? "base" : el("variant").value;
}
const modeChecks = [...el("modes").querySelectorAll("input")];
const modes = Object.fromEntries(modeChecks.map(box => [box.value, box.parentElement.textContent.trim()]));
const selectedModes = () => modeChecks.filter(box => box.checked).map(box => box.value);
const filters = [...["type", "lang", "topic", "online", "variant"].map(el), ...modeChecks];
let rows = [], stopped = false;
function selected() {
  return rows.filter(r => (!el("lang").value || r.language === el("lang").value)
    && (!el("type").value || r.noise === el("type").value)
    && (!el("topic").value || (r.kind === "tariff") === (el("topic").value === "tariff")));
}
const cutoffs = [1, 3, 5, 10];
const palette = {clean: "#24684e", noisy: "#b54b19", corrected: "#3057a2",
  split: "#825498", corrected_split: "#087e89"};

function plotHits(series) {
  const box = el("chart");
  box.replaceChildren();
  if (!el("show-chart").checked) return;
  if (!series.length) {
    box.append(node("p", "Загрузите результаты из кеша или запустите сравнение.", "muted"));
    return;
  }
  const title = "Hit@K · Устойчивость к шуму";
  const filters = ["variant", "lang", "type", "topic"].map(id => el(id).selectedOptions[0].textContent);
  const labels = series.map(s => modes[s.mode] + " · n = " + s.count);
  const colors = series.map(s => palette[s.mode]);
  const legend = node("ul", null, "rrf-legend");
  const svg = svgNode("svg", {viewBox: "0 0 920 320", width: "100%", role: "img", "aria-label": title});
  const min = Math.min(50, ...series.flatMap(s => s.values.map(v => Math.floor(v * 10) * 10)));
  const x = k => 68 + (k - 1) * 91;
  const y = pct => 270 - 246 * (pct - min) / (100 - min);
  const label = (text, px, py) => svgNode("text", {x: px, y: py, fill: "#354a43",
    "font-size": 14, "text-anchor": "middle"}, text);
  for (let tick = min; tick <= 100; tick += 10) {
    svg.append(label(tick + "%", 31, y(tick) + 5),
      svgNode("line", {x1: 60, x2: 900, y1: y(tick), y2: y(tick), stroke: "#d5e0d6"}));
  }
  for (const k of cutoffs) {
    svg.append(label("K = " + k, x(k), 299), svgNode("line", {
      x1: x(k), x2: x(k), y1: 24, y2: 270, stroke: "#d5e0d6", "stroke-dasharray": "3 5"}));
  }
  const marks = svgNode("g", {});
  series.forEach(({values}, i) => {
    const color = colors[i];
    const item = node("li");
    const swatch = svgNode("svg", {viewBox: "0 0 18 10", "aria-hidden": true});
    swatch.append(svgNode("rect", {width: 18, height: 10, rx: 3, fill: color}));
    item.append(swatch, document.createTextNode(labels[i]));
    legend.append(item);
    const points = values.map((v, j) => [x(cutoffs[j]), y(v * 100)]);
    svg.append(svgNode("polyline", {points: points.join(" "), stroke: color, fill: "none",
      "stroke-width": 2.6, "stroke-linejoin": "round"}));
    points.forEach(([cx, cy], j) => {
      const dot = svgNode("circle", {cx, cy, r: 5, fill: color, stroke: "white", "stroke-width": 1.5});
      dot.append(svgNode("title", {}, labels[i] + " · Hit@" + cutoffs[j] + " = " + (values[j] * 100).toFixed(2) + "%"));
      marks.append(dot);
    });
  });
  svg.append(marks);
  const wrap = node("div", null, "table-wrap");
  wrap.append(svg);
  box.append(chartDownloads(svg, title, filters.join(" · "), labels, colors), legend, wrap);
}
el("show-chart").onchange = render;
function render() {
  const items = selected();
  el("run").textContent = (el("online").checked ? "Сравнить (" : "Только кеш (") + items.length + ")";
  const active = selectedModes();
  el("run").disabled = !items.length || !active.length || !el("stop").disabled;
  el("pair-head").replaceChildren();
  for (const title of ["ID и шум", ...active.map(key => modes[key])]) {
    const th = document.createElement("th");
    th.textContent = title;
    el("pair-head").append(th);
  }
  el("pairs").replaceChildren();
  for (const r of items) {
    const tr = el("pairs").insertRow();
    tr.insertCell().textContent = [r.id, r.language, r.noise, r.evidence_count && r.evidence_count + " фрагм."].filter(Boolean).join(" · ");
    for (const mode of active) {
      const cell = tr.insertCell(), value = r.results[mode];
      cell.textContent = value?.question ?? r[mode] ?? "—";
      if (value?.error) {
        const error = document.createElement("p");
        error.className = "error";
        error.textContent = value.error;
        cell.append(error);
      } else if (value) {
        const info = document.createElement("small");
        if (value.subqueries) {
          const list = document.createElement("ol");
          for (const [index, part] of value.subqueries.entries()) {
            const li = document.createElement("li");
            li.textContent = part.question;
            const route = document.createElement("small");
            route.textContent = part.route === "general" ? "general · BGE" : "tariff · без BGE";
            const evidence = value.metrics.branch_evidence?.[index];
            if (evidence) route.textContent += " · эталоны в Top-5: " + (evidence.join(", ") || "нет");
            li.append(route);
            list.append(li);
          }
          cell.append(list);
        }
        const rank = value.metrics.first_rank ? "ранг " + value.metrics.first_rank : "нет в Top-10";
        info.textContent = [value.route, rank, value.metrics.complete ? "Top-5 полностью" : "Top-5 неполно"].filter(Boolean).join(" · ");
        if (typeof value.metrics.complete_per_subquery === "boolean") {
          info.textContent += " · по 5 на подвопрос: " + (value.metrics.complete_per_subquery ? "полностью" : "неполно");
        }
        cell.append(info);
      }
    }
  }
  const series = [];
  el("summary").replaceChildren();
  el("coverage-note").hidden = true;
  for (const mode of active) {
    const label = modes[mode];
    const done = items.filter(r => r.results[mode]?.metrics);
    const mean = (key, field) => done.reduce((s,r) => s + Number(r.results[key].metrics[field]), 0) / done.length;
    const ranks = done.map(r => r.results[mode].metrics.first_rank);
    const hits = cutoffs.map(k => {
      if (!done.length) return null;
      if (k === 5 || k === 10) return mean(mode, k === 5 ? "hit" : "hit_at_10");
      if (ranks.includes(undefined)) return null;
      return ranks.filter(rank => rank >= 1 && rank <= k).length / ranks.length;
    });
    if (hits.every(Number.isFinite)) series.push({mode, count: done.length, values: hits});
    const tr = el("summary").insertRow();
    const known = done.filter(r => typeof r.results[mode].metrics.complete_at_10 === "boolean").length;
    if (known < done.length) el("coverage-note").hidden = false;
    const paired = active.includes("clean") && done.length && done.every(r => r.results.clean?.metrics);
    const delta = field => paired && mode !== "clean"
      ? (100 * (mean(mode, field) - mean("clean", field))).toFixed(2) + " п.п." : "—";
    for (const v of [label, done.length + " / " + items.length,
      ...hits.map(v => Number.isFinite(v) ? (100 * v).toFixed(2) + "%" : "—"),
      done.length ? mean(mode, "reciprocal_rank").toFixed(4) : "—",
      done.length ? mean(mode, "reciprocal_rank_at_10").toFixed(4) : "—",
      delta("hit"), delta("hit_at_10")]) {
      tr.insertCell().textContent = v;
    }
  }
  plotHits(series);
}
el("stop").onclick = () => { stopped = true; };
el("run").onclick = async () => {
  stopped = false;
  const items = selected();
  const failed = [];
  filters.forEach(f => f.disabled = true);
  el("run").disabled = true;
  el("stop").disabled = false;
  try {
    for (const mode of selectedModes()) {
      for (let i = 0; i < items.length; i += 10) {
        if (stopped) { el("status").textContent = "Остановлено"; return; }
        const batch = items.slice(i, i + 10);
        el("status").textContent = modes[mode] + " · " + (i + 1) + "–" + (i + batch.length) + " из " + items.length;
        const response = await fetch(noiseUrl(), {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({mode, variant: apiVariant(), online: el("online").checked, ids: batch.map(r => r.id)})});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error);
        for (const r of batch) {
          r.results[mode] = data[r.id];
          if (data[r.id]?.error) failed.push(r.id + " · " + modes[mode] + " — " + data[r.id].error);
        }
        render();
      }
    }
    el("status").textContent = failed.length
      ? "Пропущено результатов: " + failed.length + ". " + failed.join(" · ")
      : el("online").checked ? "Сравнение завершено" : "Кеш прочитан. Прочерк означает отсутствие результата.";
  } catch (e) { el("status").textContent = e.message; }
  finally { restoreFilters(); el("stop").disabled = true; render(); }
};
filters.forEach(f => f.onchange = () => { el("status").textContent = ""; render(); });
const datasets = new Map();
function restoreFilters() {
  filters.forEach(f => f.disabled = false);
  el("lang").disabled = el("type").disabled = apiVariant() !== "base";
}
async function loadDataset() {
  const variant = el("variant").value;
  filters.forEach(f => f.disabled = true);
  el("run").disabled = true;
  el("lang").value = apiVariant() === "base" ? "" : "ro";
  el("online").checked = false;
  el("type").replaceChildren(new Option("Все виды", ""));
  el("status").textContent = "Загрузка…";
  rows = [];
  try {
    if (!datasets.has(variant)) {
      const response = await fetch(noiseUrl() + "?variant=" + apiVariant());
      if (!response.ok) throw new Error("Не удалось загрузить набор");
      const data = await response.json();
      if (apiVariant() !== "base" && data.some(r => r.language !== "ro")) {
        throw new Error("Перезапустите сервер Retriever Eval для поддержки новых наборов.");
      }
      datasets.set(variant, data.map(r => ({...r, results: {}})));
    }
    rows = datasets.get(variant);
    for (const name of new Set(rows.map(r => r.noise))) el("type").add(new Option(name, name));
    if (apiVariant() !== "base") el("type").selectedIndex = 1;
    el("status").textContent = "";
  } catch (e) { el("status").textContent = e.message; }
  finally { restoreFilters(); render(); }
}
el("variant").onchange = loadDataset;
loadDataset();
})();
