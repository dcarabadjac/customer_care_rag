"use strict";

const elements = Object.fromEntries(
  Array.from(document.querySelectorAll("[id]"), node => [node.id, node])
);
const state = { cases: [], selected: null, running: false, controller: null, batch: null, view: "questions", hasSummary: false };
const methods = { hybrid: "Гибридный · RRF", semantic: "Векторный", bm25: "BM25" };
const kinds = { text: "Текст", tariff: "Тариф", table: "Таблица" };
const number = new Intl.NumberFormat("ru", { maximumFractionDigits: 3 });
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text != null) item.textContent = text;
  if (className) item.className = className;
  return item;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Ошибка запроса.");
  return data;
}

function filtered() {
  const term = elements.query.value.trim().toLocaleLowerCase();
  return state.cases.filter(item =>
    (!elements.language.value || item.language === elements.language.value) &&
    (!elements.kind.value || item.kind === elements.kind.value) &&
    `${item.id} ${item.question}`.toLocaleLowerCase().includes(term)
  );
}

function strategies() {
  return Array.from(elements.strategies.querySelectorAll("input:checked"), input => input.value);
}

function controls() {
  const selected = strategies().length > 0;
  elements.run.disabled = state.running || !state.selected || !selected;
  elements.batch.disabled = state.running || !filtered().length || !selected;
  elements["run-all"].disabled = state.running || !state.cases.length || !selected;
  elements.stop.hidden = !state.running;
  for (const input of elements.strategies.querySelectorAll("input")) input.disabled = state.running;
  elements.method.disabled = state.running;
  elements["embedding-model"].disabled = state.running || !state.cases.length;
  elements.dimensions.disabled = state.running || elements.dimensions.options.length < 2;
}

function changeView(view) {
  state.view = view;
  const statistics = view === "statistics";
  elements["question-view"].setAttribute("aria-pressed", String(!statistics));
  elements["statistics-view"].setAttribute("aria-pressed", String(statistics));
  elements.workbench.classList.toggle("statistics-mode", statistics);
  for (const id of ["sidebar", "selected-panel", "result-panel", "run", "batch"]) {
    elements[id].hidden = statistics;
  }
  elements.summary.hidden = statistics || !state.hasSummary;
  elements.statistics.hidden = !statistics;
  elements["run-all"].hidden = !statistics;
}

function status(message, error = false) {
  elements.status.hidden = !message;
  elements.status.textContent = message;
  elements.status.classList.toggle("error", error);
}

function showList() {
  const items = filtered();
  elements["filtered-size"].textContent = items.length;
  elements.questions.replaceChildren();
  if (!items.length) elements.questions.append(node("li", "Вопросы не найдены.", "muted"));
  for (const item of items) {
    const row = node("li");
    const button = node("button");
    button.type = "button";
    button.setAttribute("aria-current", String(item.id === state.selected));
    button.append(node("span", `${item.id} · ${item.language.toUpperCase()} · ${kinds[item.kind]}`, "item-meta"));
    button.append(document.createTextNode(item.question));
    button.addEventListener("click", () => selectQuestion(item.id));
    row.append(button);
    elements.questions.append(row);
  }
  controls();
}

function reference(caseData) {
  elements["question-text"].textContent = caseData.question;
  elements.source.textContent = `${caseData.expected_document} · стр. ${caseData.expected_pages.join(", ")}`;
  elements.evidence.replaceChildren(...caseData.evidence.map(part => node("li", part)));
  elements.expected.replaceChildren();
  for (const [strategy, chunks] of Object.entries(caseData.expected_chunks)) {
    const group = node("details");
    group.append(node("summary", `${strategy} · ${chunks.length}`));
    for (const chunk of chunks) {
      group.append(node("p", `Стр. ${chunk.pages.join(", ")} · ${chunk.id}`, "chunk-source"));
      group.append(node("pre", chunk.text));
    }
    elements.expected.append(group);
  }
  elements.reference.hidden = false;
}

async function selectQuestion(id) {
  if (state.running) return;
  state.selected = id;
  elements["selected-id"].textContent = id;
  elements["question-text"].textContent = state.cases.find(item => item.id === id).question;
  elements.source.textContent = "";
  elements.reference.hidden = true;
  elements.reference.open = false;
  const cached = state.batch?.results.get(id);
  if (cached) {
    showResults(id, state.batch.method, state.batch.model, cached);
  } else {
    elements["results-method"].textContent = "";
    elements.results.replaceChildren(node("p", "Запустите проверку выбранного вопроса.", "muted"));
  }
  showList();
  elements.questions.querySelector('[aria-current="true"]')?.focus({ preventScroll: true });
  try {
    const caseData = await request(`/api/cases/${id}`);
    if (state.selected === id) reference(caseData);
  } catch (error) {
    if (state.selected === id) status(error.message, true);
  }
}

async function search(id, strategy, method, model, dimensions, signal) {
  try {
    const data = await request("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, strategy, method, embedding_model: model, dimensions }),
      signal,
    });
    return { strategy, ...data };
  } catch (error) {
    if (signal.aborted) throw error;
    return { strategy, error: error.message };
  }
}

function showResult(result) {
  const group = node("article", null, "result-group");
  group.append(node("h3", result.strategy));
  if (result.collection) group.append(node("p", result.collection, "chunk-source"));
  if (result.error) {
    group.append(node("p", result.error, "error"));
    return group;
  }
  const { metrics } = result;
  group.append(node("p",
    `Hit@5: ${metrics.hit ? "да" : "нет"} · Hit@10: ${metrics.hit_at_10 ? "да" : "нет"} · Первый ранг: ${metrics.first_rank ?? "—"} · Покрытие топ‑5: ${metrics.complete ? "полное" : "неполное"}`,
    "muted"
  ));
  if (metrics.missing_evidence_ids.length) {
    group.append(node("p", `Не найдено доказательств: ${metrics.missing_evidence_ids.join(", ")}.`, "muted"));
  }
  if (!result.hits.length) group.append(node("p", "Выдача пуста.", "muted"));
  result.hits.forEach((hit, index) => {
    const { id, metadata, embedding_text: text } = hit.chunk;
    const item = node("details", null, hit.evidence_ids.length ? "hit" : "");
    const label = hit.evidence_ids.length ? ` · Доказательства ${hit.evidence_ids.join(", ")}` : "";
    const score = hit.score == null ? "" : ` · Score ${number.format(hit.score)}`;
    item.append(node("summary", `№ ${index + 1}${label}${score}`));
    item.append(node("p", `${metadata.source} · стр. ${metadata.pages.join(", ")}`, "chunk-source"));
    item.append(node("p", id, "chunk-source"));
    item.append(node("pre", text));
    group.append(item);
  });
  return group;
}

function showResults(id, method, model, results) {
  elements["results-method"].textContent = `${id} · ${methods[method]} · ${model}`;
  elements.results.replaceChildren(...results.map(showResult));
}

function startBatch(method, model, selected) {
  const table = node("table");
  const header = node("thead");
  const titles = node("tr");
  for (const title of ["Вопрос", ...selected]) {
    const cell = node("th", title);
    cell.scope = "col";
    titles.append(cell);
  }
  header.append(titles);
  const body = node("tbody");
  table.append(header, body);
  elements["batch-results"].replaceChildren(table);
  state.batch = { method, model, body, results: new Map() };
}

function recordBatchResult(item, results) {
  state.batch.results.set(item.id, results);
  const row = node("tr");
  const title = node("td");
  const button = node("button", item.id, "row-link");
  button.type = "button";
  button.title = item.question;
  button.addEventListener("click", async () => {
    if (state.running) return;
    await selectQuestion(item.id);
    elements["results-title"].scrollIntoView({ block: "start" });
  });
  title.append(button);
  row.append(title);
  for (const { error, metrics } of results) {
    const text = error ? "Ошибка" : metrics.complete ? "Полное" : metrics.hit ? "Частичное" : metrics.hit_at_10 ? "Только топ‑10" : "Промах";
    row.append(node("td", text, error ? "error" : ""));
  }
  state.batch.body.append(row);
}

function showSummary(totals, processed, target, method, model, fullRun) {
  const prefix = fullRun ? "statistics" : "summary";
  if (!fullRun) {
    state.hasSummary = true;
    elements.summary.hidden = state.view !== "questions";
  }
  const basis = fullRun && processed === target && Object.values(totals).every(stats => stats.ok === target)
    ? "Метрики рассчитаны по всему набору."
    : "Метрики рассчитаны по успешным запросам.";
  elements[`${prefix}-note`].textContent =
    `${methods[method]} · ${model} · обработано ${processed} из ${target}. ${basis}`;
  const table = node("table");
  const heading = node("tr");
  const headings = ["Стратегия", "Успешно", "Ошибки", "Hit@5", "Hit@10", "MRR@5"];
  if (!fullRun) headings.push("Полное покрытие");
  for (const title of headings) {
    const cell = node("th", title);
    cell.scope = "col";
    heading.append(cell);
  }
  const head = node("thead");
  head.append(heading);
  const body = node("tbody");
  for (const [strategy, stats] of Object.entries(totals)) {
    const row = node("tr");
    const metric = (value, format) => stats.ok ? format.format(value / stats.ok) : "—";
    const hit = value => stats.ok ? `${value} / ${stats.ok} (${metric(value, percent)})` : "—";
    const values = [strategy, stats.ok, stats.errors, hit(stats.hit), hit(stats.hitAt10), metric(stats.rr, number)];
    if (!fullRun) values.push(metric(stats.complete, percent));
    for (const value of values) row.append(node("td", value));
    body.append(row);
  }
  table.append(head, body);
  elements[`${prefix}-table`].replaceChildren(table);
  if (fullRun) showMisses(totals);
}

function showMisses(totals) {
  elements.misses.hidden = false;
  elements["misses-list"].replaceChildren();
  for (const [strategy, stats] of Object.entries(totals)) {
    const group = node("div", null, "miss-group");
    group.append(node("strong", `${strategy} · ${stats.misses.length}`));
    if (stats.misses.length) {
      const list = node("ul", null, "miss-ids");
      for (const id of stats.misses) {
        const item = node("li");
        item.append(node("code", id));
        list.append(item);
      }
      group.append(list);
    } else {
      group.append(node("p", stats.ok ? "Промахов пока нет." : "Нет успешных запросов.", "muted"));
    }
    elements["misses-list"].append(group);
  }
}

async function run(scope) {
  if (state.running) return;
  const fullRun = scope === "all";
  const batch = scope === "filtered";
  const items = fullRun ? state.cases : batch ? filtered() : state.cases.filter(item => item.id === state.selected);
  const selected = strategies();
  const method = elements.method.value;
  const model = elements["embedding-model"].value;
  const dimensions = Number(elements.dimensions.value);
  const modelLabel = `${model} (${dimensions})`;
  const totals = Object.fromEntries(selected.map(strategy => [
    strategy, { ok: 0, errors: 0, hit: 0, hitAt10: 0, rr: 0, complete: 0, misses: [] },
  ]));
  state.running = true;
  state.controller = new AbortController();
  controls();
  const signal = state.controller.signal;
  status("Поиск выполняется…");
  let processed = 0;
  let allFailed = false;
  if (batch) startBatch(method, modelLabel, selected);
  if (batch || fullRun) showSummary(totals, processed, items.length, method, modelLabel, fullRun);
  try {
    for (const item of items) {
      const results = await Promise.all(selected.map(strategy => search(item.id, strategy, method, model, dimensions, signal)));
      if (batch) recordBatchResult(item, results);
      if (!fullRun && (!batch || item.id === state.selected)) showResults(item.id, method, modelLabel, results);
      processed += 1;
      for (const result of results) {
        const stats = totals[result.strategy];
        if (result.error) {
          stats.errors += 1;
        } else {
          stats.ok += 1;
          stats.hit += Number(result.metrics.hit);
          stats.hitAt10 += Number(result.metrics.hit_at_10);
          if (fullRun && !result.metrics.hit) stats.misses.push(item.id);
          stats.rr += result.metrics.reciprocal_rank;
          stats.complete += Number(result.metrics.complete);
        }
      }
      if (batch || fullRun) showSummary(totals, processed, items.length, method, modelLabel, fullRun);
      allFailed = processed === 1 && results.every(result => result.error);
      if (allFailed) {
        if (!fullRun) showResults(item.id, method, modelLabel, results);
        break;
      }
    }
    status(allFailed ? "Поиск недоступен для выбранных стратегий. Проверьте доступность коллекций в Qdrant." : "", allFailed);
  } catch (error) {
    status(signal.aborted ? `Прогон остановлен. Обработано вопросов: ${processed}.` : error.message, !signal.aborted);
  } finally {
    state.running = false;
    state.controller = null;
    controls();
  }
}

for (const name of ["query", "language", "kind"]) elements[name].addEventListener("input", showList);
elements["question-view"].addEventListener("click", () => changeView("questions"));
elements["statistics-view"].addEventListener("click", () => changeView("statistics"));
elements.run.addEventListener("click", () => run("question"));
elements.batch.addEventListener("click", () => run("filtered"));
elements["run-all"].addEventListener("click", () => run("all"));
elements.stop.addEventListener("click", () => state.controller?.abort());

request("/api/cases").then(data => {
  state.cases = data.cases;
  elements["dataset-size"].textContent = `${data.cases.length} контрольных вопросов`;
  elements["statistics-size"].textContent = `${data.cases.length} вопросов`;
  const modelPicker = elements["embedding-model"];
  const providerGroups = new Map();
  for (const [model, provider] of Object.entries(data.model_providers)) {
    if (!providerGroups.has(provider)) {
      const group = node("optgroup");
      group.label = provider;
      providerGroups.set(provider, group);
      modelPicker.append(group);
    }
    const option = node("option", model);
    option.value = model;
    providerGroups.get(provider).append(option);
  }
  modelPicker.value = data.default_model;
  function updateDimensions() {
    const model = modelPicker.value;
    const sizes = Object.keys(data.dimension_collections[model]);
    elements.dimensions.replaceChildren(...sizes.map(size => {
      const option = node("option", size);
      option.value = size;
      return option;
    }));
    elements.dimensions.value = data.default_dimensions[model];
    controls();
  }
  modelPicker.addEventListener("change", updateDimensions);
  updateDimensions();
  for (const strategy of Object.keys(data.collections)) {
    const input = node("input");
    input.type = "checkbox";
    input.value = strategy;
    input.checked = true;
    input.addEventListener("change", controls);
    const label = node("label");
    const updateCollection = () => {
      label.title = data.dimension_collections[modelPicker.value][elements.dimensions.value][strategy];
    };
    modelPicker.addEventListener("change", updateCollection);
    elements.dimensions.addEventListener("change", updateCollection);
    updateCollection();
    label.append(input, document.createTextNode(strategy));
    elements.strategies.append(label);
  }
  selectQuestion(data.cases[0].id);
}).catch(error => status(error.message, true));
