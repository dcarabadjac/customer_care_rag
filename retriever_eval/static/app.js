"use strict";

// Mount the same Retriever Settings block in both views.
for (const prefix of ["ragas", "gen"]) {
  const fragment = document.getElementById("retriever-settings-template").content.cloneNode(true);
  for (const control of fragment.querySelectorAll("[data-retriever-control]")) {
    const name = control.dataset.retrieverControl;
    control.id = prefix + "-" + (name === "limit" && prefix === "gen" ? "size" : name);
  }
  document.getElementById(prefix + "-retriever-settings").append(fragment);
}

const elements = Object.fromEntries(
  Array.from(document.querySelectorAll("[id]"), node => [node.id, node])
);
const state = { cases: [], selected: null, running: false, controller: null, batch: null, view: "questions", hasSummary: false, reference: null };
const methods = {
  hybrid_stanza_llm: "Гибридный",
  semantic: "Векторный",
  bm25: "BM25",
  bm25_stanza_llm: "BM25 · Stanza + LLM",
};
const strategyLabels = {semantic: "Semantic 0.78", semantic_080: "Semantic 0.8 + заголовок"};
const hybridMethods = ["hybrid_stanza_llm"];
const expandedMethods = ["bm25_stanza_llm", "hybrid_stanza_llm"];

// The same controls and request format are used by Retriever and Generation.
function initRetrieverSettings(data) {
  const settings = {};
  for (const prefix of ["ragas", "gen"]) {
    const grid = document.getElementById(prefix + "-pipeline").closest(".gen-grid");
    const fields = {};
    function add(name, title, options) {
      const label = node("label", title), select = node("select");
      select.dataset.retrieverField = name;
      select.append(...options.map(([value, text]) => new Option(text, value)));
      label.append(select);
      const anchor = ["method", "embedding_model", "dimensions"].includes(name) ? "reranker" : "run-k";
      grid.querySelector('[data-retriever-control="' + anchor + '"]').closest("label").before(label);
      fields[name] = select;
    }
    add("method", "Поиск", [["hybrid_stanza_llm", "Hybrid · Stanza + LLM"], ["semantic", "Semantic"],
      ["bm25", "BM25"], ["bm25_stanza_llm", "BM25 · Stanza + LLM"]]);
    add("embedding_model", "Embedding", Object.keys(data.dimension_collections).map(m => [m, m]));
    fields.embedding_model.value = data.dimension_collections["eu.cohere.embed-v4:0"]
      ? "eu.cohere.embed-v4:0" : data.default_model;
    add("dimensions", "Размерность", []);
    add("rerank_mode", "Режим реранкера", [["llm", "По Router"], ["on", "Всегда"], ["off", "Без реранкера"],
      ["oracle", "Oracle · тип из эталона"]]);
    fields.rerank_mode.value = "on";
    add("candidate_depth", "Кандидатов для реранкера", [10, 20, 30, 50].map(n => [String(n), String(n)]));
    fields.candidate_depth.value = "20";
    const pipeline = document.getElementById(prefix + "-pipeline");
    const strategy = document.getElementById(prefix + "-strategy");
    const reranker = document.getElementById(prefix + "-reranker");
    function sync() {
      const variants = data.dimension_collections[fields.embedding_model.value] || {};
      const oldSize = fields.dimensions.value;
      fields.dimensions.replaceChildren(...Object.keys(variants).map(n => new Option(n, n)));
      fields.dimensions.value = variants[oldSize] ? oldSize : String(data.default_dimensions[fields.embedding_model.value]);
      const available = variants[fields.dimensions.value] || {};
      for (const option of strategy.options) option.disabled = !(option.value in available);
      if (strategy.selectedOptions[0]?.disabled) strategy.value = [...strategy.options].find(o => !o.disabled)?.value || "";
      const oracle = fields.rerank_mode.querySelector('[value="oracle"]');
      oracle.disabled = pipeline.value.startsWith("agentic");
      if (oracle.disabled && fields.rerank_mode.value === "oracle") fields.rerank_mode.value = "llm";
      fields.candidate_depth.disabled = fields.rerank_mode.value === "off";
      reranker.disabled = fields.rerank_mode.value === "off";
    }
    fields.embedding_model.onchange = sync;
    fields.dimensions.onchange = () => {
      const size = fields.dimensions.value;
      const available = data.dimension_collections[fields.embedding_model.value]?.[size] || {};
      for (const option of strategy.options) option.disabled = !(option.value in available);
      if (strategy.selectedOptions[0]?.disabled) strategy.value = [...strategy.options].find(o => !o.disabled)?.value || "";
    };
    pipeline.addEventListener("change", sync);
    fields.rerank_mode.addEventListener("change", sync);
    sync();
    settings[prefix] = {grid, fields, sync};
  }
  let syncing = false;
  const sharedNames = ["dataset", "pipeline", "strategy", "reranker", "run-k"];
  const element = (prefix, name) => document.getElementById(prefix + "-" + name);
  function copy(from, to) {
    const a = settings[from], b = settings[to];
    for (const name of ["method", "embedding_model", "dimensions", "rerank_mode", "candidate_depth"])
      b.fields[name].value = a.fields[name].value;
    element(to, "pipeline").value = element(from, "pipeline").value;
    b.sync();
    b.fields.dimensions.value = a.fields.dimensions.value;
    b.sync();
    const changed = [];
    for (const name of sharedNames) {
      const target = element(to, name), value = element(from, name).value;
      if (target.value !== value) { target.value = value; changed.push(target); }
    }
    const limit = prefix => element(prefix, prefix === "gen" ? "size" : "limit");
    if (limit(to).value !== limit(from).value) limit(to).value = limit(from).value;
    for (const target of changed) target.dispatchEvent(new Event("change", {bubbles:true}));
    document.dispatchEvent(new CustomEvent("retriever-settings-changed", {detail:to}));
  }
  for (const prefix of ["ragas", "gen"]) {
    const target = prefix === "gen" ? "ragas" : "gen";
    const changed = event => {
      const control = event.target;
      const names = [...sharedNames, prefix === "gen" ? "size" : "limit"];
      if (!control.dataset.retrieverField && !names.some(n => control.id === prefix + "-" + n)) return;
      if (syncing) return;
      const targetGrid = settings[target].grid;
      if (targetGrid.inert || targetGrid.closest("fieldset:disabled")) return;
      syncing = true;
      try {
        copy(prefix, target);
        document.dispatchEvent(new CustomEvent("retriever-settings-changed", {detail:prefix}));
      } finally { syncing = false; }
    };
    settings[prefix].grid.addEventListener("change", changed);
  }
}

function retrieverMetrics() {
  return ["context_precision", "context_recall"];
}

function readRetrieverSettings(prefix, topK) {
  const get = name => document.getElementById(prefix + "-" + name).value;
  const field = name => document.querySelector("#" + prefix + "-pipeline").closest(".gen-grid")
    .querySelector('[data-retriever-field="' + name + '"]').value;
  return {pipeline:get("pipeline"), strategy:get("strategy"), reranker:get("reranker"),
    method:field("method"), embedding_model:field("embedding_model"), dimensions:Number(field("dimensions")),
    rerank_mode:field("rerank_mode"), candidate_depth:Number(field("candidate_depth")), top_k:Number(topK),
    per_subquestion:5};
}
const kinds = { text: "Текст", tariff: "Тариф", table: "Таблица" };
const agenticModes = ["agentic", "agentic_hyde"];
const number = new Intl.NumberFormat("ru", { maximumFractionDigits: 3 });
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text != null) item.textContent = text;
  if (className) item.className = className;
  return item;
}

const employeeView = location.pathname.startsWith("/employee");
const multiRoView = location.pathname === "/multi_ro" || location.pathname.startsWith("/multi_ro/");
const multiView = multiRoView || location.pathname === "/multi" || location.pathname.startsWith("/multi/");
if (multiView) {
  document.querySelector(".intro p").textContent = "50 пилотных вопросов с несколькими необходимыми фрагментами. Эталонные ответы требуют проверки.";
  elements["noise-view"].hidden = true;
}
if (employeeView) {
  document.title = "Запросы сотрудников · Retriever Eval";
  document.querySelector(".intro h1").textContent = "Запросы сотрудников";
  document.querySelector(".intro p").textContent = "Синтетические обращения с шумом. Для полного ответа нужны два или три чанка.";
}
async function request(url, options) {
  if (employeeView) url = "/employee" + url;
  else if (multiView) url = (multiRoView ? "/multi_ro" : "/multi") + url;
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Ошибка запроса.");
  return data;
}

elements["reload-aws"].addEventListener("click", async () => {
  const button = elements["reload-aws"];
  const status = elements["aws-status"];
  button.disabled = true;
  status.textContent = "Загрузка…";
  try {
    await request("/api/reload-aws", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    });
    status.textContent = "Ключ загружен из .env";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

function filtered() {
  const term = elements.query.value.trim().toLocaleLowerCase();
  return state.cases.filter(item =>
    (!elements.language.value || item.language === elements.language.value) &&
    (!elements.scope.value || item.scope === elements.scope.value) &&
    (!elements.kind.value || item.kind === elements.kind.value) &&
    `${item.id} ${item.question}`.toLocaleLowerCase().includes(term)
  );
}

let collectionSupport = null;
function syncStrategyAvailability() {
  if (!collectionSupport) return;
  const models = state.view === "statistics"
    ? Array.from(elements["compare-models"].querySelectorAll("input:checked"), box => JSON.parse(box.value))
    : [{model: elements["embedding-model"].value, dimensions: Number(elements.dimensions.value)}];
  const boxes = Array.from(elements.strategies.querySelectorAll("input"));
  for (const box of boxes) {
    const available = models.length > 0 && models.every(({model, dimensions}) =>
      Boolean(collectionSupport[model]?.[dimensions]?.[box.value]));
    box.disabled = state.running || !available;
    if (!available) box.checked = false;
    box.parentElement.title = available ? collectionSupport[models[0].model][models[0].dimensions][box.value]
      : "Недоступно для выбранной модели embeddings";
  }
  if (models.length && !boxes.some(box => box.checked && !box.disabled)) {
    const first = boxes.find(box => !box.disabled);
    if (first) first.checked = true;
  }
}

function strategies() {
  return Array.from(elements.strategies.querySelectorAll("input:checked:not(:disabled)"), input => input.value);
}

function controls() {
  syncStrategyAvailability();
  const selected = strategies().length > 0;
  const comparing = state.view === "statistics";
  const mode = elements["rerank-mode"];
  const decomposed = comparing && elements["stats-pipeline"].value !== "standard";
  elements["rerank-settings"].hidden = state.view !== "questions";
  const selectedModes = selectedSearchModes();
  elements["compare-bge"].hidden = !decomposed && !selectedModes.some(value => value.includes(":"));
  elements["compare-router-note"].hidden = !decomposed && !selectedModes.some(value => value.endsWith(":llm"));
  mode.disabled = elements["unload-reranker"].disabled = state.running;
  elements.reranker.disabled = state.running;
  elements["rerank-depth"].disabled = state.running || mode.value === "off";
  const plan = comparisonPlan();
  const groupSize = comparisonCases().length;
  const useRrfK = comparing ? plan.some(job => hybridMethods.includes(job.method))
    : state.view !== "rrf" && hybridMethods.includes(elements.method.value);
  for (const id of ["method", "embedding-model", "dimensions"]) elements[id].closest("label").hidden = comparing;
  elements.comparison.hidden = !comparing;
  for (const box of elements.comparison.querySelectorAll("input, select, button")) box.disabled = state.running;
  for (const box of elements["compare-extra"].querySelectorAll('input[value$=":oracle"]')) {
    if (agenticModes.includes(elements["stats-pipeline"].value)) box.checked = false;
    box.disabled = state.running || agenticModes.includes(elements["stats-pipeline"].value);
  }
  elements["compare-count"].textContent = plan.length && selected
    ? `Комбинаций: ${plan.length * strategies().length} · Вопросов на каждую: ${groupSize} из ${state.cases.length}. Для новых эмбеддингов возможны платные запросы.`
    : !selected ? "Выберите стратегию чанкинга в разделе стратегий." : !selectedSearchModes().length
      ? "Выберите метод поиска." : "Выберите модель и размерность.";
  const rrfInput = elements["question-rrf-k"];
  elements["question-rrf-setting"].hidden = !useRrfK;
  rrfInput.disabled = state.running || !useRrfK || !state.cases.length;
  elements.run.disabled = state.running || !state.selected || !selected;
  elements.batch.disabled = state.running || !filtered().length || !selected;
  elements["run-all"].disabled = !plan.length || state.running || !groupSize || !selected;
  elements["run-rrf"].disabled = state.running || !state.cases.length || !selected;
  elements["rrf-values"].disabled = state.running;
  elements["rrf-language"].disabled = state.running;
  elements.stop.hidden = !state.running;

  elements.method.disabled = state.running;
  elements["embedding-model"].disabled = state.running || !state.cases.length;
  elements.dimensions.disabled = state.running || elements.dimensions.options.length < 2;
}

function changeView(view) {
  const diagram = view === "architecture";
  elements.architecture.hidden = !diagram;
  const noise = view === "noise";
  elements["noise-panel"].hidden = !noise;
  elements["noise-view"].setAttribute("aria-pressed", String(noise));
  elements["dataset-size"].style.visibility = noise ? "hidden" : "";
  const ragas = view === "ragas";
  elements["ragas-panel"].hidden = !ragas;
  elements["ragas-view"].setAttribute("aria-pressed", String(ragas));
  const generation = view === "generation" || view === "retrieval-generation";
  elements["gen-panel"].hidden = !generation;
  elements["gen-view"].setAttribute("aria-pressed", String(view === "generation"));
  elements["retrieval-gen-view"].setAttribute("aria-pressed", String(view === "retrieval-generation"));
  if (generation) elements["gen-view"].dispatchEvent(new CustomEvent("generation-source", {detail:view === "generation" ? "gold" : "v2"}));
  elements.workbench.hidden = diagram || noise || generation || ragas;
  elements["architecture-view"].setAttribute("aria-pressed", String(diagram));
  if (diagram || location.hash === "#architecture") {
    history.replaceState(null, "", location.pathname + location.search + (diagram ? "#architecture" : ""));
  }
  if (diagram || noise || generation || ragas) {
    for (const id of ["question-view", "statistics-view", "rrf-view"]) elements[id].setAttribute("aria-pressed", "false");
    return;
  }
  state.view = view;
  const questions = view === "questions";
  const statistics = view === "statistics";
  const rrf = view === "rrf";
  elements["question-view"].setAttribute("aria-pressed", String(questions));
  elements["statistics-view"].setAttribute("aria-pressed", String(statistics));
  elements["rrf-view"].setAttribute("aria-pressed", String(rrf));
  elements.workbench.classList.toggle("statistics-mode", !questions);
  for (const id of ["sidebar", "selected-panel", "result-panel", "run", "batch"]) {
    elements[id].hidden = !questions;
  }
  elements.summary.hidden = !questions || !state.hasSummary;
  elements.statistics.hidden = !statistics;
  elements["run-all"].hidden = !statistics;
  elements["rrf-panel"].hidden = !rrf;
  elements["run-rrf"].hidden = !rrf;
  for (const option of elements.method.options) {
    option.disabled = rrf && !hybridMethods.includes(option.value);
  }
  if (rrf && !hybridMethods.includes(elements.method.value)) elements.method.value = "hybrid_stanza_llm";
  controls();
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
    if (item.noise_type) button.append(node("span", item.noise_type + " · " + item.evidence_count + " фрагм.", "item-meta"));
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
      if (chunk.normalized_text !== undefined) {
        group.append(node("p", `Эталонный чанк после нормализации ${caseData.normalization_label}`, "chunk-source"));
        const text = node("pre");
        const queryTokens = new Set((caseData.normalized_question || "").split(/\s+/).filter(Boolean));
        const tokens = (chunk.normalized_text || "").split(/\s+/).filter(Boolean);
        if (!tokens.length) text.textContent = "Нет токенов";
        tokens.forEach((token, index) => {
          if (index) text.append(document.createTextNode(" "));
          text.append(queryTokens.has(token) ? node("mark", token) : document.createTextNode(token));
        });
        group.append(text);
      }
    }
    elements.expected.append(group);
  }
  elements.reference.hidden = false;
}

async function selectQuestion(id) {
  if (state.running) return;
  state.selected = id;
  state.reference = null;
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
    const method = elements.method.value;
    const caseData = await request(`/api/cases/${id}?method=${encodeURIComponent(method)}`);
    if (state.selected === id && elements.method.value === method) {
      state.reference = caseData;
      reference(caseData);
    }
  } catch (error) {
    if (state.selected === id) status(error.message, true);
  }
}

function rerankDepth() {
  return elements["rerank-mode"].value === "off" ? 0 : Number(elements["rerank-depth"].value);
}

for (const id of ["rerank-mode", "rerank-depth", "reranker"]) {
  elements[id].addEventListener("change", () => {
    const mode = elements["rerank-mode"].value;
    elements["rerank-note"].textContent = mode === "llm"
      ? "LLM Router отключает реранкер для прямых запросов по тарифам. Классификация в OpenAI платная. Cohere отправляет текст в Bedrock и тарифицируется."
      : rerankDepth()
      ? (elements.reranker.value === "llm" ? "LLM оценивает список чанков через Bedrock; запрос платный." : elements.reranker.value === "qwen" ? "Qwen3 оценивает чанки локально." : elements.reranker.value === "amazon" ? "Amazon отправляет вопрос и чанки в Bedrock; запрос платный." : elements.reranker.value === "cohere" ? "Cohere отправляет вопрос и тексты чанков в Bedrock; запрос платный." : "BGE оценивает вопрос и текст чанка локально.") : "";
    controls();
  });
}
async function unloadReranker(event) {
  const button = event.currentTarget;
  const note = elements[button.id === "compare-unload" ? "compare-bge-status" : "rerank-note"];
  button.disabled = true;
  try {
    await request("/api/unload-reranker", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    });
    note.textContent = "Локальные модели выгружены. Оценки сохранены в SQLite.";
  } catch (error) {
    note.textContent = error.message;
  } finally {
    button.disabled = state.running;
  }
}
for (const id of ["unload-reranker", "compare-unload"]) elements[id].addEventListener("click", unloadReranker);

async function search(id, strategy, method, model, dimensions, signal, rrfK, metricsOnly = false, depth = 0, rerankMode = "llm") {
  const body = JSON.stringify({
    id, strategy, method, embedding_model: model, dimensions, rrf_k: rrfK, metrics_only: metricsOnly, rerank_candidates: depth,
    reranker: state.view === "statistics" ? elements["compare-reranker"].value : elements.reranker.value,
    pipeline: state.view === "statistics" ? elements["stats-pipeline"].value : "standard",
    rerank_mode: rerankMode,
  });
  for (let attempt = 0; ; attempt++) {
    try {
      const data = await request("/api/search", {
        method: "POST", headers: { "Content-Type": "application/json" }, body, signal,
      });
      return { strategy, ...data };
    } catch (error) {
      if (signal.aborted) throw error;
      const disconnected = error instanceof TypeError;
      if (metricsOnly && disconnected && attempt < 2) {
        await new Promise(resolve => setTimeout(resolve, 500 * (attempt + 1)));
        continue;
      }
      const reason = disconnected ? "Нет ответа от Retriever Eval на порту 8090" : error.message;
      return { strategy, disconnected, error: id + " · " + reason };
    }
  }
}

async function prepareEmbeddings(items, method, model, dimensions, signal) {
  if (items.length < 2 || (!hybridMethods.includes(method) && method !== "semantic" && !expandedMethods.includes(method))) return;
  try {
    await request("/api/prepare-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: items.map(item => item.id), method, embedding_model: model, dimensions }),
      signal,
    });
  } catch (error) {
    if (signal.aborted) throw error;
  }
}

function showResult(result, questionId, method) {
  const group = node("article", null, "result-group");
  group.append(node("h3", result.strategy));
  if (result.route) group.append(node("p", result.route === "tariff" ? "LLM Router · тариф, без реранкера" : "LLM Router · общий вопрос, с реранкером", "muted"));
  if (result.collection) group.append(node("p", result.collection, "chunk-source"));
  if (result.error) {
    group.append(node("p", result.error, "error"));
    return group;
  }
  const { metrics } = result;
  if (result.expanded_question) {
    if (method === "hybrid_stanza_llm") {
      group.append(node("p", "Векторный поиск использует исходный вопрос.", "chunk-source"));
    }
    group.append(node("p", "Расширение LLM для BM25", "chunk-source"));
    group.append(node("pre", result.expanded_question));
  }
  group.append(node("p",
    `Hit@5: ${metrics.hit ? "да" : "нет"} · Hit@10: ${metrics.hit_at_10 ? "да" : "нет"} · Ранг подходящего чанка: ${metrics.first_rank ?? "вне топ‑10"} · Покрытие топ‑5: ${metrics.complete ? "полное" : "неполное"}`,
    "muted"
  ));
  if (metrics.missing_evidence_ids.length) {
    group.append(node("p", `Не найдено доказательств: ${metrics.missing_evidence_ids.join(", ")}.`, "muted"));
  }
  if (result.normalized_question !== undefined) {
    group.append(node("p", "Запрос BM25 после Stanza", "chunk-source"));
    group.append(node("pre", result.normalized_question || "Нет токенов"));
  }
  if (!result.hits.length) group.append(node("p", "Выдача пуста.", "muted"));
  result.hits.forEach((hit, index) => {
    const { id, metadata, embedding_text: text } = hit.chunk;
    const item = node("details", null, hit.evidence_ids.length ? "hit" : "");
    const label = hit.evidence_ids.length ? ` · Доказательства ${hit.evidence_ids.join(", ")}` : "";
    const score = hit.rerank_score != null
      ? ` · Реранкер ${number.format(hit.rerank_score)} · исходный ранг ${hit.original_rank}`
      : hit.score == null ? "" : ` · Score ${number.format(hit.score)}`;
    item.append(node("summary", `№ ${index + 1}${label}${score}`));
    item.append(node("p", `${metadata.source} · стр. ${metadata.pages.join(", ")}`, "chunk-source"));
    item.append(node("p", id, "chunk-source"));
    item.append(node("pre", text));
    if (hit.normalized_text !== undefined) {
      item.append(node("p", "Чанк после нормализации", "chunk-source"));
      item.append(node("pre", hit.normalized_text || "Нет токенов"));
    }
    group.append(item);
  });
  return group;
}

function showResults(id, method, model, results) {
  elements["results-method"].textContent = `${id} · ${methods[method]} · ${model}`;
  elements.results.replaceChildren(...results.map(result => showResult(result, id, method)));
  const normalized = results.find(result => result.normalized_question !== undefined);
  if (state.reference && id === state.selected && method === elements.method.value && normalized) {
    state.reference.normalized_question = normalized.normalized_question;
    reference(state.reference);
  }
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

function showSummary(totals, processed, target, method, model) {
  state.hasSummary = true;
  elements.summary.hidden = state.view !== "questions";
  elements["summary-note"].textContent =
    `${methods[method]} · ${model} · обработано ${processed} из ${target}. Метрики рассчитаны по успешным запросам.`;
  elements["summary-table"].replaceChildren(metricsTable([{ totals }], false));
}

function metricsTable(jobs, comparison) {
  const table = node("table");
  const heading = node("tr");
  const headings = ["Стратегия", "Успешно", "Ошибки", "Hit@5", "Complete@5", "Hit@10", "Complete@10", "MRR@5"];
  if (comparison) headings.unshift("Метод", "Модель · размерность");

  for (const title of headings) {
    const cell = node("th", title);
    cell.scope = "col";
    heading.append(cell);
  }
  const head = node("thead");
  head.append(heading);
  const body = node("tbody");
  for (const job of jobs) for (const [strategy, stats] of Object.entries(job.totals)) {
    const row = node("tr");
    const metric = (value, format) => stats.ok ? format.format(value / stats.ok) : "—";
    const hit = value => stats.ok ? `${value} / ${stats.ok} (${metric(value, percent)})` : "—";
    const complete10 = stats.completeAt10Known
      ? `${stats.completeAt10} / ${stats.completeAt10Known} (${percent.format(stats.completeAt10 / stats.completeAt10Known)})` : "—";
    const values = [strategy, stats.ok, stats.errors, hit(stats.hit), hit(stats.complete), hit(stats.hitAt10), complete10, metric(stats.rr, number)];
    if (comparison) values.unshift(job.title, job.label);

    for (const value of values) row.append(node("td", value));
    body.append(row);
  }
  table.append(head, body);
  return table;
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

async function classifyQuestions(items, signal) {
  const routes = new Map();
  for (let i = 0; i < items.length; i += 20) {
    const ids = items.slice(i, i + 20).map(item => item.id);
    status(`LLM Router · классификация вопросов ${i + 1}–${i + ids.length} из ${items.length}`);
    const data = await request("/api/route", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal,
      body: JSON.stringify({ids}),
    });
    for (const id of ids) {
      if (!["tariff", "general"].includes(data.routes[id])) throw new Error("Нет решения LLM Router для " + id);
      routes.set(id, data.routes[id]);
    }
  }
  return routes;
}

function routerReport(items, routes) {
  const panel = elements["router-report"];
  panel.replaceChildren();
  panel.hidden = !routes;
  if (!routes) return;
  const matrix = [[0, 0], [0, 0]];
  const mistakes = [];
  for (const item of items) {
    if (!routes.has(item.id)) continue;
    const actual = Number(item.kind !== "tariff");
    const predicted = Number(routes.get(item.id) !== "tariff");
    matrix[actual][predicted]++;
    if (actual !== predicted) mistakes.push(item.id);
  }
  const [[tp, fn], [fp, tn]] = matrix;
  const n = tp + fn + fp + tn;
  const ratio = (a, b) => b ? percent.format(a / b) : "—";
  panel.append(node("h3", "LLM Router · классификация вопросов"));
  panel.append(node("p", `Оценено ${n} из ${items.length} · Accuracy ${ratio(tp + tn, n)} · Precision по тарифам ${ratio(tp, tp + fp)} · Recall по тарифам ${ratio(tp, tp + fn)} · С BGE ${fn + tn}`, "muted"));
  const wrap = node("div", null, "table-wrap");
  const table = node("table");
  for (const [i, cells] of [["Эталон", "Тариф · без реранкера", "Общий · с реранкером"],
    ["Тарифы", tp, fn], ["Не тарифы", fp, tn]].entries()) {
    const row = node("tr");
    cells.forEach((value, j) => row.append(node(i && j ? "td" : "th", value)));
    table.append(row);
  }
  wrap.append(table);
  panel.append(wrap);
  if (mistakes.length) {
    const details = node("details");
    details.append(node("summary", `Ошибки классификации · ${mistakes.length}`), node("p", mistakes.join(", "), "muted"));
    panel.append(details);
  }
}

async function run(scope) {
  if (state.running) return;
  const batch = scope === "filtered";
  const items = batch ? filtered() : state.cases.filter(item => item.id === state.selected);
  const selected = strategies();
  const method = elements.method.value;
  const model = elements["embedding-model"].value;
  const dimensions = Number(elements.dimensions.value);
  const input = elements["question-rrf-k"];
  const useRrfK = hybridMethods.includes(method);
  if (useRrfK && !input.reportValidity()) return;
  const rrfK = useRrfK ? input.valueAsNumber : undefined;
  const depth = rerankDepth();
  const useRouter = elements["rerank-mode"].value === "llm";
  const modelLabel = `${model} (${dimensions})${useRouter ? ` · Реранкер Top-${depth} · LLM Router` : depth ? ` · Реранкер top-${depth}` : ""}${useRrfK ? ` · rrf_k = ${rrfK}` : ""}`;
  const totals = emptyTotals(selected);
  state.running = true;
  state.controller = new AbortController();
  controls();
  const signal = state.controller.signal;
  status("Поиск выполняется…");
  let processed = 0;
  let allFailed = false;
  if (batch) startBatch(method, modelLabel, selected);
  if (batch) showSummary(totals, processed, items.length, method, modelLabel);
  try {
    const routes = useRouter ? await classifyQuestions(items, signal) : new Map();
    for (let index = 0; index < items.length; index++) {
      if (index % 20 === 0) {
        await prepareEmbeddings(items.slice(index, index + 20), method, model, dimensions, signal);
      }
      const item = items[index];
      const route = routes.get(item.id);
      const results = await Promise.all(selected.map(strategy => search(item.id, strategy, method, model, dimensions, signal, rrfK, false, route === "tariff" ? 0 : depth)));
      if (route) for (const result of results) result.route = route;
      if (batch) recordBatchResult(item, results);
      if (!batch || item.id === state.selected) showResults(item.id, method, modelLabel, results);
      processed += 1;
      accumulate(totals, results, item.id);
      if (batch) showSummary(totals, processed, items.length, method, modelLabel);
      allFailed = processed === 1 && results.every(result => result.error);
      if (allFailed) {
        showResults(item.id, method, modelLabel, results);
        status(results.map(result => `${result.strategy} · ${result.error}`).join("\n"), true);
        break;
      }
    }
    if (!allFailed) status("");
  } catch (error) {
    status(signal.aborted ? `Прогон остановлен. Обработано вопросов: ${processed}.` : error.message, !signal.aborted);
  } finally {
    state.running = false;
    state.controller = null;
    controls();
  }
}

function svgNode(tag, attributes, label) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (label != null) element.textContent = label;
  return element;
}

function chartFile(chart, title, subtitle, series, colors) {
  const {width, height} = chart.viewBox.baseVal;
  const measure = document.createElement("canvas").getContext("2d");
  const labels = series.map((key, i) => ({key, color: colors[i % colors.length]}));
  measure.font = "14px Arial";
  let x = 24, y = 91;
  const legend = [];
  for (const {key, color} of labels) {
    const size = measure.measureText(key).width + 44;
    if (x + size > width + 24) { x = 24; y += 24; }
    legend.push(svgNode("rect", {x, y: y - 11, width: 16, height: 11, fill: color, rx: 2}),
      svgNode("text", {x: x + 22, y, "font-size": 14}, key));
    x += size;
  }
  const w = width + 48, h = height + y + 38;
  const root = svgNode("svg", {width: w, height: h, viewBox: `0 0 ${w} ${h}`,
    "font-family": "Arial, sans-serif", color: "#182921", fill: "#182921"});
  root.append(svgNode("rect", {width: w, height: h, fill: "white"}));
  for (const [text, top, size, weight] of [[title, 35, 20, 700], [subtitle, 61, 14, 400]]) {
    measure.font = `${weight} ${size}px Arial`;
    const fontSize = size * Math.min(1, width / Math.max(1, measure.measureText(text).width));
    root.append(svgNode("text", {x: 24, y: top, "font-size": fontSize, "font-weight": weight}, text));
  }
  const plot = svgNode("g", {transform: `translate(24 ${y + 16})`});
  plot.append(...Array.from(chart.children, child => child.cloneNode(true)));
  root.append(...legend, plot);
  return {blob: new Blob([new XMLSerializer().serializeToString(root)], {type: "image/svg+xml;charset=utf-8"}), w, h};
}

async function chartPng({blob, w, h}) {
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const canvas = document.createElement("canvas");
    const scale = Math.min(2, 16384 / w, 16384 / h);
    canvas.width = Math.ceil(w * scale);
    canvas.height = Math.ceil(h * scale);
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    const png = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    if (!png) throw new Error("PNG");
    return png;
  } finally { URL.revokeObjectURL(url); }
}

function chartDownloads(chart, title, subtitle, series, colors) {
  const controls = node("div", null, "actions chart-downloads");
  const message = node("span", "", "muted");
  message.setAttribute("role", "status");
  for (const format of ["PNG", "SVG"]) {
    const button = node("button", "Скачать " + format);
    button.type = "button";
    button.setAttribute("aria-label", `Скачать ${format} · ${title}`);
    button.onclick = async () => {
      message.textContent = "";
      button.disabled = true;
      try {
        const file = chartFile(chart, title, subtitle, series, colors);
        const blob = format === "PNG" ? await chartPng(file) : file.blob;
        const link = node("a");
        link.download = title.replace(/[^\p{L}\d@.-]+/gu, "_").slice(0, 104) + "." + format.toLowerCase();
        link.href = URL.createObjectURL(blob);
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      } catch {
        message.textContent = "Не удалось сохранить " + format + ". Попробуйте другой формат.";
      } finally { button.disabled = false; }
    };
    controls.append(button);
  }
  controls.append(message);
  return controls;
}

function renderRrfChart(values, totals) {
  const container = elements["rrf-chart"];
  container.replaceChildren();
  const plotted = Object.entries(totals).filter(([, stats]) => stats.ok);
  if (!plotted.length) return;

  const chart = svgNode("svg", { viewBox: "0 0 760 324", role: "img",
    "aria-label": "График Hit@5 от rrf_k. Точные значения приведены в таблице." });
  const left = 56, right = 730, top = 18, bottom = 270;
  const lower = values[0], upper = values.at(-1);
  const x = k => lower === upper ? (left + right) / 2 : left + (right - left) * (k - lower) / (upper - lower);
  const y = hit => bottom - (bottom - top) * hit;
  const colors = ["#24684e", "#3057a2", "#a04b19", "#825498"];
  const label = (text, px, py, anchor) => svgNode("text", {
    x: px, y: py, "text-anchor": anchor, fill: "currentColor", "font-size": 13,
  }, text);

  for (const ratio of [0, .25, .5, .75, 1]) {
    chart.append(svgNode("line", { x1: left, x2: right, y1: y(ratio), y2: y(ratio), stroke: "#d5e0d6" }));
    chart.append(label(percent.format(ratio), left - 9, y(ratio) + 4, "end"));
  }
  const interval = Math.max(1, Math.ceil((upper - lower) / 5));
  for (let k = lower; k < upper; k += interval) chart.append(label(k, x(k), bottom + 21, "middle"));
  chart.append(label(upper, x(upper), bottom + 21, "middle"));
  chart.append(label("rrf_k", (left + right) / 2, 314, "middle"));

  const legend = node("ul", null, "rrf-legend");
  plotted.forEach(([strategy, stats], index) => {
    const color = colors[index % colors.length];
    const coordinates = values.map(k => [x(k), y(stats.hits[k] / stats.ok)]);
    chart.append(svgNode("polyline", {
      points: coordinates.map(pair => pair.join(",")).join(" "),
      fill: "none", stroke: color, "stroke-width": 2.5,
    }));
    coordinates.forEach(([cx, cy], i) => {
      const mark = svgNode("circle", { cx, cy, r: 3.5, fill: color });
      const k = values[i];
      mark.append(svgNode("title", {}, `${strategy} · k=${k} · ${stats.hits[k]}/${stats.ok}`));
      chart.append(mark);
    });
    const item = node("li");
    const swatch = svgNode("svg", { viewBox: "0 0 18 10", "aria-hidden": "true" });
    swatch.append(svgNode("line", { x1: 0, x2: 18, y1: 5, y2: 5, stroke: color, "stroke-width": 3 }));
    item.append(swatch, document.createTextNode(strategy));
    legend.append(item);
  });
  container.append(chartDownloads(chart, "Hit@5 по значениям rrf_k", elements["rrf-info"].textContent,
    plotted.map(([strategy]) => strategy), colors), chart, legend);
}

function showRrf(values, totals) {
  renderRrfChart(values, totals);
  const table = node("table");
  const head = node("thead");
  const headings = node("tr");
  for (const name of ["rrf_k", ...Object.keys(totals)]) {
    const cell = node("th", name);
    cell.scope = "col";
    headings.append(cell);
  }
  head.append(headings);
  const body = node("tbody");
  for (const k of values) {
    const row = node("tr");
    const key = node("th", k);
    key.scope = "row";
    row.append(key);
    for (const stats of Object.values(totals)) {
      row.append(node("td", stats.ok
        ? `${stats.hits[k]} / ${stats.ok} (${percent.format(stats.hits[k] / stats.ok)})`
        : "—"));
    }
    body.append(row);
  }
  table.append(head, body);
  elements["rrf-table"].replaceChildren(table);
}

async function runRrf() {
  if (state.running) return;
  const tokens = elements["rrf-values"].value.trim().split(/[,\s]+/);
  const values = [...new Set(tokens.map(Number))].sort((a, b) => a - b);
  if (tokens.some(token => !/^\d+$/.test(token) || Number(token) > 10000) || values.length > 20) {
    status("Укажите от 1 до 20 целых значений rrf_k в диапазоне 0–10 000.", true);
    return;
  }
  const language = elements["rrf-language"].value;
  const items = state.cases.filter(item => !language || item.language === language);
  const selected = strategies();
  if (!items.length || !selected.length) return;
  const method = elements.method.value;
  const model = elements["embedding-model"].value;
  const dimensions = Number(elements.dimensions.value);
  const totals = Object.fromEntries(selected.map(strategy => [strategy, {
    ok: 0, errors: 0, lastError: "", hits: Object.fromEntries(values.map(k => [k, 0])),
  }]));
  state.running = true;
  state.controller = new AbortController();
  controls();
  status("");
  elements["rrf-chart"].replaceChildren();
  elements["rrf-table"].replaceChildren();
  const signal = state.controller.signal;
  let processed = 0;
  const showProgress = () => {
    elements["rrf-info"].textContent =
      `${methods[method]} · ${model} (${dimensions}) · ${language.toUpperCase() || "все языки"} · ${processed} / ${items.length} вопросов`;
  };
  showProgress();
  try {
    for (let index = 0; index < items.length; index++) {
      if (index % 20 === 0) {
        await prepareEmbeddings(items.slice(index, index + 20), method, model, dimensions, signal);
      }
      const item = items[index];
      await Promise.all(selected.map(async strategy => {
        const stats = totals[strategy];
        try {
          const data = await request("/api/rrf", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              id: item.id, strategy, method, embedding_model: model, dimensions, rrf_values: values,
            }),
            signal,
          });
          stats.ok++;
          for (const k of values) stats.hits[k] += Number(data.hits_at_5[k]);
        } catch (error) {
          if (signal.aborted) throw error;
          stats.errors++;
          stats.lastError = error.message;
        }
      }));
      processed++;
      showProgress();
      if (processed === 1 && Object.values(totals).every(stats => !stats.ok)) break;
    }
  } catch (error) {
    status(signal.aborted ? `Прогон остановлен. Обработано вопросов: ${processed}.` : error.message, !signal.aborted);
  } finally {
    const errors = Object.entries(totals).filter(([, stats]) => stats.errors);
    if (errors.length && !signal.aborted) {
      status(errors.map(([strategy, stats]) => `${strategy} · ошибок: ${stats.errors} · ${stats.lastError}`).join("\n"), true);
    }
    showRrf(values, totals);
    state.running = false;
    state.controller = null;
    controls();
  }
}

for (const name of ["query", "language", "kind", "scope"]) elements[name].addEventListener("input", showList);
elements["question-view"].addEventListener("click", () => changeView("questions"));
elements["statistics-view"].addEventListener("click", () => changeView("statistics"));
elements["stats-dataset"].value = multiRoView ? "multi_ro" : multiView ? "multi" : "base";
const requestedPipeline = new URLSearchParams(location.search).get("pipeline");
if (["standard", "decomposed", ...agenticModes].includes(requestedPipeline)) elements["stats-pipeline"].value = requestedPipeline;
elements["stats-dataset"].addEventListener("change", () => {
  const path = {base: "/", multi: "/multi", multi_ro: "/multi_ro"}[elements["stats-dataset"].value];
  const query = new URLSearchParams({view: "statistics", pipeline: elements["stats-pipeline"].value});
  location.assign(path + "?" + query);
});
elements["stats-pipeline"].addEventListener("change", () => {
  comparisonJobs = []; comparisonInfo = null;
  elements["statistics-table"].replaceChildren();
  controls();
});
elements["rrf-view"].addEventListener("click", () => changeView("rrf"));
elements["run-rrf"].addEventListener("click", runRrf);
elements.method.addEventListener("change", () => {
  controls();
  if (state.selected) selectQuestion(state.selected);
});
elements.run.addEventListener("click", () => run("question"));
elements.batch.addEventListener("click", () => run("filtered"));
elements["run-all"].addEventListener("click", runComparison);
for (const id of ["show-chart", "show-method-chart", "line-metric", "line-model"]) {
  elements[id].addEventListener("change", drawComparison);
}
elements.stop.addEventListener("click", () => state.controller?.abort());

request("/api/cases").then(data => {
  initRetrieverSettings(data);
  if (new URLSearchParams(location.search).get("view") === "statistics") changeView("statistics");
  state.cases = data.cases;
  elements["stats-question"].append(...data.cases.map(item =>
    new Option(`${item.id} · ${item.question}`, item.id)));
  setupGeneration(data.cases);

  for (const id of ["scope", "stats-scope"]) {
    elements[id].closest("label").hidden = new Set(data.cases.map(item => item.scope)).size < 2;
  }
  setupComparison(data);
  elements["rrf-values"].value = data.rrf_values.join(", ");
  elements["question-rrf-k"].value = data.default_rrf_k;
  elements["dataset-size"].textContent = `${data.cases.length} контрольных вопросов`;
  elements["statistics-size"].textContent = `${data.cases.length} вопросов`;
  collectionSupport = data.dimension_collections;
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
  for (const strategy of data.strategies || Object.keys(data.collections)) {
    const input = node("input");
    input.type = "checkbox";
    input.value = strategy;
    input.checked = true;
    input.addEventListener("change", controls);
    const label = node("label");
    const updateCollection = () => {
      label.title = data.dimension_collections[modelPicker.value]?.[elements.dimensions.value]?.[strategy] || "Недоступно для выбранной модели embeddings";
    };
    modelPicker.addEventListener("change", updateCollection);
    elements.dimensions.addEventListener("change", updateCollection);
    updateCollection();
    label.append(input, document.createTextNode(strategyLabels[strategy] || strategy));
    elements.strategies.append(label);
  }
  controls();
  selectQuestion(data.cases[0].id);
}).catch(error => status(error.message, true));

let comparisonJobs = [];
let comparisonInfo = null;

function comparisonCases() {
  const scope = elements["stats-scope"].value;
  const kind = elements["stats-kind"].value;
  const language = elements["stats-language"].value;
  const question = elements["stats-question"].value;
  return state.cases.filter(item =>
    (!question || item.id === question) &&
    (!scope || item.scope === scope) &&
    (!language || item.language === language) &&
    (!kind || (kind === "tariff") === (item.kind === "tariff")));
}

for (const id of ["stats-kind", "stats-language", "stats-scope", "stats-question"]) {
  elements[id].addEventListener("change", () => {
    if (id === "stats-question" && elements[id].value) {
      for (const filter of ["stats-kind", "stats-language", "stats-scope"]) elements[filter].value = "";
    } else if (id !== "stats-question") {
      elements["stats-question"].value = "";
    }
    controls();
    updateComparison();
  });
}

function setupComparison(data) {
  function addChoice(group, value, title, checked) {
    const label = node("label");
    const input = node("input");
    input.type = "checkbox";
    input.checked = checked;
    input.value = value;
    input.addEventListener("change", controls);
    label.append(input, document.createTextNode(title));
    elements[group].append(label);
  }
  for (const [method, title] of Object.entries(methods)) {
    if (method === "hybrid_stanza_llm") {
      addChoice("compare-methods", method, "Гибридный · без реранкера", true);
      addChoice("compare-methods", method + ":on", "Гибридный · с реранкером", false);
      addChoice("compare-methods", method + ":llm", "Гибридный · реранкер + LLM Router", false);
    } else {
      addChoice("compare-methods", method, title, false);
      addChoice("compare-extra", method + ":on", title + " · с реранкером", false);
      addChoice("compare-extra", method + ":llm", title + " · реранкер + LLM Router", false);
    }
    addChoice("compare-extra", method + ":oracle", title + " · Oracle", false);
  }
  for (const [model, sizes] of Object.entries(data.dimension_collections)) {
    for (const size of Object.keys(sizes).map(Number)) {
      const name = model.replace("text-embedding-3-", "OpenAI 3 ").replace("amazon.titan-embed-text-v2:0", "Titan v2")
        .replace("eu.cohere.embed-v4:0", "Cohere v4").replace("local/multilingual-e5-small", "Local E5");
      addChoice("compare-models", JSON.stringify({model, dimensions: size, name}), name + " · " + size,
        model === data.default_model && size === data.default_dimensions[model]);
    }
  }
}

function selectedSearchModes() {
  return Array.from(document.querySelectorAll("#compare-methods input:checked, #compare-extra input:checked"),
    box => box.value).filter(value => !agenticModes.includes(elements["stats-pipeline"].value) || !value.endsWith(":oracle"));
}

function comparisonPlan() {
  const checked = id => Array.from(elements[id].querySelectorAll("input:checked"), box => box.value);
  const models = checked("compare-models").map(value => JSON.parse(value));
  return selectedSearchModes().flatMap(choice => {
    const [method, variant = "off"] = choice.split(":");
    const lexical = method.startsWith("bm25");
    return (lexical ? models.slice(0, 1) : models).map(config => ({
      ...config, method, lexical, variant, llm: variant === "llm", oracle: variant === "oracle",
      depth: variant === "off" ? 0 : Number(elements["compare-depth"].value),
      label: lexical ? "Без эмбеддинга" : config.name + " · " + config.dimensions,
    }));
  });
}

function candidateDepth(job, item) {
  if (elements["stats-pipeline"].value !== "standard") return job.depth;
  if (job.llm) {
    const decision = job.routes.get(item.id);
    if (!decision) return null;
    return decision === "tariff" ? 0 : job.depth;
  }
  return job.oracle && item.kind === "tariff" ? 0 : job.depth;
}

function emptyTotals(selected) {
  return Object.fromEntries(selected.map(strategy => [
    strategy, { ok: 0, errors: 0, hit: 0, hitAt10: 0, rr: 0, complete: 0, completeAt10: 0, completeAt10Known: 0, misses: [] },
  ]));
}

function accumulate(totals, results, id) {
  for (const {strategy, error, metrics} of results) {
    const stats = totals[strategy];
    if (error) {
      stats.errors++;
      stats.error = error;
      continue;
    }
    stats.ok++;
    stats.hit += Number(metrics.hit);
    stats.hitAt10 += Number(metrics.hit_at_10);
    stats.rr += metrics.reciprocal_rank;
    stats.complete += Number(metrics.complete);
    if (typeof metrics.complete_at_10 === "boolean") {
      stats.completeAt10Known++;
      stats.completeAt10 += Number(metrics.complete_at_10);
    }
    if (!metrics.hit) stats.misses.push(id);
  }
}

function updateComparison() {
  const items = comparisonCases();
  const count = items.length;
  elements["statistics-size"].textContent = `${count} из ${state.cases.length}`;
  if (!comparisonInfo) return;
  routerReport(items, comparisonInfo.routes);
  const reused = { memory: 0, sqlite: 0 };
  for (const job of comparisonJobs) {
    job.totals = emptyTotals(comparisonInfo.strategies);
    for (const {id} of items) {
      for (const strategy of comparisonInfo.strategies) {
        const result = job.results[strategy].get(id);
        if (!result) continue;
        if (result.source && !job.derived) reused[result.source]++;
        accumulate(job.totals, [result], id);
      }
    }
  }
  elements["statistics-table"].replaceChildren(metricsTable(comparisonJobs, true));
  drawComparison();
  const rows = comparisonJobs.flatMap(job => Object.entries(job.totals).map(([strategy, stats]) =>
    [[job.title, job.label, strategy].join(" · "), stats]));
  const complete = rows.filter(([, s]) => count && s.ok === count).length;
  const missing = comparisonInfo.total * count - rows.reduce((n, [, s]) => n + s.ok, 0);
  elements["statistics-note"].textContent = count
    ? `Полных комбинаций: ${complete} из ${comparisonInfo.total}. Из памяти: ${reused.memory}, из SQLite: ${reused.sqlite}. Таблица учитывает успешные запросы, график — только полные прогоны.` +
      (!state.running && missing ? ` Не хватает результатов: ${missing}. Запустите сравнение для этой группы.` : "")
    : "В этой группе нет вопросов.";
  if (!state.running && count) showMisses(Object.fromEntries(rows));
  else elements.misses.hidden = true;
}

elements["statistics-failures-load"].addEventListener("click", async () => {
  const target = elements["statistics-failures-results"];
  if (state.running) { target.textContent = "Дождитесь завершения прогона."; return; }
  const tasks = [];
  for (const job of comparisonJobs) for (const [strategy, results] of Object.entries(job.results)) {
    for (const [id, result] of results) {
      if (result.metrics?.complete_at_10 === false) tasks.push({job, strategy, id, key: result.cache_key});
    }
  }
  target.replaceChildren();
  if (!tasks.length) { target.textContent = "Нет проверенных вопросов с Complete@10 = 0 в текущем сравнении."; return; }
  const button = elements["statistics-failures-load"];
  button.disabled = true;
  try {
    const collected = [];
    for (let start = 0; start < tasks.length; start += 8) {
      target.textContent = `Загрузка трасс: ${start} из ${tasks.length}…`;
      collected.push(...await Promise.all(tasks.slice(start, start + 8).map(async task => {
        if (!task.key) return {...task, error: "Не указан ключ настроек трассы."};
        try {
          const params = new URLSearchParams({id: task.id, settings: task.key});
          const data = await request(`/api/statistics-traces?${params}`);
          return {...task, data};
        } catch (error) { return {...task, error: error.message}; }
      })));
    }
    target.replaceChildren();
    for (const item of collected) {
      const panel = node("details");
      panel.append(node("summary", `${item.id} · ${item.strategy} · ${item.job.title} · ${item.job.label}`));
      const trace = item.data?.traces?.[0];
      if (!trace) {
        panel.append(node("p", item.error || "Для этих настроек трасса не найдена."));
        target.append(panel);
        continue;
      }
      panel.append(node("p", trace.question));
      const branches = trace.branches || [trace];
      if (trace.branches) for (const [i, branch] of branches.entries()) {
        panel.append(node("p", `${i + 1}. ${branch.question} · ${branch.route} · реранкер ${branch.reranker_applied ? "применён" : "не применён"}`));
      }
      const wrap = node("div", null, "table-wrap"), table = node("table"), header = node("tr");
      for (const title of ["Эталонный чанк", "Vector", "BM25", "Hybrid RRF", "Реранкер / итог ветки", "Общий Top-10"]) header.append(node("th", title));
      table.append(header);
      const ranks = (hits, id) => {
        if (!hits) return "—";
        const rank = hits.findIndex(hit => hit.chunk.id === id);
        return rank < 0 ? "—" : String(rank + 1);
      };
      for (const chunk of item.data.expected_chunks[item.strategy] || []) {
        const row = node("tr"), description = node("td");
        const detail = node("details");
        detail.append(node("summary", `${chunk.id.slice(0, 8)} · эталоны ${chunk.evidence_ids.join(", ")}`));
        detail.append(node("p", chunk.text || "Текст чанка недоступен."));
        description.append(detail); row.append(description);
        for (const stage of ["semantic", "bm25", "rrf", "final"]) {
          row.append(node("td", branches.map(branch => ranks(branch[stage], chunk.id)).join(" / ")));
        }
        row.append(node("td", ranks(trace.final, chunk.id)));
        table.append(row);
      }
      wrap.append(table); panel.append(wrap); target.append(panel);
    }
  } finally { button.disabled = false; }
});

elements["statistics-trace-load"].addEventListener("click", async () => {
  const target = elements["statistics-trace-results"];
  const id = elements["statistics-trace-question"].value;
  target.textContent = "Загрузка…";
  try {
    const data = await request(`/api/statistics-traces?id=${encodeURIComponent(id)}`);
    target.replaceChildren();
    if (!data.traces.length) { target.textContent = "Сохранённых трасс нет. Запустите статистику для этого вопроса."; return; }
    for (const trace of data.traces) {
      const config = trace.settings;
      const panel = node("details");
      panel.append(node("summary", `${trace.updated_at} · ${config.strategy} · ${config.method} · ${config.model} · k=${config.rrf_k ?? "—"} · ${config.pipeline === "agentic_hyde" ? "Agentic + HyDE" : config.pipeline === "agentic" ? "Agentic RAG" : config.pipeline === "decomposed" ? "Decomposed" : "Прежний pipeline"} · ${config.reranker || "без реранкера"}${trace.final_reranker_applied ? " · экспериментальный финальный реранкер" : ""}`));
      if (trace.agent_coverage) panel.append(node("p", `Общий вопрос: ${trace.agent_coverage.covered ? "покрыт" : "покрыт не полностью"}`));
      if (trace.agent_context_status) trace.agent_context_status.forEach((status, index) => {
        panel.append(node("p", `Подвопрос ${index + 1}: ${status.covered ? "покрыт" : "недостаточно данных"}${trace.retried_branches.includes(index) ? " · повторный поиск" : ""} (оценка модели)`));
      });
      const gold = data.expected_chunks[config.strategy] || [];
      const branches = trace.branches || [trace];
      for (const [index, branch] of branches.entries()) {
        panel.append(node("p", `${trace.branches ? `${branch.attempt === "retry" ? "Повторный поиск" : `Подвопрос ${index + 1}`}: ${branch.question} · ${branch.route}` : trace.question} · реранкер ${branch.reranker_applied ? "применён" : "не применён"}`));
        if (branch.hyde) {
          const hypothetical = node("details");
          hypothetical.append(node("summary", "HyDE · текст для векторного поиска"), node("p", branch.hyde));
          panel.append(hypothetical);
        }
        const table = node("table"), header = node("tr");
        for (const name of ["Эталон", "Vector", "BM25", "RRF", "Итог"]) header.append(node("th", name));
        table.append(header);
        for (const chunk of gold) {
          const row = node("tr");
          row.append(node("td", `${chunk.id.slice(0, 8)} · фрагменты ${chunk.evidence_ids.join(", ")}`));
          for (const stage of ["semantic", "bm25", "rrf", "final"]) {
            const hits = branch[stage];
            const rank = hits?.findIndex(hit => hit.chunk.id === chunk.id);
            row.append(node("td", !hits ? "—" : rank < 0 ? `нет в ${hits.length}` : String(rank + 1)));
          }
          table.append(row);
        }
        panel.append(table);
      }
      if (trace.branches) for (const chunk of gold) {
        const rank = trace.final.findIndex(hit => hit.chunk.id === chunk.id);
        if (trace.final_reranker_applied && trace.merged) {
          const before = trace.merged.findIndex(hit => hit.chunk.id === chunk.id);
          panel.append(node("p", `${chunk.id.slice(0, 8)} · после объединения: ${before < 0 ? `нет в ${trace.merged.length}` : before + 1} · после финального реранкера: ${rank < 0 ? `нет в ${trace.final.length}` : rank + 1}`));
        } else {
          panel.append(node("p", `Общий итог · ${chunk.id.slice(0, 8)}: ${rank < 0 ? `нет в ${trace.final.length}` : rank + 1}`));
        }
      }
      target.append(panel);
    }
  } catch (error) { target.textContent = error.message; }
});

async function runComparison() {
  const plan = comparisonPlan();
  const selected = strategies();
  const k = elements["question-rrf-k"];
  const items = comparisonCases();
  elements["statistics-trace-question"].replaceChildren(...items.map(item => new Option(`${item.id} · ${item.question}`, item.id)));
  if (state.running || !items.length || !plan.length || !selected.length || !k.reportValidity()) return;
  const rrfK = k.valueAsNumber;
  state.running = true;
  state.controller = new AbortController();
  const {signal} = state.controller;
  comparisonJobs = [];
  elements["statistics-failures-results"].replaceChildren();
  elements.misses.hidden = true;
  controls();
  const problems = [];
  const force = elements["force-statistics"].checked;
  const byId = new Map(state.cases.map(item => [item.id, item]));
  comparisonInfo = {strategies: selected, total: plan.length * selected.length};
  const count = items.length;
  try {
    if (elements["stats-pipeline"].value === "standard" && plan.some(job => job.llm)) comparisonInfo.routes = await classifyQuestions(items, signal);
    for (const job of plan) {
      if (job.llm) job.routes = comparisonInfo.routes;
      const {method, model, dimensions} = job;
      const rank = hybridMethods.includes(method) ? rrfK : undefined;
      job.title = methods[method] + (rank === undefined ? "" : " · k=" + rank)
        + (job.llm ? ` · Реранкер Top-${job.depth} · LLM Router` : job.oracle ? ` · Oracle ${job.depth}` : job.depth ? ` · Реранкер ${job.depth}` : rank !== undefined ? " · без реранкера" : "");
      if (elements["stats-pipeline"].value !== "standard") job.title = (elements["stats-pipeline"].value === "agentic_hyde" ? "Agentic + HyDE · " : elements["stats-pipeline"].value === "agentic" ? "Agentic RAG · " : "Decomposed · ") + job.title;
      job.results = Object.fromEntries(selected.map(key => [key, new Map()]));
      comparisonJobs.push(job);
      // Reuse matching baseline rows; a missing BGE branch still needs retrieval.
      const branches = elements["stats-pipeline"].value === "standard" && (job.oracle || job.llm) ? comparisonJobs.filter(other => !other.oracle && !other.llm &&
        other.method === method && other.model === model && other.dimensions === dimensions) : [];
      if (branches.length) {
        for (const branch of branches) {
          for (const strategy of selected) {
            for (const [id, result] of branch.results[strategy]) {
              if (candidateDepth(job, byId.get(id)) === branch.depth) {
                job.results[strategy].set(id, result);
              }
            }
          }
        }
        if ([0, job.depth].every(depth => branches.some(branch => branch.depth === depth))) {
          job.derived = true;
          updateComparison();
          continue;
        }
      }
      if (!force) {
        const depths = elements["stats-pipeline"].value === "standard" && (job.oracle || job.llm) ? [0, job.depth] : [job.depth];
        await Promise.all(selected.map(async strategy => {
          for (const depth of depths) {
            const data = await request("/api/statistics", {
              method: "POST", headers: { "Content-Type": "application/json" }, signal,
              body: JSON.stringify({ strategy, method, embedding_model: model, dimensions, rrf_k: rank, rerank_candidates: depth, reranker: elements["compare-reranker"].value, pipeline: elements["stats-pipeline"].value, rerank_mode: job.variant, require_trace: true }),
            });
            for (const [id, metrics] of Object.entries(data.results)) {
              if (byId.has(id) && candidateDepth(job, byId.get(id)) === depth) {
                job.results[strategy].set(id, { strategy, metrics, source: data.source, cache_key: data.cache_key });
              }
            }
          }
        }));
      }
      const active = new Set(selected);
      const pending = items.filter(item => [...active].some(key => !job.results[key].has(item.id)));
      const progress = i => status(`Прогон ${comparisonJobs.length}/${plan.length} · ${job.title} · ${job.label} · ${i}/${count}`);
      progress(count - pending.length);
      elements["statistics-note"].textContent = "Таблица учитывает успешные запросы. На графике только полные прогоны.";
      updateComparison();
      for (let i = 0; i < pending.length && active.size; i++) {
        const id = pending[i].id;
        const missing = [...active].filter(key => !job.results[key].has(id));
        if (i % 20 === 0 && elements["stats-pipeline"].value === "standard") {
          const batch = pending.slice(i, i + 20).filter(item => [...active].some(key => !job.results[key].has(item.id)));
          await prepareEmbeddings(batch, method, model, dimensions, signal);
        }
        if (!missing.length) continue;
        const results = await Promise.all(missing.map(strategy =>
          search(id, strategy, method, model, dimensions, signal, rank, true, candidateDepth(job, pending[i]), job.variant)));
        for (const result of results) job.results[result.strategy].set(id, result);
        if (results.every(result => result.disconnected)) {
          throw new Error(job.title + " · " + job.label + " · " + results[0].error + " после трёх попыток.");
        }
        for (const result of results) {
          if (!job.oracle && !job.llm && result.error && !result.disconnected && i === 0) active.delete(result.strategy);
        }
        progress(count - pending.length + i + 1);
        if ((i + 1) % 20 === 0) updateComparison();
      }
      updateComparison();
      for (const [strategy, stats] of Object.entries(job.totals)) {
        if (stats.error) problems.push(`${job.title} · ${job.label} · ${strategy}: ${stats.error}`);
      }
    }
    status(problems.join("\n"), problems.length > 0);
  } catch (error) {
    status(signal.aborted ? "Прогон остановлен. Успешные результаты сохранены в SQLite." : error.message, !signal.aborted);
  } finally {
    elements["force-statistics"].checked = false;
    state.running = false;
    updateComparison();
    state.controller = null;
    controls();
  }
}

function comparisonGroups(results, byMethod) {
  if (!byMethod) {
    return [...new Set(results.map(job => job.title))].map(title => ({
      title, jobs: results.filter(job => job.title === title),
    }));
  }
  const models = new Set(results.filter(job => !job.lexical).map(job => job.label));
  if (!models.size && results.length) models.add("Без эмбеддинга");
  return [...models].map(title => ({
    title, jobs: results.filter(job => job.lexical || job.label === title),
  }));
}

function drawMethodLines(container) {
  const target = comparisonCases().length;
  const groups = comparisonGroups(comparisonJobs, true);
  const chooser = elements["line-model"];
  const previous = chooser.value;
  chooser.replaceChildren(...groups.map(g => new Option(g.title, g.title)));
  if (groups.some(g => g.title === previous)) chooser.value = previous;
  elements["line-options"].hidden = !groups.length;
  if (!target || !groups.length) return;
  const {title, jobs} = groups[chooser.selectedIndex];
  const chunking = Object.keys(jobs[0].totals);
  if (!chunking.length) return;
  const series = jobs.map(job => job.title);
  const palette = ["#08745b", "#315ec0", "#b34c13", "#8548a3", "#b32262", "#097d99",
    "#78600b", "#514ac3", "#ab342c", "#427c13", "#27668a", "#8e5267",
    "#4d607a", "#a45398", "#087d7a"];
  const colors = series.map((_, i) => palette[i] ?? `hsl(${i * 137.508 % 360}, 70%, 36%)`);
  const [metric, field, format] = elements["line-metric"].value === "rr"
    ? ["MRR@5", "rr", number] : ["Hit@5", "hit", percent];
  const heading = metric + " по стратегиям чанкинга · " + title;
  const panel = node("section", null, "compare-plot method-lines");
  const legend = node("ul", null, "rrf-legend");
  const step = Math.max(168, 820 / chunking.length);
  const width = Math.ceil(70 + chunking.length * step);
  const height = 332 + series.length * 21;
  const svg = svgNode("svg", {viewBox: `0 0 ${width} ${height}`, width, role: "img", "aria-label": heading});
  const x = i => 60 + step * (i + .5);
  const y = ratio => 278 - 250 * (Math.max(.5, ratio) - .5) / .5;
  const label = (text, px, py, attrs = {}) => svgNode("text", {
    x: px, y: py, "text-anchor": "middle", "font-size": 13, fill: "#354a43", ...attrs,
  }, text);
  for (let tick = 5; tick <= 10; tick++) {
    const py = y(tick / 10);
    svg.append(label(format.format(tick / 10), 49, py + 4, {"text-anchor": "end"}),
      svgNode("line", {x1: 60, x2: width - 10, y1: py, y2: py, stroke: "#d5e0d6"}));
  }
  chunking.forEach((key, i) => {
    svg.append(svgNode("line", {x1: x(i), x2: x(i), y1: 28, y2: 278, stroke: "#d5e0d6", "stroke-dasharray": "3 5"}),
      label(key, x(i), 302, {"font-weight": 700}));
  });
  const marks = svgNode("g", {});
  jobs.forEach((job, j) => {
    const color = colors[j];
    const item = node("li");
    const swatch = svgNode("svg", {viewBox: "0 0 18 10", "aria-hidden": true});
    swatch.append(svgNode("line", {x1: 0, x2: 18, y1: 5, y2: 5, stroke: color, "stroke-width": 2.5}),
      svgNode("circle", {cx: 9, cy: 5, r: 4, fill: color}));
    item.append(swatch, document.createTextNode(job.title));
    legend.append(item);
    let path = "", connected = false;
    chunking.forEach((key, i) => {
      const stats = job.totals[key];
      const complete = stats.ok === target;
      const ratio = stats[field] / target;
      const value = complete ? (ratio < .5 ? "↓ " : "") + format.format(ratio) : "—";
      const hint = [key, job.title, job.label, value].join(" · ");
      const cell = label(value, x(i), 328 + j * 21, {fill: color, "font-weight": 600});
      cell.append(svgNode("title", {}, hint));
      marks.append(cell);
      if (!complete) { connected = false; return; }
      path += (connected ? " L" : "M") + x(i) + " " + y(ratio);
      connected = true;
      const dot = svgNode("circle", {cx: x(i), cy: y(ratio), r: 4.8, fill: color, stroke: "white", "stroke-width": 1.5});
      dot.append(svgNode("title", {}, hint));
      marks.append(dot);
    });
    if (path) svg.append(svgNode("path", {d: path, fill: "none", stroke: color, "stroke-width": 2.6, "stroke-linejoin": "round"}));
  });
  svg.append(marks);
  const scroll = node("div", null, "table-wrap");
  scroll.append(svg);
  const filters = ["stats-language", "stats-kind", "stats-scope"].map(id => elements[id].selectedOptions[0].textContent);
  panel.append(node("h3", heading), chartDownloads(svg, heading, [...filters, "N = " + target].join(" · "), series, colors), legend, scroll);
  if (chunking.length === 1) panel.append(node("p", "Выберите несколько стратегий чанкинга, чтобы соединить точки линиями.", "muted"));
  if (jobs.some(job => job.lexical && groups.length > 1)) panel.append(node("p", "Результат BM25 общий для всех моделей.", "muted"));
  container.append(panel);
}

function drawComparison() {
  const container = elements["comparison-charts"];
  container.replaceChildren();
  elements["line-options"].hidden = true;
  if (elements["show-method-chart"].checked) drawMethodLines(container);
  if (elements["show-chart"].checked) drawModelBars(container);
}

function drawModelBars(container) {
  for (const {title, jobs} of comparisonGroups(comparisonJobs, false)) {
    const series = Object.keys(jobs[0].totals);
    const target = comparisonCases().length;
    if (!target || !jobs.some(job => series.some(key => job.totals[key].ok === target))) continue;
    for (const [metric, field, format] of [["Hit@5", "hit", percent], ["MRR@5", "rr", number]]) {
      const panel = node("section", null, "compare-plot");
      const heading = metric + " по моделям · " + title;
      panel.append(node("h3", heading));
      const colors = ["#24684e", "#3057a2", "#a04b19", "#825498"];
      const legend = node("ul", null, "rrf-legend");
      const groupWidth = Math.max(156, series.length * 54 + 22);
      const width = Math.max(600, 80 + jobs.length * groupWidth);
      const slot = Math.min(64, ((width - 68) / jobs.length - 22) / series.length);
      const barWidth = slot - 8;
      const svg = svgNode("svg", { viewBox: `0 0 ${width} 310`, width, role: "img", "aria-label": heading });
      const minimum = .5;
      const y = ratio => 244 - 210 * (Math.max(minimum, ratio) - minimum) / (1 - minimum);
      const label = (text, x, py, anchor = "middle") => svgNode("text",
        { x, y: py, "text-anchor": anchor, fill: "currentColor", "font-size": 13 }, text);
      for (const ratio of [minimum, .6, .7, .8, .9, 1]) {
        svg.append(label(format.format(ratio), 49, y(ratio) + 4, "end"),
          svgNode("line", { x1: 58, x2: width - 10, y1: y(ratio), y2: y(ratio), stroke: "#d5e0d6" }));
      }
      const x = i => 58 + (width - 68) * (i + .5) / jobs.length;
      jobs.forEach((job, i) => {
        const [first, ...rest] = job.label.split(" · ");
        svg.append(label(first, x(i), 267));
        if (rest.length) svg.append(label(rest.join(" · "), x(i), 286));
      });
      series.forEach((key, index) => {
        const color = colors[index];
        const item = node("li");
        const swatch = svgNode("svg", { viewBox: "0 0 18 10", "aria-hidden": true });
        swatch.append(svgNode("rect", {width: 18, height: 10, fill: color}));
        item.append(swatch, document.createTextNode(key));
        legend.append(item);
        jobs.forEach((job, i) => {
          const stats = job.totals[key];
          if (stats.ok !== target) return;
          const ratio = stats[field] / target;
          const center = x(i) + (index - (series.length - 1) / 2) * slot;
          const top = y(ratio);
          const bar = svgNode("rect", {
            x: center - barWidth / 2, y: top, width: barWidth, height: y(minimum) - top, fill: color, rx: 2,
          });
          bar.append(svgNode("title", {}, `${key} · ${job.title} · ${job.label} · ${format.format(ratio)}${field === "hit" ? ` (${stats.hit}/${target})` : ""}`));
          svg.append(bar, svgNode("text", {
            x: center, y: top - 6, "text-anchor": "middle", fill: color, "font-size": 11, "font-weight": 600,
          }, (ratio < minimum ? "↓" : "") + format.format(ratio)));
        });
      });
      const scroll = node("div", null, "table-wrap");
      scroll.append(svg);
      const filters = ["stats-language", "stats-kind", "stats-scope"]
        .map(id => elements[id].selectedOptions[0].textContent);
      panel.append(chartDownloads(svg, heading, [...filters, "N = " + target].join(" · "), series, colors),
        legend, scroll);
      container.append(panel);
    }
  }
}

const mapExamples = {
  tariff: ["Какая комиссия за снятие наличных с карты Neon?", "скока возьмут за сняте налички с Neon",
    "Запрошен конкретный тариф. После RRF сохраняем исходный порядок и берём первые 10 чанков."],
  general: ["Как временно заблокировать карту?", "как времено заблакировать карту",
    "Нужна инструкция. BGE сравнивает вопрос с 20 кандидатами RRF и возвращает 10 лучших."],
};
function showMapExample(route) {
  const [question, noisy, explanation] = mapExamples[route];
  const normalize = elements["map-normalize"].checked;
  for (const button of elements.architecture.querySelectorAll("[data-route]")) {
    const active = button.dataset.route === route;
    button.setAttribute("aria-pressed", String(active));
    elements["map-" + button.dataset.route].classList.toggle("active", active);
  }
  elements["map-input"].textContent = normalize ? noisy : question;
  elements["map-router-label"].textContent = normalize ? "Normalizer + LLM Router" : "LLM Router";
  elements["map-query"].textContent = (normalize ? question + " · " : "") + "Маршрут → " + route;
  elements["map-explanation"].textContent = explanation;
}
for (const button of elements.architecture.querySelectorAll("[data-route]")) {
  button.onclick = () => showMapExample(button.dataset.route);
}
elements["map-normalize"].onchange = () =>
  showMapExample(elements.architecture.querySelector('[data-route][aria-pressed="true"]').dataset.route);
showMapExample("tariff");
elements["noise-view"].onclick = () => changeView("noise");
if (location.hash === "#noise") {
  history.replaceState(null, "", location.pathname + location.search);
  changeView("noise");
}
elements["architecture-view"].onclick = () => changeView("architecture");
if (location.hash === "#architecture") changeView("architecture");
window.addEventListener("hashchange", () => {
  if (location.hash === "#architecture") changeView("architecture");
  else if (!elements.architecture.hidden) changeView(state.view);
});

function setupGeneration(cases) {
  const get = name => elements["gen-" + name];
  let candidates = [], stopped = false, v2Cases = [], chartResults = [], datasetRequest = 0, runKs = [5, 10];
  const metrics = {faithfulness: "Faithfulness", relevancy: "Answer Relevancy",
    factual_precision: "Factual Precision", factual_recall: "Factual Recall",
    factual_correctness: "Factual Correctness (F1)"};
  const fmt = value => Number.isFinite(value) ? value.toFixed(3) : "—";
  const modelOptions = () => ({generator_model: get("generator").value, judge_model: get("judge").value,
    prompt_variant: get("prompt").value});
  function selection() {
    const all = !get("size").value;
    const start = all ? 0 : get("question").selectedIndex;
    return all ? candidates : candidates.slice(Math.max(0, start), Math.max(0, start) + Number(get("size").value));
  }
  function update() {
    const count = selection().length;
    get("question").disabled = !get("size").value;
    get("count").textContent = "Выбрано " + count + " из " + candidates.length;
    get("run").disabled = !count || !get("size").checkValidity();
    const generateOnly = get("mode").value === "generate";
    const model = get("generator").value;
    const supportsStrict = model.includes("anthropic.") || model.endsWith("gpt-6-luna");
    get("prompt").disabled = !supportsStrict;
    if (!supportsStrict) get("prompt").value = "standard";
    get("judge").disabled = generateOnly;
    get("run").textContent = (get("online").checked ? (generateOnly ? "Сгенерировать" : "Оценить") : "Только кеш") + " (" + count + ")";
    const gold = get("source").value === "gold";
    if (gold && !get("gold-strategy").value) get("run").disabled = true;
    get("gold-strategy-label").hidden = !gold;
    get("gold-strategy").disabled = !gold;
    const settings = elements["gen-retriever-settings"];
    settings.querySelector("legend").textContent = gold ? "Набор вопросов" : "Retriever Settings";
    for (const label of settings.querySelectorAll(".gen-grid > label")) {
      const name = label.querySelector("[data-retriever-control]")?.dataset.retrieverControl;
      label.hidden = gold && !["dataset", "limit"].includes(name);
    }
    elements["gen-model-comparison"].hidden = gold;
    get("strategy").disabled = get("pipeline").disabled = gold;
    get("run-k").disabled = gold;
    get("summary").hidden = get("source").value === "v2" || generateOnly;
    get("note").textContent = get("source").value === "v2"
      ? "Generation использует настройки Retriever. При Online недостающая выдача будет построена и сохранена."
      : gold
      ? "Генератор получает эталонные чанки выбранной стратегии. Поиск и реранкер не вызываются."
      : "Cohere v4 · 1536 · Paragraph · Hybrid RRF k=1 · LLM Router · BGE Top-20 для general. В ответ попадает до 5 чанков и 8000 символов.";
  }
  function reset() {
    get("online").checked = false;
    get("results").replaceChildren();
    chartResults = []; get("chart-panel").hidden = get("table-panel").hidden = true;
    get("status").textContent = "";
    for (const key of Object.keys(metrics)) get(key).textContent = "—";
    update();
  }
  function filter() {
    candidates = get("source").value === "gold"
      ? v2Cases.filter(c => c.gold_strategies?.includes(get("gold-strategy").value))
      : v2Cases;
    get("question").replaceChildren(...candidates.map(c => new Option(c.id + " · " + c.question, c.id)));
    reset();
  }
  function metricChart(generation, retrieval, k, comparison = null) {
    const values = (g, r) => [r?.context_precision, r?.context_recall, g.faithfulness, g.relevancy,
      g.factual_precision, g.factual_recall, g.factual_correctness];
    const names = ["Context Precision", "Context Recall", "Faithfulness", "Answer Relevancy",
      "Factual Precision", "Factual Recall", "Factual Correctness"];
    const series = [{k, values:values(generation, retrieval)}];
    if (comparison) series.push({k:comparison.k, values:values(comparison.generation, comparison.retrieval)});
    const metrics = names.map((name, i) => [name, series[0].values[i]]);
    const wrapper = node("div", null, "generation-radar");
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "-55 -15 350 270");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", series.map(s => "Top-" + s.k + ": " +
      names.map((name, i) => name + " " + fmt(s.values[i])).join(", ")).join("; "));
    function shape(tag, attrs) {
      const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
      svg.append(el);
      return el;
    }
    const point = (i, value) => {
      const angle = -Math.PI / 2 + i * 2 * Math.PI / metrics.length;
      return [120 + 90 * value * Math.cos(angle), 120 + 90 * value * Math.sin(angle)];
    };
    for (const level of [.25, .5, .75, 1]) {
      shape("polygon", {points: metrics.map((_, i) => point(i, level).join(",")).join(" "), class: "radar-grid"});
    }
    metrics.forEach((_, i) => {
      const [x, y] = point(i, 1);
      shape("line", {x1: 120, y1: 120, x2: x, y2: y, class: "radar-axis"});
    });
    for (const s of series) {
      const colorClass = s.k === 5 || s.k === "5" ? "radar-top5" : "radar-top10";
      if (s.values.every(Number.isFinite)) {
        shape("polygon", {points: s.values.map((value, i) => point(i, Math.max(0, Math.min(1, value))).join(",")).join(" "),
          class: "radar-fill " + colorClass});
      }
      s.values.forEach((value, i) => {
        if (!Number.isFinite(value)) return;
        const [x, y] = point(i, Math.max(0, Math.min(1, value)));
        shape("circle", {cx:x, cy:y, r:4, class:"radar-point " + colorClass});
      });
    }
    const axisLabels = ["Ctx P", "Ctx R", "Faithfulness", "Relevancy", "Fact P", "Fact R", "F1"];
    axisLabels.forEach((label, i) => {
      const [x, y] = point(i, 1.17);
      const anchor = Math.abs(x - 120) < 1 ? "middle" : x > 120 ? "start" : "end";
      shape("text", {x, y: y + 4, "text-anchor": anchor, class: "radar-label"}).textContent = label;
    });
    const legend = node("div", null, "radar-legend");
    for (const s of series) {
      const section = node("div", null, s.k == 5 ? "radar-legend-top5" : "radar-legend-top10");
      section.append(node("strong", "Top-" + s.k));
      const list = node("ol");
      names.forEach((name, i) => list.append(node("li", name + " · " + fmt(s.values[i]))));
      section.append(list); legend.append(section);
    }
    wrapper.append(svg, legend);
    if (series.some(s => s.values.some(v => !Number.isFinite(v)))) wrapper.append(node("p", "Для замкнутого контура нужны все пять оценок. Прочерк означает, что оценки нет в кеше.", "muted"));
    return wrapper;
  }
  function appendFactualTrace(parent, c, source, k = 10) {
    const box = node("details"), controls = node("div", null, "actions"), output = node("div");
    box.append(node("summary", "Диагностика Factual Correctness"));
    const judge = document.createElement("select");
    judge.setAttribute("aria-label", "Судья диагностики");
    judge.append(new Option("Luna", "global.openai.gpt-6-luna"),
      new Option("Sonnet 4.6", "eu.anthropic.claude-sonnet-4-6"),
      new Option("Opus 4.6", "eu.anthropic.claude-opus-4-6-v1"),
      new Option("Astra 6.3", "global.openai.gpt-6.3-astra"),
      new Option("Opus 5.6", "global.anthropic.claude-opus-5-6"));
    if (get("judge").value) judge.value = get("judge").value;
    const view = node("button", "Показать кеш"), run = node("button", "Разобрать ответ · платно");
    view.type = run.type = "button";
    async function load(online) {
      view.disabled = run.disabled = judge.disabled = true;
      output.replaceChildren(node("p", "Загрузка…", "muted"));
      try {
        const data = await rootRequest("/api/generation/factual-trace", {method:"POST", headers:{"Content-Type":"application/json"},
          body:JSON.stringify({id:c.id, source, k, online, judge:judge.value, ...modelOptions(), dataset:get("dataset").value,
            retriever_config:source === "v2" ? readRetrieverSettings("gen", k) : undefined,
            strategy:source === "gold" ? get("gold-strategy").value : get("strategy").value, reranker:get("reranker").value})});
        output.replaceChildren();
        if (Number.isFinite(data.score)) output.append(node("p", "F1 · " + fmt(data.score)));
        if (data.error) output.append(node("p", data.error, "error"));
        const titles = ["Прямая оценка фактов судьёй"];
        for (const [i, step] of (data.steps || []).entries()) {
          output.append(node("h4", titles[i] || step.schema), node("pre", JSON.stringify(step.output, null, 2)));
        }
      } catch (error) { output.replaceChildren(node("p", error.message, "error")); }
      finally { view.disabled = run.disabled = judge.disabled = false; }
    }
    view.onclick = () => load(false);
    run.onclick = () => load(true);
    controls.append(judge, view, run); box.append(controls, output); parent.append(box);
  }
  function display(c, result, results) {
    const card = node("details", null, "panel");
    card.open = results.length === 1;
    card.append(node("summary", c.id + " · " + c.question));
    const scores = [];
    for (const [key, title] of Object.entries(metrics)) {
      const values = results.map(r => r.scores[key]).filter(Number.isFinite);
      get(key).textContent = values.length
        ? fmt(values.reduce((a,b) => a + b, 0) / values.length) + " · n = " + values.length : "—";
      scores.push(title + " " + fmt(result.scores[key]));
    }
    if (get("mode").value !== "generate") card.append(node("p", scores.join("   ·   ")));
    card.append(
      node("p", "Генератор " + result.model + " · Судья " + result.judge +
        (result.route ? " · " + result.route : ""), "muted"),
      node("p", result.answer || "Ответа в кеше пока нет."));
    if (result.error) card.append(node("p", result.error, "error"));
    if (result.invalid_citations?.length) card.append(node("p",
      "Ссылки на отсутствующие чанки: " + result.invalid_citations.join(", ") + ". Ответ сохранён.", "error"));
    if (result.passages?.length) {
      const context = node("details");
      context.append(node("summary", "Контекст · " + result.passages.length));
      for (const p of result.passages) {
        const article = node("article");
        article.append(node("small", p.label + " " + p.source + " · стр. " + p.pages.join(", "), "muted"), node("p", p.text));
        context.append(article);
      }
      card.append(context);
    }
    if (result.answer && get("mode").value !== "generate") appendFactualTrace(card, c, get("source").value);
    get("results").append(card);
    if (get("source").value === "gold" && get("mode").value !== "generate") {
      chartResults.push({case:c, scores:result.scores || {}});
      const choice = get("chart-question").value;
      get("chart-question").replaceChildren(new Option("Среднее по вопросам", "average"),
        ...chartResults.map(item => new Option(item.case.id + " · " + item.case.question, item.case.id)));
      get("chart-question").value = choice || "average";
      get("chart-panel").hidden = false;
      drawChart();
    }
  }
  function modelRadar(data) {
    const axes = [["Faithfulness", "faithfulness"], ["Relevancy", "relevancy"],
      ["Fact Precision", "factual_precision"], ["Fact Recall", "factual_recall"],
      ["Factual F1", "factual_correctness"]];
    const wrapper = node("div", null, "generation-radar");
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "-55 -15 350 270");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Сравнение сохранённых моделей");
    function shape(tag, attrs) {
      const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
      svg.append(el); return el;
    }
    function point(i, value) {
      const angle = -Math.PI / 2 + i * 2 * Math.PI / axes.length;
      return [120 + 90 * value * Math.cos(angle), 120 + 90 * value * Math.sin(angle)];
    }
    for (const v of [.25, .5, .75, 1]) {
      shape("polygon", {points:axes.map((_, i) => point(i, v).join(",")).join(" "), class:"radar-grid"});
    }
    axes.forEach(([label], i) => {
      const [x, y] = point(i, 1);
      shape("line", {x1:120, y1:120, x2:x, y2:y, class:"radar-axis"});
      const [lx, ly] = point(i, 1.17);
      shape("text", {x:lx, y:ly + 4, "text-anchor":Math.abs(lx - 120) < 1 ? "middle" : lx > 120 ? "start" : "end", class:"radar-label"}).textContent = label;
    });
    const legend = node("div", null, "radar-legend");
    data.series.forEach((series, index) => {
      const values = axes.map(([, key]) => series.scores[key]);
      if (values.every(Number.isFinite)) {
        shape("polygon", {points:values.map((v, i) => point(i, Math.max(0, Math.min(1, v))).join(",")).join(" "),
          class:"radar-fill model-series-" + index});
      }
      values.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        const [x, y] = point(i, Math.max(0, Math.min(1, v)));
        shape("circle", {cx:x, cy:y, r:3.5, class:"radar-point model-series-" + index});
      });
      const section = node("div", null, "model-series-" + index);
      section.append(node("strong", series.label));
      const list = node("ol");
      axes.forEach(([label], i) => list.append(node("li", label + " · " + fmt(values[i]))));
      section.append(list); legend.append(section);
    });
    wrapper.append(svg, legend);
    return wrapper;
  }
  get("compare-models").onclick = async () => {
    const button = get("compare-models"), status = get("model-status"), chart = get("model-chart");
    button.disabled = true; status.textContent = "Чтение кеша…"; chart.replaceChildren();
    try {
      const data = await rootRequest("/api/generation/model-comparison?dataset=" + encodeURIComponent(get("dataset").value));
      status.textContent = data.count ? "Общие вопросы · n = " + data.count + " · судья " + data.judge +
        " · Relevancy " + data.relevancy_version :
        "Нет сопоставимых сохранённых прогонов для выбранного набора.";
      if (data.count) chart.append(modelRadar(data));
    } catch (error) { status.textContent = error.message; }
    finally { button.disabled = false; }
  };
  function drawChart() {
    const gold = get("source").value === "gold";
    get("chart-k").closest("label").hidden = gold;
    get("chart-note").textContent = "Среднее каждой метрики рассчитывается по доступным оценкам; их число может различаться." +
      (gold ? " Генерация использует эталонные чанки." : " Decomposed передаёт генератору чанки выбранного Top-K.");
    if (gold) {
      const selected = get("chart-question").value;
      const items = selected === "average" ? chartResults : chartResults.filter(item => item.case.id === selected);
      const scores = {};
      for (const key of Object.keys(metrics)) {
        const values = items.map(item => item.scores[key]).filter(Number.isFinite);
        scores[key] = values.length ? values.reduce((a,b) => a+b, 0) / values.length : null;
      }
      get("chart").replaceChildren(modelRadar({series:[{label:"Эталонные чанки", scores}]}));
      return;
    }
    const k = get("chart-k").value, selected = get("chart-question").value;
    const items = selected === "average" ? chartResults : chartResults.filter(item => item.case.id === selected);
    function dataFor(topK) {
      const mean = (group, key) => {
        const values = items.map(item => item.byK[topK]?.[group]?.[key]).filter(Number.isFinite);
        return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
      };
      const generation = {faithfulness: mean("scores", "faithfulness"), relevancy: mean("scores", "relevancy"),
        factual_precision: mean("scores", "factual_precision"), factual_recall: mean("scores", "factual_recall"),
        factual_correctness: mean("scores", "factual_correctness")};
      const retrieval = {context_precision: mean("retrievalScores", "context_precision"), context_recall: mean("retrievalScores", "context_recall")};
      return {generation, retrieval, k:topK};
    }
    const first = dataFor(k === "both" ? 5 : k);
    const second = k === "both" ? dataFor(10) : null;
    get("chart").replaceChildren(metricChart(first.generation, first.retrieval, first.k, second));
  }
  function displayV2(c, byK) {
    const card = node("details", null, "panel");
    card.append(node("summary", c.id + " · " + c.question));
    for (const k of runKs) {
      const result = byK[k], detail = node("details");
      detail.append(node("summary", "Top-" + k + " · ответ и контекст"), node("p", result.answer || "Ответа в кеше пока нет."));
      if (result.error) detail.append(node("p", result.error, "error"));
      if (result.invalid_citations?.length) detail.append(node("p",
        "Ссылки на отсутствующие чанки: " + result.invalid_citations.join(", ") + ". Ответ сохранён.", "error"));
      for (const p of result.passages || []) {
        const article = node("article");
        article.append(node("small", p.label + " " + p.source + " · стр. " + p.pages.join(", "), "muted"), node("p", p.text));
        detail.append(article);
      }
      if (result.answer && get("mode").value !== "generate") appendFactualTrace(detail, c, "v2", k);
      card.append(detail);
    }
    get("results").append(card);
    if (get("mode").value === "generate") return;
    chartResults.push({case:c, byK});
    renderTable();
    const choice = get("chart-question").value;
    get("chart-question").replaceChildren(new Option("Среднее по вопросам", "average"), ...chartResults.map(item => new Option(item.case.id + " · " + item.case.question, item.case.id)));
    get("chart-question").value = choice || "average";
    get("chart-panel").hidden = false;
    drawChart();
  }
  function renderTable() {
    const table = node("table"), head = node("tr"), body = node("tbody");
    const fields = [["Context Recall", "retrievalScores", "context_recall"], ["Context Precision", "retrievalScores", "context_precision"],
      ["Faithfulness", "scores", "faithfulness"], ["Answer Relevancy", "scores", "relevancy"],
      ["Factual Precision", "scores", "factual_precision"], ["Factual Recall", "scores", "factual_recall"],
      ["Factual Correctness (F1)", "scores", "factual_correctness"]];
    for (const title of ["Вопрос", ...runKs.flatMap(k => fields.map(([name]) => name + "@" + k))]) head.append(node("th", title));
    const average = node("tr"); average.append(node("th", "Среднее"));
    for (const k of runKs) for (const [, group, key] of fields) {
      const values = chartResults.map(item => item.byK[k]?.[group]?.[key]).filter(Number.isFinite);
      average.append(node("td", values.length ? fmt(values.reduce((a, b) => a + b, 0) / values.length) + " · n=" + values.length : "—"));
    }
    body.append(average);
    for (const item of chartResults) {
      const row = node("tr"); row.append(node("td", item.case.id));
      for (const k of runKs) for (const [, group, key] of fields) row.append(node("td", fmt(item.byK[k]?.[group]?.[key])));
      body.append(row);
    }
    table.append(head, body); get("table").replaceChildren(table); get("table-panel").hidden = false;
  }
  get("chart-question").onchange = get("chart-k").onchange = drawChart;
  get("save-radar").onclick = () => {
    const original = get("chart").querySelector("svg");
    if (!original) return;
    const copy = original.cloneNode(true);
    const sourceNodes = [original, ...original.querySelectorAll("*")];
    const targetNodes = [copy, ...copy.querySelectorAll("*")];
    sourceNodes.forEach((element, index) => {
      const style = getComputedStyle(element);
      for (const property of ["fill", "fill-opacity", "stroke", "stroke-width", "stroke-opacity",
        "stroke-dasharray", "opacity", "font-family", "font-size", "font-weight", "text-anchor"]) {
        targetNodes[index].style.setProperty(property, style.getPropertyValue(property));
      }
    });
    copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    copy.setAttribute("width", "1050");
    copy.setAttribute("height", "810");
    const blob = new Blob([new XMLSerializer().serializeToString(copy)], {type:"image/svg+xml;charset=utf-8"});
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "generation-radar-" + get("chart-question").value + ".svg";
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  async function rootRequest(url, options) {
    const response = await fetch(url, options), data = await response.json();
    if (!response.ok) throw new Error(data.error || "Ошибка запроса.");
    return data;
  }
  async function loadDataset() {
    const seq = ++datasetRequest;
    v2Cases = []; filter();
    get("status").textContent = "Загрузка набора…";
    try {
      const data = await rootRequest("/api/ragas-retriever?dataset=" + encodeURIComponent(get("dataset").value));
      if (seq !== datasetRequest) return;
      v2Cases = data;
      const previous = get("gold-strategy").value;
      const names = {paragraph:"Paragraph", section:"Section", section_with_parent:"Section with parent", sliding_window:"Sliding window",
        semantic:"Semantic 0.78", semantic_080:"Semantic 0.8 + заголовок"};
      const available = Object.keys(names).filter(s => data.some(c => c.gold_strategies?.includes(s)));
      get("gold-strategy").replaceChildren(...available.map(s => new Option(
        names[s] + " · " + data.filter(c => c.gold_strategies?.includes(s)).length + "/" + data.length, s)));
      if (available.includes(previous)) get("gold-strategy").value = previous;
      filter();
    } catch (error) { if (seq === datasetRequest) get("status").textContent = error.message; }
  }
  get("source").onchange = filter;
  get("dataset").onchange = () => {
    get("model-status").textContent = "";
    get("model-chart").replaceChildren();
    loadDataset();
  };
  get("strategy").onchange = get("reranker").onchange = get("size").onchange = get("question").onchange = reset;
  get("generator").onchange = get("judge").onchange = get("run-k").onchange = get("prompt").onchange = reset;
  get("gold-strategy").onchange = filter;
  document.addEventListener("retriever-settings-changed", event => {
    if (event.detail === "gen") reset();
  });
  get("mode").onchange = reset;
  get("online").onchange = update;
  get("stop").onclick = () => { stopped = true; get("status").textContent = "Остановка после текущего вопроса…"; };
  get("run").onclick = async () => {
    const selected = selection(), results = [], online = get("online").checked;
    const source = get("source").value;
    const generateOnly = get("mode").value === "generate";
    const selectionK = get("run-k").value;
    runKs = selectionK === "both" ? [5, 10] : [Number(selectionK)];
    get("chart-k").replaceChildren(
      ...(runKs.length === 2 ? [new Option("Top-5 и Top-10", "both")] : []),
      ...runKs.map(k => new Option("Top-" + k, String(k))));
    get("chart-k").value = runKs.length === 2 ? "both" : String(runKs[0]);
    stopped = false;
    get("controls").disabled = get("run").disabled = true;
    elements["gen-view"].disabled = elements["retrieval-gen-view"].disabled = true;
    get("stop").disabled = false;
    get("results").replaceChildren();
    chartResults = []; get("chart-panel").hidden = get("table-panel").hidden = true;
    for (const key of Object.keys(metrics)) get(key).textContent = "—";
    try {
      for (const c of selected) {
        if (stopped) break;
        get("status").textContent = c.id + " · " + (results.length + 1) + " из " + selected.length;
        if (source === "v2") {
          const byK = {};
          for (const k of runKs) {
            get("status").textContent = c.id + " · Top-" + k + " · " + (results.length + 1) + " из " + selected.length;
            const data = await rootRequest("/api/generation", {method:"POST", headers:{"Content-Type":"application/json"},
              body: JSON.stringify({id:c.id, source, k, online, generate_only:generateOnly, ...modelOptions(),
                dataset:get("dataset").value, retriever_config:readRetrieverSettings("gen", k)})});
            const contextMetrics = retrieverMetrics("gen");
            if (!generateOnly && contextMetrics.length) try {
              const retrieval = await rootRequest("/api/ragas-retriever", {method:"POST", headers:{"Content-Type":"application/json"},
                body: JSON.stringify({id:c.id, k, metrics:contextMetrics, online:online && !data.error,
                  dataset:get("dataset").value, retriever_config:readRetrieverSettings("gen", k)})});
              data.retrievalScores = retrieval.scores;
            } catch (_) { data.retrievalScores = {}; }
            byK[k] = data;
            if (data.error) break;
          }
          for (const k of runKs) byK[k] ||= {scores:{}, retrievalScores:{}};
          const summaryK = runKs[runKs.length - 1];
          results.push(byK[summaryK]); displayV2(c, byK);
          for (const key of Object.keys(metrics)) {
            const values = results.map(r => r.scores?.[key]).filter(Number.isFinite);
            get(key).textContent = values.length ? fmt(values.reduce((a,b) => a+b, 0) / values.length) + " · n = " + values.length + " · Top-" + summaryK : "—";
          }
          const error = runKs.map(k => byK[k].error).find(Boolean);
          if (error) { get("status").textContent = c.id + " · " + error; return; }
          continue;
        }
        const data = await rootRequest("/api/generation", {method:"POST", headers:{"Content-Type":"application/json"},
          body: JSON.stringify({id:c.id, source, online, generate_only:generateOnly, dataset:get("dataset").value,
            strategy:get("gold-strategy").value, ...modelOptions()})});
        results.push(data);
        display(c, data, results);
        if (data.error) { get("status").textContent = c.id + " · " + data.error; return; }
      }
      get("status").textContent = (stopped ? "Остановлено" : "Готово") + " · ответов " +
        results.filter(r => r.answer).length + " из " + selected.length;
    } catch (error) {
      get("status").textContent = error.message;
    } finally {
      get("controls").disabled = get("online").checked = false;
      elements["gen-view"].disabled = elements["retrieval-gen-view"].disabled = false;
      get("stop").disabled = true;
      update();
    }
  };
  get("view").onclick = () => changeView("generation");
  elements["retrieval-gen-view"].onclick = () => changeView("retrieval-generation");
  elements["gen-view"].addEventListener("generation-source", event => {
    if (get("source").value === event.detail) return;
    get("source").value = event.detail;
    reset();
    filter();
  });
  filter();
  loadDataset();
}

{
  const get = id => elements["ragas-" + id];
  let questions = [], stopped = false, busy = false;
  const titles = {context_precision:"Context Precision", context_recall:"Context Recall"};
  const chosen = retrieverMetrics;
  function refresh() {
    const limit = get("limit");
    limit.setCustomValidity(limit.value && (!Number.isInteger(Number(limit.value)) || Number(limit.value) < 1 || Number(limit.value) > questions.length)
      ? `Укажите число от 1 до ${questions.length}.` : "");
    get("run").disabled = busy || !questions.length || !chosen().length || !limit.checkValidity();
    get("run").textContent = get("online").checked ? "Рассчитать весь набор" : "Только кеш";
  }
  let contextRequest = 0;
  async function showContext() {
    const key = get("context-question").value;
    const sequence = ++contextRequest;
    const target = get("context-items");
    target.replaceChildren();
    if (!key) return;
    get("context-status").textContent = "Загрузка…";
    try {
      const params = new URLSearchParams({dataset:get("dataset").value, id:key,
        config:JSON.stringify(readRetrieverSettings("ragas", get("k").value))});
      const response = await fetch("/api/shared-context?" + params);
      const data = await response.json();
      if (sequence !== contextRequest) return;
      if (!response.ok) throw new Error(data.error || "Не удалось загрузить выдачу");
      const paragraphs = data.contexts.slice(0, Number(get("k").value));
      get("context-status").textContent = paragraphs.length ? "" : "Сохранённая выдача для этого вопроса отсутствует.";
      if (!paragraphs.length) return;
      target.append(node("p", "Вопрос · " + data.question), node("p", "Эталонный ответ (" + data.status + ") · " + data.reference));
      paragraphs.forEach((text, i) => {
        const card = node("article");
        card.append(node("strong", "Чанк " + (i + 1)), node("p", text));
        target.append(card);
      });
      function showRanking(ranking, route, title) {
        const info = route === "tariff"
          ? "Маршрут tariff: реранкер не применялся, итоговый порядок совпадает с RRF."
          : `Маршрут general: применён ${data.reranker === "cohere" ? "Cohere" : "BGE"}.`;
        const details = node("details");
        details.open = true;
        details.append(node("summary", title), node("p", info + " Прочерк означает, что чанк отсутствует в сохранённом списке этого этапа."));
        const table = node("table"), head = node("tr"), body = node("tbody");
        for (const title of ["Чанк", "Вектор", "BM25", "RRF", route === "tariff" ? "Реранкер" : data.reranker === "cohere" ? "Cohere" : "BGE", "Итог"]) head.append(node("th", title));
        table.append(head, body);
        for (const item of ranking) {
          const row = node("tr"), textCell = node("td"), chunk = node("details");
          chunk.append(node("summary", item.id.slice(0, 12)), node("p", item.text));
          textCell.append(chunk); row.append(textCell);
          for (const value of [item.semantic_rank, item.bm25_rank, item.rrf_rank,
            route === "general" ? item.final_rank : null, item.final_rank]) row.append(node("td", value == null ? "—" : String(value)));
          body.append(row);
        }
        details.append(table); target.append(details);
      }
      if (data.agent) {
        if (data.agent.coverage) target.append(node("p", `Общий вопрос: ${data.agent.coverage.covered ? "покрыт" : "покрыт не полностью"}`));
        data.agent.context_status.forEach((status, i) => target.append(node("p", `Подвопрос ${i + 1}: ${status.covered ? "покрыт" : "недостаточно данных"}${data.agent.retried_branches.includes(i) ? " · повторный поиск" : ""} (оценка модели)`)));
      }
      if (data.branches) {
        target.append(node("p", "Подготовленный вопрос · " + data.plan.question));
        data.branches.forEach((branch, i) => showRanking(branch.ranking, branch.route, `${branch.attempt === "retry" ? "Повторный поиск" : `Подвопрос ${i + 1}`} · ${branch.question}`));
      } else if (data.ranking) {
        showRanking(data.ranking, data.route, "Позиции кандидатов по этапам");
      } else {
        target.append(node("p", "Для этого сохранённого снимка позиции по этапам недоступны.", "muted"));
      }
    } catch (e) {
      if (sequence === contextRequest) get("context-status").textContent = e.message;
    }
  }
  get("context-question").onchange = showContext;
  let datasetRequest = 0;
  async function loadRagasDataset() {
    const requestId = ++datasetRequest;
    ++contextRequest;
    questions = [];
    get("results").replaceChildren();
    get("context-items").replaceChildren();
    get("context-question").replaceChildren();
    get("context-status").textContent = "";
    get("status").textContent = "Загрузка набора…";
    get("run").disabled = true;
    get("status").textContent = "";
    try {
      const response = await fetch("/api/ragas-retriever?dataset=" + get("dataset").value);
      const data = await response.json();
      if (requestId !== datasetRequest) return;
      if (!response.ok) throw new Error(data.error || "Не удалось загрузить набор");
      questions = data;
      get("limit").max = questions.length;
      get("context-question").replaceChildren(...questions.map(q => new Option(q.id + " · " + q.question, q.id)));
      get("status").textContent = "";
      showContext();
      refresh();
    } catch (e) { if (requestId === datasetRequest) get("status").textContent = e.message; }
  }
  get("view").onclick = () => { changeView("ragas"); if (!questions.length) loadRagasDataset(); };
  get("dataset").onchange = loadRagasDataset;
  const refreshRagasContext = () => {
    get("results").replaceChildren();
    get("status").textContent = "";
    showContext();
  };
  get("reranker").onchange = refreshRagasContext;
  get("strategy").onchange = refreshRagasContext;
  get("pipeline").onchange = () => { refresh(); refreshRagasContext(); };
  document.addEventListener("retriever-settings-changed", event => {
    if (event.detail === "ragas") {
      if (get("run-k").value !== "both") get("k").value = get("run-k").value;
      refresh(); refreshRagasContext();
    }
  });
  get("online").onchange = refresh;
  get("limit").oninput = refresh;
  get("k").onchange = () => { refresh(); showContext(); };
  get("stop").onclick = () => { stopped = true; get("status").textContent = "Остановка после текущего вопроса…"; };
  get("run").onclick = async () => {
    const selected = chosen(), online = get("online").checked;
    const ks = get("run-k").value === "both" ? [5, 10] : [Number(get("run-k").value)];
    const columns = selected.flatMap(metric => ks.map(k => ({metric, k})));
    const batch = questions.slice(0, get("limit").value ? Number(get("limit").value) : questions.length);
    const table = node("table"), head = node("tr"), body = node("tbody");
    for (const name of ["Вопрос", ...columns.map(x => titles[x.metric] + "@" + x.k), "Hit@10", "Complete@10",
      ...ks.map(k => "Max(Recall@" + k + ", Complete@" + k + ")")]) head.append(node("th", name));
    table.append(head, body); get("results").replaceChildren(table);
    const values = Object.fromEntries(columns.map(x => [x.metric + "@" + x.k, []]));
    const retrievalValues = {hit_at_10: [], complete_at_10: []};
    const maxValues = {5: [], 10: []};
    busy = true; stopped = false; get("stop").disabled = false;
    const settingsGrid = get("pipeline").closest(".gen-grid");
    settingsGrid.inert = true;
    for (const id of ["dataset","pipeline","strategy","reranker","limit","run-k","k","online"]) get(id).disabled = true;
    refresh();
    try {
      for (const [index, q] of batch.entries()) {
        if (stopped) break;
        get("status").textContent = q.id + " · " + (index+1) + " / " + batch.length;
        const row = node("tr"); row.append(node("td",q.id));
        const scores = {};
        let retrievalMetrics = null;
        for (const k of ks) {
          if (stopped) break;
          get("status").textContent = q.id + " · Top-" + k + " · " + (index+1) + " / " + batch.length;
          const response = await fetch("/api/ragas-retriever", {method:"POST",headers:{"Content-Type":"application/json"},
            body:JSON.stringify({id:q.id,k,metrics:selected,online,dataset:get("dataset").value,
              retriever_config:readRetrieverSettings("ragas", k)})});
          const data = await response.json();
          if (!response.ok) throw new Error(data.error || "Ошибка запроса");
          if (data.error) throw new Error(q.id + " · " + data.error);
          scores[k] = data.scores;
          if (k === 10) retrievalMetrics = data.retrieval_metrics;
        }
        for (const {metric, k} of columns) {
          const v = scores[k]?.[metric];
          row.append(node("td",Number.isFinite(v) ? v.toFixed(3) : "—"));
          if (Number.isFinite(v)) values[metric + "@" + k].push(v);
        }
        for (const metric of ["hit_at_10", "complete_at_10"]) {
          const value = retrievalMetrics?.[metric];
          row.append(node("td", typeof value === "boolean" ? String(Number(value)) : "—"));
          if (typeof value === "boolean") retrievalValues[metric].push(Number(value));
        }
        for (const k of ks) {
          const recall = scores[k]?.context_recall, complete = retrievalMetrics?.["complete_at_" + k];
          const max = Number.isFinite(recall) && typeof complete === "boolean" ? Math.max(recall, Number(complete)) : null;
          row.append(node("td", max === null ? "—" : max.toFixed(3)));
          if (max !== null) maxValues[k].push(max);
        }
        body.append(row);
      }
      const row = node("tr"); row.append(node("td","Среднее"));
      for (const {metric, k} of columns) {
        const v = values[metric + "@" + k];
        row.append(node("td",v.length ? (v.reduce((a,b)=>a+b,0)/v.length).toFixed(3)+" · n="+v.length : "—"));
      }
      for (const metric of ["hit_at_10", "complete_at_10"]) {
        const v = retrievalValues[metric];
        row.append(node("td", v.length ? (100 * v.reduce((a,b) => a + b, 0) / v.length).toFixed(1) + "% · n=" + v.length : "—"));
      }
      for (const k of ks) {
        const v = maxValues[k];
        row.append(node("td", v.length ? (v.reduce((a,b) => a + b, 0) / v.length).toFixed(3) + " · n=" + v.length : "—"));
      }
      body.prepend(row);
      get("status").textContent = stopped ? "Остановлено" : "Готово. Прочерк означает отсутствие оценки или данных выдачи для расчёта.";
    } catch (e) { get("status").textContent = e.message; }
    finally {
      settingsGrid.inert = false;
      busy = false; get("stop").disabled = true;
      for (const id of ["dataset","pipeline","strategy","reranker","limit","run-k","k","online"]) get(id).disabled = false;
      get("online").checked = false; refresh();
    }
  };
}
