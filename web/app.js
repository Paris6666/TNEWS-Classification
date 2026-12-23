import { createBatchView, MAX_BATCH_TITLES } from "./batch.js";
import { initAnalysis } from "./analysis.js";

const models = [
  { id: "svm", name: "TF-IDF + SVM", short: "SVM", detail: "传统机器学习" },
  { id: "textcnn", name: "TextCNN", short: "TextCNN", detail: "从头训练" },
  { id: "bert", name: "BERT", short: "BERT", detail: "预训练微调" },
  { id: "llm", name: "Qwen3", short: "Qwen3", detail: "零样本提示" },
];

const byId = (id) => document.getElementById(id);
const form = byId("predict-form");
const input = byId("title");
const choices = Array.from(form.querySelectorAll('input[name="model"]'));
const modeButtons = [...document.querySelectorAll("[data-input-mode]")];
const fillBatchButton = byId("fill-batch");
const inputNote = byId("input-note");
const predictButton = byId("predict");
const examplesNode = byId("examples");
const predictionsNode = byId("predictions");
const statusNode = byId("service");
const statusLabel = byId("service-label");
const serviceError = byId("service-error");
const resultSummary = byId("result-summary");
const resultPanel = byId("model-results");
const resultRuntime = byId("result-runtime");
const predictionError = byId("prediction-error");
const goldNode = byId("gold");
const goldLabel = byId("gold-label");
const benchmarkClass = byId("benchmark-class");
const caseList = byId("case-list");
const countFormat = new Intl.NumberFormat("zh-CN");

let examples = [];
let cases = [];
let activeCase;
let labels = [];
let benchmark;
let serviceStatus = "loading";
let predicting = false;
let statusRequest = false;
let statusTimer;
let inputMode = "single";
const drafts = { single: "", batch: "" };

const batchView = createBatchView({ models, requestPrediction, setProgress(completed, total) {
  resultSummary.textContent = completed < total
    ? `正在预测 ${completed} / ${total} 条…`
    : "批量预测已完成。";
} });

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function newCard(model) {
  const card = element("article", "prediction");
  const value = element("p", "prediction-value", "等待预测");
  const meta = element("p", "prediction-meta");
  card.append(element("h3", "", model.name), element("p", "method-note", model.detail), value, meta);
  return { card, value, meta };
}

const predictionCards = new Map(models.map((model) => {
  const view = newCard(model);
  predictionsNode.append(view.card);
  return [model.id, view];
}));

function selectedModel() {
  return choices.find((option) => option.checked).value;
}

function displayModelName(id) {
  return id === "all" ? "四模型对比" : models.find((model) => model.id === id).name;
}

function batchTitles() {
  return input.value.split(/\r\n|[\r\n]/).map((title) => title.trim()).filter(Boolean);
}

function showGold(label) {
  goldNode.hidden = !label;
  goldLabel.textContent = label || "";
}

function paintCard(view, row, truth) {
  const label = row.label;
  view.value.dataset.empty = String(!label);
  view.value.textContent = label || "无效输出";
  const details = [];
  if (row.label_id) details.push("类号 " + row.label_id);
  if (truth && label) {
    const correct = label === truth;
    view.card.dataset.match = correct ? "yes" : "no";
    details.push(correct ? "分类正确" : "分类错误");
  } else {
    view.card.removeAttribute("data-match");
  }
  view.meta.textContent = details.join(" · ");
}

function updateControls() {
  const batch = inputMode === "batch";
  const titles = batch ? batchTitles() : [input.value.trim()].filter(Boolean);
  const overLimit = batch && titles.length > MAX_BATCH_TITLES;
  predictButton.disabled = serviceStatus !== "ready" || predicting || !titles.length || overLimit;
  predictButton.textContent = predicting ? "预测中…" : "开始预测";
  input.disabled = predicting;
  inputNote.textContent = batch
    ? `每行一条，已输入 ${titles.length} 条，最多 ${MAX_BATCH_TITLES} 条。`
    : "可直接输入标题，也可使用演示案例。";
  inputNote.dataset.error = String(overLimit);
  if (overLimit) input.setAttribute("aria-invalid", "true");
  else input.removeAttribute("aria-invalid");
  choices.forEach((choice) => { choice.disabled = predicting; });
  for (const button of modeButtons) {
    button.disabled = predicting;
    button.setAttribute("aria-pressed", String(button.dataset.inputMode === inputMode));
  }
  byId("try-case").disabled = predicting;
  fillBatchButton.hidden = !batch || !examples.length;
  const selected = new Set(titles);
  fillBatchButton.disabled = predicting || examples.every(({ title }) => selected.has(title));
  for (const button of examplesNode.querySelectorAll("button")) {
    button.disabled = predicting;
    const example = examples.find(({ id }) => id === button.dataset.example);
    button.setAttribute("aria-pressed", String(selected.has(example?.title)));
  }
}

function clearPredictions(message = input.value.trim()
  ? "点击「开始预测」查看分类结果。"
  : inputMode === "batch" ? "输入多条标题后，点击「开始预测」。"
    : "选择演示案例或输入标题，再点击「开始预测」。") {
  resultSummary.textContent = message;
  resultRuntime.hidden = true;
  showGold();
  batchView.clear();
  predictionsNode.hidden = inputMode === "batch";
  const model = selectedModel();
  predictionsNode.dataset.mode = model === "all" ? "compare" : "single";
  for (const [id, { card, value, meta }] of predictionCards) {
    card.hidden = model !== "all" && id !== model;
    card.removeAttribute("data-match");
    value.dataset.empty = "true";
    value.textContent = predicting ? "预测中…" : "等待预测";
    meta.textContent = "";
  }
}

function updateTitle() {
  predictionError.hidden = true;
  clearPredictions();
  updateControls();
}

function fillTitle(title) {
  input.value = title;
  updateTitle();
}

function addBatchTitles(titles) {
  const existing = batchTitles();
  const added = titles.filter((title) => !existing.includes(title));
  if (added.length) fillTitle([...existing, ...added].join("\n"));
}

function setInputMode(mode) {
  if (predicting || inputMode === mode) return;
  drafts[inputMode] = input.value;
  inputMode = mode;
  const batch = mode === "batch";
  byId("title-label").textContent = batch ? "新闻标题列表" : "新闻标题";
  input.rows = batch ? 4 : 2;
  input.placeholder = batch ? "每行输入一条新闻标题" : "输入一条新闻标题，或选择演示案例";
  fillTitle(drafts[mode]);
}

function tryTitle(title, model) {
  if (predicting) return;
  setInputMode("single");
  const choice = choices.find(({ value }) => value === model);
  if (choice) {
    choice.checked = true;
    highlightMetrics();
  }
  fillTitle(title);
  byId("classification").scrollIntoView({ block: "start" });
  input.focus({ preventScroll: true });
}

function displayExamples(items) {
  if (examples.length || !Array.isArray(items) || !items.length) return;
  examples = items;
  examplesNode.replaceChildren();
  for (const example of examples) {
    const button = element("button", "example");
    button.type = "button";
    button.dataset.example = example.id;
    button.append(element("span", "example-focus", example.focus), element("span", "example-title", example.title));
    button.addEventListener("click", () => {
      if (inputMode === "batch") addBatchTitles([example.title]);
      else fillTitle(example.title);
    });
    examplesNode.append(button);
  }
  updateControls();
}

function percentage(ratio) {
  const valid = typeof ratio === "number" && ratio >= 0 && ratio <= 1;
  return valid ? (ratio * 100).toFixed(2) + "%" : "—";
}

function renderCategory() {
  if (!benchmark || !benchmarkClass.value) return;
  const rows = [];
  let support;
  const selected = selectedModel();
  for (const model of models) {
    const row = benchmark.results.find((entry) => entry.id === model.id);
    const metrics = row?.per_class?.find((entry) => String(entry.id) === benchmarkClass.value);
    if (!metrics) continue;
    support = metrics.support;
    const tr = element("tr", "");
    tr.dataset.active = String(model.id === selected);
    const th = element("th", "", model.short);
    th.scope = "row";
    tr.append(th, element("td", "", percentage(metrics.precision)),
      element("td", "", percentage(metrics.recall)), element("td", "", percentage(metrics.f1)));
    rows.push(tr);
  }
  byId("class-support").textContent = support === undefined
    ? "该类别的测试指标暂不可用。" : "该类测试样本 " + countFormat.format(support) + " 条";
  byId("class-metrics").replaceChildren(...rows);
}

function highlightMetrics() {
  const selected = selectedModel();
  for (const row of byId("benchmark-rows").children) {
    row.dataset.active = String(row.dataset.model === selected);
  }
  renderCategory();
}

function displayBenchmark(data, classList) {
  if (benchmark || !data?.results?.length) return;
  benchmark = data;
  labels = Array.isArray(classList) ? classList : [];
  byId("benchmark-size").textContent = countFormat.format(data.sample_count) + " 条测试标题 · 四种方法共享划分";
  const rows = byId("benchmark-rows");
  for (const row of data.results) {
    const item = element("section", "benchmark-row");
    item.dataset.model = row.id;
    item.append(element("h3", "", row.name));
    for (const [key, label, series] of [["accuracy", "Accuracy", "accuracy"], ["macro_f1", "Macro-F1", "f1"]]) {
      const formatted = percentage(row[key]);
      const metric = element("div", "metric");
      metric.setAttribute("aria-label", label + " " + formatted);
      const track = element("div", "bar-track");
      track.setAttribute("aria-hidden", "true");
      const bar = element("span", "bar-value " + series);
      bar.style.width = formatted === "—" ? "0%" : formatted;
      track.append(bar);
      metric.append(track, element("span", "metric-value", formatted));
      item.append(metric);
    }
    rows.append(item);
  }

  const options = labels.map((label) => {
    const option = element("option", "", label.name);
    option.value = String(label.id);
    return option;
  });
  benchmarkClass.replaceChildren(...options);
  benchmarkClass.disabled = !options.length;
  const firstSuggested = labels.find((label) => label.name === "财经") || labels[0];
  if (firstSuggested) benchmarkClass.value = String(firstSuggested.id);
  highlightMetrics();
}

function showCase(item) {
  activeCase = item;
  byId("case-detail").hidden = false;
  byId("case-group").textContent = item.group;
  byId("case-title").textContent = item.title;
  byId("case-label").textContent = item.label;
  byId("case-analysis-text").textContent = item.analysis;
  for (const button of caseList.children) {
    button.setAttribute("aria-pressed", String(button.dataset.case === item.id));
  }
  const cards = item.predictions.flatMap((row) => {
    const model = models.find(({ id }) => id === row.id);
    if (!model) return [];
    const view = newCard(model);
    paintCard(view, row, item.label);
    return [view.card];
  });
  byId("case-predictions").replaceChildren(...cards);
}

function displayCases(items) {
  if (cases.length || !Array.isArray(items) || !items.length) return;
  cases = items;
  byId("case-count").textContent = countFormat.format(cases.length) + " 条测试案例 · 显示测试记录和人工分析";
  for (const item of cases) {
    const button = element("button", "case-choice");
    button.type = "button";
    button.dataset.case = item.id;
    button.append(element("span", "", item.group), element("strong", "", item.title));
    button.addEventListener("click", () => showCase(item));
    caseList.append(button);
  }
  showCase(cases[0]);
}

function showService(status, device, name, error) {
  serviceStatus = status;
  statusNode.dataset.state = status;
  statusLabel.textContent = status === "ready"
    ? (device === "cuda" ? "GPU" : "CPU") + " 推理就绪"
    : status === "error" ? "服务暂不可用" : "加载本地模型";
  statusNode.title = name || "";
  serviceError.hidden = status !== "error";
  byId("service-error-text").textContent = error || "本地服务暂不可用，请稍后重试。";
  updateControls();
}

async function readJson(response) {
  let value;
  try {
    value = await response.json();
  } catch {
    throw new Error("本地服务返回了无法读取的响应，请重试。");
  }
  if (!response.ok) throw new Error(value.error || "请求失败，请重试。");
  return value;
}

async function requestJson(url) {
  return readJson(await fetch(url, { cache: "no-store" }));
}

async function requestPrediction(title, model) {
  const data = await readJson(await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, model }),
  }));
  if (data.model !== model || data.title !== title || !data.predictions?.length) {
    throw new Error("收到不完整的预测结果，请重试。");
  }
  return data;
}

async function refreshStatus() {
  if (statusRequest) return;
  clearTimeout(statusTimer);
  statusRequest = true;
  try {
    const data = await requestJson("/api/status");
    displayExamples(data.examples);
    displayBenchmark(data.benchmark, data.labels);
    displayCases(data.cases);
    showService(data.status, data.device, data.device_name, data.error);
    if (data.status === "loading") statusTimer = setTimeout(refreshStatus, 1200);
  } catch {
    showService("error", null, null, "无法连接本地模型服务。");
  } finally {
    statusRequest = false;
  }
}

function showPredictions({ predictions, actual_label, model, duration_ms }) {
  showGold(actual_label);
  const byMethod = new Map(predictions.map((row) => [row.id, row]));
  const counts = new Map();
  let valid = 0;
  for (const [id, view] of predictionCards) {
    const row = byMethod.get(id);
    view.card.hidden = !row;
    if (!row) continue;
    paintCard(view, row, actual_label);
    if (row.label) {
      valid += 1;
      counts.set(row.label, (counts.get(row.label) || 0) + 1);
    }
  }

  if (!valid) {
    resultSummary.textContent = "没有返回可用的预测类别。";
  } else if (model !== "all") {
    resultSummary.textContent = displayModelName(model) + " 已完成分类";
  } else {
    const outputs = [...counts].sort((a, b) => b[1] - a[1]).map(([label, count]) => label + " " + count + " 个");
    const invalid = valid < predictions.length ? " · 无效输出 " + (predictions.length - valid) + " 个" : "";
    if (valid === models.length && counts.size === 1) {
      resultSummary.textContent = "四个模型预测一致 · " + counts.keys().next().value;
    } else {
      resultSummary.textContent = (counts.size > 1 ? "预测分歧" : "有效预测一致") + " · " + outputs.join("，") + invalid;
    }
  }

  if (typeof duration_ms === "number" && Number.isFinite(duration_ms)) {
    resultRuntime.textContent = "本次预测耗时 " + (duration_ms < 1000
      ? duration_ms.toFixed(0) + " ms" : (duration_ms / 1000).toFixed(2) + " s");
    resultRuntime.hidden = false;
  }
  const focusLabel = labels.find((label) => label.name === actual_label)?.id
    || predictions.find((row) => row.label_id)?.label_id;
  if (focusLabel !== undefined && labels.some(({ id }) => String(id) === String(focusLabel))) {
    benchmarkClass.value = String(focusLabel);
    renderCategory();
  }
}

async function predict() {
  const batch = inputMode === "batch";
  const titles = batch ? batchTitles() : [input.value.trim()].filter(Boolean);
  const model = selectedModel();
  if (!titles.length || titles.length > MAX_BATCH_TITLES || serviceStatus !== "ready" || predicting) return;
  predicting = true;
  predictionError.hidden = true;
  clearPredictions(displayModelName(model) + " 正在预测…");
  updateControls();
  resultPanel.scrollIntoView({ block: "start" });
  resultPanel.focus({ preventScroll: true });

  try {
    if (batch) await batchView.run(titles, model);
    else showPredictions(await requestPrediction(titles[0], model));
  } catch (error) {
    predicting = false;
    clearPredictions("本次预测未完成。");
    predictionError.textContent = error instanceof TypeError
      ? "无法连接本地模型服务，请重试。"
      : error.message || "预测失败，请重试。";
    predictionError.hidden = false;
  } finally {
    predicting = false;
    updateControls();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  predict();
});
input.addEventListener("input", updateTitle);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !predictButton.disabled) {
    event.preventDefault();
    form.requestSubmit(predictButton);
  }
});
for (const button of modeButtons) {
  button.addEventListener("click", () => setInputMode(button.dataset.inputMode));
}
fillBatchButton.addEventListener("click", () => addBatchTitles(examples.map(({ title }) => title)));
for (const choice of choices) {
  choice.addEventListener("change", () => {
    predictionError.hidden = true;
    clearPredictions();
    highlightMetrics();
  });
}
benchmarkClass.addEventListener("change", renderCategory);
byId("reconnect").addEventListener("click", refreshStatus);
byId("try-case").addEventListener("click", () => {
  if (activeCase) tryTitle(activeCase.title);
});
clearPredictions();
refreshStatus();
initAnalysis({ models, requestJson, tryTitle });
