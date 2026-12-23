const numberFormat = new Intl.NumberFormat("zh-CN");
const metricNames = { accuracy: "Accuracy", macro_f1: "Macro-F1" };
const movement = {
  ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1],
};

function element(tag, className, content) {
  const node = document.createElement(tag);
  node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function makeConfusionGrid(matrix, selectCell) {
  const { labels, rows, invalid } = matrix;
  const showInvalid = invalid?.some((count) => count > 0);
  const columns = showInvalid ? [...labels, { id: "invalid", name: "无效输出" }] : labels;
  const totals = { correct: 1, error: 1 };
  for (const [rowIndex, row] of rows.entries()) {
    for (const [columnIndex, count] of row.entries()) {
      const kind = rowIndex === columnIndex ? "correct" : "error";
      totals[kind] = Math.max(totals[kind], count);
    }
  }
  if (showInvalid) totals.error = Math.max(totals.error, ...invalid);

  const table = element("table", "confusion-grid");
  const caption = element("caption", "sr-only",
    "测试集混淆矩阵。行对应真实类别，列对应预测类别。方向键移动到相邻非零格，按回车查看标题。");
  const header = document.createElement("thead");
  const headerRow = header.insertRow();
  for (const name of ["真实 / 预测", ...columns.map(({ name }) => name)]) {
    const th = element("th", "", name);
    th.scope = "col";
    headerRow.append(th);
  }

  const body = document.createElement("tbody");
  const buttons = [];
  let tabStop;
  let active;

  function moveTabStop(next) {
    if (tabStop) tabStop.tabIndex = -1;
    tabStop = next;
    tabStop.tabIndex = 0;
  }

  for (const [rowIndex, actual] of labels.entries()) {
    const row = body.insertRow();
    const heading = element("th", "", actual.name);
    heading.scope = "row";
    row.append(heading);
    buttons[rowIndex] = columns.map((predicted, columnIndex) => {
      const count = predicted.id === "invalid" ? invalid[rowIndex] : rows[rowIndex][columnIndex];
      const cell = row.insertCell();
      if (!count) {
        cell.className = "confusion-empty";
        cell.textContent = "0";
        return null;
      }

      const kind = rowIndex === columnIndex ? "correct" : "error";
      const countText = numberFormat.format(count);
      const button = element("button", "confusion-cell", countText);
      button.type = "button";
      button.tabIndex = -1;
      button.dataset.kind = kind;
      button.dataset.row = String(rowIndex);
      button.dataset.column = String(columnIndex);
      button.style.setProperty("--cell-intensity", String(Math.sqrt(count / totals[kind])));
      button.setAttribute("aria-label", `真实${actual.name}，预测${predicted.name}，${countText} 条`);
      button.setAttribute("aria-controls", "confusion-cases");
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => {
        if (active) active.setAttribute("aria-pressed", "false");
        active = button;
        active.setAttribute("aria-pressed", "true");
        moveTabStop(button);
        selectCell(actual, predicted);
      });
      cell.append(button);
      if (!tabStop) moveTabStop(button);
      return button;
    });
  }

  table.addEventListener("keydown", (event) => {
    const button = event.target.closest(".confusion-cell");
    const direction = movement[event.key];
    if (!button || !direction) return;
    event.preventDefault();
    const [rowStep, columnStep] = direction;
    let row = Number(button.dataset.row) + rowStep;
    let column = Number(button.dataset.column) + columnStep;
    while (buttons[row]?.[column] !== undefined) {
      const next = buttons[row][column];
      if (next) {
        moveTabStop(next);
        next.focus();
        break;
      }
      row += rowStep;
      column += columnStep;
    }
  });

  table.append(caption, header, body);
  return table;
}

function makeCaseList(cases, tryCase) {
  const list = element("ul", "confusion-case-list");
  for (const sample of cases) {
    const item = element("li", "confusion-case");
    const copy = element("div", "confusion-case-copy");
    copy.append(element("h4", "", sample.title), element("p", "confusion-case-result",
      `真实类别 ${sample.actual} · 预测类别 ${sample.predicted}`));
    if (sample.analysis) copy.append(element("p", "", sample.analysis));
    const button = element("button", "secondary-button confusion-case-button", "在工作台试用");
    button.type = "button";
    button.addEventListener("click", () => tryCase(sample.title));
    item.append(copy, button);
    list.append(item);
  }
  return list;
}

function makeExperimentChart(experiment) {
  const chart = element("article", "experiment-chart");
  const source = [experiment.split, experiment.sample_count && `${numberFormat.format(experiment.sample_count)} 条`]
    .filter(Boolean).join(" · ");
  chart.append(element("h3", "", experiment.title));
  if (source) chart.append(element("p", "experiment-meta", source));
  if (experiment.description) chart.append(element("p", "experiment-description", experiment.description));
  const rows = element("div", "experiment-series");
  for (const series of experiment.series) {
    const row = element("div", "experiment-row");
    const label = element("div", "experiment-row-title");
    label.append(element("strong", "", series.label));
    if (series.detail) label.append(element("small", "", series.detail));
    const bars = element("div", "experiment-bars");
    for (const [metric, metricName] of Object.entries(metricNames)) {
      const ratio = series[metric];
      const valid = Number.isFinite(ratio) && ratio >= 0 && ratio <= 1;
      const percentage = valid ? `${(ratio * 100).toFixed(2)}%` : "—";
      const bar = element("div", "experiment-bar");
      bar.dataset.metric = metric;
      const track = element("span", "experiment-track");
      track.setAttribute("aria-hidden", "true");
      const fill = element("span", "experiment-fill");
      fill.style.setProperty("--bar-width", valid ? percentage : "0%");
      track.append(fill);
      bar.append(element("span", "sr-only", metricName), track, element("span", "experiment-value", percentage));
      bars.append(bar);
    }
    row.append(label, bars);
    rows.append(row);
  }
  chart.append(rows);
  return chart;
}

export async function initAnalysis({ models, requestJson, tryTitle }) {
  const modelSelect = document.getElementById("confusion-model");
  const matrixStatus = document.getElementById("confusion-status");
  const matrixNode = document.getElementById("confusion-matrix");
  const caseNode = document.getElementById("confusion-cases");
  const experimentsNode = document.getElementById("experiments");
  const experimentStatus = document.getElementById("experiment-status");
  let caseRequest = 0;

  async function showCases(modelId, actual, predicted) {
    const request = ++caseRequest;
    caseNode.hidden = false;
    const heading = element("h3", "confusion-case-heading", `${actual.name} → ${predicted.name}`);
    const message = element("p", "confusion-case-note", "正在读取测试标题…");
    message.setAttribute("role", "status");
    caseNode.replaceChildren(heading, message);

    try {
      const query = new URLSearchParams({ model: modelId, actual: actual.id, predicted: predicted.id });
      const data = await requestJson(`/api/confusion-cases?${query}`);
      if (request !== caseRequest) return;
      const cases = Array.isArray(data.cases) ? data.cases : [];
      const total = numberFormat.format(data.total);
      message.textContent = cases.length
        ? `共 ${total} 条 · 展示 ${numberFormat.format(cases.length)} 条`
        : `共 ${total} 条 · 标题暂不可用`;
      if (cases.length) caseNode.append(makeCaseList(cases, (title) => tryTitle(title, modelId)));
    } catch {
      if (request === caseRequest) message.textContent = "暂时无法读取测试标题，点击格子可重试。";
    }
  }

  let data;
  try {
    data = await requestJson("/api/analysis");
  } catch {
    matrixStatus.textContent = "无法读取混淆矩阵。";
    experimentStatus.textContent = "无法读取补充实验结果。";
    return;
  }

  const matrices = data.matrices ?? {};
  const available = models.filter(({ id }) => matrices[id]?.labels?.length && matrices[id]?.rows?.length);
  if (available.length) {
    modelSelect.replaceChildren(...available.map(({ id, name }) => {
      const option = element("option", "", name);
      option.value = id;
      return option;
    }));
    modelSelect.disabled = false;
    if (available.some(({ id }) => id === "bert")) modelSelect.value = "bert";
    const showMatrix = () => {
      caseRequest += 1;
      caseNode.hidden = true;
      caseNode.replaceChildren();
      const model = available.find(({ id }) => id === modelSelect.value);
      const matrix = matrices[model.id];
      const validCount = matrix.rows.flat().reduce((sum, value) => sum + value, 0);
      const invalidCount = matrix.invalid?.reduce((sum, value) => sum + value, 0) ?? 0;
      matrixStatus.textContent = `${model.name} · ${numberFormat.format(validCount + invalidCount)} 条测试标题`;
      matrixNode.replaceChildren(makeConfusionGrid(matrix, (actual, predicted) => showCases(model.id, actual, predicted)));
    };
    modelSelect.addEventListener("change", showMatrix);
    showMatrix();
  } else {
    matrixStatus.textContent = "暂无混淆矩阵数据。";
  }

  const experiments = Array.isArray(data.experiments) ? data.experiments.filter(({ series }) => series?.length) : [];
  experimentsNode.replaceChildren(...experiments.map(makeExperimentChart));
  experimentStatus.hidden = experiments.length > 0;
  if (!experiments.length) experimentStatus.textContent = "暂无补充实验结果。";
}
