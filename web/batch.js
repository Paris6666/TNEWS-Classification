export const MAX_BATCH_TITLES = 20;

function makeCell(tag, value, className) {
  const cell = document.createElement(tag);
  cell.textContent = value;
  if (className) cell.className = className;
  return cell;
}

function csvCell(value) {
  const text = String(value ?? "");
  // Quoting keeps commas and quotes intact. Prefix potential Excel formulas as text.
  const prefix = /^(?:[\s\u200B-\u200F\u202A-\u202E\u2060-\u206F]*[=+\-@＝＋－＠]|[\t\r\n])/u.test(text)
    ? "'" : "";
  return '"' + prefix + text.replaceAll('"', '""') + '"';
}

function rowNote(row) {
  if (row.error) return row.error;
  if (row.disagreement) return "预测分歧";
  if (row.labels.some((label) => !label)) return "包含无效输出";
  return "";
}

function buildResultRow(row) {
  const tr = document.createElement("tr");
  const title = document.createElement("th");
  title.scope = "row";
  title.className = "batch-title";
  title.append(makeCell("span", row.title, "batch-title-text"));
  const note = rowNote(row);
  if (note) title.append(makeCell("span", note, "batch-row-note"));
  if (row.disagreement) tr.dataset.disagreement = "true";
  if (row.error) tr.dataset.error = "true";
  tr.append(title);
  for (const label of row.labels) {
    const cell = makeCell("td", label || (row.error ? "—" : "无效输出"));
    if (!label) cell.dataset.invalid = "true";
    tr.append(cell);
  }
  return tr;
}

function renderRows(batch, onlyDisagreements) {
  const filtered = onlyDisagreements ? batch.rows.filter((row) => row.disagreement) : batch.rows;
  if (onlyDisagreements && !filtered.length) {
    const row = document.createElement("tr");
    const cell = makeCell("td", "这批标题中没有四个模型均给出类别且存在分歧的结果。", "batch-empty");
    cell.colSpan = batch.methods.length + 1;
    row.append(cell);
    batch.body.replaceChildren(row);
    return;
  }
  batch.body.replaceChildren(...filtered.map(buildResultRow));
}

function exportBatch(batch) {
  const header = ["新闻标题", ...batch.methods.map((method) => method.name), "状态"];
  const records = batch.rows.map((row) => [
    row.title,
    ...row.labels.map((label) => label || (row.error ? "" : "无效输出")),
    rowNote(row) || "完成",
  ]);
  const csv = [header, ...records].map((row) => row.map(csvCell).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\uFEFF", csv, "\r\n"], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "新闻标题分类结果.csv";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function createBatchView({ models, requestPrediction, setProgress }) {
  const panel = document.getElementById("batch-results");
  const summary = document.getElementById("batch-summary");
  const tableBox = document.getElementById("batch-table");
  const exportButton = document.getElementById("batch-export");
  const filter = document.getElementById("batch-filter");
  const disagreements = document.getElementById("batch-disagreements");
  let activeBatch;

  function clear() {
    activeBatch = undefined;
    panel.hidden = true;
    summary.textContent = "";
    tableBox.replaceChildren();
    exportButton.disabled = true;
    filter.hidden = true;
    disagreements.checked = false;
    disagreements.disabled = true;
  }

  async function run(titles, model) {
    const total = titles.length;
    if (!total || total > MAX_BATCH_TITLES) {
      throw new RangeError("每次可预测 1 至 " + MAX_BATCH_TITLES + " 条标题。");
    }
    clear();
    const compare = model === "all";
    const methods = compare ? models : models.filter((method) => method.id === model);
    const table = document.createElement("table");
    table.className = "batch-results-table";
    table.setAttribute("aria-label", "批量分类结果");
    const header = table.createTHead().insertRow();
    for (const title of ["新闻标题", ...methods.map((method) => method.short || method.name)]) {
      const th = makeCell("th", title);
      th.scope = "col";
      header.append(th);
    }
    const batch = { methods, body: table.createTBody(), rows: [] };
    activeBatch = batch;
    tableBox.append(table);
    panel.hidden = false;
    filter.hidden = !compare;
    summary.textContent = "正在预测 · 0 / " + total + " 条";
    setProgress(0, total);

    for (const title of titles) {
      const row = { title, labels: methods.map(() => ""), error: "", disagreement: false };
      try {
        const result = await requestPrediction(title, model);
        const byModel = new Map(result.predictions.map((prediction) => [prediction.id, prediction.label]));
        if (methods.some((method) => !byModel.has(method.id))) {
          throw new Error("收到不完整的模型结果。");
        }
        row.labels = methods.map((method) => byModel.get(method.id));
        row.disagreement = compare && row.labels.every(Boolean) && new Set(row.labels).size > 1;
      } catch (error) {
        row.error = error instanceof TypeError ? "无法连接本地推理服务。" : error?.message || "本条预测失败。";
      }
      if (activeBatch !== batch) return;
      batch.rows.push(row);
      batch.body.append(buildResultRow(row));
      summary.textContent = "正在预测 · " + batch.rows.length + " / " + total + " 条";
      setProgress(batch.rows.length, total);
    }

    const disagreed = batch.rows.filter((row) => row.disagreement).length;
    const failed = batch.rows.filter((row) => row.error).length;
    const invalid = batch.rows.filter((row) => !row.error && row.labels.some((label) => !label)).length;
    const notes = ["已处理 " + total + " 条"];
    if (compare) notes.push(disagreed + " 条有分歧");
    if (invalid) notes.push(invalid + " 条含无效输出");
    if (failed) notes.push(failed + " 条失败");
    summary.textContent = notes.join(" · ");
    exportButton.disabled = false;
    disagreements.disabled = !compare;
  }

  disagreements.addEventListener("change", () => renderRows(activeBatch, disagreements.checked));
  exportButton.addEventListener("click", () => exportBatch(activeBatch));
  clear();
  return { clear, run };
}
