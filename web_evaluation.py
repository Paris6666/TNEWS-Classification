"""Read the saved evaluation data for the local web demonstration."""

import csv
import json
import math
import sys

from evaluate import read_unique


CASE_LIMIT = 6
INVALID_LABEL = "invalid"

EXPERIMENTS = (
    (
        "bert-scale", "BERT 训练数据规模", "按标签分层抽样，分别用 25%、50% 和完整的训练集微调。",
        "experiment-scale",
        (
            ("bert-25", "25% 训练数据"),
            ("bert-50", "50% 训练数据"),
            ("bert-100", "100% 训练数据"),
        ),
    ),
    (
        "textcnn-weights", "TextCNN 类别权重", "比较普通交叉熵和按训练集类别频次加权的交叉熵。",
        "experiment-weights",
        (
            ("textcnn-unweighted", "普通交叉熵"),
            ("textcnn-balanced", "类别加权交叉熵"),
        ),
    ),
    (
        "qwen-prompt", "Qwen3 提示输出格式", "在统一解析规则下对比数字类号与中文类名。无效输出计错。",
        "validation-label-comparison",
        (
            ("llm-validation-id", "要求数字类号"),
            ("llm-validation-name-shared-parser", "要求中文类名"),
        ),
    ),
)


def warn_unavailable(resource, error):
    print(f"网页评估数据 {resource} 暂不可用（{error}）", file=sys.stderr)


def read_scale_counts(path):
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return {f"bert-{row['train_pct']}": int(row["train_examples"]) for row in csv.DictReader(stream)}
    except (OSError, ValueError, KeyError) as error:
        warn_unavailable("BERT 训练样本数", error)
        return {}


def read_experiment(runs_dir, config):
    experiment_id, title, description, directory, settings = config
    path = runs_dir / directory / "metrics.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["split"] != "validation":
        raise ValueError("补充实验应使用验证集")

    methods = {row["method"]: row for row in report["models"]}
    sample_counts = {methods[method]["test_examples"] for method, _ in settings}
    if len(sample_counts) != 1 or min(sample_counts) <= 0:
        raise ValueError("补充实验的验证集样本数不一致")

    train_counts = read_scale_counts(path.parent / "scale_summary.csv") if experiment_id == "bert-scale" else {}
    series = []
    for method, label in settings:
        row = methods[method]
        accuracy, macro_f1 = float(row["accuracy"]), float(row["macro_f1"])
        if not all(math.isfinite(score) and 0 <= score <= 1 for score in (accuracy, macro_f1)):
            raise ValueError("补充实验指标超出取值范围")
        entry = {"label": label, "accuracy": accuracy, "macro_f1": macro_f1}
        if experiment_id == "qwen-prompt":
            entry["detail"] = f"无效输出 {row['invalid_predictions']:,} 条"
        if method in train_counts:
            entry["detail"] = f"{train_counts[method]:,} 条训练标题"
        series.append(entry)

    return {
        "id": experiment_id,
        "title": title,
        "description": description,
        "split": "验证集",
        "sample_count": sample_counts.pop(),
        "series": series,
    }


def read_matrix(runs_dir, labels, result):
    path = runs_dir / "comparison-four" / f"{result['id']}-confusion.csv"
    headers = [f"{label['id']} {label['name']}" for label in labels]
    supports = {row["id"]: row["support"] for row in result["per_class"]}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header, *records = csv.reader(stream)
    if header != ["true/predicted", *headers, "非法输出"] or len(records) != len(headers):
        raise ValueError("混淆矩阵与类别表不一致")

    rows, invalid = [], []
    for label, name, record in zip(labels, headers, records, strict=True):
        if len(record) != len(header) or record[0] != name:
            raise ValueError("混淆矩阵与类别表不一致")
        counts = [int(value) for value in record[1:]]
        if min(counts) < 0 or sum(counts) != supports[label["id"]]:
            raise ValueError("混淆矩阵的计数与测试集指标不一致")
        rows.append(counts[:-1])
        invalid.append(counts[-1])

    correct = sum(row[index] for index, row in enumerate(rows))
    if not math.isclose(correct / sum(supports.values()), result["accuracy"]):
        raise ValueError("混淆矩阵的正确样本数与测试集指标不一致")
    return {"labels": labels, "rows": rows, "invalid": invalid}


def read_test_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row["id"]
            if sample_id in rows:
                raise ValueError(f"测试集存在重复样本 ID {sample_id}")
            rows[sample_id] = row
    return rows


def index_case_previews(runs_dir, model, matrix, test_rows, curated):
    path = runs_dir / model / "test.jsonl"
    predictions = read_unique(path, "prediction")
    labels = {label["id"]: label["name"] for label in matrix["labels"]}
    names = {**labels, INVALID_LABEL: "无效输出"}
    if predictions.keys() != test_rows.keys():
        raise ValueError("测试预测的样本 ID 与测试集不一致")

    # Match the stored test predictions to their gold labels, then keep a short preview per cell.
    counts = {}
    previews = {}
    sample_ids = [sample_id for sample_id in curated if sample_id in test_rows]
    sample_ids.extend(sample_id for sample_id in test_rows if sample_id not in curated)
    for sample_id in sample_ids:
        row = test_rows[sample_id]
        actual_id = row["label"]
        predicted_id = predictions[sample_id]
        if predicted_id is None:
            predicted_id = INVALID_LABEL
        key = (actual_id, predicted_id)
        counts[key] = counts.get(key, 0) + 1
        cell = previews.setdefault(key, [])
        if len(cell) < CASE_LIMIT:
            case = {"title": row["title"], "actual": names[actual_id], "predicted": names[predicted_id]}
            note = curated.get(sample_id)
            if (
                note and note["title"] == case["title"] and note["label"] == case["actual"] and note["analysis"]
                and any(item["id"] == model and item["label_id"] == predictions[sample_id] for item in note["predictions"])
            ):
                case["analysis"] = note["analysis"]
            cell.append(case)

    for row_index, actual_id in enumerate(labels):
        expected = [*matrix["rows"][row_index], matrix["invalid"][row_index]]
        if any(counts.get((actual_id, predicted_id), 0) != count for predicted_id, count in zip(names, expected, strict=True)):
            raise ValueError("测试预测的计数与混淆矩阵不一致")
    return previews


class WebEvaluation:
    def __init__(self, project, test_path, labels, benchmark, cases):
        runs_dir = project / "runs"
        self.matrices = {}
        self.experiments = []
        self.previews = {}
        self.label_indexes = {label["id"]: index for index, label in enumerate(labels)}
        self.test_sample_count = benchmark["sample_count"]
        curated = {row["id"]: row for row in cases}
        for result in benchmark["results"]:
            model = result["id"]
            try:
                self.matrices[model] = read_matrix(runs_dir, labels, result)
            except (OSError, ValueError, KeyError, TypeError) as error:
                warn_unavailable(f"{model} 混淆矩阵", error)

        if self.matrices:
            try:
                test_rows = read_test_rows(test_path)
            except (OSError, ValueError, KeyError, TypeError) as error:
                warn_unavailable("测试集标题", error)
            else:
                for model, matrix in self.matrices.items():
                    try:
                        self.previews[model] = index_case_previews(runs_dir, model, matrix, test_rows, curated)
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        warn_unavailable(f"{model} 测试预测案例", error)

        for config in EXPERIMENTS:
            try:
                self.experiments.append(read_experiment(runs_dir, config))
            except (OSError, ValueError, KeyError, TypeError) as error:
                warn_unavailable(config[1], error)

    def overview(self):
        return {"matrices": self.matrices, "experiments": self.experiments, "sample_count": self.test_sample_count}

    def confusion_cases(self, model, actual, predicted):
        row = self.label_indexes.get(actual)
        column = self.label_indexes.get(predicted)
        if row is None or (column is None and predicted != INVALID_LABEL):
            raise ValueError("请选择有效的真实类别和预测类别。")
        matrix = self.matrices[model]
        total = matrix["invalid"][row] if predicted == INVALID_LABEL else matrix["rows"][row][column]
        cases = self.previews.get(model, {}).get((actual, predicted), [])
        return {"total": total, "cases": cases}
