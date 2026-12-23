import argparse
import csv
import json
import re
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


INVALID = "__invalid__"


def run_directory_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise argparse.ArgumentTypeError("Expected a single run directory name.")
    return value


def read_unique(path, field):
    indexed = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row["id"]
            if sample_id in indexed:
                raise ValueError(f"Duplicate sample ID {sample_id} in {path}")
            indexed[sample_id] = row[field]
    return indexed


def evaluate(method, gold, labels, runs_dir, output_dir, split):
    label_ids = [label["id"] for label in labels]
    names = {label["id"]: label["name"] for label in labels}
    predictions = read_unique(runs_dir / method / f"{split}.jsonl", "prediction")
    if gold.keys() != predictions.keys():
        missing = len(gold.keys() - predictions.keys())
        unexpected = len(predictions.keys() - gold.keys())
        raise ValueError(f"{method}: {missing} missing and {unexpected} unexpected sample IDs")
    if any(value is not None and value not in names for value in predictions.values()):
        raise ValueError(f"{method}: use null for invalid predictions")
    true = list(gold.values())
    pred = [predictions[sample_id] or INVALID for sample_id in gold]
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=label_ids, zero_division=0
    )
    matrix_labels = [*label_ids, INVALID]
    matrix = confusion_matrix(true, pred, labels=matrix_labels)[:-1]
    with (output_dir / f"{method}-confusion.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", *[f"{key} {names[key]}" for key in label_ids], "非法输出"])
        for label_id, row in zip(label_ids, matrix, strict=True):
            writer.writerow([f"{label_id} {names[label_id]}", *row.tolist()])
    rows = []
    for label_id, p, r, score, count, predicted in zip(
        label_ids, precision, recall, f1, support, matrix[:, :-1].sum(axis=0), strict=True
    ):
        rows.append({
            "id": label_id, "name": names[label_id], "precision": float(p), "recall": float(r),
            "f1": float(score), "support": int(count), "predicted_count": int(predicted),
        })
    confusions = []
    for i, true_id in enumerate(label_ids):
        for j, pred_id in enumerate(label_ids):
            if i != j and matrix[i, j]:
                confusions.append({"true": names[true_id], "predicted": names[pred_id], "count": int(matrix[i, j])})
    confusions.sort(key=lambda row: row["count"], reverse=True)
    return {
        "method": method,
        "test_examples": len(true),
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1.mean()),
        "invalid_predictions": pred.count(INVALID),
        "per_class": rows,
        "top_confusions": confusions[:10],
    }


def main():
    parser = argparse.ArgumentParser(description="Compare model predictions for identical TNEWS sample IDs.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/comparison"))
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--methods", nargs="+", type=run_directory_name, default=["svm", "textcnn", "llm"])
    args = parser.parse_args()
    gold = read_unique(args.data_dir / f"{args.split}.jsonl", "label")
    labels = json.loads((args.data_dir / "labels.json").read_text(encoding="utf-8"))
    if not gold or set(gold.values()) != {label["id"] for label in labels}:
        raise ValueError("The evaluation split must cover all dataset labels.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [evaluate(method, gold, labels, args.runs_dir, args.output_dir, args.split) for method in args.methods]
    summary = {"split": args.split, "models": results}
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = ("method", "test_examples", "accuracy", "macro_f1", "invalid_predictions")
    with (args.output_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    with (args.output_dir / "per_class.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ("method", "id", "name", "precision", "recall", "f1", "support", "predicted_count")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for row in result["per_class"]:
                writer.writerow({"method": result["method"], **row})
    for row in results:
        print(f"{row['method']}: n={row['test_examples']} accuracy={row['accuracy']:.4f} macro_F1={row['macro_f1']:.4f} invalid={row['invalid_predictions']}")


if __name__ == "__main__":
    main()
