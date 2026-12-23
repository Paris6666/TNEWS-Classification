import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def train(data_dir, output_dir, seed):
    started = perf_counter()
    train_path = data_dir / "train.jsonl"
    validation_path = data_dir / "validation.jsonl"
    test_path = data_dir / "test.jsonl"
    labels_path = data_dir / "labels.json"
    train_set = read_jsonl(train_path)
    validation_set = read_jsonl(validation_path)
    test_set = read_jsonl(test_path)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    label_ids = [label["id"] for label in labels]

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2)
    train_features = vectorizer.fit_transform([row["title"] for row in train_set])
    validation_features = vectorizer.transform([row["title"] for row in validation_set])
    train_labels = [row["label"] for row in train_set]
    validation_labels = [row["label"] for row in validation_set]
    best_f1 = -1.0
    candidates = []
    for penalty in (0.1, 1.0, 10.0):
        model = LinearSVC(C=penalty, max_iter=5000, random_state=seed)
        model.fit(train_features, train_labels)
        predictions = model.predict(validation_features)
        macro_f1 = float(f1_score(
            validation_labels, predictions, labels=label_ids, average="macro", zero_division=0
        ))
        accuracy = float(accuracy_score(validation_labels, predictions))
        candidates.append({"C": penalty, "validation_accuracy": accuracy, "validation_macro_f1": macro_f1})
        print(f"C={penalty:g} validation accuracy={accuracy:.4f} macro_F1={macro_f1:.4f}", flush=True)
        if macro_f1 > best_f1:
            best_f1, best_model = macro_f1, model
    training_seconds = perf_counter() - started
    inference_start = perf_counter()
    predictions = best_model.predict(vectorizer.transform([row["title"] for row in test_set]))
    inference_seconds = perf_counter() - inference_start

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "classifier": best_model, "labels": labels}, output_dir / "model.joblib", compress=3)
    with (output_dir / "test.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row, prediction in zip(test_set, predictions, strict=True):
            stream.write(json.dumps({"id": row["id"], "prediction": str(prediction)}) + "\n")
    fingerprints = {}
    for path in (train_path, validation_path, test_path, labels_path):
        with path.open("rb") as stream:
            fingerprints[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "model": "Char TF-IDF + LinearSVC",
        "seed": seed,
        "ngram_range": [1, 3],
        "min_df": 2,
        "max_iter": 5000,
        "best_C": best_model.C,
        "best_validation_macro_f1": best_f1,
        "candidates": candidates,
        "training_seconds": training_seconds,
        "test_inference_seconds": inference_seconds,
        "test_examples": len(test_set),
        "device": "cpu",
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "data_sha256": fingerprints,
    }
    (output_dir / "run.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Best C: {best_model.C:g}; {len(test_set)} test predictions in {inference_seconds:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train or run the TNEWS TF-IDF/SVM baseline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/svm"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--title", help="Classify one title with a trusted, locally trained model.")
    args = parser.parse_args()
    if args.title is None:
        train(args.data_dir, args.output_dir, args.seed)
        return
    if not args.title.strip():
        parser.error("--title must contain a nonempty title")
    bundle = joblib.load(args.output_dir / "model.joblib")
    prediction = bundle["classifier"].predict(bundle["vectorizer"].transform([args.title.strip()]))[0]
    answer = next(label for label in bundle["labels"] if label["id"] == prediction)
    print(json.dumps(answer, ensure_ascii=False))


if __name__ == "__main__":
    main()
