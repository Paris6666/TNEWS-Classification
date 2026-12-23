import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import sklearn
from sklearn.model_selection import train_test_split


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_indices(records, candidates, size, seed):
    selected, _ = train_test_split(
        candidates, train_size=size, random_state=seed,
        stratify=[records[index]["label"] for index in candidates],
    )
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description="Create nested 25% and 50% stratified TNEWS training subsets.")
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/scale"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with args.train_file.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    label_counts = Counter(row["label"] for row in records)
    if len(label_counts) != 15 or len({row["id"] for row in records}) != len(records):
        raise ValueError("Expected unique training IDs and all 15 TNEWS classes.")

    half = sample_indices(records, list(range(len(records))), len(records) // 2, args.seed)
    quarter = sample_indices(records, half, len(records) // 4, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "seed": args.seed,
        "scikit_learn": sklearn.__version__,
        "source_count": len(records),
        "source_sha256": hash_file(args.train_file),
        "source_label_counts": dict(sorted(label_counts.items())),
        "sampling": "25% sampled from the stratified 50% subset of the original training split",
        "subsets": {},
    }
    for percentage, indices in ((25, quarter), (50, half)):
        path = args.output_dir / f"train-{percentage}.jsonl"
        subset = [records[index] for index in indices]
        counts = Counter(row["label"] for row in subset)
        if counts.keys() != label_counts.keys():
            raise ValueError(f"{percentage}% subset is missing a class.")
        staged = path.with_suffix(".tmp")
        with staged.open("w", encoding="utf-8", newline="\n") as stream:
            for row in subset:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        staged.replace(path)
        metadata["subsets"][str(percentage)] = {
            "file": path.name,
            "count": len(subset),
            "sha256": hash_file(path),
            "label_counts": dict(sorted(counts.items())),
        }
        print(f"{percentage}%: {len(subset)} titles, {len(counts)} classes")
    (args.output_dir / "subsets.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
