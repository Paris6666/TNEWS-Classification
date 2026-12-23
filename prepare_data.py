"""Prepare full, deduplicated TNEWS splits from the PaddleNLP public archive."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable
import unicodedata
from zipfile import ZipFile

import sklearn
from sklearn.model_selection import train_test_split


ARCHIVE_URL = "https://bj.bcebos.com/paddlenlp/datasets/tnews_public.zip"
ARCHIVE_MD5 = "38186ed0a751bc33e3ae0c1b59319777"
LABEL_NAMES = {
    "100": "故事",
    "101": "文化",
    "102": "娱乐",
    "103": "体育",
    "104": "财经",
    "106": "房产",
    "107": "汽车",
    "108": "教育",
    "109": "科技",
    "110": "军事",
    "112": "旅游",
    "113": "国际",
    "114": "股票",
    "115": "三农",
    "116": "游戏",
}


@dataclass(frozen=True)
class Sample:
    id: str
    title: str
    label: str


def title_key(title: str) -> str:
    return "".join(unicodedata.normalize("NFKC", title).split())


def read_labels(archive: ZipFile) -> list[dict]:
    contents = archive.read("labels.json").decode("utf-8-sig").strip()
    rows = (
        json.loads(contents)
        if contents.startswith("[")
        else [json.loads(line) for line in contents.splitlines() if line.strip()]
    )
    label_ids = [str(row["label"]) for row in rows]
    if len(label_ids) != len(LABEL_NAMES) or set(label_ids) != LABEL_NAMES.keys():
        raise ValueError(f"The archive must contain the 15 TNEWS labels. Found {label_ids!r}.")
    return [{"id": label, "name": LABEL_NAMES[label]} for label in sorted(label_ids, key=int)]


def read_samples(archive: ZipFile, source: str) -> list[Sample]:
    samples = []
    with archive.open(f"{source}.json") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.decode("utf-8-sig")
            if not line.strip():
                continue
            row = json.loads(line)
            title = row.get("sentence")
            label = str(row.get("label"))
            if not isinstance(title, str) or label not in LABEL_NAMES:
                raise ValueError(f"{source}.json line {line_number} has an invalid title or label.")
            samples.append(Sample(f"{source}:{line_number}", title.strip(), label))
    return samples


def label_counts(samples: Iterable[Sample]) -> dict[str, int]:
    counts = Counter(sample.label for sample in samples)
    return {label: counts[label] for label in LABEL_NAMES}


def deduplicate(
    raw: dict[str, list[Sample]],
) -> tuple[dict[str, list[Sample]], dict]:
    groups = defaultdict(list)
    empty_counts = Counter()
    for source in ("dev", "train"):
        for sample in raw[source]:
            key = title_key(sample.title)
            if key:
                groups[key].append((source, sample))
            else:
                empty_counts[source] += 1

    clean = {"train": [], "dev": []}
    stats = {
        "overlapping_title_keys": 0,
        "conflicting_title_groups": 0,
        "conflicting_records_dropped": 0,
        "same_label_duplicates_dropped": 0,
        "empty_titles_dropped": {source: empty_counts[source] for source in raw},
    }
    for group in groups.values():
        if len({source for source, _ in group}) > 1:
            stats["overlapping_title_keys"] += 1
        if len({sample.label for _, sample in group}) > 1:
            stats["conflicting_title_groups"] += 1
            stats["conflicting_records_dropped"] += len(group)
            continue
        # Groups are already ordered by split priority and original line number.
        source, sample = group[0]
        clean[source].append(sample)
        stats["same_label_duplicates_dropped"] += len(group) - 1

    for samples in clean.values():
        samples.sort(key=lambda sample: int(sample.id.split(":", 1)[1]))
    return clean, stats


def audit_splits(splits: dict[str, list[Sample]]) -> None:
    seen_keys = set()
    seen_ids = set()
    for name, samples in splits.items():
        missing_labels = LABEL_NAMES.keys() - {sample.label for sample in samples}
        if missing_labels:
            raise ValueError(f"{name} is missing TNEWS labels: {sorted(missing_labels)}.")
        for sample in samples:
            key = title_key(sample.title)
            if key in seen_keys or sample.id in seen_ids:
                raise ValueError(f"Duplicate title key or sample ID found in {name}: {sample.id}.")
            seen_keys.add(key)
            seen_ids.add(sample.id)


def prepare(archive_path: Path, output_dir: Path, validation_size: int, seed: int) -> dict:
    with archive_path.open("rb") as file:
        checksum = hashlib.file_digest(file, "md5").hexdigest()
    if checksum != ARCHIVE_MD5:
        raise ValueError(
            f"Unexpected TNEWS archive MD5: {checksum}. "
            f"Expected {ARCHIVE_MD5} from {ARCHIVE_URL}."
        )
    with ZipFile(archive_path) as archive:
        labels = read_labels(archive)
        raw = {source: read_samples(archive, source) for source in ("train", "dev")}

    clean, deduplication = deduplicate(raw)
    train, validation = train_test_split(
        clean["train"],
        test_size=validation_size,
        random_state=seed,
        stratify=[sample.label for sample in clean["train"]],
    )
    splits = {"train": train, "validation": validation, "test": clean["dev"]}
    audit_splits(splits)
    stats = {
        "dataset": "TNEWS",
        "archive": {"filename": archive_path.name, "url": ARCHIVE_URL, "md5": checksum},
        "validation_size": validation_size,
        "seed": seed,
        "scikit_learn_version": sklearn.__version__,
        "deduplication": deduplication,
    }
    for kind, groups in (("raw", raw), ("clean", clean), ("split", splits)):
        stats[f"{kind}_counts"] = {name: len(samples) for name, samples in groups.items()}
        stats[f"{kind}_label_counts"] = {
            name: label_counts(samples) for name, samples in groups.items()
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, samples in splits.items():
        with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as file:
            for sample in samples:
                file.write(json.dumps(asdict(sample), ensure_ascii=False) + "\n")
    for name, data in (("labels", labels), ("stats", stats)):
        (output_dir / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/tnews_public.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--validation-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        stats = prepare(args.archive, args.output_dir, args.validation_size, args.seed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not prepare TNEWS: {error}\n")
    print(json.dumps(stats["split_counts"], ensure_ascii=False))
    print(f"Data metadata written to {args.output_dir / 'stats.json'}.")


if __name__ == "__main__":
    main()
