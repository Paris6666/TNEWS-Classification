import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import sklearn
import torch
import transformers
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)


WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0


def read_records(path):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if not records or any(not record["title"] for record in records):
        raise ValueError(f"Expected nonempty titles in {path}")
    return records


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch reports it as unavailable.")
    return torch.device(name)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_loader(records, tokenizer, max_positions, batch_size, device, label_indices=None, generator=None):
    encodings = tokenizer(
        [record["title"] for record in records],
        padding=False,
        truncation=False,
    )
    longest = max(map(len, encodings["input_ids"]))
    if longest > max_positions:
        raise ValueError(f"Longest tokenized title is {longest} tokens, exceeding {max_positions} model positions.")
    pad_multiple = 8 if device.type == "cuda" and (longest + 7) // 8 * 8 <= max_positions else None
    examples = []
    for index, record in enumerate(records):
        example = {name: values[index] for name, values in encodings.items()}
        if label_indices is not None:
            example["label"] = label_indices[record["label"]]
        examples.append(example)
    loader = DataLoader(
        examples,
        batch_size=batch_size,
        shuffle=generator is not None,
        generator=generator,
        collate_fn=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=pad_multiple),
        pin_memory=device.type == "cuda",
    )
    return loader, longest


def make_optimizer(model, learning_rate, device):
    decayed, unregularized = [], []
    for name, value in model.named_parameters():
        group = unregularized if name.endswith(("bias", "LayerNorm.weight")) else decayed
        group.append(value)
    return torch.optim.AdamW(
        [
            {"params": decayed, "weight_decay": WEIGHT_DECAY},
            {"params": unregularized, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        fused=device.type == "cuda",
    )


def move_batch(batch, device):
    return {name: value.to(device, non_blocking=device.type == "cuda") for name, value in batch.items()}


def train_epoch(model, loader, optimizer, scheduler, device, bf16, epoch, epochs):
    model.train()
    running_loss = torch.zeros((), device=device)
    samples = 0
    synchronize(device)
    started = perf_counter()
    for step, batch in enumerate(loader, 1):
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        scheduler.step()
        batch_size = batch["labels"].numel()
        running_loss += loss.detach() * batch_size
        samples += batch_size
        if step == 1 or step % 100 == 0 or step == len(loader):
            mean_loss = running_loss.item() / samples
            if not math.isfinite(mean_loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}, step {step}.")
            print(
                f"Epoch {epoch:02d}/{epochs} step {step}/{len(loader)}: "
                f"mean_loss={mean_loss:.4f} time={perf_counter() - started:.1f}s",
                flush=True,
            )
    return mean_loss


@torch.inference_mode()
def predict(model, loader, device, bf16):
    model.eval()
    predictions = []
    for batch in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            logits = model(**move_batch(batch, device)).logits
        predictions.append(logits.argmax(dim=1))
    return torch.cat(predictions).cpu().tolist()


def data_fingerprints(paths):
    fingerprints = {}
    for name, path in paths.items():
        with path.open("rb") as stream:
            fingerprints[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return fingerprints


def predict_records(model, records, tokenizer, batch_size, device, bf16):
    synchronize(device)
    started = perf_counter()
    loader, longest = make_loader(
        records, tokenizer, model.config.max_position_embeddings, batch_size, device,
    )
    predictions = predict(model, loader, device, bf16)
    return predictions, longest, perf_counter() - started


def write_predictions(path, records, predictions, label_ids):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record, index in zip(records, predictions, strict=True):
            stream.write(json.dumps({"id": record["id"], "prediction": label_ids[index]}) + "\n")


def prediction_metadata(split, count, seconds):
    metadata = {
        "prediction_split": split,
        "prediction_examples": count,
        "prediction_inference_seconds": seconds,
    }
    if split == "test":
        metadata.update(test_examples=count, test_inference_seconds=seconds)
    return metadata


def run_training(args):
    train_path = args.train_file or args.data_dir / "train.jsonl"
    validation_path = args.data_dir / "validation.jsonl"
    labels_path = args.data_dir / "labels.json"
    train = read_records(train_path)
    validation = read_records(validation_path)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    label_ids = [label["id"] for label in labels]
    label_indices = {label_id: index for index, label_id in enumerate(label_ids)}
    validation_targets = [label_indices[row["label"]] for row in validation]

    device = select_device(args.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        local_files_only=True,
        num_labels=len(label_ids),
        id2label=dict(enumerate(label_ids)),
        label2id=label_indices,
    ).to(device)
    config = model.config
    train_loader, train_max_tokens = make_loader(
        train, tokenizer, config.max_position_embeddings, args.batch_size, device,
        label_indices, torch.Generator().manual_seed(args.seed),
    )
    validation_loader, validation_max_tokens = make_loader(
        validation, tokenizer, config.max_position_embeddings, args.batch_size, device,
    )
    optimizer = make_optimizer(model, args.learning_rate, device)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"Device: {hardware}; precision: {'BF16 autocast' if bf16 else 'FP32'}; "
        f"train: {len(train)}; validation: {len(validation)}; warmup steps: {warmup_steps}",
        flush=True,
    )

    history = []
    best_epoch, best_f1, best_weights = 0, -1.0, None
    categories = list(range(len(labels)))
    synchronize(device)
    training_started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = perf_counter()
        loss = train_epoch(model, train_loader, optimizer, scheduler, device, bf16, epoch, args.epochs)
        validation_started = perf_counter()
        validation_predictions = predict(model, validation_loader, device, bf16)
        validation_seconds = perf_counter() - validation_started
        macro_f1 = float(f1_score(
            validation_targets, validation_predictions, labels=categories, average="macro", zero_division=0,
        ))
        accuracy = float(accuracy_score(validation_targets, validation_predictions))
        if macro_f1 > best_f1:
            best_epoch, best_f1 = epoch, macro_f1
            best_weights = {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}
        entry = {
            "epoch": epoch,
            "train_loss": loss,
            "validation_accuracy": accuracy,
            "validation_macro_f1": macro_f1,
            "validation_inference_seconds": validation_seconds,
            "seconds": perf_counter() - epoch_started,
        }
        history.append(entry)
        print(
            f"Epoch {epoch:02d}: loss={loss:.4f} accuracy={accuracy:.4f} "
            f"macro_F1={macro_f1:.4f} time={entry['seconds']:.1f}s",
            flush=True,
        )
    training_seconds = perf_counter() - training_started
    del optimizer, scheduler
    model.load_state_dict(best_weights)
    del best_weights

    prediction_file = f"{args.prediction_split}.jsonl"
    prediction_path = args.data_dir / prediction_file
    prediction_records = validation if args.prediction_split == "validation" else read_records(prediction_path)
    predictions, prediction_max_tokens, prediction_seconds = predict_records(
        model, prediction_records, tokenizer, args.batch_size, device, bf16,
    )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output_dir / "checkpoint"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    write_predictions(args.output_dir / prediction_file, prediction_records, predictions, label_ids)
    source_path = args.model / "source.json"
    source = json.loads(source_path.read_text(encoding="utf-8")) if source_path.is_file() else {}
    metadata = {
        "model": "BERT fine-tuning",
        "pretrained_model": str(args.model),
        "pretrained_source": source,
        "checkpoint": "checkpoint",
        "model_type": config.model_type,
        "parameter_count": sum(value.numel() for value in model.parameters()),
        "optimizer": "AdamW",
        "fused_optimizer": device.type == "cuda",
        "learning_rate": args.learning_rate,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "warmup_steps": warmup_steps,
        "max_grad_norm": MAX_GRAD_NORM,
        "scheduler": "linear",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "train_file": str(train_path),
        "train_examples": len(train),
        "max_positions": config.max_position_embeddings,
        "longest_title_tokens": {
            "train": train_max_tokens,
            "validation": validation_max_tokens,
            args.prediction_split: prediction_max_tokens,
        },
        "truncation": False,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "training_seconds": training_seconds,
        **prediction_metadata(args.prediction_split, len(prediction_records), prediction_seconds),
        "device": str(device),
        "hardware": hardware,
        "precision": "bf16 autocast" if bf16 else "fp32",
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "scikit_learn": sklearn.__version__,
        "data_sha256": data_fingerprints({
            "train.jsonl": train_path,
            "validation.jsonl": validation_path,
            prediction_file: prediction_path,
            "labels.json": labels_path,
        }),
        "history": history,
    }
    (args.output_dir / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"Best epoch: {best_epoch}; {len(prediction_records)} {args.prediction_split} "
        f"predictions in {prediction_seconds:.2f}s",
        flush=True,
    )


def run_checkpoint_prediction(args):
    prediction_file = f"{args.prediction_split}.jsonl"
    prediction_path = args.data_dir / prediction_file
    labels_path = args.data_dir / "labels.json"
    records = read_records(prediction_path)
    label_ids = [label["id"] for label in json.loads(labels_path.read_text(encoding="utf-8"))]
    device = select_device(args.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(args.predict_checkpoint, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.predict_checkpoint, local_files_only=True,
    ).to(device)
    if model.config.id2label != dict(enumerate(label_ids)):
        raise ValueError("Checkpoint class IDs do not match labels.json.")

    predictions, max_tokens, seconds = predict_records(
        model, records, tokenizer, args.batch_size, device, bf16,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_predictions(args.output_dir / prediction_file, records, predictions, label_ids)
    metadata = {
        "model": "BERT checkpoint prediction",
        "source_checkpoint": str(args.predict_checkpoint),
        "batch_size": args.batch_size,
        "device": str(device),
        "precision": "bf16 autocast" if bf16 else "fp32",
        "longest_title_tokens": max_tokens,
        "truncation": False,
        **prediction_metadata(args.prediction_split, len(records), seconds),
        "data_sha256": data_fingerprints({prediction_file: prediction_path, "labels.json": labels_path}),
    }
    (args.output_dir / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{len(records)} {args.prediction_split} predictions in {seconds:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a local BERT checkpoint on full TNEWS titles.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-file", type=Path, help="Read training examples from this JSONL file.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/bert"))
    parser.add_argument("--model", type=Path, default=Path("models/bert-base-chinese"))
    parser.add_argument("--predict-checkpoint", type=Path, help="Export predictions from a local fine-tuned checkpoint.")
    parser.add_argument("--prediction-split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    if args.train_file is not None and args.predict_checkpoint is not None:
        parser.error("--train-file applies to training only")
    model_dir = args.predict_checkpoint if args.predict_checkpoint is not None else args.model
    if not model_dir.is_dir():
        parser.error(f"local model directory does not exist: {model_dir}")
    if args.output_dir.exists():
        parser.error(f"choose a new output directory: {args.output_dir} already exists")
    if args.predict_checkpoint is not None:
        run_checkpoint_prediction(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
