import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import sklearn
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


PAD_ID = 0
UNK_ID = 1
MODEL_CONFIG = {
    "embedding_dim": 64,
    "channels": 32,
    "kernel_sizes": [3, 4, 5],
    "dropout": 0.3,
}
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 3


class TextCNN(nn.Module):
    def __init__(self, vocab_size, class_count, embedding_dim, channels, kernel_sizes, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.kernel_sizes = kernel_sizes
        self.convolutions = nn.ModuleList(
            nn.Conv1d(embedding_dim, channels, width) for width in kernel_sizes
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(kernel_sizes), class_count)

    def forward(self, token_ids, lengths):
        embedded = self.embedding(token_ids).transpose(1, 2)
        pooled = []
        for width, convolution in zip(self.kernel_sizes, self.convolutions, strict=True):
            features = convolution(embedded).relu()
            # A title shorter than this filter still has one partially padded window.
            valid_windows = (lengths - width + 1).clamp_min(1)
            starts = torch.arange(features.shape[2], device=features.device)
            valid = starts.unsqueeze(0) < valid_windows.unsqueeze(1)
            pooled.append(features.masked_fill(~valid.unsqueeze(1), -torch.inf).amax(dim=2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))


def read_records(path):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if not records or any(not record["title"] for record in records):
        raise ValueError(f"Expected nonempty titles in {path}")
    return records


def encode_title(title, vocab):
    return torch.tensor([vocab.get(char, UNK_ID) for char in title], dtype=torch.long)


def collate(examples):
    titles, labels = zip(*examples, strict=True)
    lengths = torch.tensor([title.numel() for title in titles], dtype=torch.long)
    tokens = pad_sequence(titles, batch_first=True, padding_value=PAD_ID)
    min_width = max(MODEL_CONFIG["kernel_sizes"])
    if tokens.shape[1] < min_width:
        tokens = nn.functional.pad(tokens, (0, min_width - tokens.shape[1]), value=PAD_ID)
    return tokens, lengths, torch.tensor(labels, dtype=torch.long)


def make_loader(records, vocab, label_indices, batch_size, shuffle=False, generator=None):
    examples = [(encode_title(row["title"], vocab), label_indices[row["label"]]) for row in records]
    return DataLoader(
        examples,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=collate,
    )


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch reports it as unavailable.")
    return torch.device(name)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_epoch(model, loader, optimizer, device, class_weights=None):
    model.train()
    total_loss = torch.zeros((), device=device)
    total_weight = torch.zeros((), device=device) if class_weights is not None else None
    for tokens, lengths, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens.to(device), lengths.to(device))
        targets = labels.to(device)
        loss = nn.functional.cross_entropy(logits, targets, weight=class_weights)
        loss.backward()
        optimizer.step()
        if class_weights is None:
            batch_weight = labels.numel()
        else:
            batch_weight = class_weights[targets].sum()
            total_weight += batch_weight
        total_loss += loss.detach() * batch_weight
    denominator = len(loader.dataset) if total_weight is None else total_weight.item()
    return total_loss.item() / denominator


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    synchronize(device)
    start = perf_counter()
    predictions = []
    for tokens, lengths, _ in loader:
        logits = model(tokens.to(device), lengths.to(device))
        predictions.append(logits.argmax(dim=1))
    predicted_ids = torch.cat(predictions).cpu().tolist()
    synchronize(device)
    return predicted_ids, perf_counter() - start


def data_fingerprints(data_dir, names):
    fingerprints = {}
    for name in names:
        with (data_dir / name).open("rb") as stream:
            fingerprints[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return fingerprints


def run_training(args):
    train = read_records(args.data_dir / "train.jsonl")
    validation = read_records(args.data_dir / "validation.jsonl")
    score_test = args.prediction_split == "test"
    prediction_file = f"{args.prediction_split}.jsonl"
    scored_records = read_records(args.data_dir / prediction_file) if score_test else validation
    labels = json.loads((args.data_dir / "labels.json").read_text(encoding="utf-8"))
    label_ids = [label["id"] for label in labels]
    label_indices = {label_id: index for index, label_id in enumerate(label_ids)}
    class_counts = Counter(record["label"] for record in train)
    class_weights = dict.fromkeys(label_ids, 1.0)
    if args.class_weight == "balanced":
        if any(class_counts[label_id] == 0 for label_id in label_ids):
            raise ValueError("Balanced class weights require every declared class in the training split.")
        class_weights = {
            label_id: len(train) / (len(label_ids) * class_counts[label_id])
            for label_id in label_ids
        }
    chars = {char for record in train for char in record["title"]}
    vocab = {char: index for index, char in enumerate(sorted(chars), start=2)}
    vocab_size = len(vocab) + 2

    device = select_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = make_loader(train, vocab, label_indices, args.batch_size, True, generator)
    validation_loader = make_loader(validation, vocab, label_indices, args.batch_size)
    validation_targets = [label_indices[row["label"]] for row in validation]

    model = TextCNN(vocab_size, len(labels), **MODEL_CONFIG).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_weights = None
    if args.class_weight == "balanced":
        loss_weights = torch.tensor(list(class_weights.values()), dtype=torch.float32, device=device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"Device: {hardware}; vocabulary: {vocab_size}; classes: {len(labels)}; "
        f"class weight: {args.class_weight}", flush=True,
    )

    history = []
    best_epoch = 0
    best_f1 = -1.0
    best_weights = None
    synchronize(device)
    training_start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, device, loss_weights)
        predictions, validation_seconds = predict(model, validation_loader, device)
        macro_f1 = float(f1_score(
            validation_targets, predictions, labels=list(label_indices.values()),
            average="macro", zero_division=0,
        ))
        accuracy = float(accuracy_score(validation_targets, predictions))
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_accuracy": accuracy,
            "validation_macro_f1": macro_f1,
            "validation_inference_seconds": validation_seconds,
            "seconds": perf_counter() - epoch_start,
        })
        print(
            f"Epoch {epoch:02d}: loss={train_loss:.4f} accuracy={accuracy:.4f} "
            f"macro_F1={macro_f1:.4f} time={history[-1]['seconds']:.1f}s",
            flush=True,
        )
        if macro_f1 > best_f1:
            best_epoch = epoch
            best_f1 = macro_f1
            best_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        if epoch - best_epoch >= EARLY_STOPPING_PATIENCE:
            break
    training_seconds = perf_counter() - training_start

    model.load_state_dict(best_weights)
    synchronize(device)
    prediction_start = perf_counter()
    scored_loader = make_loader(scored_records, vocab, label_indices, args.batch_size) if score_test else validation_loader
    predictions, _ = predict(model, scored_loader, device)
    prediction_seconds = perf_counter() - prediction_start
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_weights,
        "vocab": vocab,
        "labels": labels,
        "model_config": MODEL_CONFIG,
        "best_epoch": best_epoch,
    }, args.output_dir / "model.pt")
    with (args.output_dir / prediction_file).open("w", encoding="utf-8", newline="\n") as stream:
        for record, index in zip(scored_records, predictions, strict=True):
            stream.write(json.dumps({"id": record["id"], "prediction": label_ids[index]}) + "\n")
    files = ["train.jsonl", "validation.jsonl"]
    if score_test:
        files.append(prediction_file)
    run = {
        "model": "TextCNN",
        "model_config": MODEL_CONFIG,
        "vocab_size": vocab_size,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "training_seconds": training_seconds,
        "train_examples": len(train),
        "train_class_counts": {label_id: class_counts[label_id] for label_id in label_ids},
        "class_weight": args.class_weight,
        "class_weights": class_weights,
        "prediction_split": args.prediction_split,
        "prediction_examples": len(scored_records),
        "prediction_seconds": prediction_seconds,
        "device": str(device),
        "hardware": hardware,
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "scikit_learn": sklearn.__version__,
        "data_sha256": data_fingerprints(args.data_dir, (*files, "labels.json")),
        "history": history,
    }
    if score_test:
        run["test_inference_seconds"] = prediction_seconds
        run["test_examples"] = len(scored_records)
    (args.output_dir / "run.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Best epoch: {best_epoch}; {len(scored_records)} {args.prediction_split} "
        f"predictions in {prediction_seconds:.2f}s", flush=True,
    )


@torch.inference_mode()
def classify_title(title, checkpoint_path, device):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    labels = saved["labels"]
    vocab = saved["vocab"]
    model = TextCNN(len(vocab) + 2, len(labels), **saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    model.to(device).eval()
    tokens, lengths, _ = collate([(encode_title(title, vocab), 0)])
    index = model(tokens.to(device), lengths.to(device)).argmax(dim=1).item()
    return labels[index]


def main():
    parser = argparse.ArgumentParser(description="Train or run the TNEWS character TextCNN.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/textcnn"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    parser.add_argument("--prediction-split", choices=("validation", "test"), default="test")
    parser.add_argument("--title", help="Classify one title with a saved model instead of training.")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.title is not None:
        if not args.title.strip():
            parser.error("--title must contain a nonempty title")
        checkpoint = args.checkpoint or args.output_dir / "model.pt"
        answer = classify_title(args.title.strip(), checkpoint, select_device(args.device))
        print(json.dumps(answer, ensure_ascii=False))
    else:
        if args.epochs < 1 or args.batch_size < 1:
            parser.error("--epochs and --batch-size must be positive")
        run_training(args)


if __name__ == "__main__":
    main()
