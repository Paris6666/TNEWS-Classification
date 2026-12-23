"""Run local zero-shot Qwen3 classification on prepared TNEWS titles."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 8
SYSTEM_TASK = (
    "你负责给中文新闻标题分类。请根据标题的主要主题，从下列 15 个类别中选择唯一一个最匹配的类别。"
)
ANSWER_FORMATS = {
    "id": {
        "instruction": "只输出对应的三位数字编号，不要输出类别名、理由、标点或其他文字。\n",
        "title_prompt": "新闻标题：{quoted_title}\n类别编号：",
        "output_parser": "exact class ID or ID followed by its exact class name, otherwise null",
    },
    "name": {
        "instruction": "只输出对应的中文类别名，不要输出数字编号、理由、标点或其他文字。\n",
        "title_prompt": "新闻标题：{quoted_title}\n类别名称：",
        "output_parser": "exact class name or ID followed by its exact class name, otherwise null",
    },
}


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/llm"),
        help="A new directory for the prediction JSONL and run metadata.",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="Directory containing a downloaded model, or a locally cached Hugging Face model ID.",
    )
    parser.add_argument("--revision", help="Model revision to load and record.")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--limit", type=positive_int, help="Use the first N rows for a small run.")
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--answer-format", choices=ANSWER_FORMATS, default="id")
    parser.add_argument("--accept-either-format", action="store_true", help="Accept a valid class ID or name during scoring.")
    return parser.parse_args()


def read_inputs(data_dir, split, limit):
    with (data_dir / "labels.json").open(encoding="utf-8") as source:
        labels = json.load(source)
    label_ids = {row["id"] for row in labels}
    if len(labels) != 15 or len(label_ids) != 15:
        raise ValueError("Expected 15 distinct class IDs in labels.json.")

    rows = []
    seen_ids = set()
    with (data_dir / f"{split}.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            row_id = row["id"]
            if row_id in seen_ids:
                raise ValueError(f"Duplicate sample ID: {row_id}")
            seen_ids.add(row_id)
            if limit is None or len(rows) < limit:
                rows.append((row_id, row["title"]))
    if not rows:
        raise ValueError(f"No titles found in {split}.jsonl.")
    return labels, rows


def predict_batch(model, tokenizer, generation_config, device, system_prompt, title_prompt, batch):
    messages = [
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": title_prompt.format(quoted_title=json.dumps(title, ensure_ascii=False)),
            },
        ]
        for _, title in batch
    ]
    prompts = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=generation_config)
    # Generation returns the entire left-padded prompt before the new tokens.
    completion_ids = output[:, inputs.input_ids.shape[1]:]
    return tokenizer.batch_decode(completion_ids, skip_special_tokens=True)


def parse_prediction(response, label_names, answer_format="id"):
    clean = response.strip()
    if answer_format == "id" and clean in label_names:
        return clean
    if answer_format == "name":
        for code, name in label_names.items():
            if clean == name:
                return code
    code_and_name = clean.split(maxsplit=1)
    if len(code_and_name) == 2:
        code, name = code_and_name
        if label_names.get(code) == name:
            return code
    return None


def main():
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output_dir}")

    labels, rows = read_inputs(args.data_dir, args.split, args.limit)
    label_names = {row["id"]: row["name"] for row in labels}
    if args.answer_format == "name" and len(set(label_names.values())) != len(label_names):
        raise ValueError("Class names must be distinct for name-format predictions.")
    format_config = ANSWER_FORMATS[args.answer_format]
    system_prompt = SYSTEM_TASK + format_config["instruction"] + "\n".join(
        f"{row['id']} {row['name']}" for row in labels
    )
    title_prompt = format_config["title_prompt"]
    alternate_format = "name" if args.answer_format == "id" else "id"

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, local_files_only=True, padding_side="left",
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, local_files_only=True, dtype=dtype,
        attn_implementation="sdpa",
    ).to(device).eval()
    generation_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,
    )
    model_load_seconds = time.perf_counter() - started

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    invalid_count = 0
    invalid_examples = []
    if device == "cuda":
        torch.cuda.synchronize()
    started = last_progress = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f".{args.output_dir.name}-", dir=args.output_dir.parent) as temp:
        stage = Path(temp)
        with (stage / f"{args.split}.jsonl").open("w", encoding="utf-8", newline="\n") as output:
            for offset in range(0, len(rows), args.batch_size):
                batch = rows[offset:offset + args.batch_size]
                responses = predict_batch(model, tokenizer, generation_config, device, system_prompt, title_prompt, batch)
                for (row_id, _), response in zip(batch, responses, strict=True):
                    prediction = parse_prediction(response, label_names, args.answer_format)
                    if prediction is None and args.accept_either_format:
                        prediction = parse_prediction(response, label_names, alternate_format)
                    if prediction is None:
                        invalid_count += 1
                        if len(invalid_examples) < 10:
                            invalid_examples.append({"id": row_id, "response": response.strip()})
                    output.write(json.dumps(
                        {"id": row_id, "prediction": prediction, "response": response.strip()},
                        ensure_ascii=False,
                    ) + "\n")
                now = time.perf_counter()
                completed = offset + len(batch)
                if offset == 0 or now - last_progress >= 30 or completed == len(rows):
                    print(f"{completed}/{len(rows)} titles, {invalid_count} invalid outputs, {now - started:.1f}s", flush=True)
                    last_progress = now
        if device == "cuda":
            torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - started
        summary = {
            "method": "llm-zero-shot",
            "model": args.model,
            "revision": getattr(model.config, "_commit_hash", None) or args.revision,
            "answer_format": args.answer_format,
            "accept_either_format": args.accept_either_format,
            "prompt": {"system": system_prompt, "user_template": title_prompt},
            "split": args.split,
            "sample_count": len(rows),
            "requested_limit": args.limit,
            "batch_size": args.batch_size,
            "device": device,
            "device_name": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "dtype": str(dtype),
            "attention_implementation": "sdpa",
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "generation": {"enable_thinking": False, "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS},
            "output_parser": (
                "exact class ID, exact class name, or matching ID-name pair, otherwise null"
                if args.accept_either_format else format_config["output_parser"]
            ),
            "invalid_count": invalid_count,
            "invalid_examples": invalid_examples,
            "model_load_seconds": model_load_seconds,
            "inference_seconds": inference_seconds,
            "mean_ms_per_title": inference_seconds * 1000 / len(rows),
        }
        fingerprints = {}
        for name in (f"{args.split}.jsonl", "labels.json"):
            with (args.data_dir / name).open("rb") as source:
                fingerprints[name] = hashlib.file_digest(source, "sha256").hexdigest()
        summary["data_sha256"] = fingerprints
        (stage / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # Publish both files as a unit. Interrupted runs leave no completed output directory.
        os.rename(stage, args.output_dir)


if __name__ == "__main__":
    main()
