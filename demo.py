"""Compare four trained TNEWS classifiers on a single news title."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, GenerationConfig
from transformers.utils import logging as transformers_logging

from predict_llm import ANSWER_FORMATS, MAX_NEW_TOKENS, SYSTEM_TASK, parse_prediction, predict_batch
from train_bert import predict_records
from train_textcnn import TextCNN, collate, encode_title, select_device


PROJECT = Path(__file__).resolve().parent
LABELS = PROJECT / "data/processed/labels.json"
SVM_MODEL = PROJECT / "runs/svm/model.joblib"
TEXTCNN_MODEL = PROJECT / "runs/textcnn/model.pt"
BERT_MODEL = PROJECT / "runs/bert/checkpoint"
QWEN_MODEL = PROJECT / "models/Qwen3-0.6B"


def missing_assets():
    files = (LABELS, SVM_MODEL, TEXTCNN_MODEL, QWEN_MODEL / "generation_config.json")
    for folder in (BERT_MODEL, QWEN_MODEL):
        files += tuple(folder / name for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"))
    return [path.relative_to(PROJECT) for path in files if not path.is_file()]


def load_predictors(labels, device):
    label_names = {row["id"]: row["name"] for row in labels}
    label_ids = list(label_names)
    svm = joblib.load(SVM_MODEL)
    textcnn_state = torch.load(TEXTCNN_MODEL, map_location="cpu", weights_only=True)
    if svm["labels"] != labels or textcnn_state["labels"] != labels:
        raise ValueError("SVM 或 TextCNN 的检查点类别表与当前数据不一致。")
    vocab = textcnn_state["vocab"]
    textcnn = TextCNN(len(vocab) + 2, len(labels), **textcnn_state["model_config"])
    textcnn.load_state_dict(textcnn_state["state_dict"])
    textcnn.to(device).eval()

    bert_tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL, local_files_only=True, use_fast=True)
    bert = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL, local_files_only=True).to(device).eval()
    if bert.config.id2label != dict(enumerate(label_ids)):
        raise ValueError("BERT 的检查点类别表与当前数据不一致。")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    qwen_dtype = torch.float32
    if device.type == "cuda":
        qwen_dtype = torch.bfloat16 if bf16 else torch.float16
    qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL, local_files_only=True, padding_side="left")
    if qwen_tokenizer.pad_token_id is None:
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token
    qwen = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL, local_files_only=True, dtype=qwen_dtype, attn_implementation="sdpa",
    ).to(device).eval()
    generation = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
        pad_token_id=qwen_tokenizer.pad_token_id,
        eos_token_id=qwen.generation_config.eos_token_id,
    )
    label_format = ANSWER_FORMATS["id"]
    system_prompt = SYSTEM_TASK + label_format["instruction"] + "\n".join(
        f"{label_id} {label_name}" for label_id, label_name in label_names.items()
    )

    def classify_svm(title):
        features = svm["vectorizer"].transform([title])
        return str(svm["classifier"].predict(features)[0])

    def classify_textcnn(title):
        tokens, lengths, _ = collate([(encode_title(title, vocab), 0)])
        index = textcnn(tokens.to(device), lengths.to(device)).argmax(dim=1).item()
        return label_ids[index]

    def classify_bert(title):
        indices, _, _ = predict_records(bert, [{"title": title}], bert_tokenizer, 1, device, bf16)
        return label_ids[indices[0]]

    def classify_qwen(title):
        response, = predict_batch(
            qwen, qwen_tokenizer, generation, device, system_prompt,
            label_format["title_prompt"], [("demo", title)],
        )
        return parse_prediction(response, label_names, answer_format="id")

    return (
        ("TF-IDF + SVM", classify_svm),
        ("TextCNN", classify_textcnn),
        ("BERT", classify_bert),
        ("Qwen3", classify_qwen),
    )


@torch.inference_mode()
def display_predictions(title, predictors, labels):
    predictions = [(name, predict(title)) for name, predict in predictors]
    print(f"\n标题：{title}")
    print("方法          \t类号\t预测主题")
    for name, label_id in predictions:
        if label_id is None:
            print(f"{name:<14}\t-\t无效输出")
        else:
            print(f"{name:<14}\t{label_id}\t{labels[label_id]}")


def main():
    parser = argparse.ArgumentParser(description="TNEWS 中文新闻标题四模型演示")
    parser.add_argument("--title", help="分类一条标题，省略则进入交互模式")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    title = args.title.strip() if args.title is not None else None
    if title == "":
        parser.error("--title 需要非空标题")

    missing = missing_assets()
    if missing:
        paths = "\n".join(f"  {path}" for path in missing)
        parser.exit(1, f"缺少以下本地文件。请按 {PROJECT / 'README.md'} 准备数据和模型。\n{paths}\n")

    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    label_names = {row["id"]: row["name"] for row in labels}
    if len(labels) != 15 or len(label_names) != 15:
        parser.exit(1, f"类别表需要包含 15 个不同的类号。请检查 {LABELS}。\n")
    try:
        device = select_device(args.device)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    print(f"正在加载四个模型。推理设备 {device}\n", flush=True)
    predictors = load_predictors(labels, device)
    if title is not None:
        try:
            display_predictions(title, predictors, label_names)
        except ValueError as error:
            parser.error(str(error))
        return

    print("输入一条新闻标题，输入 :q 或结束输入即可退出。")
    while True:
        try:
            title = input("\n新闻标题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if title == ":q":
            return
        if not title:
            print("请输入非空标题。")
            continue
        try:
            display_predictions(title, predictors, label_names)
        except ValueError as error:
            print(f"无法分类：{error}", file=sys.stderr)


if __name__ == "__main__":
    main()
