"""Serve the local four-model TNEWS demonstration over HTTP."""

import argparse
import csv
import json
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import torch
from transformers.utils import logging as transformers_logging

from demo import LABELS, PROJECT, load_predictors, missing_assets, select_device
from web_evaluation import WebEvaluation


WEB = PROJECT / "web"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/batch.js": ("batch.js", "text/javascript; charset=utf-8"),
    "/analysis.js": ("analysis.js", "text/javascript; charset=utf-8"),
}
MODELS = {
    "svm": "TF-IDF + SVM",
    "textcnn": "TextCNN",
    "bert": "BERT",
    "llm": "Qwen3",
}
CASES = {
    "dev:8": "财经与科技",
    "dev:5029": "主题明确",
    "dev:717": "股票小类",
}
CASE_PREDICTION_FIELDS = {
    "svm": "SVM预测",
    "textcnn": "TextCNN预测",
    "bert": "BERT预测",
    "llm": "Qwen3预测",
}
MAX_BODY_BYTES = 8192


def read_examples(label_names):
    chosen = {}
    with (LABELS.parent / "test.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            sample_id = row["id"]
            if sample_id in CASES:
                chosen[sample_id] = {
                    "id": sample_id,
                    "title": row["title"],
                    "label": label_names[row["label"]],
                    "focus": CASES[sample_id],
                }
            if chosen.keys() == CASES.keys():
                return [chosen[sample_id] for sample_id in CASES]
    raise ValueError("缺少演示所需的测试样本，请按 README 准备实验数据。")


def read_benchmark(label_names):
    results_path = PROJECT / "runs/comparison-four/metrics.json"
    report = json.loads(results_path.read_text(encoding="utf-8"))
    rows = {row["method"]: row for row in report["models"]}
    if report["split"] != "test" or rows.keys() != MODELS.keys():
        raise ValueError("四模型测试表的模型信息不完整，请按 README 生成汇总结果。")
    sample_counts = {int(row["test_examples"]) for row in rows.values()}
    if len(sample_counts) != 1:
        raise ValueError("四模型测试样本数不一致。")
    sample_count = sample_counts.pop()
    results = []
    for model_id, name in MODELS.items():
        row = rows[model_id]
        per_class = row["per_class"]
        if (
            {entry["id"]: entry["name"] for entry in per_class} != label_names
            or sum(entry["support"] for entry in per_class) != sample_count
        ):
            raise ValueError("测试集类别指标与标签表不一致。")
        results.append({
            "id": model_id,
            "name": name,
            "accuracy": row["accuracy"],
            "macro_f1": row["macro_f1"],
            "per_class": per_class,
        })
    return {"sample_count": sample_count, "results": results}


def read_cases(label_names):
    path = PROJECT / "runs/comparison-four/error_cases.csv"
    label_ids = {name: label_id for label_id, name in label_names.items()}
    try:
        stream = path.open(encoding="utf-8-sig", newline="")
    except FileNotFoundError:
        return []
    with stream:
        cases = []
        for row in csv.DictReader(stream):
            predictions = []
            for model_id, field in CASE_PREDICTION_FIELDS.items():
                label_id = label_ids.get(row[field])
                predictions.append({
                    "id": model_id,
                    "name": MODELS[model_id],
                    "label_id": label_id,
                    "label": label_names.get(label_id),
                })
            cases.append({
                "id": row["样本ID"],
                "title": row["原标题"],
                "label": row["真实类别（TNEWS）"],
                "group": row["案例组别（定性选例）"],
                "analysis": row["人工判读"],
                "predictions": predictions,
            })
    return cases


class Demonstration:
    def __init__(self, device):
        self.device = device
        self.device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        self.labels = json.loads(LABELS.read_text(encoding="utf-8"))
        self.label_names = {row["id"]: row["name"] for row in self.labels}
        if len(self.labels) != 15 or len(self.label_names) != 15:
            raise ValueError("类别表需要包含 15 个不同的类号。")
        self.examples = read_examples(self.label_names)
        self.cases = read_cases(self.label_names)
        self.example_labels = {row["title"]: row["label"] for row in (*self.examples, *self.cases)}
        self.benchmark = read_benchmark(self.label_names)
        self.evaluation = WebEvaluation(PROJECT, LABELS.parent / "test.jsonl", self.labels, self.benchmark, self.cases)
        self.predictors = None
        self.load_error = None
        self.lock = threading.Lock()

    def load_models(self):
        try:
            predictors = load_predictors(self.labels, self.device)
            # Run one real prediction during startup to warm up GPU kernels.
            with torch.inference_mode():
                for _, predict in predictors:
                    predict(self.examples[0]["title"])
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
            self.predictors = predictors
            print(f"四个模型已就绪，推理设备 {self.device_name}。", flush=True)
        except (OSError, RuntimeError, ValueError) as error:
            self.load_error = str(error) or "本地模型加载失败，请检查启动终端。"
            traceback.print_exc()

    def status(self):
        if self.load_error is not None:
            state = "error"
        elif self.predictors is None:
            state = "loading"
        else:
            state = "ready"
        return {
            "status": state,
            "device": self.device.type,
            "device_name": self.device_name,
            "error": self.load_error,
            "examples": self.examples,
            "labels": self.labels,
            "benchmark": self.benchmark,
            "cases": self.cases,
        }

    @torch.inference_mode()
    def predict(self, title, model):
        with self.lock:
            started = perf_counter()
            results = []
            for model_id, (name, predict) in zip(MODELS, self.predictors, strict=True):
                if model != "all" and model_id != model:
                    continue
                label_id = predict(title)
                results.append({
                    "id": model_id,
                    "name": name,
                    "label_id": label_id,
                    "label": self.label_names.get(label_id),
                })
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            milliseconds = (perf_counter() - started) * 1000
        return {
            "title": title,
            "model": model,
            "actual_label": self.example_labels.get(title),
            "predictions": results,
            "duration_ms": round(milliseconds, 1),
        }


class DemoHandler(BaseHTTPRequestHandler):
    def send_body(self, status, content_type, payload):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, status, data):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_body(status, "application/json; charset=utf-8", payload)

    def check_host(self):
        port = self.server.server_port
        host = self.headers.get("Host", "").lower()
        allowed = (f"127.0.0.1:{port}", f"localhost:{port}")
        if host in allowed or (port == 80 and host in ("127.0.0.1", "localhost")):
            return True
        self.send_json(HTTPStatus.FORBIDDEN, {"error": "请通过本机演示地址访问。"})
        return False

    def do_GET(self):
        if not self.check_host():
            return
        request_url = urlsplit(self.path)
        path = request_url.path
        if path == "/api/status":
            self.send_json(HTTPStatus.OK, self.server.demonstration.status())
            return
        if path == "/api/analysis":
            self.send_json(HTTPStatus.OK, self.server.demonstration.evaluation.overview())
            return
        if path == "/api/confusion-cases":
            self.send_confusion_cases(request_url.query)
            return
        if path not in ASSETS:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "页面不存在。"})
            return
        filename, content_type = ASSETS[path]
        try:
            payload = (WEB / filename).read_bytes()
        except FileNotFoundError:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "网页文件不存在，请检查项目目录。"})
            return
        self.send_body(HTTPStatus.OK, content_type, payload)

    def send_confusion_cases(self, query):
        try:
            parameters = parse_qs(query, max_num_fields=3, strict_parsing=True)
            model, = parameters["model"]
            actual, = parameters["actual"]
            predicted, = parameters["predicted"]
            if model not in MODELS:
                raise ValueError
        except (KeyError, ValueError):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "请选择模型、真实类别和预测类别。"})
            return

        evaluation = self.server.demonstration.evaluation
        if model not in evaluation.matrices:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "该模型的混淆矩阵暂不可用。"})
            return
        try:
            data = evaluation.confusion_cases(model, actual, predicted)
        except ValueError as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        self.send_json(HTTPStatus.OK, data)

    def do_POST(self):
        if not self.check_host():
            return
        if urlsplit(self.path).path != "/api/predict":
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在。"})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "请求需要使用 JSON。"})
            return
        try:
            count = int(self.headers.get("Content-Length", "0"))
            if not 0 < count <= MAX_BODY_BYTES:
                raise ValueError
            request = json.loads(self.rfile.read(count))
        except ValueError:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "请提交一条有效的新闻标题。"})
            return
        title = request.get("title") if isinstance(request, dict) else None
        if not isinstance(title, str) or not title.strip():
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "请输入非空标题。"})
            return
        model = request.get("model", "all")
        if not isinstance(model, str) or (model != "all" and model not in MODELS):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "请选择有效的模型算法。"})
            return
        demo = self.server.demonstration
        if demo.predictors is None:
            self.send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": demo.load_error or "本地模型正在加载，请稍等。"},
            )
            return
        try:
            self.send_json(HTTPStatus.OK, demo.predict(title.strip(), model))
        except ValueError as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except RuntimeError:
            traceback.print_exc()
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "本地推理失败，请检查启动终端。"})

    def log_message(self, format, *args):
        # Status polling stays out of the terminal used to launch the demo.
        if len(args) < 2 or str(args[1]) not in ("200", "304"):
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765).")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port 需要在 1 到 65535 之间")
    missing = missing_assets()
    if missing:
        files = "\n".join(f"  {path}" for path in missing)
        parser.exit(1, f"请按 README 准备以下本地模型和数据文件。\n{files}\n")
    try:
        demo = Demonstration(select_device(args.device))
        server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")

    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    server.demonstration = demo
    threading.Thread(target=demo.load_models, daemon=True).start()
    print(f"Local: http://127.0.0.1:{args.port}", flush=True)
    print("加载模型期间可以打开网页。按 Ctrl+C 结束服务。", flush=True)
    try:
        with server:
            server.serve_forever()
    except KeyboardInterrupt:
        print("\n演示服务已退出。", flush=True)


if __name__ == "__main__":
    main()
