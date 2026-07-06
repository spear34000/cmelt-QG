"""HTTP API server for C-MELT-QG packed models (stdlib, blocking).

This server uses Python's http.server (stdlib). It is single-threaded
and does not support streaming. For production use with streaming and
request queueing, use the FastAPI backend:
    python -m cmelt.cli serve --packed <dir> --server-backend fastapi

Usage:
    python -m cmelt.cli serve --packed outputs/qwen3_4b/packed --host 127.0.0.1 --port 8080
"""
import json
import time
import traceback
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from typing import Optional
import torch
from cmelt.batch_gen import single_generate, static_batch_generate


_global_model = None
_global_tokenizer = None
_global_device = "cuda"
_global_stats = {
    "requests_served": 0,
    "total_generated_tokens": 0,
    "total_generation_time": 0.0,
    "start_time": None,
}


class CModelHandler(BaseHTTPRequestHandler):
    """HTTP request handler for packed model inference."""

    def log_message(self, format, *args):
        pass

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data, ensure_ascii=False)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body.encode("utf-8"))))
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path == "/health":
            return self._handle_health()
        elif path == "/stats":
            return self._handle_stats()
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self._send_json({"error": "Empty request body"}, 400)
            return

        body = self.rfile.read(content_length)
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON"}, 400)
            return

        if path == "/generate":
            return self._handle_generate(data)
        elif path == "/batch_generate":
            return self._handle_batch_generate(data)
        else:
            self._send_json({"error": "Not found"}, 404)

    def _handle_health(self):
        self._send_json({"status": "ok"})

    def _handle_stats(self):
        elapsed = time.time() - _global_stats["start_time"] if _global_stats["start_time"] else 0
        avg_speed = (
            _global_stats["total_generated_tokens"] / _global_stats["total_generation_time"]
            if _global_stats["total_generation_time"] > 0 else 0
        )
        self._send_json({
            "uptime_sec": round(elapsed, 1),
            "requests_served": _global_stats["requests_served"],
            "total_generated_tokens": _global_stats["total_generated_tokens"],
            "total_generation_time_sec": round(_global_stats["total_generation_time"], 3),
            "avg_tokens_per_sec": round(avg_speed, 2),
            "device": _global_device,
        })

    def _handle_generate(self, data: dict):
        prompt = data.get("prompt", "")
        if not prompt:
            self._send_json({"error": "Missing 'prompt' field"}, 400)
            return

        max_new_tokens = data.get("max_new_tokens", 65536)
        temperature = data.get("temperature", 0.0)
        top_p = data.get("top_p", 1.0)
        top_k = data.get("top_k", 50)
        do_sample = data.get("do_sample", False)

        try:
            result = single_generate(
                _global_model, _global_tokenizer, prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
            )
            _global_stats["requests_served"] += 1
            _global_stats["total_generated_tokens"] += result["tokens_generated"]
            _global_stats["total_generation_time"] += result["elapsed_s"]
            self._send_json({
                "text": result["text"],
                "tokens_generated": result["tokens_generated"],
                "elapsed_s": result["elapsed_s"],
                "tokens_per_sec": result["tokens_per_sec"],
            })
        except Exception as e:
            traceback.print_exc()
            self._send_json({"error": str(e)}, 500)

    def _handle_batch_generate(self, data: dict):
        prompts = data.get("prompts", [])
        if not prompts or not isinstance(prompts, list):
            self._send_json({"error": "Missing or invalid 'prompts' list"}, 400)
            return

        max_new_tokens = data.get("max_new_tokens", 65536)
        temperature = data.get("temperature", 0.0)
        top_p = data.get("top_p", 1.0)
        top_k = data.get("top_k", 50)
        do_sample = data.get("do_sample", False)

        try:
            results = static_batch_generate(
                _global_model, _global_tokenizer, prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
            )
            _global_stats["requests_served"] += 1
            total_gen = sum(r["tokens_generated"] for r in results)
            _global_stats["total_generated_tokens"] += total_gen
            _global_stats["total_generation_time"] += results[0]["elapsed_s"]
            self._send_json({
                "results": [
                    {
                        "text": r["text"],
                        "tokens_generated": r["tokens_generated"],
                    }
                    for r in results
                ],
                "batch_size": len(prompts),
                "elapsed_s": results[0]["elapsed_s"],
            })
        except Exception as e:
            traceback.print_exc()
            self._send_json({"error": str(e)}, 500)


def start_server(
    model,
    tokenizer,
    host: str = "127.0.0.1",
    port: int = 8080,
    device: str = "cuda",
):
    """Start the HTTP API server (blocking)."""
    global _global_model, _global_tokenizer, _global_device, _global_stats
    _global_model = model
    _global_tokenizer = tokenizer
    _global_device = device
    _global_stats["start_time"] = time.time()

    server = HTTPServer((host, port), CModelHandler)
    print(f"C-MELT-QG Serving API running on http://{host}:{port}")
    print(f"Endpoints:")
    print(f"  GET  /health         Health check")
    print(f"  GET  /stats          Server stats")
    print(f"  POST /generate       Generate text (single)")
    print(f"  POST /batch_generate Batch generate text")
    print()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.shutdown()
