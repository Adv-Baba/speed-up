#!/usr/bin/env python3
"""Fast (<1s, no model download) unit test for NPlus1Engine Python API & OpenAI-compatible HTTP server."""

from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nplus1_moe import NPlus1Engine
from scripts.serve import create_server


class _DummyStore:
    def __init__(self):
        self.layout = SimpleNamespace(raw_bytes=1024 * 1024)
        self.stats = SimpleNamespace(ssd_bytes_read=0)
        self.closed = False

    def reset_stats(self):
        self.stats.ssd_bytes_read = 0

    def close(self):
        self.closed = True


class _DummyMoE:
    def __init__(self):
        self.num_loaded = 2
        self.decode_hits = 18
        self.decode_misses = 2
        self._pending = {}

    def reset_stats(self):
        pass

    def flush_pending_to_slab(self, max_slab_experts=None):
        self._pending.clear()


class _DummyTokenizer:
    chat_template = "dummy"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n".join(f"{m['role']}:{m['content']}" for m in messages) + "\nassistant:"


def _fake_stream_generate(model, tokenizer, prompt, max_tokens=512, **kwargs):
    tokens = ["Hello", " from", " nplus1", " API", "!", " STOP_HERE", " ignored"]
    for tok in tokens[:max_tokens]:
        yield SimpleNamespace(text=tok)


def main():
    dummy_store = _DummyStore()
    dummy_moes = [_DummyMoE(), _DummyMoE()]
    dummy_tok = _DummyTokenizer()

    with (
        patch("nplus1_moe.api.load_nplus1_model", return_value=(object(), dummy_tok, dummy_store, dummy_moes, 100)),
        patch("nplus1_moe.api.stream_generate", side_effect=_fake_stream_generate),
        patch("nplus1_moe.api.mx.set_cache_limit"),
        patch("nplus1_moe.api.mx.clear_cache"),
    ):
        with NPlus1Engine("./dummy-model", bits="2p1", max_um_gb=12.0) as engine:
            # 1. Direct Python API: generate() with stop sequence
            res = engine.generate("Say hello", max_tokens=32, stop=[" STOP_HERE"])
            assert res.text == "Hello from nplus1 API!", f"Unexpected text: {res.text!r}"
            assert res.finish_reason == "stop"

            # 2. Direct Python API: stream()
            streamed = "".join(engine.stream("Say hello", max_tokens=5))
            assert streamed == "Hello from nplus1 API!", f"Unexpected stream: {streamed!r}"

            # 3. Direct Python API: stats()
            st = engine.stats()
            assert st.loaded_experts == 4 and st.total_experts == 100 and st.bits == "2p1"

            # 4. OpenAI-compatible HTTP server test
            server = create_server(engine, host="127.0.0.1", port=0, model_name="test-2p1")
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/health") as r:
                    health = json.loads(r.read())
                    assert health["status"] == "ok" and health["bits"] == "2p1"

                req = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps({
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 5,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req) as r:
                    chat_resp = json.loads(r.read())
                    content = chat_resp["choices"][0]["message"]["content"]
                    assert content == "Hello from nplus1 API!", f"Unexpected HTTP content: {content!r}"

                req_s = urllib.request.Request(
                    f"{base}/v1/completions",
                    data=json.dumps({"prompt": "hi", "max_tokens": 5, "stream": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_s) as r:
                    sse_body = r.read().decode("utf-8")
                    assert "data: [DONE]" in sse_body and "nplus1" in sse_body
            finally:
                server.shutdown()
                server.server_close()

        assert dummy_store.closed, "Engine context manager should close SSD store"
    print("Python NPlus1Engine API & HTTP Server Tests -> PASS")


if __name__ == "__main__":
    main()
