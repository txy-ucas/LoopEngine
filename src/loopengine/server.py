"""Local OpenAI-compatible server and a small chat page."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from loopengine.config import GenerateConfig
from loopengine.runtime import Engine

PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>LoopEngine</title>
  <style>
    :root { color-scheme: light; }
    body { margin: 0; font: 16px/1.5 ui-sans-serif, system-ui; background: #f4f1ea; color: #1c1915; }
    main { max-width: 760px; margin: 0 auto; padding: 32px 20px 64px; }
    h1 { font-size: 28px; margin: 0 0 8px; }
    p { color: #5c564c; }
    label { display: block; margin: 14px 0 6px; font-size: 13px; }
    textarea, input, select { width: 100%; box-sizing: border-box; border: 1px solid #d9d1c3; border-radius: 10px; padding: 10px; background: white; font: inherit; }
    textarea { min-height: 120px; }
    .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; }
    button { margin-top: 16px; background: #1c1915; color: white; border: 0; border-radius: 999px; padding: 10px 18px; font: inherit; }
    pre { white-space: pre-wrap; background: white; border-radius: 12px; padding: 14px; min-height: 80px; }
  </style>
</head>
<body>
  <main>
    <h1>LoopEngine</h1>
    <p>本机 loop-transformer 推理。循环次数、cache 策略和提前退出都可以改。</p>
    <label>提示</label>
    <textarea id="prompt">Loop transformers reuse</textarea>
    <div class="row">
      <div><label>loops</label><input id="loops" type="number" value="4" min="1"/></div>
      <div><label>max tokens</label><input id="max" type="number" value="48" min="1"/></div>
      <div><label>cache</label>
        <select id="policy">
          <option>full</option>
          <option>decode_last</option>
          <option>ring</option>
          <option>kv_int8</option>
        </select>
      </div>
    </div>
    <button id="go">生成</button>
    <label>输出</label>
    <pre id="out"></pre>
  </main>
  <script>
    const out = document.getElementById('out');
    document.getElementById('go').onclick = async () => {
      out.textContent = '生成中…';
      const body = {
        prompt: document.getElementById('prompt').value,
        max_tokens: Number(document.getElementById('max').value),
        loops: Number(document.getElementById('loops').value),
        cache_policy: document.getElementById('policy').value
      };
      const res = await fetch('/v1/completions', {method:'POST', headers:{'content-type':'application/json'}, body: JSON.stringify(body)});
      const data = await res.json();
      out.textContent = data.error || (data.choices && data.choices[0].text) || JSON.stringify(data, null, 2);
    };
  </script>
</body>
</html>
"""


def serve(engine: Engine, host: str = "127.0.0.1", port: int = 8080) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            print("[loopengine]", fmt % args)

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                return
            if path == "/health":
                self._send(200, b'{"ok":true}', "application/json")
                return
            if path == "/v1/models":
                payload = {"data": [{"id": engine.model.family, "object": "model"}]}
                self._send(200, json.dumps(payload).encode(), "application/json")
                return
            self._send(404, b'{"error":"not found"}', "application/json")

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            length = int(self.headers.get("content-length", "0"))
            if length > 1_000_000:
                self._send(413, b'{"error":"request too large"}', "application/json")
                return
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send(400, b'{"error":"invalid json"}', "application/json")
                return
            if path not in ("/v1/completions", "/v1/chat/completions"):
                self._send(404, b'{"error":"not found"}', "application/json")
                return
            try:
                prompt = _prompt_from(payload, chat=path.endswith("chat/completions"))
                cfg = GenerateConfig(
                    max_tokens=int(payload.get("max_tokens", 64)),
                    loops=payload.get("loops"),
                    cache_policy=str(payload.get("cache_policy", "full")),
                    halt=str(payload.get("halt", "off")),
                    halt_threshold=float(payload.get("halt_threshold", 1.0)),
                    temperature=float(payload.get("temperature", 0.0)),
                    seed=int(payload.get("seed", 0)),
                )
                result = engine.generate(prompt, cfg, chat=path.endswith("chat/completions"))
            except Exception as exc:  # surfaced to the local client
                self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
                return
            if path.endswith("chat/completions"):
                body = {
                    "id": "loopengine",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text}}],
                    "usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.generated_tokens,
                    },
                }
            else:
                body = {
                    "id": "loopengine",
                    "object": "text_completion",
                    "choices": [{"index": 0, "text": result.text}],
                    "usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.generated_tokens,
                    },
                    "loopengine": {
                        "prefill_s": result.prefill_s,
                        "decode_tok_s": result.decode_tok_s,
                        "cache_bytes": result.cache_bytes,
                        "mean_loops": result.mean_loops,
                    },
                }
            self._send(200, json.dumps(body).encode(), "application/json")

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"LoopEngine listening on http://{host}:{port}")
    httpd.serve_forever()


def _prompt_from(payload: dict, chat: bool) -> str:
    if not chat:
        prompt = payload.get("prompt", "")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        return prompt
    messages = payload.get("messages") or []
    if not messages:
        raise ValueError("messages must be a non-empty list")
    parts = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        parts.append(f"{role}: {content}")
    return "\n".join(parts) + "\nassistant:"
