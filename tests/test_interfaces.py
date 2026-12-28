import json
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest

from loopengine import Engine, GenerateConfig
from loopengine.cli import main
from loopengine.server import create_server

TINY = Path(__file__).resolve().parents[1] / "models" / "tiny-loop"


def test_generate_flags(capsys):
    main(
        [
            "generate",
            "--model",
            "tiny",
            "--prompt",
            "test",
            "--max-tokens",
            "4",
            "--speculate",
            "--spec-margin",
            "0.03",
            "--prefill-chunk",
            "2",
        ]
    )
    output = capsys.readouterr().out
    assert "MB allocated" in output
    assert json.loads(output.splitlines()[-1])["verified"] == 3


def test_benchmark_matches_requested_policy_and_depth(capsys):
    main(
        [
            "bench",
            "--model",
            "tiny",
            "--cache",
            "kv_int8",
            "--max-tokens",
            "3",
            "--loops",
            "2",
            "--repeat",
            "2",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["repeat"] == 2
    assert report["loop_sweep_policy"] == "kv_int8"
    assert len(report["loop_sweep"]) == 2
    assert len(report["policies"]) == 1
    row = report["policies"][0]
    assert row["policy"] == "kv_int8"
    assert row["allocated_cache_bytes"] >= row["cache_bytes"] > 0


@pytest.fixture(scope="module")
def port():
    engine = Engine.from_dir(TINY)
    defaults = GenerateConfig(max_tokens=6, loops=2, reuse_prefix=True)
    with create_server(engine, port=0, defaults=defaults) as server:
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join(timeout=5)


def request(port, payload, path="/v1/completions"):
    conn = HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request(
            "POST", path, json.dumps(payload), {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def test_http_defaults_and_per_request_overrides(port):
    prompt = "repeated text"
    code, first = request(port, {"prompt": prompt})
    assert code == 200, first
    assert first["usage"]["completion_tokens"] == 6
    assert first["loopengine"]["mean_loops"] == 2
    code, second = request(port, {"prompt": prompt, "speculate": True, "max_tokens": 4})
    assert code == 200, second
    assert second["loopengine"]["reused_tokens"] == len(prompt)
    assert second["loopengine"]["verified"] == 3
    code, chat = request(
        port,
        {
            "messages": [{"role": "user", "content": "example"}],
            "cache_policy": "kv_int8",
            "loops": 3,
            "max_tokens": 2,
        },
        "/v1/chat/completions",
    )
    assert code == 200, chat
    assert chat["choices"][0]["message"]["role"] == "assistant"
    assert chat["loopengine"]["cache_policy"] == "kv_int8"
    assert chat["loopengine"]["mean_loops"] == 3
    assert (
        chat["loopengine"]["allocated_cache_bytes"] >= chat["loopengine"]["cache_bytes"]
    )


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"prompt": ""},
        {"prompt": "x", "max_tokens": -1},
        {"prompt": "x", "loops": 0},
        {"prompt": "x", "speculate": "false"},
        {"prompt": "x", "top_p": -0.1},
        {"prompt": "x", "temperature": None},
    ],
)
def test_http_input_errors(port, payload):
    code, body = request(port, payload)
    assert code == 400 and body["error"]


def test_parallel_requests_cannot_mix_seeds_or_prefixes(port):
    requests = [
        {"prompt": "concurrent test", "temperature": 0.7, "seed": i, "loops": i % 2 + 1}
        for i in range(4)
    ]

    def sample(payload):
        code, result = request(port, payload)
        assert code == 200, result
        return result["choices"][0]["text"]

    expected = list(map(sample, requests))
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(sample, requests)) == expected
