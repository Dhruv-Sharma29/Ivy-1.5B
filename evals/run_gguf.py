"""Run a GGUF model (via llama.cpp's llama-server) over eval scenarios and write outputs for evals/score.py.

    PYTHONPATH=src .venv/bin/python evals/run_gguf.py --gguf checkpoints/exports/NAME-q8_0.gguf \
        --scenarios evals/sft_heldout.jsonl --out outputs.jsonl

Prompts are rendered by ivy_model.chat_format (the same renderer as SFT and evals/run_model.py) and sent as TOKEN IDS from the
frozen tokenizer, so llama.cpp's own text tokenisation and special-token parsing play no part. Greedy (temperature 0), at most
160 new tokens, stops at <|end|>. Measures what quantisation does to tool-use accuracy; the server runs on CPU.
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ivy_model import chat_format as CF  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url: str, payload: dict, timeout: float = 300) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server", default=str(ROOT / "third_party" / "llama.cpp" / "build" / "bin" / "llama-server"))
    ap.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "ivy-bpe-32k" / "tokenizer.json"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    end_id = tok.token_to_id("<|end|>")
    port = free_port()
    srv = subprocess.Popen([a.server, "-m", a.gguf, "--port", str(port), "--host", "127.0.0.1", "-t", str(a.threads), "-c", "2048",
                            "-np", "1", "--no-webui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):  # wait for the model to load
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.5)
        else:
            sys.exit("llama-server did not become ready")
        sc = [json.loads(l) for l in Path(a.scenarios).read_text().splitlines() if l.strip()][: a.limit]
        t0 = time.time()
        with open(a.out, "w") as f:
            for i, s in enumerate(sc):
                ids = CF.encode_prompt(tok, s["devices"], s.get("messages") or [{"role": "user", "content": s["user"]}])
                r = post(base + "/completion", {"prompt": ids, "n_predict": a.max_new, "temperature": 0, "top_k": 1,
                                                "stop": ["<|end|>"], "cache_prompt": False, "return_tokens": True})
                out_ids = [t for t in r.get("tokens", []) if t != end_id]
                text = tok.decode(out_ids, skip_special_tokens=False) if out_ids else r.get("content", "")
                f.write(json.dumps({"id": s["id"], "output": text}, ensure_ascii=False) + "\n")
                if (i + 1) % 100 == 0:
                    print(f"{i + 1}/{len(sc)} ({(i + 1) / (time.time() - t0):.1f}/s)", flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            srv.kill()


if __name__ == "__main__":
    main()
