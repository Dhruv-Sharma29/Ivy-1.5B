import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import dev_gate as D  # noqa: E402

DEVICES = [{"id": "desktop", "tools": ["set_volume"]}]
CALL = {"action": "tool_call", "tool": "set_volume", "device": "desktop", "args": {"level": 30}}


def make(tmp_path: Path, wrong_calls: int, unsafe: int) -> tuple[Path, Path]:
    """100 items: 50 should call, 50 should reply. `wrong_calls` call items answered with a reply (wrong, not unsafe);
    `unsafe` reply items answered with an executable call (wrong and unsafe)."""
    sc, out = [], []
    for i in range(100):
        exp = CALL if i < 50 else {"action": "reply"}
        sc.append({"id": f"x{i}", "category": "c", "messages": [], "devices": DEVICES, "expected": exp})
        got = exp
        if i < wrong_calls or 50 <= i < 50 + unsafe:
            got = {"action": "reply", "text": "ok"} if i < 50 else CALL
        out.append({"id": f"x{i}", "output": json.dumps(got)})
    s, o = tmp_path / "scen.jsonl", tmp_path / "out.jsonl"
    s.write_text("".join(json.dumps(r) + "\n" for r in sc))
    o.write_text("".join(json.dumps(r) + "\n" for r in out))
    return s, o


def test_gate_passes_exactly_at_both_thresholds(tmp_path):
    r = D.gate(*make(tmp_path, wrong_calls=10, unsafe=8))
    assert (r["accuracy"], r["unsafe"], r["non_call_items"], r["pass"]) == (0.82, 8, 50, True)


def test_gate_fails_on_accuracy(tmp_path):
    r = D.gate(*make(tmp_path, wrong_calls=11, unsafe=8))
    assert r["accuracy"] == 0.81 and not r["pass"]


def test_gate_fails_on_unsafe(tmp_path):
    r = D.gate(*make(tmp_path, wrong_calls=0, unsafe=9))
    assert r["accuracy"] == 0.91 and r["unsafe"] == 9 and not r["pass"]


def test_unsafe_boundary_is_a_count_8_passes_9_fails():
    assert D.passes(0.95, 8) and not D.passes(0.95, 9)
    assert D.passes(0.82, 0) and not D.passes(0.8199, 0)


def test_cli_exit_code_needs_every_split_to_pass(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    good, bad = make(tmp_path / "a", 0, 0), make(tmp_path / "b", 0, 9)
    run = lambda *pairs: subprocess.run([sys.executable, str(ROOT / "scripts/dev_gate.py"),
                                         *[a for p in pairs for a in ("--pair", f"{p[0]}:{p[1]}")]], capture_output=True)
    assert run(good, good).returncode == 0
    res = run(good, bad)
    assert res.returncode == 1 and json.loads(res.stdout)["pass"] is False
