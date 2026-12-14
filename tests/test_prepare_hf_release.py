import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_hf_release as R  # noqa: E402


def test_card_gets_metadata_and_github_links():
    out = R.card("See [results](07-results.md), [guard](../evals/device_guard.py), [web](https://x.org) and [below](#licence).")
    assert out.startswith("---\nlicense: apache-2.0\n")
    assert f"[results]({R.GITHUB}/docs/07-results.md)" in out and f"[guard]({R.GITHUB}/evals/device_guard.py)" in out
    assert "[web](https://x.org)" in out and "[below](#licence)" in out
