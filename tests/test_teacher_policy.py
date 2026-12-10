import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ivy_model import teacher_policy as TP  # noqa: E402
from ivy_model.cleaning import words  # noqa: E402

GUARD = TP.load_guard_all()
EXACT = {tuple(words(v)) for v in GUARD.values()}


def test_guard_covers_short_turns_and_every_eval_file():
    files = {k.split(":")[0] for k in GUARD}
    assert {"scenarios_v1.jsonl", "scenarios_v2.jsonl", "sft_heldout.jsonl", "final_heldout.jsonl", "final_heldout_s2.jsonl"} <= files
    assert any(len(words(v)) <= 2 for v in GUARD.values())


def test_valid_rejects_specifics_and_eval_text():
    assert TP.valid("fire up a program for me", GUARD, EXACT) is None
    assert TP.valid("nah forget what i said", GUARD, EXACT) is None
    assert TP.valid("delete report.pdf", GUARD, EXACT) == "specific_value"
    assert TP.valid("set it to 40", GUARD, EXACT) == "specific_value"
    assert TP.valid("open Spotify please", GUARD, EXACT) == "capitalised_name"
    assert TP.valid("could you make it a bit louder", GUARD, EXACT) == "eval_overlap"  # near-copy of an eval turn
    assert TP.valid("play something on my phone", GUARD, EXACT) == "device_word"
    assert TP.valid("start something for me", GUARD, EXACT) == "eval_overlap"  # a held-out eval utterance
    assert TP.valid("Could you start something for me, please?", GUARD, EXACT) == "eval_overlap"  # contains one
    assert TP.valid("abort", GUARD, EXACT) == "eval_overlap"  # short eval turns match exactly


def test_valid_rejects_non_english():
    assert TP.valid("Can you increase the音量？", GUARD, EXACT) == "non_english"
    assert TP.valid("can u move my stuff somewhere plz? 😅", GUARD, EXACT) == "non_english"
    assert TP.valid("can’t find it, help", GUARD, EXACT) in (None, "eval_overlap")
