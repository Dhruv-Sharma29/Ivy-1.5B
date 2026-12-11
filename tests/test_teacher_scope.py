import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ivy_model import teacher_scope as TS  # noqa: E402
from ivy_model.cleaning import words  # noqa: E402
from ivy_model.sft_gen import Gen  # noqa: E402
from ivy_model.teacher_policy import load_guard_all  # noqa: E402

GUARD = load_guard_all()
EXACT = {tuple(words(v)) for v in GUARD.values()}


def test_unsupported_requests_may_name_people_and_times():
    assert TS.valid_scope("unsupported", "Call Priya at six and tell her I'm late", GUARD, EXACT) is None
    assert TS.valid_scope("confirm_no", "Call Priya at six", GUARD, EXACT) is not None  # replies keep teacher_policy's filters


def test_eval_turns_are_guarded():
    assert TS.valid_scope("unsupported", "could you book a taxi to the station for me", GUARD, EXACT) == "eval_overlap"
    assert TS.valid_scope("confirm_no", "please just leave it alone", GUARD, EXACT) == "eval_overlap"


def test_confirm_rows_end_with_the_reply_and_matching_label():
    g = Gen(1234, "train", "")
    devs, msgs, ans = TS.confirm_row(g, False, "nah, keep it")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"] and msgs[-1]["content"] == "nah, keep it"
    assert ans == {"action": "decline", "reason": "Okay, cancelled."}
    devs, msgs, ans = TS.confirm_row(g, True, "sure thing")
    assert ans["action"] == "tool_call" and ans["device"] == devs[0]["id"]


def test_replies_that_name_deleting_only_answer_delete_questions():
    g = Gen(1234, "train", "")
    for _ in range(20):
        _, msgs, _ = TS.confirm_row(g, True, "alright, delete away")
        assert msgs[1]["content"].startswith("Delete ")
