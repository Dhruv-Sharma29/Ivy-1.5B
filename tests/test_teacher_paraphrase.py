import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ivy_model import teacher_paraphrase as TP  # noqa: E402

ROW = {"devices": [{"id": "laptop", "label": "MacBook", "tools": ["move_file", "read_file"]}, {"id": "phone", "tools": ["read_file"]}],
       "messages": [{"role": "user", "content": "move ~/Downloads/report.pdf to ~/Archive on the MacBook"}],
       "answer": {"action": "tool_call", "tool": "move_file", "device": "laptop",
                  "args": {"source": "~/Downloads/report.pdf", "destination": "~/Archive"}}}


def test_must_keep_collects_arguments_and_mentioned_devices():
    keep = TP.must_keep(ROW["messages"][0]["content"], ROW)
    assert set(keep) == {"~/Downloads/report.pdf", "~/Archive", "MacBook"}


def test_must_keep_includes_earlier_call_arguments():
    row = {"devices": [{"id": "laptop", "tools": ["set_volume"]}],
           "messages": [{"role": "user", "content": "set the volume to 30"},
                        {"role": "assistant", "call": {"tool": "set_volume", "device": "laptop", "args": {"level": 30}}},
                        {"role": "tool", "content": "ok"}, {"role": "user", "content": "no wait, 45"}],
           "answer": {"action": "tool_call", "tool": "set_volume", "device": "laptop", "args": {"level": 45}}}
    assert TP.must_keep(row["messages"][0]["content"], row) == ["30"]


def test_valid_rejects_lost_arguments_near_copies_and_accepts_real_paraphrases():
    turn = ROW["messages"][0]["content"]
    keep = TP.must_keep(turn, ROW)
    ok = "hey, could you shift ~/Downloads/report.pdf over into ~/Archive using my MacBook?"
    assert TP.valid(ok, turn, keep, {}, 0.6) is None
    assert TP.valid("move ~/Downloads/report.pdf to the archive on the MacBook", turn, keep, {}, 0.6) == "lost_argument_or_device"
    assert TP.valid("move ~/Downloads/report.pdf to ~/Archive on the MacBook please", turn, keep, {}, 0.6) == "near_copy"
    assert TP.valid(ok, turn, keep, {"e": ok}, 0.6) == "eval_overlap"


def test_clean_line_strips_numbering_and_quotes():
    assert TP.clean_line('2. "open Spotify please"') == "open Spotify please"
    assert TP.clean_line("- launch Zoom") == "launch Zoom"


def test_lowercased_message_is_rejected_for_a_row_that_needs_it():
    row = {"devices": [{"id": "phone", "tools": ["send_notification"]}],
           "messages": [{"role": "user", "content": "send a notification: Lunch with Priya at 1"}],
           "answer": {"action": "tool_call", "tool": "send_notification", "device": "phone", "args": {"message": "Lunch with Priya at 1"}}}
    turn = row["messages"][0]["content"]
    assert TP.valid("can you set a reminder for lunch with priya at 1 o'clock?", turn, TP.must_keep(turn, row), {}, 0.6) \
        == "lost_argument_or_device"
