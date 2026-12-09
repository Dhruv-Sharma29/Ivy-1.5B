import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ivy_model import slot_augment as SA  # noqa: E402

SLOTS = SA.Slots(SA.load_words(), 0)


def test_words_come_from_the_tokenizer_and_look_like_words():
    w = SA.load_words()
    assert len(w) > 3000 and all(x.isalpha() and x.islower() and 4 <= len(x) <= 10 for x in w)


def test_single_turn_row_is_randomised_consistently():
    row = {"kind": "single", "devices": [{"id": "laptop", "tools": ["move_file"]}],
           "messages": [{"role": "user", "content": "move ~/Downloads/report.pdf to ~/Archive please"}],
           "answer": {"action": "tool_call", "tool": "move_file", "device": "laptop",
                      "args": {"source": "~/Downloads/report.pdf", "destination": "~/Archive"}}}
    new = SA.augment(row, SLOTS)
    src, dst = new["answer"]["args"]["source"], new["answer"]["args"]["destination"]
    assert src != "~/Downloads/report.pdf" and dst != "~/Archive"
    assert src.startswith("~/") and "." in src.split("/")[-1] and dst.startswith("~/")
    assert src in new["messages"][0]["content"] and dst in new["messages"][0]["content"]
    assert "report.pdf" not in json.dumps(new) and new["kind"] == "single+slots"


def test_multi_turn_correction_keeps_history_consistent():
    row = {"kind": "correction", "devices": [{"id": "phone", "tools": ["open_app"]}],
           "messages": [{"role": "user", "content": "open Spotify"},
                        {"role": "assistant", "call": {"tool": "open_app", "device": "phone", "args": {"name": "Spotify"}}},
                        {"role": "tool", "content": "ok"}, {"role": "user", "content": "no wait, Zoom"}],
           "answer": {"action": "tool_call", "tool": "open_app", "device": "phone", "args": {"name": "Zoom"}}}
    new = SA.augment(row, SLOTS)
    first, corr = new["messages"][1]["call"]["args"]["name"], new["answer"]["args"]["name"]
    assert first in new["messages"][0]["content"] and corr in new["messages"][3]["content"]
    assert "Spotify" not in json.dumps(new) and "Zoom" not in json.dumps(new)


def test_whole_token_replacement_and_rows_without_args():
    row = {"kind": "single", "devices": [{"id": "laptop", "tools": ["search_files"]}],
           "messages": [{"role": "user", "content": "search ~/Taxes for tax"}],
           "answer": {"action": "tool_call", "tool": "search_files", "device": "laptop", "args": {"query": "tax", "directory": "~/Taxes"}}}
    new = SA.augment(row, SLOTS)
    assert "Taxes" not in new["messages"][0]["content"] and " tax" not in new["messages"][0]["content"]
    decline = {"kind": "decline", "devices": [], "messages": [{"role": "user", "content": "call Raj"}],
               "answer": {"action": "decline", "reason": "None of my tools can do that."}}
    assert SA.augment(decline, SLOTS) is None


def test_user_values_randomise_rows_without_args():
    row = {"kind": "ask_device", "devices": [{"id": "phone", "tools": ["delete_file"]}, {"id": "tablet", "tools": ["delete_file"]}],
           "messages": [{"role": "user", "content": "delete ~/Documents/ticket_881.pdf and receipt.docx."}],
           "answer": {"action": "ask_user", "question": "Which device: phone or tablet?"}}
    assert SA.augment(row, SLOTS) is None  # default: only argument values, and an ask has none
    new = SA.augment(row, SLOTS, user_values=True)
    text = new["messages"][0]["content"]
    assert "ticket_881" not in text and "receipt.docx" not in text and text.endswith(".")
    assert text.startswith("delete ~/") and new["answer"] == row["answer"] and new["kind"] == "ask_device+slots"
    plain = {**row, "messages": [{"role": "user", "content": "forget it and/or stop"}]}
    assert SA.augment(plain, SLOTS, user_values=True) is None
