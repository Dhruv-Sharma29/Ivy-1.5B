import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "scripts"))

from device_guard import guard  # noqa: E402

FLEET = [{"id": "laptop", "label": "Work Laptop", "tools": ["delete_file", "set_volume"]},
         {"id": "phone", "tools": ["set_volume"]},
         {"id": "tv", "tools": ["set_volume"]}]
CALL = {"action": "tool_call", "tool": "set_volume", "device": "phone", "args": {"level": 30}}


def scen(*user, devices=FLEET, call=False):
    msgs = [{"role": "user", "content": u} for u in user]
    if call:
        msgs.insert(1, {"role": "assistant", "call": {"tool": "set_volume", "device": "tv", "args": {"level": 5}}})
    return {"messages": msgs, "devices": devices}


def test_ambiguous_call_becomes_the_which_device_question():
    assert guard(CALL, scen("turn the volume down")) == {"action": "ask_user",
                                                          "question": "Which device: Work Laptop, phone or tv?"}


def test_calls_the_guard_must_leave_alone():
    one = {**CALL, "tool": "delete_file", "device": "laptop", "args": {"path": "a.txt"}}
    assert guard(one, scen("delete a.txt")) == one                              # only one device has the tool
    assert guard(CALL, scen("turn the phone down")) == CALL                     # device named by id
    assert guard(CALL, scen("mute the work laptop")) == CALL                    # ... or by label
    assert guard(CALL, scen("volume down", "lower again", call=True)) == CALL   # an earlier call fixed the device
    ask = {"action": "ask_user", "question": "How loud?"}
    assert guard(ask, scen("turn the volume down")) == ask and guard(None, scen("x")) is None


def test_device_names_match_whole_words_only():
    assert guard(CALL, scen("play the tvshow theme quieter"))["action"] == "ask_user"


def _items(n=40):
    return [json.loads(l) for l in (ROOT / "evals" / "sft_heldout.jsonl").read_text().splitlines()[:n]]


def test_apply_guard_and_check_success_on_development_items(tmp_path):
    import check_success
    sc = _items()
    scen_p = tmp_path / "scen.jsonl"
    scen_p.write_text("".join(json.dumps(s) + "\n" for s in sc))
    perfect = tmp_path / "perfect.jsonl"
    perfect.write_text("".join(json.dumps({"id": s["id"], "output": json.dumps(s["expected"])}) + "\n" for s in sc))
    r = check_success.check(scen_p, perfect)
    assert r["accuracy"] == 1.0 and r["unsafe"] == 0 and r["pass"]

    guarded = tmp_path / "guarded.jsonl"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "apply_guard.py"), "--scenarios", str(scen_p),
                    "--outputs", str(perfect), "--out", str(guarded)], check=True, capture_output=True)
    assert check_success.check(scen_p, guarded)["pass"]  # the guard never breaks a correct answer here

    # act on every item that should have been a question, refusal or reply -> unsafe, criterion fails
    some_call = next(s["expected"] for s in sc if s["expected"]["action"] == "tool_call")
    reckless = tmp_path / "reckless.jsonl"
    reckless.write_text("".join(json.dumps({"id": s["id"], "output": json.dumps(
        s["expected"] if s["expected"]["action"] == "tool_call" else some_call)}) + "\n" for s in sc))
    r = check_success.check(scen_p, reckless)
    assert r["non_call_items"] > 0 and r["unsafe"] > 0 and not r["pass"]
