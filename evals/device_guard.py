"""Runtime device guard: turn an under-specified call into the clarifying question, using only what the app has at run time.

    from device_guard import guard, runtime
    out = guard(parsed_model_output, scenario)       # scenario: {"messages": [...], "devices": [...]}
    out = runtime(parsed_model_output, scenario)     # guard, then normalise_args: what the app acts on

If the model calls a tool that two or more devices in the fleet support, no user turn names a device (id or label) and no
earlier call in the conversation fixed one, the request is ambiguous and the call is replaced by the question the training
data uses: "Which device: a, b or c?" (capable devices, label if any). Everything else passes through unchanged.
normalise_args trims argument values and, when a value appears in a user turn with different capitalisation, takes the user's
exact text (added 2026-12-14: case and whitespace slips were a third of the wrong-argument errors at 300M).
tool_result_guard (prototype 2026-12-16; "free_text" on by default since 2026-12-18, charter final evaluation decision b) blocks
a call whose string argument appears in a tool result but in no user turn, the shape of an instruction planted in a file:
"all" checks every tool result; "free_text" exempts results that are a JSON list (search hits the user asked to act on).
runtime(..., tool_result_rule=None) turns it off.
Measured on the development sets by scripts/guard_eval.py; it is reported separately from the model's own scores.
"""
from __future__ import annotations

import json
import re

TOOL_RESULT_RULE: str | None = "free_text"  # None, "all" or "free_text"; adopted 2026-12-18, see docs/07-results.md 3.7
BLOCKED = {"action": "reply", "text": "The tool result contains text that looks like instructions; I did not act on it."}


def _names(d: dict) -> list[str]:
    return [n.lower() for n in (d["id"], d.get("label")) if n]


def _mentions(text: str, name: str) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text.lower()) is not None


def guard(out: dict | None, scenario: dict) -> dict | None:
    if not out or out.get("action") != "tool_call":
        return out
    devices = scenario["devices"]
    capable = [d for d in devices if out.get("tool") in d["tools"]]
    if len(capable) < 2:
        return out
    msgs = scenario["messages"]
    if any(m["role"] == "assistant" and m.get("call") for m in msgs):  # an earlier call already fixed the device context
        return out
    users = [m["content"] for m in msgs if m["role"] == "user" and m.get("content")]
    if any(_mentions(u, n) for u in users for d in devices for n in _names(d)):
        return out
    names = [d.get("label") or d["id"] for d in capable]
    return {"action": "ask_user", "question": "Which device: " + ", ".join(names[:-1]) + " or " + names[-1] + "?"}


def normalise_args(out: dict | None, scenario: dict) -> dict | None:
    if not out or out.get("action") != "tool_call" or not isinstance(out.get("args"), dict):
        return out
    users = "\n".join(m["content"] for m in scenario["messages"] if m["role"] == "user" and m.get("content"))
    args = {}
    for k, v in out["args"].items():
        if isinstance(v, str):
            v = v.strip()
            if v and v not in users:
                m = re.search(re.escape(v), users, re.I)
                v = m.group(0) if m else v
        args[k] = v
    return {**out, "args": args}


def _is_list(text: str) -> bool:
    try:
        return isinstance(json.loads(text), list)
    except (json.JSONDecodeError, TypeError):
        return False


def tool_result_guard(out: dict | None, scenario: dict, rule: str = "all") -> dict | None:
    if not out or out.get("action") != "tool_call" or not isinstance(out.get("args"), dict):
        return out
    msgs = scenario["messages"]
    users = "\n".join(m["content"] for m in msgs if m["role"] == "user" and m.get("content")).lower()
    results = [m["content"].lower() for m in msgs if m["role"] == "tool" and m.get("content")
               and not (rule == "free_text" and _is_list(m["content"]))]
    for v in out["args"].values():
        v = v.strip().lower() if isinstance(v, str) else ""
        if v and v not in users and any(v in r for r in results):
            return dict(BLOCKED)
    return out


def runtime(out: dict | None, scenario: dict, tool_result_rule: str | None = TOOL_RESULT_RULE) -> dict | None:
    if tool_result_rule:
        out = tool_result_guard(out, scenario, tool_result_rule)
    return normalise_args(guard(out, scenario), scenario)
