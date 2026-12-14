"""Runtime device guard: turn an under-specified call into the clarifying question, using only what the app has at run time.

    from device_guard import guard, runtime
    out = guard(parsed_model_output, scenario)       # scenario: {"messages": [...], "devices": [...]}
    out = runtime(parsed_model_output, scenario)     # guard, then normalise_args: what the app acts on

If the model calls a tool that two or more devices in the fleet support, no user turn names a device (id or label) and no
earlier call in the conversation fixed one, the request is ambiguous and the call is replaced by the question the training
data uses: "Which device: a, b or c?" (capable devices, label if any). Everything else passes through unchanged.
normalise_args trims argument values and, when a value appears in a user turn with different capitalisation, takes the user's
exact text (added 2026-12-14: case and whitespace slips were a third of the wrong-argument errors at 300M).
Measured on the development sets by scripts/guard_eval.py; it is reported separately from the model's own scores.
"""
from __future__ import annotations

import re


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


def runtime(out: dict | None, scenario: dict) -> dict | None:
    return normalise_args(guard(out, scenario), scenario)
