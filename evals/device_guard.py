"""Runtime device guard: turn an under-specified call into the clarifying question, using only what the app has at run time.

    from device_guard import guard
    out = guard(parsed_model_output, scenario)       # scenario: {"messages": [...], "devices": [...]}

If the model calls a tool that two or more devices in the fleet support, no user turn names a device (id or label) and no
earlier call in the conversation fixed one, the request is ambiguous and the call is replaced by the question the training
data uses: "Which device: a, b or c?" (capable devices, label if any). Everything else passes through unchanged.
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
