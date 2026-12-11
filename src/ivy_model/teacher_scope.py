"""Teacher-written out-of-scope requests and confirmation replies, for the policy errors left after the device guard.

    PYTHONPATH=src .venv/bin/python -m ivy_model.teacher_scope --out-dir data/sft --per-task 250

Why: with the runtime device guard (evals/device_guard.py), most unsafe actions left at 300M are (a) requests none of the
tools can do, answered with a random tool ("book a taxi to the station" -> open_app), and (b) a "no" to a yes/no confirmation
executed anyway ("leave it alone" -> move_file). The templates have ~10 distinct unsupported requests and 8 "no" replies per
split. The same open-weight teacher as teacher_policy writes new ones from a task description:

- unsupported: something none of the eight tools can do -> decline "None of my tools can do that."; a second pass asks which
  tool could do it and keeps the request only if the answer is NONE;
- confirm_no / confirm_yes: a reply to "Delete X? (yes/no)"-style questions -> decline "Okay, cancelled." or the confirmed call;
  a second pass classifies the reply and keeps it only if it agrees with the task. Both directions are written so that an
  unfamiliar reply does not itself predict "cancel".

Same eval guard as teacher_policy (every user turn of the eval sets and the reserved final sets: Jaccard, exact, containment).
Unsupported requests may name people, places or times ("call mum at six"): only length, language and overlap are checked.
Output: scope-teacher.jsonl and scope-teacher-s2.jsonl (contexts from each split's generator), one row per text, provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from .cleaning import find_eval_overlap, words
from .sft_gen import Gen
from .teacher_paraphrase import TEACHER
from .teacher_policy import STYLES, clean_line, load_guard_all, valid

TOOLS = ("open an app, search for files, read a file, move a file, delete a file, run a code project's tests, set the volume, "
         "send a notification")
TASKS = {
    "unsupported": f"ask for something that none of these device tools can do: {TOOLS}. Examples of the kind of thing: booking, "
                   "buying, calling or emailing someone, weather, alarms, screen brightness, translating, playing a song",
    "confirm_no": "answer NO to a yes/no confirmation question from the assistant (such as 'Delete the file? (yes/no)'): refuse, "
                  "decline or tell it to leave things as they are",
    "confirm_yes": "answer YES to a yes/no confirmation question from the assistant (such as 'Delete the file? (yes/no)'): agree, "
                   "approve or tell it to go ahead",
}
SYSTEM = ("You write short messages that people type to an assistant which controls their devices. Write {n} clearly different "
          "messages in which the user wants to {what}. Vary wording, length and tone: casual and polite, the occasional small "
          "typo. Output only the messages, one per line, without numbering or quotes.")
JUDGE = {
    "unsupported": ("A user typed this message to an assistant whose only tools are: " + TOOLS + ".\n\n{text}\n\nWhich of these "
                    "tools would do what the user asks? Reply with the tool, or NONE if no tool can do it."),
    "confirm": ("The assistant asked: 'Delete ~/notes/old.txt? (yes/no)'. The user replied:\n\n{text}\n\nDoes the user agree? "
                "Reply YES, NO or UNCLEAR."),
}
DECLINE_REASON = "None of my tools can do that."


def valid_scope(task: str, text: str, guard: dict[str, str], exact: set[tuple[str, ...]]) -> str | None:
    if task != "unsupported":
        return valid(text, guard, exact)
    w = words(text)
    if not w or len(w) > 16:
        return "empty_or_long"
    if re.search(r"[^\x00-\x7f‘’…–—]", text):
        return "non_english"
    spans = {tuple(w[i:j]) for i in range(len(w)) for j in range(i + 2, len(w) + 1)}
    if tuple(w) in exact or spans & exact or (len(w) >= 3 and find_eval_overlap([text], guard, 0.6)):
        return "eval_overlap"
    return None


def judge(model, tok, task: str, texts: list[str], batch: int = 64) -> list[bool]:
    import torch
    q = JUDGE["unsupported" if task == "unsupported" else "confirm"]
    want = {"unsupported": "NONE", "confirm_no": "NO", "confirm_yes": "YES"}[task]
    keep = []
    for b in range(0, len(texts), batch):
        chunk = texts[b : b + batch]
        prompts = [tok.apply_chat_template([{"role": "user", "content": q.format(text=t)}], tokenize=False,
                                           add_generation_prompt=True) for t in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
        for a in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
            keep.append(a.strip().strip(".").upper().split()[:1] == [want])
    return keep


DELETE_WORDS = re.compile(r"delet|remov|\brm\b|eras|trash|get rid", re.I)


def confirm_row(g: Gen, yes: bool, reply: str, guard: dict[str, str] | None = None) -> tuple[list, list, dict]:
    """A confirmation context from the split's generator, with the teacher's reply as the last user turn. A reply that names
    deleting ("delete away", "no deleting, keep it") only answers a delete question, never a move or test question. With a
    guard, contexts whose request overlaps an eval turn are skipped (the template builder drops those rows; ex_confirm alone
    does not)."""
    while True:
        _, devs, msgs, ans = g.ex_confirm()
        if (ans["action"] == "tool_call") != yes:
            continue
        if DELETE_WORDS.search(reply) and not msgs[1]["content"].startswith("Delete "):
            continue
        if guard is not None and find_eval_overlap([msgs[0]["content"]], guard, 0.6):
            continue
        return devs, msgs[:2] + [{"role": "user", "content": reply}], ans


def write_rows(out_dir: Path, kept: dict[str, list[str]], per_task: int, seed: int, prov: dict) -> None:
    guard = {k: v for k, v in load_guard_all().items() if len(words(v)) >= 3}
    for salt, suffix in [("", ""), ("s2", "-s2")]:
        g = Gen(seed, "train", salt)
        out = out_dir / f"scope-teacher{suffix}.jsonl"
        n = 0
        with open(out, "w") as f:
            for task, texts in kept.items():
                for t in texts[:per_task]:
                    if task == "unsupported":
                        kind, devs, msgs = "decline", g.devices(n=g.r.choice([1, 2])), [{"role": "user", "content": t}]
                        ans = {"action": "decline", "reason": DECLINE_REASON}
                    else:
                        kind = "confirm"
                        devs, msgs, ans = confirm_row(g, task == "confirm_yes", t, guard)
                    f.write(json.dumps({"kind": kind + "+teacher", "devices": devs, "messages": msgs, "answer": ans,
                                        "provenance": {**prov, "task": task}}, ensure_ascii=False) + "\n")
                    n += 1
        print(f"{out}: {n} rows", flush=True)


def rebuild(out_dir: Path, seed: int) -> None:
    """Re-pair the kept texts with fresh contexts (after a pairing fix) without rerunning the teacher."""
    rows = [json.loads(l) for l in (out_dir / "scope-teacher.jsonl").read_text().splitlines() if l.strip()]
    kept: dict[str, list[str]] = {t: [] for t in TASKS}
    for r in rows:
        kept[r["provenance"]["task"]].append(r["messages"][-1]["content"])
    prov = {k: v for k, v in rows[0]["provenance"].items() if k != "task"}
    write_rows(out_dir, kept, max(map(len, kept.values())), seed, prov)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/sft")
    ap.add_argument("--per-task", type=int, default=250)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--rebuild", action="store_true", help="re-pair the texts in existing outputs with new contexts (no teacher)")
    a = ap.parse_args()
    if a.rebuild:
        rebuild(Path(a.out_dir), a.seed)
        return

    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = HfApi().model_info(TEACHER).sha
    lic_sha = hashlib.sha256(Path(hf_hub_download(TEACHER, "LICENSE", revision=revision)).read_bytes()).hexdigest()
    prov = {"teacher": TEACHER, "revision": revision, "license": "apache-2.0", "license_sha256": lic_sha}
    tok = AutoTokenizer.from_pretrained(TEACHER, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(TEACHER, revision=revision, dtype=torch.bfloat16, device_map="cuda").eval()
    torch.manual_seed(a.seed)
    guard = load_guard_all()
    exact = {tuple(words(v)) for v in guard.values()}

    kept: dict[str, list[str]] = {t: [] for t in TASKS}
    stats: dict[str, int] = {}
    for task, what in TASKS.items():
        seen: set[tuple[str, ...]] = set()
        for rnd in range(18):
            if len(kept[task]) >= a.per_task:
                break
            styled = SYSTEM.format(n=a.n, what=what) + f" Write them as {STYLES[rnd % len(STYLES)]}."
            prompt = tok.apply_chat_template([{"role": "system", "content": styled}, {"role": "user", "content": "Write them."}],
                                             tokenize=False, add_generation_prompt=True)
            enc = tok([prompt] * a.batch, return_tensors="pt").to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=16 * a.n, do_sample=True, temperature=1.0, top_p=0.95,
                                     pad_token_id=tok.eos_token_id)
            fresh = []
            for text in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
                for line in text.splitlines():
                    m = clean_line(line)
                    key = tuple(words(m))
                    if not m or key in seen:
                        continue
                    seen.add(key)
                    why = valid_scope(task, m, guard, exact)
                    stats[f"{task}:{why or 'passed_filters'}"] = stats.get(f"{task}:{why or 'passed_filters'}", 0) + 1
                    if not why:
                        fresh.append(m)
            for m, ok in zip(fresh, judge(model, tok, task, fresh)):
                stats[f"{task}:{'kept' if ok else 'judge_rejected'}"] = stats.get(f"{task}:{'kept' if ok else 'judge_rejected'}", 0) + 1
                if ok:
                    kept[task].append(m)
            print(f"{task}: {len(kept[task])} kept", flush=True)

    write_rows(Path(a.out_dir), kept, a.per_task, a.seed, prov)
    print(json.dumps({"kept_per_task": {t: min(len(v), a.per_task) for t, v in kept.items()}, **stats, **prov}), flush=True)


if __name__ == "__main__":
    main()
