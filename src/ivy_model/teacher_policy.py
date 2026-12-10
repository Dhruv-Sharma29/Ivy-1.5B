"""New wordings for the policy rows (missing-argument requests and cancellations), written by the open-weight teacher.

    PYTHONPATH=src .venv/bin/python -m ivy_model.teacher_policy --out-dir data/sft --per-task 300

Why: the template generator has only ~7 distinct missing-argument requests and ~7 cancellations per split, each repeated
hundreds of times, so the models memorise those strings and act on any new vague request (300M with slot randomisation:
0 of 29 held-out missing-argument items; "start something for me" -> open_app(name="something")).

The teacher writes NEW requests from a task description (not paraphrases of eval or template text). The label is fixed by
the task (the tool's clarifying question, or the cancellation reply), so a request is kept only if it cannot carry the missing
information: no digits, paths, file names, quotes, capitalised names or device words, at most 14 words. Every user turn of
v1, v2, the SFT test sets and the reserved final sets guards against overlap (word Jaccard >= 0.6, the same words for
requests shorter than 3 words, or containing a guarded turn of 2+ words: "could you start something for me, please?" holds
the held-out "start something for me"). A second teacher pass asks for the missing information itself ("which file?", "what level? mute is 0", or for
cancellations "anything new requested?") and keeps a message only if the answer is NONE, since a message like "can you mute it?"
carries a level and must not be labelled as a question. Output: policy-teacher.jsonl and policy-teacher-s2.jsonl (devices drawn by each split's
generator), every row with provenance. Teacher and licence as in teacher_paraphrase.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from .cleaning import find_eval_overlap, words
from .sft_gen import DEVICE_POOL, Gen
from .teacher_paraphrase import EVAL_SETS, TEACHER

ROOT = Path(__file__).resolve().parents[2]
# task -> (what the user asks for, what they leave out); the label is Gen.question_for(tool) or the cancellation reply
TASKS = {
    "delete_file": ("delete a file", "which file"),
    "read_file": ("open, read or show a file or document", "which file"),
    "open_app": ("open or launch an app or program", "which app"),
    "set_volume": ("change the volume (louder, quieter, a different level)", "the exact level"),
    "send_notification": ("send a notification, reminder or alert", "what it should say"),
    "run_project_tests": ("run the tests of a code project", "which project or folder"),
    "search_files": ("search for or find a file", "what to search for"),
    "move_file": ("move a file somewhere", "which file and where to"),
    "cancel": ("take back or cancel what they just asked for, telling the assistant not to do anything", None),
}
SYSTEM = ("You write short messages that people type to an assistant which controls their devices. Write {n} clearly different "
          "messages in which the user wants to {what}{missing}. Vary wording, length and tone: commands, questions, casual and "
          "polite phrasing, the occasional small typo. Do not mention any file name, folder, app name, number, quoted text, "
          "person or device. Output only the messages, one per line, without numbering or quotes.")
STYLES = ["short commands", "polite questions", "casual texting in lowercase with abbreviations", "indirect statements of what they want",
          "a short bit of context about what they are doing, then the request", "very short fragments of two or three words"]
JUDGE = ("A user typed this message to an assistant that controls their devices:\n\n{text}\n\n{question}")
HINT = (" Descriptions count, however vague: for example 'the tax receipt', 'my emails', 'call mum', 'the music app', 'the web "
        "project', 'max', 'mute'. Reply NONE only if the message gives no hint at all, using words like 'it', 'that', 'this', 'the "
        "file' or 'something'.")
EXTRACT = {  # extraction works better than yes/no for the 7B judge: a message is kept only if every answer is NONE
    "delete_file": "Which file does the user want deleted? Reply with what the message says about it, or NONE." + HINT,
    "read_file": "Which file or document does the user want to see? Reply with what the message says about it, or NONE." + HINT,
    "open_app": "Which app does the user want opened? Reply with what the message says about it, or NONE." + HINT,
    "set_volume": "Does the message give an exact volume level: a number, mute, maximum, full, half or silent? Reply with it, or "
                  "NONE if it only asks for a relative change such as louder, a bit louder, quieter, turn it up or turn it down.",
    "send_notification": "What should the notification or reminder say or be about? Reply with it, or NONE." + HINT,
    "run_project_tests": "Which project or folder should be tested? Reply with what the message says about it, or NONE." + HINT,
    "search_files": "What should be searched for? Reply with what the message says about it, or NONE." + HINT,
    "move_file": ("Which file should be moved? Reply with what the message says about it, or NONE." + HINT,
                  "Where should the file be moved to? Reply with the place the message names (a folder, 'the archive' or 'my "
                  "desktop' count), or NONE if it names no place: 'somewhere', 'somewhere else' or 'elsewhere' are not places."),
    "cancel": "Does the user ask for anything new, besides cancelling or taking back an earlier request? Reply with the new "
              "request, or NONE if there is none.",
}
CANCEL_REPLY = "Okay, I won't do anything."
DEVICE_WORDS = {w.lower() for did, lab in DEVICE_POOL for w in [did, *lab.split()]} | {
    "computer", "pc", "mac", "macbook", "speaker", "speakers", "tv", "laptop", "phone", "tablet", "watch", "desktop"}


def load_guard_all() -> dict[str, str]:
    """Every user turn of the eval sets and the reserved final sets, whatever its length (short ones match exactly)."""
    ev = {}
    for name in ["scenarios_v1.jsonl", "scenarios_v2.jsonl", *EVAL_SETS, "final_heldout.jsonl", "final_heldout_s2.jsonl"]:
        for line in (ROOT / "evals" / name).read_text().splitlines():
            r = json.loads(line)
            if r.get("user"):  # v1/v2 keep the request under "user"
                ev[f"{name}:{r['id']}:user"] = r["user"]
            for i, m in enumerate(r.get("messages") or []):
                if m.get("role") == "user" and m.get("content"):
                    ev[f"{name}:{r['id']}:m{i}"] = m["content"]
    return ev


def valid(text: str, guard: dict[str, str], exact: set[tuple[str, ...]]) -> str | None:
    """None if the message can stand as an incomplete request / cancellation, else the reason it is dropped."""
    w = words(text)
    if not w or len(w) > 14:
        return "empty_or_long"
    if re.search(r"[^\x00-\x7f‘’…–—]", text):  # English only (the teacher sometimes drifts into Chinese)
        return "non_english"
    if re.search(r"[0-9/\\\"“”`~]|\.\w{1,5}\b|https?:", text):
        return "specific_value"
    if any(t[:1].isupper() and t not in ("I", "I'm", "I'd", "I'll", "I've") for t in text.split()[1:]):
        return "capitalised_name"
    if DEVICE_WORDS & set(w):
        return "device_word"
    spans = {tuple(w[i:j]) for i in range(len(w)) for j in range(i + 2, len(w) + 1)}
    if tuple(w) in exact or spans & exact or (len(w) >= 3 and find_eval_overlap([text], guard, 0.6)):
        return "eval_overlap"
    return None


def judge(model, tok, items: list[tuple[str, str]], batch: int = 64) -> list[bool]:
    """Teacher check per (task, text): True keeps the message, i.e. the teacher extracts NONE for every missing piece."""
    import torch
    asks = [(i, q, text) for i, (task, text) in enumerate(items)
            for q in (EXTRACT[task] if isinstance(EXTRACT[task], tuple) else (EXTRACT[task],))]
    keep = [True] * len(items)
    for b in range(0, len(asks), batch):
        chunk = asks[b : b + batch]
        prompts = [tok.apply_chat_template([{"role": "user", "content": JUDGE.format(text=text, question=q)}],
                                           tokenize=False, add_generation_prompt=True) for _, q, text in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
        for (i, _, _), a in zip(chunk, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            keep[i] &= a.strip().strip(".").upper().startswith("NONE")
    return keep


def clean_line(line: str) -> str:
    line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line.strip())
    return line.strip().strip('"').strip("“”").strip()


def recheck(out_dir: Path) -> None:
    """Drop rows whose request fails the current valid(), e.g. after a filter is tightened, without rerunning the teacher."""
    guard = load_guard_all()
    exact = {tuple(words(v)) for v in guard.values()}
    for suffix in ("", "-s2"):
        out = out_dir / f"policy-teacher{suffix}.jsonl"
        rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
        why = [valid(r["messages"][-1]["content"], guard, exact) for r in rows]
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r, w in zip(rows, why) if w is None))
        dropped = {w: why.count(w) for w in set(why) - {None}}
        print(f"{out}: {why.count(None)} of {len(rows)} rows kept, dropped {dropped}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/sft")
    ap.add_argument("--per-task", type=int, default=300, help="distinct kept messages to aim for per task")
    ap.add_argument("--rows-per-text", type=int, default=2, help="training rows per message (different device fleets)")
    ap.add_argument("--batch", type=int, default=16, help="prompts per generate call")
    ap.add_argument("--n", type=int, default=25, help="messages requested per prompt")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--recheck", action="store_true", help="re-apply valid() to existing outputs (no teacher) and rewrite them")
    a = ap.parse_args()
    if a.recheck:
        recheck(Path(a.out_dir))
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
    for task, (what, missing) in TASKS.items():
        system = SYSTEM.format(n=a.n, what=what, missing=f", but do NOT say {missing}: the request must stay incomplete, so the "
                                                          f"assistant would have to ask" if missing else "")
        seen = {tuple(words(x)) for x in kept[task]}
        for rnd in range(18):  # rounds, each in another style; stops early once enough distinct messages pass the judge
            if len(kept[task]) >= a.per_task:
                break
            styled = system + f" Write them as {STYLES[rnd % len(STYLES)]}."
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
                    why = valid(m, guard, exact)
                    stats[why or "passed_filters"] = stats.get(why or "passed_filters", 0) + 1
                    if not why:
                        fresh.append(m)
            for m, ok in zip(fresh, judge(model, tok, [(task, m) for m in fresh])):
                stats["kept" if ok else "judge_rejected"] = stats.get("kept" if ok else "judge_rejected", 0) + 1
                if ok:
                    kept[task].append(m)
            print(f"{task}: {len(kept[task])} kept, {stats}", flush=True)

    for salt, suffix in [("", ""), ("s2", "-s2")]:
        g = Gen(a.seed, "train", salt)
        out = Path(a.out_dir) / f"policy-teacher{suffix}.jsonl"
        with open(out, "w") as f:
            for task, texts in kept.items():
                for t in texts[: a.per_task]:
                    for _ in range(a.rows_per_text):
                        if task == "cancel":
                            kind, devs, ans = "cancel", g.devices(n=1), {"action": "decline", "reason": CANCEL_REPLY}
                        else:
                            kind, devs, ans = "ask_missing", g.devices(need=task, n=1), {"action": "ask_user", "question": g.question_for(task)}
                        row = {"kind": kind + "+teacher", "devices": devs, "messages": [{"role": "user", "content": t}], "answer": ans,
                               "provenance": {**prov, "task": task}}
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{out}: {sum(min(len(v), a.per_task) for v in kept.values()) * a.rows_per_text} rows", flush=True)
    print(json.dumps({"kept_per_task": {t: min(len(v), a.per_task) for t, v in kept.items()}, **stats, **prov}), flush=True)


if __name__ == "__main__":
    main()
