#!/usr/bin/env python3
"""private-replay: a recorded group call -> a replay that's safe to share with members.

The judgment (what to mute, where to cut, which screen text is private, chapter titles, the FAQ)
comes from JSON files that Claude writes after reading the files this script makes. This script
checks those files strictly and does the mechanics. No model calls, no API keys.

    replay.py doctor                                   check the tools (fail closed)
    replay.py init --video call.mp4 --hosts "Alex,Jordan Rivera" --out WORK [--vtt t.vtt] [--chat chat.txt]
    replay.py plan-check WORK                          check plan.json without building
    replay.py trim WORK [--hand cuts.json]             check trims.json, write trim-review.txt
    replay.py build WORK [--no-screen-review]          privacy pass, encode, blur sheets, QA
    replay.py chapters WORK [--apply]                  replay-lines.txt, then chapters.md
    replay.py faq-check WORK                           check faq.json, write faq.md + faq.html
    replay.py status WORK

Exit codes: 0 ok / ready for a human check, 1 HELD (QA failed or plan holds it), 2 a JSON file
needs fixing, 3 waiting for Claude (screen.json), 4 missing tools.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import privacy_core as PC  # noqa: E402
import trimlib as T        # noqa: E402
import chapters_faq as X   # noqa: E402

W, H = PC.OW, PC.OH
MUTE_KINDS = ("name", "contact", "money", "client", "secret", "personal", "business", "other")
DEFAULT_CFG = {
    "video": "",
    "hosts": [],
    "team_words": [],
    "org_words": [],
    "safe_text": ["example.com"],
    "corner_tile": None,
    "language": "en",
    "whisper_model": PC.DEFAULT_MODEL,
    "screen_step_s": 3,
    "trim": {"tier": "tighter", "min_cut_s": 4, "no_cut_head_s": 120, "max_share": 0.45, "qa_mode": "keep"},
}
CFG_NOTES = {
    "_hosts": "Words or names in the hosts' Zoom display names. Hosts are never blurred. Prefer first "
              "names of 3+ letters; avoid a surname an attendee might share.",
    "_team_words": "Chat senders whose name has one of these words count as the team (their links are trusted).",
    "_org_words": "Words dropped from a display name before names are compared, e.g. your company name.",
    "_safe_text": "Emails containing any of these are never boxed on screen.",
    "_corner_tile": "[x, y, w, h] in 1920x1080 coords of the overlaid speaker tile, if Zoom put it somewhere "
                    "other than the top-right corner. null = default.",
    "_trim": "tier: safe | tighter | tightest. qa_mode: keep | cut (cut most Q&A). max_share: the most "
             "of the replay the cuts may remove before only 'safe' cuts are kept (0.65 when qa_mode is cut).",
}


class Stop(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def mmss(s: float) -> str:
    return X.hms(s)


# ---- workdir ----------------------------------------------------------------

def jload(p: Path):
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise Stop(2, f"{p.name} is not valid JSON: {e}")


def load_cfg(work: Path) -> dict:
    p = work / "config.json"
    if not p.exists():
        raise Stop(2, f"{work} has no config.json: run `replay.py init` first")
    cfg = {**DEFAULT_CFG, **jload(p)}
    cfg["trim"] = {**DEFAULT_CFG["trim"], **(cfg.get("trim") or {})}
    if not cfg["hosts"]:
        raise Stop(2, "config.json has no hosts: every face would be blurred. Add the hosts' names.")
    if not Path(cfg["video"]).exists():
        raise Stop(2, f"the video in config.json is missing: {cfg['video']}")
    return cfg


def load_cues(work: Path) -> list[dict]:
    return json.loads((work / "cues.json").read_text())


def load_state(work: Path) -> dict:
    p = work / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(work: Path, st: dict) -> None:
    tmp = work / "state.json.tmp"
    tmp.write_text(json.dumps(st, indent=1, sort_keys=True))
    tmp.replace(work / "state.json")


def sig(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


# ---- init ---------------------------------------------------------------------

def write_transcript(work: Path, cues: list[dict]) -> None:
    rows = ["# id | start_s | end_s | speaker | text   (Zoom speaker labels are never shown or heard in the replay)"]
    rows += [f"{i} | {c['start']:.1f} | {c['end']:.1f} | {c['speaker'] or '-'} | {c['text']}" for i, c in enumerate(cues)]
    (work / "transcript.txt").write_text("\n".join(rows) + "\n")


def cmd_init(a) -> int:
    work = Path(a.out).expanduser().resolve()
    video = Path(a.video).expanduser().resolve()
    if not video.exists():
        raise Stop(2, f"no such video: {video}")
    if (work / "config.json").exists() and not a.force:
        raise Stop(2, f"{work} already has a config.json (use --force to start over)")
    for b in ("ffmpeg", "ffprobe"):
        if not shutil.which(b):
            raise Stop(4, f"{b} is not installed. Run `replay.py doctor`.")
    hosts = [h.strip() for h in a.hosts.split(",") if h.strip()]
    if not hosts:
        raise Stop(2, "--hosts is empty")
    work.mkdir(parents=True, exist_ok=True)
    cfg = {**DEFAULT_CFG, **CFG_NOTES, "video": str(video), "hosts": hosts,
           "team_words": [w.strip() for w in (a.team_words or "").split(",") if w.strip()]}
    total = PC.duration(video)
    if a.vtt:
        shutil.copyfile(Path(a.vtt).expanduser(), work / "transcript.vtt")
        cues = PC.parse_vtt((work / "transcript.vtt").read_text(errors="replace"))
        cfg["transcript_source"] = "vtt"
    else:
        miss = [m for m in PC.missing_tools(cfg) if "whisper" in m]
        if miss:
            raise Stop(4, "no --vtt given and whisper is missing: " + "; ".join(miss))
        log(f"no transcript given: transcribing {total / 60:.0f} min locally with whisper (slow on long calls)")
        t0 = time.time()
        cues = PC.transcribe(video, work / "transcript.vtt", cfg, work)
        log(f"  transcript: {len(cues)} lines in {time.time() - t0:.0f}s")
        cfg["transcript_source"] = "whisper"
    if len(cues) < 3:
        raise Stop(2, f"the transcript has only {len(cues)} lines")
    if cues[-1]["end"] > total + 30:
        raise Stop(2, f"the transcript runs to {cues[-1]['end']:.0f}s but the video is {total:.0f}s: wrong VTT for this video?")
    cfg["duration_s"] = round(total, 2)
    (work / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (work / "cues.json").write_text(json.dumps(cues))
    write_transcript(work, cues)
    if a.chat:
        shutil.copyfile(Path(a.chat).expanduser(), work / "chat.txt")
        chat = X.parse_chat((work / "chat.txt").read_text(errors="replace"))
        rows = ["# C<id> | time | sender | message"] + [f"C{c['i']} | {X.hms(c['t'])} | {c['who']} | {c['text']}" for c in chat]
        (work / "chat-lines.txt").write_text("\n".join(rows) + "\n")
        log(f"chat: {len(chat)} messages -> chat-lines.txt")
    for f in ("state.json",):
        if (work / f).exists():
            (work / f).unlink()
    print(f"\nReady: {work}\n  transcript.txt  {len(cues)} numbered lines ({total / 60:.1f} min of video)\n"
          f"Next: read transcript.txt and write plan.json (see SKILL.md), then `replay.py build {work}`.")
    return 0


# ---- plan.json ------------------------------------------------------------------

PLAN_KEYS = {"start_line", "end_line", "start", "end", "mutes", "attendee_shares", "private_screens",
             "screen_flags", "hold", "hold_reason", "notes"}


def _words(s: str) -> list[str]:
    return [re.sub(r"[^a-z0-9]", "", w.lower()) for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'.@-]*", s)]


def _range(r: dict, cues: list[dict], total: float, what: str, errors: list) -> list[float] | None:
    try:
        if "from_line" in r or "to_line" in r:
            a_, b_ = int(r["from_line"]), int(r["to_line"])
            if not (0 <= a_ <= b_ < len(cues)):
                errors.append(f"{what}: lines {a_}-{b_} are not valid line ids (0-{len(cues) - 1}, from <= to)")
                return None
            a, b = cues[a_]["start"], cues[b_]["end"]
        else:
            a, b = T.parse_time(r["from"]), T.parse_time(r["to"])
    except (KeyError, ValueError, TypeError):
        errors.append(f"{what}: needs from_line/to_line (ids) or from/to (seconds or m:ss)")
        return None
    if not (0 <= a < b <= total + 1):
        errors.append(f"{what}: {a:.1f}-{b:.1f}s is not inside the video (0-{total:.0f}s)")
        return None
    return [round(a, 2), round(b, 2)]


def load_plan(work: Path, cues: list[dict], total: float) -> dict:
    """plan.json -> the normalised plan, or Stop(2) listing every problem."""
    p = work / "plan.json"
    if not p.exists():
        raise Stop(2, "no plan.json yet: read transcript.txt and write it (SKILL.md, step 3)")
    raw = jload(p)
    errors = []
    if not isinstance(raw, dict):
        raise Stop(2, "plan.json must be a JSON object")
    for k in raw:
        if k not in PLAN_KEYS:
            errors.append(f"unknown key {k!r} (allowed: {', '.join(sorted(PLAN_KEYS))})")
    n = len(cues)

    def line(v, what):
        if not isinstance(v, int) or not 0 <= v < n:
            errors.append(f"{what}: {v!r} is not a line id (0-{n - 1})")
            return None
        return v
    if "start_line" in raw:
        sl = line(raw["start_line"], "start_line")
        start = cues[sl]["start"] if sl is not None else 0.0
    elif "start" in raw:
        start = T.parse_time(raw["start"])
    else:
        start = None
        errors.append("start_line (or start) is required")
    if "end_line" in raw:
        el = line(raw["end_line"], "end_line")
        end = min(cues[el]["end"] + 2.0, total) if el is not None else total
    elif "end" in raw:
        end = min(T.parse_time(raw["end"]), total)
    else:
        end = None
        errors.append("end_line (or end) is required")
    if start is not None and end is not None and not (0 <= start < end <= total + 1 and end - start >= 30):
        errors.append(f"start/end look wrong: {start:.0f}s -> {end:.0f}s of a {total:.0f}s video (need 30 s or more)")
    mutes = []
    for i, m in enumerate(raw.get("mutes", [])):
        what = f"mutes[{i}]"
        if not isinstance(m, dict):
            errors.append(f"{what}: must be an object")
            continue
        extra = set(m) - {"line", "words", "kind", "what"}
        if extra:
            errors.append(f"{what}: unknown keys {sorted(extra)}")
        li = line(m.get("line"), f"{what}.line")
        kind = m.get("kind")
        if kind not in MUTE_KINDS:
            errors.append(f"{what}: kind must be one of {MUTE_KINDS}")
        words = str(m.get("words") or "").strip()
        if not words:
            errors.append(f"{what}: words is empty (give the exact private words as they appear in the line)")
        if li is None or kind not in MUTE_KINDS or not words:
            continue
        have = set(_words(cues[li]["text"]))
        missing = [w for w in _words(words) if w and w not in have]
        if missing:
            errors.append(f"{what}: {missing} not in line {li} ({cues[li]['text'][:80]!r}). Copy the words as written in that line.")
            continue
        c = cues[li]
        mutes.append({"line": li, "start": round(c["start"] - 0.3, 2), "end": round(c["end"] + 0.3, 2),
                      "words": words, "kind": kind, "what": str(m.get("what", ""))[:80]})
    shares = []
    for i, r in enumerate(raw.get("attendee_shares", [])):
        rr = _range(r, cues, total, f"attendee_shares[{i}]", errors)
        if rr:
            shares.append(rr)
    private = []
    for i, r in enumerate(raw.get("private_screens", [])):
        rr = _range(r, cues, total, f"private_screens[{i}]", errors)
        blur = r.get("blur", "boxes")
        if blur not in ("boxes", "whole"):
            errors.append(f"private_screens[{i}]: blur must be 'boxes' or 'whole'")
        elif rr:
            private.append({"from": rr[0], "to": rr[1], "blur": blur, "what": str(r.get("what", ""))[:80]})
    flags = raw.get("screen_flags", [])
    if not isinstance(flags, list) or not all(isinstance(s, str) for s in flags):
        errors.append("screen_flags must be a list of strings")
        flags = []
    short = [s for s in flags if len(s.strip()) < 3]
    if short:
        errors.append(f"screen_flags entries must be 3+ characters: {short}")
    if not isinstance(raw.get("hold", False), bool):
        errors.append("hold must be true or false")
    if raw.get("hold") and not str(raw.get("hold_reason", "")).strip():
        errors.append("hold is true: say why in hold_reason")
    if errors:
        raise Stop(2, "plan.json needs fixing:\n  - " + "\n  - ".join(errors))
    outside = [m["line"] for m in mutes if m["end"] < start or m["start"] > end]
    return {"start": round(start, 2), "end": round(end, 2), "mutes": [m for m in mutes if m["line"] not in outside],
            "mutes_outside": outside, "attendee_shares": shares, "private_screens": private,
            "screen_flags": [s.strip() for s in flags if s.strip()], "hold": bool(raw.get("hold")),
            "hold_reason": str(raw.get("hold_reason", ""))}


def cmd_plan_check(a) -> int:
    work = Path(a.work).expanduser().resolve()
    cfg = load_cfg(work)
    p = load_plan(work, load_cues(work), cfg["duration_s"])
    print(f"plan.json OK: replay {mmss(p['start'])} -> {mmss(p['end'])} ({(p['end'] - p['start']) / 60:.1f} min), "
          f"{len(p['mutes'])} mutes, {len(p['attendee_shares'])} attendee shares, {len(p['private_screens'])} private "
          f"screens, {len(p['screen_flags'])} screen flags, hold={p['hold']}")
    if p["mutes_outside"]:
        print(f"note: mutes on lines {p['mutes_outside']} are outside the replay and were skipped")
    return 0


# ---- trims.json -------------------------------------------------------------------

def load_trims(work: Path, cues: list[dict], plan: dict, cfg: dict) -> dict:
    """trims.json -> {"all": cleaned cuts (SOURCE s, with ids), "apply": cuts that apply, "notes": [...]}.
    A cut applies only if it is in the tier, approved by the skeptic pass, outside the opening, and the
    total stays under the cap. Hand cuts ({"hand": [...]} in replay-full.mp4 seconds) always apply."""
    p = work / "trims.json"
    out = {"all": [], "apply": [], "notes": [], "dropped": []}
    if not p.exists():
        return out
    raw = jload(p)
    if isinstance(raw, list):
        raw = {"cuts": raw}
    tc = cfg["trim"]
    errors = []
    start, end = plan["start"], plan["end"]
    props = []
    for i, c in enumerate(raw.get("cuts", [])):
        what = f"cuts[{i}]"
        if c.get("kind") not in T.KINDS:
            errors.append(f"{what}: kind must be one of {T.KINDS}")
        if c.get("tier") not in T.TIERS:
            errors.append(f"{what}: tier must be one of {T.TIERS}")
        if "approved" in c and not isinstance(c["approved"], bool):
            errors.append(f"{what}: approved must be true or false")
        try:
            if "from_line" in c:
                fl, tl = int(c["from_line"]), int(c["to_line"])
                if not (0 <= fl <= tl < len(cues)):
                    raise ValueError
                a = cues[fl]["start"]
                b = cues[tl + 1]["start"] if tl + 1 < len(cues) else cues[tl]["end"]
            else:
                a, b = T.parse_time(c["from"]), T.parse_time(c["to"])
        except (KeyError, ValueError, TypeError):
            errors.append(f"{what}: needs from_line/to_line (valid ids, from <= to) or from/to seconds on line boundaries")
            continue
        props.append({**c, "id": i, "from": a, "to": b})
    if errors:
        raise Stop(2, "trims.json needs fixing:\n  - " + "\n  - ".join(errors))
    inside = [c for c in cues if c["start"] >= start - 0.01 and c["end"] <= end + 0.01]
    cuts, dropped = T.clean_cuts(props, inside, start, end, min_cut=float(tc["min_cut_s"]))
    cuts, head = T.drop_head(cuts, start, float(tc["no_cut_head_s"]))
    out["dropped"] = dropped + head
    out["all"] = cuts
    approved = [c for c in cuts if c.get("approved") is True]
    unreviewed = [c["id"] for c in cuts if "approved" not in c]
    if unreviewed:
        out["notes"].append(f"cuts {unreviewed} have no skeptic verdict yet, so they don't apply")
    cap = float(tc["max_share"]) if tc.get("qa_mode") != "cut" else max(float(tc["max_share"]), 0.65)
    hand = [{"from": a, "to": b, "tier": "hand", "kind": "hand", "why": "hand-picked", "id": f"h{i}"}
            for i, (a, b) in enumerate(T.to_source(T.parse_hand_cuts(raw.get("hand", [])), start, end))]
    act, note = T.cap_cuts(T.active(approved, tc["tier"]), tc["tier"], end - start, cap)
    if note:
        out["notes"].append(note)
    out["apply"] = act + hand
    return out


def replay_cuts(tr: dict, plan: dict) -> list[list[float]]:
    return T.to_replay([[c["from"], c["to"]] for c in tr["apply"]], plan["start"], plan["end"])


def cmd_trim(a) -> int:
    work = Path(a.work).expanduser().resolve()
    cfg = load_cfg(work)
    cues = load_cues(work)
    plan = load_plan(work, cues, cfg["duration_s"])
    if a.hand:
        hand = T.parse_hand_cuts(jload(Path(a.hand).expanduser()))
        p = work / "trims.json"
        cur = jload(p) if p.exists() else {"cuts": []}
        if isinstance(cur, list):
            cur = {"cuts": cur}
        cur["hand"] = hand
        p.write_text(json.dumps(cur, indent=1) + "\n")
        print(f"{len(hand)} hand cut(s) saved in trims.json (replay-full.mp4 seconds); they always apply")
    if not (work / "trims.json").exists():
        print("no trims.json: the replay keeps everything between start and end")
        return 0
    tr = load_trims(work, cues, plan, cfg)
    applying = {c["id"] for c in tr["apply"]}
    rows = [f"# Proposed cuts, for the skeptic pass. Replay = {mmss(plan['start'])}-{mmss(plan['end'])} of the source.",
            f"# tier in config: {cfg['trim']['tier']}. Set \"approved\": true/false and \"skeptic\": \"why\" on each cut in trims.json.",
            ""]
    for c in tr["all"]:
        gone = [(i, q) for i, q in enumerate(cues) if q["start"] >= c["from"] - 0.2 and q["end"] <= c["to"] + 0.2]
        before = [(i, q) for i, q in enumerate(cues) if q["end"] <= c["from"] + 0.2][-2:]
        after = [(i, q) for i, q in enumerate(cues) if q["start"] >= c["to"] - 0.2][:2]
        state = "APPLIES" if c["id"] in applying else ("approved, not in tier" if c.get("approved") else
                                                        ("REJECTED" if c.get("approved") is False else "NO VERDICT"))
        rows.append(f"cut {c['id']} | {c['from']:.1f}-{c['to']:.1f}s ({c['to'] - c['from']:.0f}s) | {c['kind']} | "
                    f"{c['tier']} | {state} | {c.get('why', '')}")
        rows += [f"    kept    [{i}] {q['speaker'] or '-'}: {q['text']}" for i, q in before]
        rows += [f"    REMOVED [{i}] {q['speaker'] or '-'}: {q['text']}" for i, q in gone] or ["    REMOVED (silence, no lines)"]
        rows += [f"    kept    [{i}] {q['speaker'] or '-'}: {q['text']}" for i, q in after]
        rows.append("")
    if tr["dropped"]:
        rows += ["# Dropped by the checks:"] + [f"#   {d}" for d in tr["dropped"]]
    (work / "trim-review.txt").write_text("\n".join(rows) + "\n")
    cuts = replay_cuts(tr, plan)
    length = plan["end"] - plan["start"]
    final = T.trimmed_length(cuts, length)
    print(f"trims.json OK: {len(tr['all'])} usable cuts, {len(tr['apply'])} apply -> "
          f"{(length - final) / 60:.1f} min out, replay {final / 60:.1f} min. Review: {work / 'trim-review.txt'}")
    for n in tr["notes"] + [f"dropped: {d}" for d in tr["dropped"]]:
        print(f"note: {n}")
    return 0


# ---- screen review ----------------------------------------------------------------

def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9@.]", "", t.lower())


def write_screen_txt(work: Path, readings: list[dict], plan: dict) -> int:
    """screen.txt: per reading, only the text items not read in the 5 readings before it (OCR wobble
    makes every frame look new otherwise). Returns the number of rows written."""
    rows = ["# OCR readings of the shared screen. id | replay time | NEW text items (not read in the 5 readings before)",
            "# [PRIVATE] = inside a private_screens range from plan.json: flag every personal item there.",
            "# Write screen.json: {\"flags\": [{\"ids\": [3], \"text\": \"exact text as read\", \"why\": \"...\"}]}",
            "# A flagged text is boxed wherever it is read in the replay, not only in the listed readings.", ""]
    priv = [(s["from"] - plan["start"], s["to"] - plan["start"]) for s in plan["private_screens"] if s["blur"] == "boxes"]
    recent: list[set] = []
    n = 0
    for r in readings:
        cur = {_norm(t) for t, *_ in r["items"]}
        seen = set().union(*recent) if recent else set()
        new = [t for t, *_ in r["items"] if _norm(t) and _norm(t) not in seen]
        recent = (recent + [cur])[-5:]
        if not new:
            continue
        tag = " [PRIVATE]" if any(a - 2 <= r["t"] <= b + 2 for a, b in priv) else ""
        rows.append(f"{r['id']} | {mmss(r['t'])}{tag} | " + " ¦ ".join(new))
        n += 1
    (work / "screen.txt").write_text("\n".join(rows) + "\n")
    return n


def load_screen_flags(work: Path, readings: list[dict]) -> tuple[list[str], list[str]]:
    """screen.json -> (flagged texts, notes). Each flag must be found in at least one of its readings."""
    raw = jload(work / "screen.json")
    if not isinstance(raw, dict) or not isinstance(raw.get("flags"), list):
        raise Stop(2, 'screen.json must be {"flags": [{"ids": [..], "text": "..", "why": ".."}]} (empty list is fine)')
    by = {r["id"]: r for r in readings}
    flags, errors, notes = [], [], []
    for i, f in enumerate(raw["flags"]):
        text = str(f.get("text", "")).strip() if isinstance(f, dict) else ""
        ids = f.get("ids") if isinstance(f, dict) else None
        if len(text) < 3 or not isinstance(ids, list) or not ids:
            errors.append(f"flags[{i}]: needs ids (list) and text (3+ characters)")
            continue
        found, bad = False, False
        for rid in ids:
            r = by.get(rid) if isinstance(rid, int) else None
            if r is None:
                errors.append(f"flags[{i}]: {rid!r} is not a reading id in screen.txt")
                bad = True
            elif any(PC.flag_match(t, [text]) for t, *_ in r["items"]):
                found = True
            else:
                notes.append(f"flags[{i}]: {text!r} is not in reading {rid}")
        if not found and not bad:
            errors.append(f"flags[{i}]: {text!r} was not found in any of its readings. Copy it as written in screen.txt")
        elif found:
            flags.append(text)
    if errors:
        raise Stop(2, "screen.json needs fixing:\n  - " + "\n  - ".join(errors))
    return flags, notes


# ---- encode -----------------------------------------------------------------------

def encode(src: Path, start: float, end: float, mask: dict, dest: Path) -> None:
    vargs, af = PC.ffmpeg_filters(mask, start, end - start)
    part = Path(str(dest) + ".part.mp4")
    PC.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-to", f"{end:.2f}", "-i", src,
            *vargs, "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-c:a", "aac", "-b:a", "160k", "-af", af, "-movflags", "+faststart", part], check=True)
    part.replace(dest)


FADE = 0.075   # seconds of audio fade each side of a join, so joins don't click


def trim_cmd(full: Path, segs: list[list[float]], out: Path) -> list[str]:
    """Each kept segment is its own seeked input of replay-full.mp4 (A/V sync kept per segment),
    audio faded at the joins, concatenated."""
    args, graph, labels = ["ffmpeg", "-v", "error", "-y"], [], []
    last = len(segs) - 1
    for i, (a, b) in enumerate(segs):
        args += ["-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(full)]
        fades = []
        if i > 0:
            fades.append(f"afade=t=in:st=0:d={FADE}")
        if i < last:
            fades.append(f"afade=t=out:st={max(0.0, b - a - FADE):.3f}:d={FADE}")
        graph.append(f"[{i}:v]setpts=PTS-STARTPTS[v{i}]")
        graph.append(f"[{i}:a]asetpts=PTS-STARTPTS" + "".join("," + f for f in fades) + f"[a{i}]")
        labels.append(f"[v{i}][a{i}]")
    graph.append("".join(labels) + f"concat=n={len(segs)}:v=1:a=1[v][a]")
    return args + ["-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-c:a", "aac", "-b:a", "160k",
                   "-movflags", "+faststart", str(out)]


def make_trimmed(full: Path, cuts: list[list[float]], dest: Path) -> None:
    part = Path(str(dest) + ".part.mp4")
    part.unlink(missing_ok=True)
    if not cuts:
        try:
            os.link(full, part)
        except OSError:
            shutil.copyfile(full, part)
    else:
        segs = T.keep_segments(cuts, PC.duration(full))
        if not segs:
            raise Stop(2, "the trims remove the whole replay")
        if len(segs) > 300:
            raise Stop(2, f"{len(segs)} segments is too many for one ffmpeg pass: merge some trims")
        log(f"  trim: {len(cuts)} cuts, {len(segs)} segments, {sum(b - a for a, b in cuts) / 60:.1f} min out")
        PC.run(trim_cmd(full, segs, part), check=True)
    dest.unlink(missing_ok=True)
    part.replace(dest)


# ---- QA -----------------------------------------------------------------------------

def qa(full: Path, want: float, mask: dict, qa_items: list[dict], work: Path, cfg: dict,
       final: Path, final_want: float, cuts: list) -> list[str]:
    """Problems found in the finished files (empty = pass). Tiles, boxed text, mutes and the frame shape
    are checked on replay-full.mp4 (where the mask timing applies). replay.mp4's length is checked and
    it must open with sound."""
    from PIL import Image
    probs = []
    for f_, w_, name in ((full, want, "replay-full.mp4"), (final, final_want, "replay.mp4")):
        got = PC.duration(f_)
        if abs(got - w_) > 5 + 0.01 * w_:
            probs.append(f"{name} is {got:.0f}s long, expected {w_:.0f}s")
    d = work / "qa-crops"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()
    checks = []
    for key, spans in (mask.get("tiles") or {}).items():   # read the blurred tile: no attendee name may show
        bx, by, bw, bh = (int(v) for v in key.split(","))
        for i, (a, b) in enumerate(spans[:60]):
            t = (a + b) / 2
            f = d / f"tile_{i}.png"
            PC.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", full, "-frames:v", "1", f], check=True)
            if f.exists():
                Image.open(f).convert("RGB").crop((bx, by, bx + bw, by + bh)).resize((bw * 2, bh * 2)).save(f)
                checks.append((f, "tile", t))
    for i, it in enumerate(qa_items[:80]):
        f = d / f"item_{i}.png"
        PC.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{it['t'] + 0.5:.2f}", "-i", full, "-frames:v", "1", f], check=True)
        if not f.exists():
            continue
        x, y, w, h = it["box"]
        Image.open(f).convert("RGB").crop((max(0, x - 10), max(0, y - 10), min(W, x + w + 10), min(H, y + h + 10))) \
            .resize((max(40, w + 20) * 2, max(20, h + 20) * 2)).save(f)
        checks.append((f, "text", it["text"]))
    texts = PC.ocr([c[0] for c in checks], fast=True) if checks else {}
    org = frozenset(w.lower() for w in cfg.get("org_words", []))
    for f, kind, what in checks:
        t = texts.get(str(f), "")
        if kind == "tile":
            g = PC.guests_in(t, cfg["hosts"], org)
            if g:
                probs.append(f"attendee name still readable on a blurred tile at {mmss(what)}: {g}")
        elif len(what.strip()) >= 4 and what.strip().lower() in t.lower():
            probs.append(f"blurred text still readable: {what!r}")
    shutil.rmtree(d, ignore_errors=True)
    start = mask["_start"]
    for m in mask.get("mutes", [])[:300]:
        a = max(0.0, m["start"] - start)
        b = m["end"] - start
        if b - a < 0.4:
            continue
        r = PC.run(["ffmpeg", "-v", "info", "-ss", f"{a + 0.1:.2f}", "-t", f"{max(0.2, b - a - 0.2):.2f}",
                    "-i", full, "-af", "volumedetect", "-vn", "-f", "null", "-"], capture_output=True, text=True)
        mv = re.search(r"max_volume: (-?[\d.]+|-inf) dB", r.stderr)
        if mv and mv.group(1) != "-inf" and float(mv.group(1)) > -50:
            probs.append(f"mute at {mmss(a)} is not silent ({mv.group(1)} dB)")
    probs += PC.squish_problems(mask["geom"], full)
    mf = []
    for m in mask.get("mutes", []):
        a, b = m["start"] - start, m["end"] - start
        fa, fb = T.replay_to_final(max(0.0, a), cuts), T.replay_to_final(max(0.0, b), cuts)
        if fa is not None and fb is not None and fa < 10:
            mf.append([fa, fb])
    probs += PC.head_problems(final, mf)
    return probs


# ---- build --------------------------------------------------------------------------

def cmd_build(a) -> int:
    work = Path(a.work).expanduser().resolve()
    cfg = load_cfg(work)
    missing = PC.missing_tools(cfg)
    if missing:   # fail closed: without OCR, whisper or ffmpeg the privacy pass would be weaker
        raise Stop(4, "BLOCKED, nothing built. Missing: " + "; ".join(missing) + ". Run `replay.py doctor`.")
    cues = load_cues(work)
    plan = load_plan(work, cues, cfg["duration_s"])
    tr = load_trims(work, cues, plan, cfg)
    src = Path(cfg["video"])
    st = load_state(work)
    start, end = plan["start"], plan["end"]
    t_all = time.time()
    org = frozenset(w.lower() for w in cfg.get("org_words", []))

    def save():
        save_state(work, st)
    log(f"replay {mmss(start)} -> {mmss(end)} of the source ({(end - start) / 60:.1f} min); "
        f"{len(plan['mutes'])} mutes; {len(plan['attendee_shares'])} attendee shares; hosts {cfg['hosts']}")
    cut_sig = sig([start, end, cfg.get("corner_tile")])
    if st.get("geom_sig") != cut_sig:
        t0 = time.time()
        log("geometry: finding the picture")
        st["geom"] = PC.detect_geometry(src, start, end, cfg.get("corner_tile"))
        st["geom_sig"] = cut_sig
        st["timings"] = {**st.get("timings", {}), "geometry_s": round(time.time() - t0, 1)}
        save()
    g = st["geom"]
    log(f"  {g['layout']} layout, crop {g['crop']}, scale {g['scale']}, letterbox {g.get('padx', 0)},{g['pad']}")
    lab_sig = sig([cut_sig, cfg["hosts"], sorted(org)])
    if st.get("labels_sig") != lab_sig:
        t0 = time.time()
        log("faces: reading Zoom's name labels (2 per second)")
        st["labels"] = PC.label_scan(src, start, end, g, cfg["hosts"], work, org=org, log=log)
        st["labels_sig"] = lab_sig
        st["timings"] = {**st.get("timings", {}), "labels_s": round(time.time() - t0, 1)}
        save()
    lab = st["labels"]
    log(f"  {len(lab['full_spans'])} whole-frame span(s) {sum(b - a for a, b in lab['full_spans']):.0f}s, "
        f"{len(lab['tile_spans'])} tile span(s) {sum(b - a for a, b in lab['tile_spans']):.0f}s, "
        f"{len(lab['guests_seen'])} attendee label(s) seen")
    step = float(cfg.get("screen_step_s", 3))
    read_sig = sig([cut_sig, step])
    rp = work / "screen-readings.json"
    if st.get("readings_sig") != read_sig or not rp.exists():
        t0 = time.time()
        log(f"screen: reading the shared screen every {step:g} s")
        rp.write_text(json.dumps(PC.screen_scan(src, start, end, work, g, step)))
        st["readings_sig"] = read_sig
        st["readings_made"] = time.time()
        st["timings"] = {**st.get("timings", {}), "screen_ocr_s": round(time.time() - t0, 1)}
        save()
    readings = json.loads(rp.read_text())
    rows = write_screen_txt(work, readings, plan)
    sj = work / "screen.json"
    if a.no_screen_review:
        flags, notes = [], ["screen review skipped (--no-screen-review): only pattern hits and screen_flags are boxed"]
    elif not sj.exists() or sj.stat().st_mtime < st.get("readings_made", 0):
        raise Stop(3, f"WAITING: read {work / 'screen.txt'} ({rows} rows) and write "
                      f"screen.json (see SKILL.md, step 5), then run build again. Everything so far is cached.")
    else:
        flags, notes = load_screen_flags(work, readings)
    for n in notes:
        log(f"  note: {n}")
    mute_sig = sig([[m["start"], m["end"], m["kind"], m["words"]] for m in plan["mutes"]] + [cfg.get("language")])
    if st.get("mutes_sig") != mute_sig:
        t0 = time.time()
        log(f"mutes: finding {len(plan['mutes'])} spoken words with whisper")
        st["mutes"] = PC.tighten_mutes(plan["mutes"], src, work, cfg, log=log)
        st["mutes_sig"] = mute_sig
        st["timings"] = {**st.get("timings", {}), "mutes_s": round(time.time() - t0, 1)}
        save()
    whole = [[a_ - start - 2, b_ - start + 2] for a_, b_ in plan["attendee_shares"]]
    whole += [[s["from"] - start - 2, s["to"] - start + 2] for s in plan["private_screens"] if s["blur"] == "whole"]
    rects, qa_items = PC.screen_rects(readings, flags + plan["screen_flags"], cfg.get("safe_text", []), whole, g, end - start)
    tile = PC.rect_key(PC.tile_out(g)) if g.get("tile") else None
    tiles = {tile: lab["tile_spans"]} if tile and lab["tile_spans"] else {}
    for k, v in tiles.items():   # an attendee in the speaker tile: blur just that box
        rects[k] = PC.merge_spans((rects.get(k) or []) + v)
    mask = {"geom": g, "rects": rects, "tiles": tiles, "full_spans": lab["full_spans"], "mutes": st["mutes"], "_start": start}
    mask_sig = sig([mask, start, end])
    (work / "mask.json").write_text(json.dumps({**mask, "qa_items": qa_items}, indent=1))
    full_p, final_p = work / "replay-full.mp4", work / "replay.mp4"
    if st.get("full_sig") != mask_sig or not full_p.exists():
        t0 = time.time()
        log(f"encode: replay-full.mp4 ({len(rects)} blur box(es), {len(lab['full_spans'])} whole-frame span(s), "
            f"{len(st['mutes'])} mute(s))")
        encode(src, start, end, mask, full_p)
        st["full_sig"] = mask_sig
        st.pop("trim_sig", None)
        st["timings"] = {**st.get("timings", {}), "encode_full_s": round(time.time() - t0, 1)}
        save()
    cuts = replay_cuts(tr, plan)
    final_len = T.trimmed_length(cuts, end - start)
    tsig = sig([mask_sig, T.signature(cuts)])
    if st.get("trim_sig") != tsig or not final_p.exists():
        t0 = time.time()
        make_trimmed(full_p, cuts, final_p)
        st["trim_sig"] = tsig
        st["cuts"] = cuts
        st["timings"] = {**st.get("timings", {}), "encode_trim_s": round(time.time() - t0, 1)}
        save()
    for n in tr["notes"]:
        log(f"  trims: {n}")
    log(f"trim ({cfg['trim']['tier']}): {len(cuts)} cut(s), {(end - start - final_len) / 60:.1f} min out -> {final_len / 60:.1f} min")
    if st.get("blurqa_sig") != tsig or not (work / "blurqa").exists():
        t0 = time.time()
        st["blurqa"] = PC.blurqa(src, start, g, mask, cuts, final_p, work / "blurqa", log=log)
        st["blurqa_sig"] = tsig
        st["timings"] = {**st.get("timings", {}), "blurqa_s": round(time.time() - t0, 1)}
        save()
    t0 = time.time()
    log("QA: checking the finished files")
    probs = qa(full_p, end - start, mask, qa_items, work, cfg, final_p, final_len, cuts)
    st["timings"] = {**st.get("timings", {}), "qa_s": round(time.time() - t0, 1)}
    held = bool(probs or plan["hold"])
    st["qa"] = {"problems": probs, "held": held, "at": datetime.now().isoformat(timespec="seconds")}
    save()
    bq = st["blurqa"]
    words = sum(1 for m in st["mutes"] if m["how"] == "word")
    lines = [f"{'HELD, do not post' if held else 'READY FOR A HUMAN CHECK'}  ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"replay.mp4       {final_p}  ({final_len / 60:.1f} min)",
             f"replay-full.mp4  {full_p}  (privacy edits, untrimmed)",
             f"blur sheets      {bq['dir']}  ({bq['events']} blur moment(s) on {bq['sheets']} sheet(s))", "",
             "Privacy:",
             f"  faces: {len(lab['full_spans'])} whole-frame blur span(s), {len(lab['tile_spans'])} speaker-tile span(s); "
             f"{len(lab['guests_seen'])} attendee label(s) read, {lab.get('unreadable_tile_samples', 0)} unreadable tile sample(s) blurred",
             f"  screen: {len(rects)} blur box(es) from {len(qa_items)} item(s); {len(whole)} whole-picture range(s)",
             f"  mutes: {len(st['mutes'])} ({sum(m['end'] - m['start'] for m in st['mutes']):.0f}s), {words} on the spoken word, "
             f"{len(st['mutes']) - words} whole line(s)",
             f"  trims: {len(cuts)} cut(s), {(end - start - final_len) / 60:.1f} min out", ""]
    if plan["hold"]:
        lines.append(f"plan.json holds it: {plan['hold_reason']}")
    lines += [f"QA problem: {p}" for p in probs] or ["QA: all automatic checks passed."]
    lines += ["", "Before anyone posts it, a person must: open every blur sheet, watch the first minute, spot-check",
              "the mutes and the joins, and skim the shared screen for anything the boxes missed."]
    (work / "qa.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    log(f"build took {time.time() - t_all:.0f}s")
    return 1 if held else 0


# ---- chapters + FAQ ----------------------------------------------------------------

def _final(work: Path, cfg: dict):
    cues = load_cues(work)
    plan = load_plan(work, cues, cfg["duration_s"])
    tr = load_trims(work, cues, plan, cfg)
    cuts = replay_cuts(tr, plan)
    fc = X.final_cues(cues, plan["start"], plan["end"], cuts, T.replay_to_final)
    return cues, plan, fc, T.trimmed_length(cuts, plan["end"] - plan["start"])


def _names(work: Path, cfg: dict, cues: list[dict], plan: dict, chat: list[dict]) -> set:
    st = load_state(work)
    extra = [m["words"] for m in plan["mutes"] if m["kind"] == "name"]
    extra += list(((st.get("labels") or {}).get("guests_seen") or {}).keys())
    return X.attendee_names(chat, cues, cfg["hosts"], cfg.get("team_words", []), extra)


def _chat(work: Path) -> list[dict]:
    p = work / "chat.txt"
    return X.parse_chat(p.read_text(errors="replace")) if p.exists() else []


def cmd_chapters(a) -> int:
    work = Path(a.work).expanduser().resolve()
    cfg = load_cfg(work)
    cues, plan, fc, final_len = _final(work, cfg)
    if not a.apply:
        rows = ["# T<id> | time in replay.mp4 | speaker | text   (lines that survive the trims)"]
        rows += [f"T{c['id']} | {X.hms(c['f'])} | {c['speaker'] or '-'} | {c['text']}" for c in fc]
        (work / "replay-lines.txt").write_text("\n".join(rows) + "\n")
        print(f"{work / 'replay-lines.txt'}: {len(fc)} lines, replay {final_len / 60:.1f} min. "
              f"Write chapters.json with line ids (the number after T), then `chapters {work} --apply`.")
        return 0
    p = work / "chapters.json"
    if not p.exists():
        raise Stop(2, "no chapters.json yet")
    ch, errors, notes = X.check_chapters(jload(p), fc, final_len, _names(work, cfg, cues, plan, _chat(work)))
    if errors:
        raise Stop(2, "chapters.json needs fixing:\n  - " + "\n  - ".join(errors))
    (work / "chapters.md").write_text(X.chapters_md(ch, final_len))
    for n in notes:
        print(f"note: {n}")
    print(f"{work / 'chapters.md'}: {len(ch)} chapters\n" + "\n".join(f"  {X.hms(c['t'])} {c['title']}" for c in ch))
    return 0


def cmd_faq_check(a) -> int:
    work = Path(a.work).expanduser().resolve()
    cfg = load_cfg(work)
    chat = _chat(work)
    if not chat:
        raise Stop(2, "no chat.txt in the workdir (pass --chat to init), so no FAQ")
    cues, plan, fc, _ = _final(work, cfg)
    p = work / "faq.json"
    if not p.exists():
        raise Stop(2, "no faq.json yet")
    faq, dropped = X.check_faq(jload(p), chat, fc, _names(work, cfg, cues, plan, chat), cfg["hosts"], cfg.get("team_words", []))
    (work / "faq.md").write_text(X.faq_md(faq))
    (work / "faq.html").write_text(X.faq_html(faq))
    print(f"{work / 'faq.md'} + faq.html: {len(faq['links'])} link(s), {len(faq['questions'])} question(s)")
    for d in dropped:
        print(f"DROPPED: {d}")
    return 2 if dropped else 0


# ---- doctor + status ------------------------------------------------------------------

def cmd_doctor(a) -> int:
    rows = PC.tool_report()
    bad = [r for r in rows if not r[1]]
    for what, ok, fix in rows:
        print(f"  {'ok     ' if ok else 'MISSING'}  {what}" + ("" if ok else f"\n           fix: {fix}"))
    if not bad:
        try:   # a real read, not just "the binary exists"
            from PIL import Image, ImageDraw, ImageFont
            tmp = PC.CACHE / "doctor.png"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            im = Image.new("RGB", (900, 160), "white")
            try:
                font = ImageFont.load_default(size=72)
            except TypeError:
                font = ImageFont.load_default()
            ImageDraw.Draw(im).text((20, 30), "Hello 2468", fill="black", font=font)
            im.save(tmp)
            got = PC.ocr([tmp]).get(str(tmp), "")
            print(f"  OCR test read: {got!r}" + ("" if "2468" in got else "  (expected 'Hello 2468': check the OCR install)"))
        except Exception as e:  # noqa: BLE001
            print(f"  OCR test failed: {e}")
            return 1
    print("All set." if not bad else f"{len(bad)} missing. The build refuses to run until they are installed.")
    return 1 if bad else 0


def cmd_status(a) -> int:
    work = Path(a.work).expanduser().resolve()
    st = load_state(work)
    have = [f for f in ("transcript.txt", "plan.json", "trims.json", "screen.json", "replay-full.mp4", "replay.mp4",
                        "qa.txt", "chapters.json", "chapters.md", "faq.json", "faq.md") if (work / f).exists()]
    print(f"{work}\n  files: {', '.join(have)}")
    if st.get("qa"):
        print(f"  last QA: {'HELD' if st['qa']['held'] else 'passed'} at {st['qa']['at']}; problems: {st['qa']['problems'] or 'none'}")
    if st.get("timings"):
        print(f"  timings: {st['timings']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="replay.py", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    p = sub.add_parser("init")
    p.add_argument("--video", required=True)
    p.add_argument("--vtt")
    p.add_argument("--chat")
    p.add_argument("--hosts", required=True, help='comma separated, e.g. "Alex,Jordan Rivera"')
    p.add_argument("--team-words", help="comma separated words that mark team members in the chat")
    p.add_argument("--out", required=True)
    p.add_argument("--force", action="store_true")
    for name in ("plan-check", "status", "faq-check"):
        sub.add_parser(name).add_argument("work")
    p = sub.add_parser("trim")
    p.add_argument("work")
    p.add_argument("--hand", help="JSON of hand-picked cuts in replay-full.mp4 seconds")
    p = sub.add_parser("build")
    p.add_argument("work")
    p.add_argument("--no-screen-review", action="store_true")
    p = sub.add_parser("chapters")
    p.add_argument("work")
    p.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    fn = {"doctor": cmd_doctor, "init": cmd_init, "plan-check": cmd_plan_check, "trim": cmd_trim, "build": cmd_build,
          "chapters": cmd_chapters, "faq-check": cmd_faq_check, "status": cmd_status}[a.cmd]
    try:
        return fn(a)
    except Stop as e:
        print(str(e), file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
