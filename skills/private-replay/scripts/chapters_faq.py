"""Chapters and the live-chat FAQ. Claude picks chapter lines and writes the FAQ. This module checks
that work and renders it:

  chapters   chapters.json names transcript LINES (ids from replay-lines.txt). The TIMES come from
             code (line start -> its time in the trimmed replay.mp4), never from the model. First
             chapter = 0:00, starts at least 60 s apart, nothing in the last 30 s
  faq        faq.json links + questions. Every link must have been posted verbatim in the chat by a
             host or team member. Every answer must point at real chat (C<n>) or transcript (T<n>)
             lines. No attendee name may appear anywhere
Pure functions, unit-tested in tests/test_chapters_faq.py.
"""
from __future__ import annotations

import html as _html
import re

import privacy_core as PC


def clean(s: str) -> str:
    """Plain copy: no dashes used as punctuation, single spaces."""
    s = re.sub(r"\s*[—–]\s*", ", ", str(s).strip())
    s = re.sub(r"\s+-\s+", ", ", s)
    return re.sub(r"\s+", " ", s).strip()


def hms(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


# ---- chat ------------------------------------------------------------------------------

_OLD = re.compile(r"^(\d\d):(\d\d):(\d\d)\t(.+?):\t?(.*)$")                                 # 00:05:12<TAB>Name:<TAB>text
_NEW = re.compile(r"^(\d\d):(\d\d):(\d\d)\s+From\s+(.+?)\s+to\s+(?:.+?):\s*(.*)$")         # 00:05:12 From Name to Everyone:


def parse_chat(text: str) -> list[dict]:
    """A Zoom chat file (either of Zoom's two layouts) -> [{i, t, who, text}]. Continuation lines
    belong to the last message."""
    out = []
    for line in text.replace("\r", "").splitlines():
        m = _NEW.match(line) or _OLD.match(line)
        if m:
            h, mi, s, who, msg = m.groups()
            out.append({"t": int(h) * 3600 + int(mi) * 60 + int(s), "who": who.strip(), "text": msg.strip()})
        elif out and line.strip():
            out[-1]["text"] = (out[-1]["text"] + "\n" + line.strip()).strip()
    for i, c in enumerate(out):
        c["i"] = i
    return out


def is_team(who: str, hosts: list[str], team_words: list[str]) -> bool:
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", who)}
    return PC.is_host(who, hosts) or any(t.lower() in words for t in team_words if t)


# common words that are also first names, plus generic business words seen in display names
STOP = {"the", "and", "for", "you", "your", "with", "from", "that", "this", "what", "how", "why", "can", "not",
        "pro", "biz", "llc", "inc", "ltd", "co", "agency", "media", "digital", "marketing", "group", "studio",
        "solutions", "consulting", "zoom", "iphone", "ipad", "android", "galaxy", "user", "guest", "host",
        "business", "team", "help", "sales", "social", "video", "email", "ads", "leads", "manager", "one",
        "may", "will", "mark", "grant", "bill", "chase", "art", "hope", "joy", "sky", "max", "ray", "rich",
        "faith", "hunter", "summer", "page", "rose", "june", "april", "dawn", "say", "said", "everyone"}


def attendee_names(chat: list[dict], cues: list[dict], hosts: list[str], team_words: list[str],
                   extra: list[str] = ()) -> set:
    """Name words of everyone who isn't the team (chat senders, transcript speakers, attendee labels
    read off the video, names muted in plan.json), for the no-names check."""
    names = set()
    whos = {c["who"] for c in chat} | {c.get("speaker") or "" for c in cues}
    for who in whos:
        if not who or is_team(who, hosts, team_words):
            continue
        for w in re.findall(r"[A-Za-z][A-Za-z']+", who.split("|")[0]):
            if len(w) >= 3 and w.lower() not in STOP:
                names.add(w.lower())
    for e in extra:
        for w in re.findall(r"[A-Za-z][A-Za-z']+", e):
            if len(w) >= 3 and w.lower() not in STOP and not PC.is_host(w, hosts):
                names.add(w.lower())
    return names


def leaks(text: str, names: set) -> list[str]:
    return sorted({w for w in re.findall(r"[A-Za-z][A-Za-z']+", text) if w.lower() in names})


# ---- the lines that survive into replay.mp4 -----------------------------------------------

def final_cues(cues: list[dict], start: float, end: float, cuts, to_final) -> list[dict]:
    """Transcript lines that survive into replay.mp4, each with its time there ("f") and a new id."""
    out = []
    for c in cues:
        if not (start <= c["start"] < end):
            continue
        mid = (c["start"] + min(c["end"], end)) / 2 - start
        if to_final(mid, cuts) is None:       # most of the line was cut (a cut starts a hair after a line)
            continue
        f = to_final(c["start"] - start, cuts)
        out.append({**c, "f": f if f is not None else to_final(mid, cuts)})
    for i, c in enumerate(out):
        c["id"] = i
    return out


# ---- chapters ---------------------------------------------------------------------------

def check_chapters(data: dict, fc: list[dict], final_len: float, names: set) -> tuple[list[dict], list[str], list[str]]:
    """chapters.json -> (chapters [{t, title}], errors, notes). Errors mean: fix chapters.json."""
    errors, notes = [], []
    if not isinstance(data, dict) or not isinstance(data.get("chapters"), list):
        return [], ['chapters.json must be {"chapters": [{"line": <id>, "title": "..."}]}'], []
    by = {c["id"]: c for c in fc}
    ch = []
    for x in data["chapters"]:
        line, title = x.get("line"), clean(x.get("title", ""))
        if not isinstance(line, int) or line not in by:
            errors.append(f"chapter {x!r}: line {line!r} is not an id in replay-lines.txt")
            continue
        if not title:
            errors.append(f"chapter at line {line}: empty title")
            continue
        if len(title) > 80:
            errors.append(f"chapter at line {line}: title over 80 characters")
        bad = leaks(title, names)
        if bad:
            errors.append(f"chapter at line {line}: title has attendee name(s) {bad}")
        ch.append({"t": by[line]["f"], "title": title, "line": line})
    ch.sort(key=lambda c: c["t"])
    out = []
    for c in ch:
        if c["t"] >= final_len - 30 and out:
            notes.append(f"dropped '{c['title']}': in the last 30 s")
            continue
        if out and c["t"] - out[-1]["t"] < 60:
            notes.append(f"dropped '{c['title']}': under 60 s after '{out[-1]['title']}'")
            continue
        out.append(c)
    if not out and not errors:
        errors.append("no usable chapters")
    if out:
        out[0]["t"] = 0.0                   # the first chapter is the start of the video
    if 0 < len(out) < 3:
        notes.append(f"only {len(out)} chapter(s): YouTube needs at least 3 to show chapters")
    return out, errors, notes


def chapters_md(ch: list[dict], final_len: float) -> str:
    lines = [f"# Chapters ({round(final_len / 60)} min)", "",
             "Paste the list below into a YouTube description, or under the video wherever you post it.", ""]
    lines += [f"{hms(c['t'])} {c['title']}" for c in ch]
    return "\n".join(lines) + "\n"


# ---- FAQ ------------------------------------------------------------------------------

URL = re.compile(r"https?://\S+")


def check_faq(data: dict, chat: list[dict], fc: list[dict], names: set, hosts: list[str],
              team_words: list[str]) -> tuple[dict, list[str]]:
    """faq.json -> ({links, questions}, dropped). Anything that fails a check is dropped and listed."""
    if not isinstance(data, dict) or not isinstance(data.get("links", []), list) or not isinstance(data.get("questions", []), list):
        return {"links": [], "questions": []}, ['faq.json must be {"links": [...], "questions": [...]}']
    team_text = "\n".join(c["text"] for c in chat if is_team(c["who"], hosts, team_words))
    team_urls = {u.rstrip(".,);]") for u in URL.findall(team_text)}
    ids = {f"C{c['i']}" for c in chat} | {f"T{c['id']}" for c in fc}
    links, qs, dropped, seen = [], [], [], set()
    for l in data.get("links", []):
        u = str(l.get("url", "")).strip()
        label = clean(l.get("label", ""))
        if not u.startswith(("http://", "https://")):
            dropped.append(f"link {u[:60]!r}: not an http(s) link")
        elif u in seen:
            dropped.append(f"link {u[:60]}: duplicate")
        elif u not in team_urls:
            dropped.append(f"link {u[:60]}: not posted verbatim in the chat by a host or team member")
        elif "zoom.us" in u:
            dropped.append(f"link {u[:60]}: a meeting link")
        elif not label:
            dropped.append(f"link {u[:60]}: no label")
        elif leaks(label, names):
            dropped.append(f"link {u[:60]}: label has attendee name(s) {leaks(label, names)}")
        else:
            seen.add(u)
            links.append({"url": u, "label": label})
    for q in data.get("questions", []):
        qq, aa = clean(q.get("q", "")), clean(q.get("a", ""))
        refs = [r for r in q.get("refs", []) if r in ids]
        bad_refs = [r for r in q.get("refs", []) if r not in ids]
        bad = leaks(qq + " " + aa, names)
        if not qq or not aa:
            dropped.append(f"q {qq[:50]!r}: empty question or answer")
        elif bad_refs:
            dropped.append(f"q {qq[:50]!r}: refs {bad_refs} are not C/T ids")
        elif not refs:
            dropped.append(f"q {qq[:50]!r}: no refs to the chat or transcript")
        elif bad:
            dropped.append(f"q {qq[:50]!r}: has attendee name(s) {bad}")
        elif URL.search(aa) and not all(u.rstrip(".,);]") in team_urls for u in URL.findall(aa)):
            dropped.append(f"q {qq[:50]!r}: the answer has a link the team never posted")
        else:
            qs.append({"q": qq, "a": aa, "refs": refs})
    if len(qs) > 15:
        dropped.append(f"{len(qs) - 15} question(s) over the limit of 15")
        qs = qs[:15]
    return {"links": links, "questions": qs}, dropped


def faq_md(faq: dict) -> str:
    out = ["# From the live chat", ""]
    if faq["links"]:
        out += ["## Links we shared", ""] + [f"- [{l['label']}]({l['url']})" for l in faq["links"]] + [""]
    if faq["questions"]:
        out += ["## Questions answered", ""]
        for q in faq["questions"]:
            out += [f"**{q['q']}**", "", q["a"], ""]
    return "\n".join(out)


def faq_html(faq: dict) -> str:
    e = lambda s: _html.escape(s, quote=True)   # noqa: E731
    h = ['<div class="live-chat-faq">', "<h3>From the live chat</h3>"]
    if faq["links"]:
        h.append("<p><strong>Links we shared</strong></p><ul>")
        h += [f'<li><a href="{e(l["url"])}" target="_blank" rel="noopener noreferrer nofollow">{e(l["label"])}</a></li>'
              for l in faq["links"]]
        h.append("</ul>")
    if faq["questions"]:
        h.append("<p><strong>Questions answered</strong></p>")
        h += [f"<p><strong>{e(q['q'])}</strong> {e(q['a'])}</p>" for q in faq["questions"]]
    h.append("</div>")
    return "\n".join(h) + "\n"
