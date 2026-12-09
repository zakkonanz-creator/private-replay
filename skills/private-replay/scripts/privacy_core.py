"""The privacy mechanics for a call replay. No model calls: every judgment (what to mute, which screen
text is private, where to cut) comes from JSON files that Claude writes and replay.py validates.

  tools      what this needs on the machine; a missing tool stops the build (fail closed)
  ocr        macOS Vision (ocr.swift, compiled on first use) or RapidOCR on Linux (ocr_rapid.py)
  transcript VTT parsing, and a local whisper transcript when there is no VTT
  geometry   find the recording's real picture and encode it crop -> scale (aspect kept) ->
             letterbox to 1920x1080. Never squished
  labels     read Zoom's name labels at 2 fps and blur only attendees: their camera filling the frame
             = whole frame, their face in the speaker tile = just the tile. Hosts are never blurred.
             A tile that shows but can't be read for 2 s is blurred (fail closed)
  screen     OCR the shared screen every few seconds. Small boxes only, for emails, phone numbers,
             keys, secret links and anything flagged in screen.json. Never a whole-screen fallback
  mutes      tighten each name mute from the caption line to the spoken word(s) with local whisper
             word timestamps. The whole line stays muted when the word can't be found
  encode     the ffmpeg filter graph for the blur boxes, whole-frame blur and mutes
  blurqa     sheets of every blur moment: original frame with the box outlined | final frame
  checks     squish and "opens with sound" checks used by QA

Coordinates: SOURCE px = the recording; OUT px = the 1920x1080 encode (what every blur box uses).
Pure helpers are unit-tested in tests/.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OW, OH = 1920, 1080
STEP = 0.5                      # name-label samples: 2 per second
CACHE = Path(os.environ.get("PRIVATE_REPLAY_CACHE", "~/.cache/private-replay")).expanduser()
DEFAULT_MODEL = "~/.cache/whisper.cpp/ggml-small.en.bin"


def whisper_model(cfg: dict | None = None) -> Path:
    m = os.environ.get("PRIVATE_REPLAY_WHISPER_MODEL") or (cfg or {}).get("whisper_model") or DEFAULT_MODEL
    return Path(m).expanduser()


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], **kw)


# ---- tools ---------------------------------------------------------------

def _rapidocr_module() -> str | None:
    for mod in ("rapidocr", "rapidocr_onnxruntime"):
        r = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True)
        if r.returncode == 0:
            return mod
    return None


def _pywhispercpp() -> bool:
    try:
        import pywhispercpp.model  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def tool_report(cfg: dict | None = None) -> list[tuple[str, bool, str]]:
    """[(what, ok, how to fix)] for everything the privacy steps need."""
    mac = sys.platform == "darwin"
    rows = []
    for b in ("ffmpeg", "ffprobe"):
        rows.append((b, bool(shutil.which(b)), "brew install ffmpeg" if mac else "sudo apt install ffmpeg"))
    for mod, pkg in (("PIL", "pillow"), ("numpy", "numpy")):
        try:
            __import__(mod)
            ok = True
        except ImportError:
            ok = False
        rows.append((f"python module {mod}", ok, f"python3 -m pip install --user {pkg}"))
    if mac:
        ok, why = True, ""
        try:
            ensure_ocr()
        except Exception as e:  # noqa: BLE001
            ok, why = False, str(e)[:200]
        rows.append(("OCR: macOS Vision helper (swiftc)" + (f" [{why}]" if why else ""), ok, "xcode-select --install"))
    else:
        rows.append(("OCR: python module rapidocr", bool(_rapidocr_module()),
                     "python3 -m pip install --user rapidocr onnxruntime"))
    has_cli = bool(shutil.which("whisper-cli"))
    rows.append(("whisper: whisper-cli on PATH or python module pywhispercpp", has_cli or _pywhispercpp(),
                 "brew install whisper-cpp" if mac else "python3 -m pip install --user pywhispercpp"))
    m = whisper_model(cfg)
    rows.append((f"whisper model {m}", m.exists(),
                 f"mkdir -p {m.parent} && curl -L -o {m} https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{m.name}"))
    return rows


def missing_tools(cfg: dict | None = None) -> list[str]:
    return [what for what, ok, _ in tool_report(cfg) if not ok]


# ---- OCR -----------------------------------------------------------------

def ensure_ocr() -> Path:
    """Compile ocr.swift once into the cache folder (rebuilt when the source is newer)."""
    out = CACHE / "bin" / "ocr"
    src = HERE / "ocr.swift"
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    if not shutil.which("swiftc"):
        raise RuntimeError("swiftc not found")
    out.parent.mkdir(parents=True, exist_ok=True)
    tries = [[]]
    sdks = Path("/Library/Developer/CommandLineTools/SDKs")
    if sdks.exists():   # a newer default SDK than the compiler can read is common: try each SDK, newest first
        tries += [["-sdk", str(p)] for p in sorted(sdks.glob("MacOSX[0-9]*.sdk"), reverse=True)]
    err = ""
    for extra in tries:
        r = run(["swiftc", *extra, "-O", "-swift-version", "5", src, "-o", out], capture_output=True, text=True)
        if r.returncode == 0:
            return out
        err = (r.stderr or r.stdout)[-300:]
    raise RuntimeError(f"could not compile ocr.swift: {err}")


def ocr(paths: list[Path], boxes: dict | None = None, *, fast: bool = False, workers: int = 4) -> dict[str, str]:
    """path -> text (+ path -> [[text, x, y, w, h]] normalised, origin bottom-left, in `boxes`).
    `fast` = small crops (labels, QA crops): RapidOCR without upscaling. Vision ignores it."""
    out: dict[str, str] = {}
    if not paths:
        return out
    if sys.platform == "darwin":
        cmd = [str(ensure_ocr())]
    else:
        cmd = [sys.executable, str(HERE / "ocr_rapid.py")] + (["--fast"] if fast else [])
    batches = [paths[i:i + 200] for i in range(0, len(paths), 200)]

    def one(b):
        r = run([*cmd, *b], capture_output=True, text=True, check=True)
        t, bx = {}, {}
        for line in r.stdout.splitlines():
            row = json.loads(line)
            t[row["path"]] = row["text"]
            bx[row["path"]] = row.get("boxes", [])
        return t, bx
    with ThreadPoolExecutor(max(1, min(workers, len(batches)))) as ex:
        for t, bx in ex.map(one, batches):
            out.update(t)
            if boxes is not None:
                boxes.update(bx)
    return out


# ---- transcript ----------------------------------------------------------

def _secs(ts: str) -> float:
    parts = ts.replace(",", ".").split(":")
    t = 0.0
    for p in parts:
        t = t * 60 + float(p)
    return t


_SPEAKER = re.compile(r"^[^.!?:]{1,40}$")


def parse_vtt(text: str) -> list[dict]:
    """[{start, end, speaker, text}]. Zoom's audio transcript puts "Name: text" on every cue. Closed
    captions and whisper output have no speakers, so a colon there is just part of a sentence: speakers
    are only read when most cues have one."""
    raw = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        lines = block.strip().splitlines()
        arrow = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if arrow is None or arrow + 1 >= len(lines):
            continue
        a, b = [x.strip().split()[0] for x in lines[arrow].split("-->")]
        body = " ".join(l.strip() for l in lines[arrow + 1:]).strip()
        if body:
            raw.append((_secs(a), _secs(b), body))

    def split(body):
        speaker, sep, said = body.partition(": ")
        if sep and said.strip() and _SPEAKER.match(speaker) and len(speaker.split()) <= 6:
            return speaker.strip(), said.strip()
        return None
    with_speaker = sum(1 for *_, body in raw if split(body))
    speakers = bool(raw) and with_speaker >= 0.8 * len(raw)
    cues = []
    for a, b, body in raw:
        sp = split(body) if speakers else None
        cues.append({"start": a, "end": b, "speaker": sp[0] if sp else "", "text": sp[1] if sp else body})
    return cues


def vtt_ts(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"


def write_vtt(cues: list[dict], dest: Path) -> None:
    rows = ["WEBVTT", ""]
    for c in cues:
        rows += [f"{vtt_ts(c['start'])} --> {vtt_ts(c['end'])}",
                 (f"{c['speaker']}: " if c.get("speaker") else "") + c["text"], ""]
    dest.write_text("\n".join(rows))


def transcribe(src: Path, dest: Path, cfg: dict, work: Path) -> list[dict]:
    """Local whisper transcript of the whole recording -> dest (VTT). Slow on a long call."""
    wav = work / "audio-16k.wav"
    run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav], check=True)
    lang = cfg.get("language", "en")
    try:
        if shutil.which("whisper-cli"):
            base = work / "whisper"
            run(["whisper-cli", "-m", whisper_model(cfg), "-f", wav, "-l", lang, "-ovtt", "-of", base, "-np"],
                capture_output=True, check=True)
            cues = parse_vtt(Path(str(base) + ".vtt").read_text(errors="replace"))
            Path(str(base) + ".vtt").unlink()
        else:
            from pywhispercpp.model import Model
            m = Model(str(whisper_model(cfg)), print_progress=False, print_realtime=False,
                      n_threads=min(8, os.cpu_count() or 4))
            cues = [{"start": s.t0 / 100, "end": s.t1 / 100, "speaker": "", "text": s.text.strip()}
                    for s in m.transcribe(str(wav), language=lang) if s.text.strip()]
    finally:
        wav.unlink(missing_ok=True)
    write_vtt(cues, dest)
    return cues


# ---- geometry ------------------------------------------------------------

def probe_size(src: Path) -> tuple[int, int]:
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
             "-of", "csv=p=0", src], capture_output=True, text=True, check=True)
    w, h = r.stdout.strip().split(",")[:2]
    return int(w), int(h)


def duration(p: Path) -> float:
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p],
                     capture_output=True, text=True, check=True).stdout.strip())


def content_box(colmax, rowmax, thresh: float = 24) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) inclusive of the columns/rows that ever show picture (max brightness over
    the sampled frames > thresh). Falls back to the whole frame if nothing is found."""
    import numpy as np
    cols = np.where(np.asarray(colmax) > thresh)[0]
    rows = np.where(np.asarray(rowmax) > thresh)[0]
    if not len(cols) or not len(rows):
        return 0, 0, len(colmax) - 1, len(rowmax) - 1
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


DEFAULT_CORNER_TILE = [1605, 0, 315, 180]


def layout(src_w: int, src_h: int, box: tuple[int, int, int, int], corner_tile: list | None = None) -> dict:
    """The encode geometry for a content box. A Zoom speaker + shared-screen recording is either a 16:9
    main area with the active-speaker tile in a column to its right, or a 16:9 frame with the tile
    overlaid in a corner (`corner_tile`, in 1920x1080 coords, default top-right)."""
    x0, y0, x1, y1 = box
    x0 -= x0 % 2
    y0 -= y0 % 2
    cw, ch = x1 + 1 - x0, y1 + 1 - y0
    cw -= cw % 2
    ch -= ch % 2
    s = min(OW / cw, OH / ch)
    sw, sh = int(round(cw * s / 2) * 2), int(round(ch * s / 2) * 2)
    sw, sh = min(sw, OW), min(sh, OH)
    padx, pady = (OW - sw) // 2, (OH - sh) // 2
    main_w = int(round(ch * 16 / 9))
    col_w = cw - main_w
    if cw / ch > 16 / 9 * 1.05 and 0.08 * main_w <= col_w <= 0.35 * main_w:
        lay = "column"
        main = [x0, y0, main_w, ch]
        tile = [x0 + main_w, y0, col_w, int(round(col_w * 9 / 16))]
    else:
        lay = "overlay"
        main = [x0, y0, cw, ch]
        tx, ty, tw, th = corner_tile or DEFAULT_CORNER_TILE
        tile = [x0 + int(tx * cw / OW), y0 + int(ty * ch / OH), int(tw * cw / OW), int(th * ch / OH)]
    return {"src": [src_w, src_h], "crop": [cw, ch, x0, y0], "scale": [sw, sh], "pad": pady, "padx": padx,
            "main": main, "tile": tile, "layout": lay}


def detect_geometry(src: Path, start: float, end: float, corner_tile: list | None = None, n: int = 48) -> dict:
    """Sample `n` frames across the cut, find the picture's bounding box, return layout()."""
    import numpy as np
    w, h = probe_size(src)
    colmax, rowmax = np.zeros(w), np.zeros(h)
    for i in range(n):
        t = start + (end - start) * (i + 0.5) / n
        r = run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", src, "-frames:v", "1",
                 "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True)
        if len(r.stdout) < w * h:
            continue
        a = np.frombuffer(r.stdout[:w * h], dtype=np.uint8).reshape(h, w).astype("float32")
        colmax = np.maximum(colmax, np.percentile(a, 99.5, axis=0))
        rowmax = np.maximum(rowmax, np.percentile(a, 99.5, axis=1))
    return layout(w, h, content_box(colmax, rowmax), corner_tile)


def geom_filter(g: dict) -> str:
    """ffmpeg filter for SOURCE -> the 1920x1080 OUT frame: crop, scale with the aspect kept, letterbox."""
    cw, ch, cx, cy = g["crop"]
    sw, sh = g["scale"]
    return f"crop={cw}:{ch}:{cx}:{cy},scale={sw}:{sh},pad={OW}:{OH}:{g.get('padx', 0)}:{g['pad']}:black,setsar=1"


def to_out(g: dict, x: float, y: float, w: float, h: float, margin: int = 0) -> list[int]:
    """SOURCE rect -> OUT rect (ints, clamped, even), with `margin` px added each side."""
    cw, ch, cx, cy = g["crop"]
    sx, sy = g["scale"][0] / cw, g["scale"][1] / ch
    ox0 = (x - cx) * sx + g.get("padx", 0) - margin
    oy0 = (y - cy) * sy + g["pad"] - margin
    ox1 = (x + w - cx) * sx + g.get("padx", 0) + margin
    oy1 = (y + h - cy) * sy + g["pad"] + margin
    ox0, oy0 = max(0, int(ox0)) // 2 * 2, max(0, int(oy0)) // 2 * 2
    ox1, oy1 = min(OW, int(ox1 + 1.999)), min(OH, int(oy1 + 1.999))
    return [ox0, oy0, (ox1 - ox0) // 2 * 2, (oy1 - oy0) // 2 * 2]


def rect_key(r: list[int]) -> str:
    return ",".join(str(int(v)) for v in r)


def main_out(g: dict) -> list[int]:
    return to_out(g, *g["main"])


def tile_out(g: dict) -> list[int] | None:
    return to_out(g, *g["tile"], margin=2) if g.get("tile") else None


def label_crops(g: dict) -> dict[str, list[int]]:
    """SOURCE crops [x, y, w, h] of Zoom's name labels: L = main video bottom-left, C = the centred
    camera-off name card, T = the speaker tile's label. Derived from the geometry."""
    mx, my, mw, mh = g["main"]
    lh = max(24, int(round(mh * 0.040)))
    out = {"L": [mx, my + mh - lh, int(round(mw * 0.25)), lh]}
    cw, chh = int(round(mw * 0.47)), int(round(mh * 0.15))
    out["C"] = [mx + (mw - cw) // 2, my + (mh - chh) // 2, cw, chh]
    if g.get("tile"):
        tx, ty, tw, th = g["tile"]
        tl = max(16, int(round(th * 0.18)))
        out["T"] = [tx, ty + th - tl, tw, tl]
    return {k: [int(v) for v in r] for k, r in out.items()}


# ---- labels: is this a Zoom name label, and whose? -------------------------

def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z]+", s.lower())


def _word_match(t: str, p: str) -> bool:
    """OCR wobble: short host words (3-4 letters) must match exactly, longer ones may be a bit off."""
    if t == p:
        return True
    return len(p) >= 5 and len(t) >= 4 and (p.startswith(t) or t.startswith(p[:5])
                                             or difflib.SequenceMatcher(None, t, p).ratio() >= 0.86)


def is_host(text: str, hosts: list[str]) -> bool:
    """True if the text reads like one of the hosts' labels. Each host entry is a name or a single
    word ("Alex", "Rivera", "Alex Rivera"); every word of the entry (3+ letters) must be found, with
    a little OCR tolerance ("Alex | Acme *", "Jordan Rivra")."""
    toks = _tokens(text)
    if not toks:
        return False
    for h in hosts:
        words = [w for w in _tokens(h) if len(w) >= 3]
        if words and all(any(_word_match(t, w) for t in toks) for w in words):
            return True
    return False


def label_text(boxes: list, crop_w_src: int, crop_h_src: int, gray, edge_px: float, kind: str) -> str:
    """The Zoom name label in one crop, or "" if the crop holds something else (share text, a video
    player, a slide). A Zoom label is white text on a dark box flush with the video's left edge (main,
    tile). A camera-off card is white text on black, centred. `gray` = the crop image (numpy, as OCR'd)."""
    import numpy as np
    if not boxes:
        return ""
    H, W = gray.shape
    if kind == "C":
        if float(gray.mean()) >= 45:
            return ""
        rows = boxes
        cx = min(b[1] for b in rows) + (max(b[1] + b[3] for b in rows) - min(b[1] for b in rows)) / 2
        if len(rows) > 2 or abs(cx - 0.5) > 0.12:
            return ""
    else:
        first = min(boxes, key=lambda b: b[1])
        if first[1] * crop_w_src > edge_px:
            return ""
        yc = first[2] + first[4] / 2
        rows = [b for b in boxes if abs((b[2] + b[4] / 2) - yc) < max(first[4], 0.05) * 0.6]
    x0 = min(b[1] for b in rows)
    x1 = max(b[1] + b[3] for b in rows)
    y0 = min(1 - b[2] - b[4] for b in rows)
    y1 = max(1 - b[2] for b in rows)
    reg = gray[max(0, int(y0 * H)):max(int(y0 * H) + 1, int(y1 * H)), max(0, int(x0 * W)):max(int(x0 * W) + 1, int(x1 * W))]
    if reg.size == 0 or float(np.percentile(reg, 99)) < 225 or float(np.median(reg)) > (90 if kind == "C" else 150):
        return ""
    text = " ".join(b[0] for b in sorted(rows, key=lambda b: b[1])).strip()
    # a display name is short ("Sam | Acme Co", "K Morgan"). A sentence on a dark slide is not,
    # however label-like it looks
    if len(re.findall(r"[A-Za-z]", text)) < 2 or len(text) > 40 or len(re.findall(r"[A-Za-z0-9']+", text)) > 5:
        return ""
    return text


def norm_name(text: str, org: frozenset | set = frozenset()) -> str:
    """'Sam | Acme Co' -> 'sam acme co' (a company half is kept: it is part of who they are, unless
    it is one of the `org` words, such as the host team's own company name)."""
    return " ".join(t for t in _tokens(text) if t not in org)


def classify(texts: list[str], hosts: list[str], min_count: int = 2, org: frozenset | set = frozenset()) -> dict[str, str]:
    """label text -> 'P' (host) / 'A' (attendee) / 'U' (unsure). A text that reads like a host
    label seen this session (OCR wobble) is P. An attendee name must be seen at least `min_count`
    times (any crop) so one OCR glitch can't start a blur."""
    from collections import Counter
    cnt = Counter(norm_name(t, org) for t in texts if t)
    hosts_seen = [n for n, c in cnt.items() if c >= 3 and is_host(n, hosts)]
    out = {}
    for t in set(texts):
        if not t:
            out[t] = "U"
            continue
        n = norm_name(t, org)
        if is_host(t, hosts) or any(difflib.SequenceMatcher(None, n, p).ratio() >= 0.75 for p in hosts_seen):
            out[t] = "P"
        elif n and cnt[n] >= min_count:
            out[t] = "A"
        else:
            out[t] = "U"
    return out


def build_spans(states: list[str], dur: float, step: float = STEP, max_gap: int = 4,
                pad: float = 0.25, pad_unknown: float = 0.5) -> list[list[float]]:
    """Blur spans (seconds) from per-sample states ('A' attendee, 'P' host, 'U' unknown), sample i
    at i*step. Runs of A. A gap of only U up to `max_gap` samples between two A runs is bridged. A
    span never covers a P sample. Padded `pad` each side, plus `pad_unknown` into a U neighbour."""
    n = len(states)
    out: list[list[float]] = []
    i = 0
    while i < n:
        if states[i] != "A":
            i += 1
            continue
        j = i
        while True:
            k = j + 1
            while k < n and states[k] == "A":
                k += 1
            g = k
            while g < n and states[g] == "U" and g - k < max_gap:
                g += 1
            if g < n and states[g] == "A" and g > k:
                j = g
                continue
            j = k - 1
            break
        a, b = i * step - pad, j * step + pad
        if i > 0 and states[i - 1] == "U":
            a -= pad_unknown
        if j + 1 < n and states[j + 1] == "U":
            b += pad_unknown
        if i > 0 and states[i - 1] == "P":       # never reach into a host sample
            a = max(a, (i - 1) * step + 0.01)
        if j + 1 < n and states[j + 1] == "P":
            b = min(b, (j + 1) * step - 0.01)
        a, b = max(0.0, a), min(dur, b)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], round(b, 2))
        else:
            out.append([round(a, 2), round(b, 2)])
        i = j + 1
    return out


def promote_unreadable(states: list[str], min_run: int = 4) -> list[str]:
    """Tile states: 'X' = a tile is showing but its label can't be read. A run of X at least `min_run`
    samples long counts as an attendee (fail closed for a small box). Shorter runs (speaker
    switching) are unknown."""
    out = list(states)
    i = 0
    while i < len(out):
        if out[i] != "X":
            i += 1
            continue
        j = i
        while j < len(out) and out[j] == "X":
            j += 1
        for k in range(i, j):
            out[k] = "A" if j - i >= min_run else "U"
        i = j
    return out


def label_scan(src: Path, start: float, end: float, g: dict, hosts: list[str], work: Path,
               org: frozenset | set = frozenset(), log=print, parts: int = 6) -> dict:
    """Read the name labels every STEP s across [start, end] -> whole-frame spans + tile spans (cut
    seconds) and what was read. Per-sample readings go to work/labels.json for checking."""
    import numpy as np
    from PIL import Image
    crops = label_crops(g)
    dur = end - start
    n = int(dur / STEP)
    d = work / "label-frames"
    d.mkdir(parents=True, exist_ok=True)
    edge = max(8.0, g["main"][3] * 0.01)
    scale = {"L": 2, "T": 3, "C": 1}

    def part(pi: int) -> list[dict]:
        i0, i1 = pi * n // parts, (pi + 1) * n // parts
        if i1 <= i0:
            return []
        pd = d / f"p{pi}"
        if pd.exists():
            shutil.rmtree(pd)
        pd.mkdir()
        fc, outs = [f"[0:v]fps={1 / STEP:g},split={len(crops)}" + "".join(f"[s{k}]" for k in crops)], []
        for k, (x, y, w, h) in crops.items():
            fc.append(f"[s{k}]crop={w}:{h}:{x}:{y},scale={w * scale[k]}:{h * scale[k]}[o{k}]")
            outs += ["-map", f"[o{k}]", str(pd / f"{k}_%06d.png")]
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start + i0 * STEP:.3f}", "-t", f"{(i1 - i0) * STEP:.3f}",
             "-i", src, "-filter_complex", ";".join(fc), *outs], check=True)
        rows = []
        for i in range(i0, i1):
            r = {"i": i}
            for k in crops:
                p = pd / f"{k}_{i - i0 + 1:06d}.png"
                if p.exists():
                    r[k] = p
            rows.append(r)
        to_read, grays = [], {}
        for r in rows:
            for k in crops:
                p = r.get(k)
                if not p:
                    continue
                a = np.asarray(Image.open(p).convert("L"), dtype="float32")
                grays[str(p)] = a
                if k == "T":
                    r["tile_on"] = float(a.mean()) >= 15
                if k == "C" and float(a.mean()) >= 45:
                    continue      # the camera-off card only shows on a dark frame
                to_read.append(p)
        bx: dict = {}
        ocr(to_read, bx, fast=True, workers=2)
        res = []
        for r in rows:
            o = {"i": r["i"], "tile_on": r.get("tile_on", False)}
            for k in crops:
                p = r.get(k)
                if not p or str(p) not in bx:
                    o[k] = ""
                    continue
                o[k] = label_text(bx[str(p)], crops[k][2], crops[k][3], grays[str(p)], edge, k)
            res.append(o)
        shutil.rmtree(pd, ignore_errors=True)
        return res

    log(f"  labels: {n} samples ({STEP:g} s) in {parts} parts")
    samples: list[dict] = []
    with ThreadPoolExecutor(min(parts, 3)) as ex:
        for res in ex.map(part, range(parts)):
            samples += res
    samples.sort(key=lambda s: s["i"])
    shutil.rmtree(d, ignore_errors=True)
    res = spans_from_samples(samples, list(crops), hosts, dur, org)
    (work / "labels.json").write_text(json.dumps({"step": STEP, "crops": crops, "classes": res.pop("_classes"),
                                                  "samples": samples}, separators=(",", ":")))
    return res


def spans_from_samples(samples: list[dict], kinds: list[str], hosts: list[str], dur: float,
                       org: frozenset | set = frozenset()) -> dict:
    """Per-sample label readings ({"L","C","T": label text or "", "tile_on"}) -> blur spans + counts."""
    from collections import Counter
    texts = [s.get(k, "") for s in samples for k in kinds]
    cls = classify(texts, hosts, org=org)

    def main_state(s):
        st = [cls.get(s.get("L", ""), "U"), cls.get(s.get("C", ""), "U")]
        return "P" if "P" in st else ("A" if "A" in st else "U")

    def tile_state(s):
        c = cls.get(s.get("T", ""), "U")
        if c == "U" and s.get("tile_on") and not s.get("T"):
            return "X"
        return c
    raw_tile = [tile_state(s) for s in samples] if "T" in kinds else []
    tile_states = promote_unreadable(raw_tile)
    full = build_spans([main_state(s) for s in samples], dur)
    tile = build_spans(tile_states, dur) if tile_states else []
    seen = Counter(t for t in texts if t)
    guests = Counter(norm_name(t, org) for t in texts if t and cls.get(t) == "A")
    return {"full_spans": full, "tile_spans": tile,
            "names_seen": dict(seen.most_common(25)), "guests_seen": dict(guests.most_common()),
            "samples": len(samples),
            "unreadable_tile_samples": sum(1 for r, t in zip(raw_tile, tile_states) if r == "X" and t == "A"),
            "_classes": cls}


NAME = re.compile(r"^[A-Za-z][A-Za-z .'\-]{1,40}$")


def guests_in(text: str, hosts: list[str], org: frozenset | set = frozenset()) -> list[str]:
    """Name-like pieces of an OCR result that aren't hosts (used by QA on a blurred tile)."""
    out = []
    for seg in (t.strip(" |,.\\/()") for t in text.split("|")):
        if not seg or seg.lower() in org:
            continue
        if NAME.match(seg) and len(seg.split()) <= 4 and not is_host(seg, hosts):
            out.append(seg)
    return out


# ---- the shared screen ---------------------------------------------------

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(?:\+?\d[\s().-]?){10,14}|\+?\d{0,3}[\s.-]?\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}")
KEY = re.compile(r"\b(?:sk|pk|rk|pit|ghp|gho|github_pat|glpat|xox[abpr])[-_][A-Za-z0-9_-]{12,}"
                 r"|\beyJ[A-Za-z0-9_-]{20,}"                     # a JWT
                 r"|\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{30,}")
SECRET_LINK = re.compile(r"[?&#](?:key|sk|token|access_token|auth|sig|signature|sharekey|share_key|password|pwd|code|secret|invite)=[^&\s]{6,}", re.I)
PASSWORD = re.compile(r"(?i)\b(?:password|passcode|passwd|pwd|api[ _-]?key|secret)\s*[:=]\s*\S{4,}")


def regex_hit(text: str, safe: list[str]) -> str | None:
    """Why this OCR'd text is private by pattern alone, or None."""
    m = regex_match(text, safe)
    return m[0] if m else None


def regex_match(text: str, safe: list[str]) -> tuple[str, int, int] | None:
    """(why, start char, end char) of the first private pattern in the text, or None."""
    low = text.lower()
    for why, rx in (("email", EMAIL), ("phone", PHONE), ("key", KEY), ("secret link", SECRET_LINK), ("password", PASSWORD)):
        for m in rx.finditer(text):
            if why == "email" and any(s.lower() in m.group(0).lower() for s in safe if s):
                continue
            return why, m.start(), m.end()
    return None


def flag_match(item: str, flags) -> tuple[int, int] | None:
    """Where a flagged text sits in one OCR item: (start char, end char), or None.
    - the flag inside the item matches that part,
    - an OCR misread of it (6+ characters, 80% alike, e.g. "Rivr's nofes" for "River's notes") too,
    - an item inside a flag (OCR split the flagged text) matches whole, but only if it is a real piece
      of it, so a short word like a product name inside a flagged link does not."""
    low = item.lower()
    for f in flags:
        f = f.strip().lower()
        if len(f) < 3:
            continue
        i = low.find(f)
        if i >= 0:
            return i, i + len(f)
        if len(low) >= max(6, len(f) // 2) and low in f:
            return 0, len(low)
        if len(f) >= 6:
            best, at = 0.0, -1
            for j in range(0, max(1, len(low) - len(f) + 1)):
                r = difflib.SequenceMatcher(None, low[j:j + len(f)], f).ratio()
                if r > best:
                    best, at = r, j
            if best >= 0.8:
                return at, min(len(low), at + len(f))
    return None


def sub_box(text: str, x: int, y: int, w: int, h: int, i0: int, i1: int) -> list[int]:
    """The part of an OCR line box that holds characters i0..i1 (by character share, one extra
    character each side for safety). OCR gives one box per line, so this keeps a blur to the words."""
    n = max(1, len(text))
    a, b = max(0, i0 - 1), min(n, i1 + 1)
    return [x + int(w * a / n), y, max(8, int(w * (b - a) / n) + 1), h]


def screen_scan(src: Path, start: float, end: float, work: Path, g: dict, step: float = 3.0) -> list[dict]:
    """OCR the picture every `step` s -> readings [{id, t, until, items: [[text, x, y, w, h] OUT px]}]
    with consecutive duplicates joined (t is relative to `start`). The speaker tile is left out (the
    label pass handles faces there)."""
    d = work / "screen-frames"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-t", f"{end - start:.2f}", "-i", src,
         "-vf", f"fps=1/{step},{geom_filter(g)}", "-q:v", "2", d / "f_%05d.jpg"], check=True)
    frames = sorted(d.glob("f_*.jpg"))
    tile = tile_out(g)
    bx: dict = {}
    ocr(frames, bx)
    out, last = [], None
    for i, fp in enumerate(frames):
        items = []
        for text, x, y, w, h in bx.get(str(fp), []):
            px, py, pw, ph = int(x * OW), int((1 - y - h) * OH), int(w * OW), int(h * OH)
            if tile and px + pw > tile[0] and px < tile[0] + tile[2] and py + ph > tile[1] and py < tile[1] + tile[3]:
                continue
            items.append([text, px, py, pw, ph])
        sig = " ¦ ".join(t for t, *_ in items)
        if sig != last:
            out.append({"id": len(out), "t": i * step, "until": (i + 1) * step, "items": items})
            last = sig
        elif out:
            out[-1]["until"] = (i + 1) * step
    shutil.rmtree(d, ignore_errors=True)
    return out


def merge_spans(spans: list[list[float]], gap: float = 0.5) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [[round(a, 2), round(b, 2)] for a, b in out]


MAX_BOX = (560, 160)   # a merged screen blur box never grows past this (px)


def screen_rects(readings: list[dict], flag_strings: list[str], safe: list[str],
                 whole: list[list[float]], g: dict, dur: float) -> tuple[dict, list]:
    """-> (rects {"x,y,w,h": [[a, b], ...]} relative to the cut, boxed items for QA).
    Boxes go on: pattern hits (emails, phones, keys, secret links, passwords) and flagged text
    (screen.json flags + plan.json screen_flags), wherever OCR reads it in the replay. `whole` =
    ranges (cut seconds) where the main picture is blurred whole (an attendee's own screen share)."""
    rects: dict[str, list] = {}
    qa_items = []
    hits = [s for s in flag_strings if len(s.strip()) >= 3]

    def add(x, y, w, h, a, b):
        x, y = max(0, x - 8) // 4 * 4, max(0, y - 6) // 4 * 4
        w, h = min(OW - x, w + 16) // 4 * 4 + 4, min(OH - y, h + 12) // 4 * 4 + 4
        rects.setdefault(f"{x},{y},{min(w, OW - x)},{min(h, OH - y)}", []).append([max(0.0, a), min(dur, b)])

    for r in readings:
        a, b = r["t"] - 1.5, r["until"] + 1.5
        for text, x, y, w, h in r["items"]:
            hit = regex_match(text, safe)
            if hit:
                why, i0, i1 = hit
            else:
                fm = flag_match(text, hits)
                if not fm:
                    continue
                why, (i0, i1) = "flagged", fm
            box = sub_box(text, x, y, w, h, i0, i1)
            add(*box, a, b)
            qa_items.append({"t": r["t"], "text": text[i0:i1], "box": box, "why": why})
    mx, my, mw, mh = main_out(g)
    for a, b in whole:
        add(mx, my, mw, mh, a, b)
    merged = cluster_rects({k: merge_spans(v) for k, v in rects.items()}, limit=150)
    return merged, qa_items


def cluster_rects(rects: dict, limit: int = 150) -> dict:
    """Fewer, slightly bigger boxes so the ffmpeg graph stays small: boxes that touch (<= 8 px apart)
    AND are on screen at overlapping times are joined into their bounding box, with the union of their
    times. Only when there are more than `limit` boxes does the gap grow (16, 32 ... px), because a
    merged box is live whenever any of its parts is. A merged box never grows past MAX_BOX, so a scrolling
    list can't chain into one screen-sized blur. Never falls back to a whole-screen blur."""
    items = []
    for k, spans in rects.items():
        x, y, w, h = map(int, k.split(","))
        items.append([x, y, x + w, y + h, [list(s) for s in spans], w > MAX_BOX[0] or h > MAX_BOX[1]])

    def touch(sa, sb):
        return any(a1 <= b2 + 1 and a2 <= b1 + 1 for a1, b1 in sa for a2, b2 in sb)
    gap = 8
    while True:
        changed = True
        while changed:
            changed = False
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    A, B = items[i], items[j]
                    if A[5] or B[5]:
                        continue   # a deliberate whole-picture box is never merged
                    if (A[0] - gap <= B[2] and B[0] - gap <= A[2] and A[1] - gap <= B[3] and B[1] - gap <= A[3]
                            and touch(A[4], B[4])
                            and max(A[2], B[2]) - min(A[0], B[0]) <= MAX_BOX[0]
                            and max(A[3], B[3]) - min(A[1], B[1]) <= MAX_BOX[1]):
                        items[i] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3]),
                                    merge_spans(A[4] + B[4]), False]
                        del items[j]
                        changed = True
                        break
                if changed:
                    break
        if len(items) <= limit or gap > 256:
            break
        gap *= 2
    out: dict = {}
    for x0, y0, x1, y1, spans, _ in items:
        k = f"{x0},{y0},{x1 - x0},{y1 - y0}"
        out[k] = merge_spans(out.get(k, []) + spans)
    return out


# ---- mutes: the name word, not the whole caption line -------------------------

STOP = {"attendee", "attendees", "another", "likely", "said", "read", "and", "the", "name", "names", "aloud",
        "out", "from", "chat", "greeted", "thanked", "called", "on", "their", "his", "her", "first", "last",
        "an", "a", "of", "in", "to", "by", "is", "member", "members"}


def name_targets(m: dict) -> list[str]:
    """The word(s) to find for one mute: its "words"."""
    w = m.get("words")
    if isinstance(w, list):
        w = " ".join(map(str, w))
    return [t for t in re.findall(r"[A-Za-z][A-Za-z'\-]*", str(w or "")) if t.lower() not in STOP]


def _letters(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def word_hits(words: list[tuple[str, float, float]], targets: list[str]) -> list[tuple[float, float]]:
    """Time ranges of the spoken target words. A word matches a target if it starts with the target's
    first 3 letters (2-letter targets exactly) or, for names of 5+ letters, is close to it. For a
    multi-word name each hit also covers the next word (a misheard surname)."""
    keys = [_letters(t) for t in targets if _letters(t)]
    if not keys:
        return []
    out = []
    for i, (w, a, b) in enumerate(words):
        lw = _letters(w)
        if not lw:
            continue
        hit = any((lw == k) if len(k) <= 2 else
                  (lw.startswith(k[:3]) or (len(k) >= 5 and difflib.SequenceMatcher(None, lw, k).ratio() >= 0.8))
                  for k in keys)
        if hit:
            if len(keys) > 1 and i + 1 < len(words) and words[i + 1][1] - b < 0.6:
                b = max(b, words[i + 1][2])
            out.append((a, b))
    return out


_WHISPER = None


def word_times(wav: Path, cfg: dict) -> list[tuple[str, float, float]]:
    """[(word, start_s, end_s)] for a 16 kHz mono wav: whisper-cli or pywhispercpp, one word per segment."""
    global _WHISPER
    lang = cfg.get("language", "en")
    if shutil.which("whisper-cli"):
        base = wav.with_suffix("")
        run(["whisper-cli", "-m", whisper_model(cfg), "-f", wav, "-l", lang, "-ml", "1", "-sow",
             "-oj", "-of", base, "-np"], capture_output=True, check=True)
        data = json.loads(Path(str(base) + ".json").read_text(errors="replace"))
        return [(t["text"].strip(), t["offsets"]["from"] / 1000, t["offsets"]["to"] / 1000)
                for t in data.get("transcription", []) if t["text"].strip()]
    fd = os.dup(2)
    try:
        nul = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nul, 2)      # whisper.cpp logs to stderr from C. Keep the output readable
        os.close(nul)
        if _WHISPER is None:
            from pywhispercpp.model import Model
            _WHISPER = Model(str(whisper_model(cfg)), print_progress=False, print_realtime=False,
                             n_threads=min(8, os.cpu_count() or 4))
        segs = _WHISPER.transcribe(str(wav), token_timestamps=True, max_len=1, split_on_word=True, language=lang)
    finally:
        os.dup2(fd, 2)
        os.close(fd)
    return [(s.text.strip(), s.t0 / 100, s.t1 / 100) for s in segs if s.text.strip()]


def cluster_hits(hits: list[tuple[float, float]], gap: float = 0.8) -> list[tuple[float, float]]:
    """Join word hits from several whisper passes that overlap or sit within `gap` s (one spoken name
    seen at slightly different times by each pass) into one range each."""
    out: list[list[float]] = []
    for a, b in sorted(hits):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def tighten_mutes(line_mutes: list[dict], src: Path, work: Path, cfg: dict,
                  windows: tuple[float, ...] = (4.0, 2.0, 1.0), pad: float = 0.3, log=print) -> list[dict]:
    """line_mutes = [{start, end, kind, words, ...}] in SOURCE seconds (the caption line, padded).
    Name mutes -> just the spoken name word(s): whisper runs on the line +- each of `windows` seconds,
    because its word times move by up to ~0.6 s with where the clip starts. The union of every pass's
    hits, padded, is muted. Other kinds (contact details, money, ...) and names no pass can find keep
    the whole line (safe side)."""
    d = work / "mute-words"
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for i, lm in enumerate(line_mutes):
        targets = name_targets(lm) if lm.get("kind") == "name" else []
        if not targets:
            out.append({**lm, "how": "line"})
            continue
        hits = []
        for j, win in enumerate(windows):
            a = max(0.0, lm["start"] - win)
            wav = d / f"m{i}_{j}.wav"
            run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.2f}", "-t", f"{lm['end'] + win - a:.2f}", "-i", src,
                 "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav], check=True)
            hits += [(a + ha, a + hb) for ha, hb in word_hits(word_times(wav, cfg), targets)]
        if not hits:
            out.append({**lm, "how": "line (word not heard)"})
            log(f"    mute at {lm['start']:.0f}s: {targets} not heard, whole line kept ({lm['end'] - lm['start']:.0f}s)")
            continue
        for ha, hb in cluster_hits(hits):
            out.append({**lm, "start": round(ha - pad, 2), "end": round(hb + pad, 2), "how": "word"})
    out.sort(key=lambda m: m["start"])
    merged: list[dict] = []
    for m in out:
        if merged and m["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], m["end"])
        else:
            merged.append(dict(m))
    shutil.rmtree(d, ignore_errors=True)
    return merged


# ---- encode arguments -------------------------------------------------------

def ffmpeg_filters(mask: dict, start: float, dur: float, a_in: float = 0.5, a_out: float = 1.0) -> tuple[list[str], str]:
    """Video filter_complex args (mapped to [v]) and an audio filter string, relative to the cut."""
    def enable(spans):
        return "+".join(f"between(t,{a:.2f},{b:.2f})" for a, b in spans)
    v = f"[0:v]{geom_filter(mask['geom'])}[base]"
    last = "base"
    # One blurred copy of the frame, shown only through a mask of the boxes (drawbox with enable=).
    # A crop/blur/overlay chain per box runs single-threaded and stalls at ~50 boxes.
    rects = [(tuple(map(int, k.split(","))), sp) for k, sp in sorted((mask.get("rects") or {}).items()) if sp]
    if rects:
        boxes = ",".join(f"drawbox=x={x}:y={y}:w={w}:h={h}:color=white:t=fill:enable='{enable(spans)}'"
                         for (x, y, w, h), spans in rects)
        # the blur and the overlay only run while some box is on screen (the mask is black otherwise),
        # so a long call with a few boxes encodes at nearly the plain speed
        live = enable(merge_spans([sp for _, spans in rects for sp in spans], gap=1.0))
        v += (f";[{last}]format=yuv420p,split=3[ro][rb][rm];[rb]boxblur=30:2:enable='{live}'[rbl];"
              f"[rm]format=gray,drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill,{boxes}[rmk];"
              f"[rbl][rmk]alphamerge[rba];[ro][rba]overlay=0:0:format=yuv420:enable='{live}',format=yuv420p[rv]")
        last = "rv"
    if mask.get("full_spans"):
        v += f";[{last}]boxblur=60:6:enable='{enable(mask['full_spans'])}'[vf]"
        last = "vf"
    v += f";[{last}]null[v]"
    af = f"afade=t=in:d={a_in},afade=t=out:st={max(0, dur - a_out):.2f}:d={a_out}"
    rel = [(m["start"] - start, m["end"] - start) for m in mask.get("mutes", []) if m["end"] > start and m["start"] < start + dur]
    if rel:
        af = f"volume=0:enable='{enable([(max(0, a), b) for a, b in rel])}'," + af
    return ["-filter_complex", v, "-map", "[v]", "-map", "0:a:0?"], af


# ---- blur QA sheets -------------------------------------------------------------

def blur_events(mask: dict, cuts: list[list[float]], long_s: float = 8.0, cap: int = 400) -> list[dict]:
    """Every blur that survives into the final replay: [{t (cut s), f (final s), kind, key}], a long
    span sampled at its start, middle and end."""
    import trimlib as T
    ev = []
    spans = [("box", k, sp) for k, v in (mask.get("rects") or {}).items() for sp in v]
    spans += [("FULL", "", sp) for sp in (mask.get("full_spans") or [])]
    for kind, key, (a, b) in spans:
        ts = sorted({a + 0.4, (a + b) / 2, b - 0.4}) if b - a > long_s else [(a + b) / 2]
        for t in ts:
            f = T.replay_to_final(t, cuts)
            if f is not None:
                ev.append({"t": round(t, 2), "f": f, "kind": kind, "key": key})
    ev.sort(key=lambda e: e["t"])
    if len(ev) > cap:   # keep an even spread
        ev = [ev[int(i * len(ev) / cap)] for i in range(cap)]
    return ev


def blurqa(src: Path, start: float, g: dict, mask: dict, cuts: list[list[float]], final: Path,
           out: Path, log=print) -> dict:
    """out/: sheetNN.jpg (4 events each: original frame with the blur box outlined in red | the same
    moment in replay.mp4) + index.txt. For a person to check every blur."""
    from PIL import Image, ImageDraw
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ev = blur_events(mask, cuts)
    vf = geom_filter(g)
    tmp = out / "frames"
    tmp.mkdir()

    def grab(i_e):
        i, e = i_e
        a, b = tmp / f"{i}a.png", tmp / f"{i}b.png"
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start + e['t']:.2f}", "-i", src, "-frames:v", "1", "-vf", vf, a], check=True)
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{e['f']:.2f}", "-i", final, "-frames:v", "1", b], check=True)
        return i
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(grab, enumerate(ev)))
    rows, lines = [], []
    for i, e in enumerate(ev):
        # ffmpeg exits 0 but writes nothing when -ss is at or after the end: grey stand-in
        fa, fb = tmp / f"{i}a.png", tmp / f"{i}b.png"
        A = Image.open(fa).convert("RGB") if fa.exists() else Image.new("RGB", (OW, OH), (90, 90, 90))
        B = Image.open(fb).convert("RGB") if fb.exists() else Image.new("RGB", (OW, OH), (90, 90, 90))
        dr = ImageDraw.Draw(A)
        for k, spans in (mask.get("rects") or {}).items():   # every box live at this moment
            if any(a <= e["t"] <= b for a, b in spans):
                x, y, w, h = map(int, k.split(","))
                dr.rectangle((x, y, x + w, y + h), outline=(255, 0, 0), width=6 if k == e["key"] else 3)
        if e["kind"] == "FULL":
            dr.rectangle((3, 3, A.width - 4, A.height - 4), outline=(255, 0, 0), width=10)
        im = Image.new("RGB", (1920, 560), "white")
        im.paste(A.resize((960, 540)), (0, 20))
        im.paste(B.resize((960, 540)), (960, 20))
        mm = f"{int(e['f'] // 3600)}:{int(e['f'] % 3600 // 60):02d}:{int(e['f'] % 60):02d}"
        ImageDraw.Draw(im).text((8, 4), f"#{i}  replay.mp4 {mm}  {e['kind']} {e['key']}   left: original + box | right: final",
                                fill=(0, 0, 0))
        rows.append(im)
        lines.append(f"#{i}\tsheet{i // 4:02d}\treplay {mm}\t{e['kind']}\t{e['key']}")
    for j in range(0, len(rows), 4):
        sheet = Image.new("RGB", (1920, 560 * len(rows[j:j + 4])), "white")
        for r, im in enumerate(rows[j:j + 4]):
            sheet.paste(im, (0, 560 * r))
        sheet.save(out / f"sheet{j // 4:02d}.jpg", quality=80)
    shutil.rmtree(tmp, ignore_errors=True)
    (out / "index.txt").write_text("Every blur in replay.mp4 (left: original frame, red box = blurred area; "
                                   "right: the final frame)\n" + "\n".join(lines) + "\n")
    log(f"  blur QA: {len(ev)} blur moments on {(len(rows) + 3) // 4} sheets in {out}")
    return {"dir": str(out), "events": len(ev), "sheets": (len(rows) + 3) // 4}


# ---- QA checks ---------------------------------------------------------------------

def squish_problems(g: dict, full: Path) -> list[str]:
    """The encode keeps the picture's shape: aspect preserved, frame 1920x1080, letterbox black."""
    import numpy as np
    probs = []
    cw, ch = g["crop"][:2]
    sw, sh = g["scale"]
    if abs((sw / sh) / (cw / ch) - 1) > 0.01:
        probs.append(f"picture squished: {cw}x{ch} scaled to {sw}x{sh}")
    w, h = probe_size(full)
    if (w, h) != (OW, OH):
        probs.append(f"replay frame is {w}x{h}, expected {OW}x{OH}")
        return probs
    if g["pad"] >= 4:
        t = min(60.0, duration(full) / 2)
        r = run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", full, "-frames:v", "1", "-f", "rawvideo",
                 "-pix_fmt", "gray", "-"], capture_output=True)
        if len(r.stdout) >= OW * OH:
            a = np.frombuffer(r.stdout[:OW * OH], dtype=np.uint8).reshape(OH, OW)
            top = float(a[:max(1, g["pad"] - 2)].mean())
            if top > 12:
                probs.append(f"letterbox missing (top band brightness {top:.0f}): the frame may be stretched")
    return probs


def head_problems(final: Path, mutes_final: list[list[float]], secs: float = 5.0) -> list[str]:
    """The replay must open with sound: not silent, and no more than half of the first `secs` muted."""
    probs = []
    muted = sum(max(0.0, min(b, secs) - max(a, 0.0)) for a, b in mutes_final)
    if muted > secs / 2:
        probs.append(f"{muted:.1f}s of the first {secs:g}s is muted")
    r = run(["ffmpeg", "-v", "info", "-t", f"{secs:g}", "-i", final, "-af", "volumedetect", "-vn",
             "-f", "null", "-"], capture_output=True, text=True)
    mv = re.search(r"max_volume: (-?[\d.]+|-inf) dB", r.stderr)
    if not mv or mv.group(1) == "-inf" or float(mv.group(1)) < -45:
        probs.append(f"the first {secs:g}s of the replay are silent ({mv.group(1) if mv else '?'} dB)")
    return probs
