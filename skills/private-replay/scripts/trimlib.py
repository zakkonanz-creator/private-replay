"""Pure helpers for the trim step (no I/O, no ffmpeg). Unit-tested in tests/test_trimlib.py.

Time frames:
  SOURCE seconds  = position in the original recording (what plan.json and trims.json use)
  REPLAY seconds  = position in replay-full.mp4 (the privacy-edited cut, 0 = plan start)
  FINAL seconds   = position in replay.mp4 (replay-full with the trim ranges removed)
"""
from __future__ import annotations

TIERS = ("safe", "tighter", "tightest")
NO_CUT_HEAD_S = 120.0   # no automatic cut in the opening: the replay starts the way the call did
KINDS = ("dead-air", "fumbling", "logistics", "small-talk", "run-up", "repeat", "tangent", "qa-repeat", "qa")


def merge_ranges(ranges, gap: float = 0.0) -> list[list[float]]:
    """Sort and join overlapping ranges (and ranges <= `gap` apart). Drops empty/backwards ones."""
    out: list[list[float]] = []
    for a, b in sorted([float(a), float(b)] for a, b in ranges):
        if b <= a:
            continue
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def clip_ranges(ranges, lo: float, hi: float) -> list[list[float]]:
    return merge_ranges([[max(lo, a), min(hi, b)] for a, b in ranges])


def to_replay(ranges, start: float, end: float) -> list[list[float]]:
    """SOURCE ranges -> REPLAY ranges, clipped to the replay [0, end-start] and merged."""
    return [[round(a, 3), round(b, 3)] for a, b in clip_ranges([[a - start, b - start] for a, b in ranges], 0.0, end - start)]


def to_source(ranges, start: float, end: float) -> list[list[float]]:
    """REPLAY ranges -> SOURCE ranges (clipped to the replay first)."""
    return [[round(a + start, 3), round(b + start, 3)] for a, b in clip_ranges(ranges, 0.0, end - start)]


def keep_segments(cuts, dur: float, min_keep: float = 0.5) -> list[list[float]]:
    """REPLAY cut ranges -> the REPLAY segments to keep, in order. A kept sliver shorter than
    `min_keep` between two cuts is dropped (joined into the cut) rather than left as a flash."""
    cuts = clip_ranges(cuts, 0.0, dur)
    segs, t = [], 0.0
    for a, b in cuts:
        if a - t >= min_keep:
            segs.append([round(t, 3), round(a, 3)])
        t = b
    if dur - t >= min_keep:
        segs.append([round(t, 3), round(dur, 3)])
    return segs


def trimmed_length(cuts, dur: float, min_keep: float = 0.5) -> float:
    return round(sum(b - a for a, b in keep_segments(cuts, dur, min_keep)), 3)


def replay_to_final(t: float, cuts) -> float | None:
    """A REPLAY second -> its FINAL second (None if it falls inside a cut)."""
    removed = 0.0
    for a, b in merge_ranges(cuts):
        if t < a:
            break
        if t < b:
            return None
        removed += b - a
    return round(t - removed, 3)


def active(trims: list[dict], tier: str) -> list[dict]:
    """Trims applied at tier `tier` (tiers up to and including it). Hand-picked ones always apply."""
    if tier not in TIERS:
        raise ValueError(f"trim tier must be one of {TIERS}, not {tier!r}")
    allowed = set(TIERS[:TIERS.index(tier) + 1]) | {"hand"}
    return [c for c in trims if c.get("tier") in allowed]


def boundaries(cues: list[dict]) -> list[float]:
    return sorted({round(float(c["start"]), 3) for c in cues} | {round(float(c["end"]), 3) for c in cues})


def snap(t: float, bounds: list[float], tol: float = 2.0) -> float | None:
    """Nearest line boundary to `t` within `tol` seconds, else None."""
    if not bounds:
        return None
    b = min(bounds, key=lambda x: abs(x - t))
    return b if abs(b - t) <= tol else None


def clean_cuts(raw: list[dict], cues: list[dict], lo: float, hi: float, min_cut: float = 4.0,
               pad: float = 0.1) -> tuple[list[dict], list[str]]:
    """Proposed cuts (SOURCE seconds) -> cuts on line boundaries inside [lo, hi], >= min_cut long,
    not overlapping (the safest tier wins). Returns (cuts, reasons for dropped ones).
    `pad` keeps a hair of each neighbouring line so a join doesn't clip a syllable."""
    bounds = [b for b in boundaries(cues) if lo <= b <= hi] + [lo, hi]
    bounds = sorted(set(bounds))
    out, dropped = [], []
    rank = {t: i for i, t in enumerate(TIERS)}
    for c in sorted(raw, key=lambda c: (rank.get(c.get("tier"), 9), float(c.get("from", 0)))):
        a, b = snap(float(c["from"]), bounds), snap(float(c["to"]), bounds)
        if a is None or b is None:
            dropped.append(f"{c.get('from')}-{c.get('to')}: not on a line boundary")
            continue
        a, b = max(lo, a + pad), min(hi, b - pad)
        if b - a < min_cut:
            dropped.append(f"{c.get('from')}-{c.get('to')}: shorter than {min_cut:g}s")
            continue
        if c.get("tier") not in TIERS:
            dropped.append(f"{c.get('from')}-{c.get('to')}: unknown tier {c.get('tier')!r}")
            continue
        if any(a < o["to"] and o["from"] < b for o in out):
            dropped.append(f"{c.get('from')}-{c.get('to')}: overlaps another cut")
            continue
        out.append({**c, "from": round(a, 3), "to": round(b, 3)})
    return sorted(out, key=lambda c: c["from"]), dropped


def parse_time(v) -> float:
    """Seconds from a number or an "m:ss" / "h:mm:ss" string."""
    if isinstance(v, (int, float)):
        return float(v)
    t = 0.0
    for p in str(v).strip().split(":"):
        t = t * 60 + float(p)
    return t


def parse_hand_cuts(data) -> list[list[float]]:
    """Hand-picked cuts: [[a, b], ...] or [{"from": a, "to": b}, ...] or {"cuts": [...]}.
    Values are REPLAY seconds or "m:ss" / "h:mm:ss" strings."""
    if isinstance(data, dict):
        data = data.get("cuts", [])
    out = []
    for c in data:
        a, b = (c["from"], c["to"]) if isinstance(c, dict) else (c[0], c[1])
        a, b = parse_time(a), parse_time(b)
        if b <= a:
            raise ValueError(f"cut {a}-{b} ends before it starts")
        out.append([a, b])
    return merge_ranges(out)


def signature(cuts) -> str:
    """Stable id of a REPLAY cut list, so replay.mp4 is rebuilt only when the cuts change."""
    return ";".join(f"{a:.2f}-{b:.2f}" for a, b in merge_ranges(cuts))


def drop_head(cuts: list[dict], start: float, head: float = NO_CUT_HEAD_S) -> tuple[list[dict], list[str]]:
    """Automatic cuts (SOURCE seconds) that start inside the first `head` seconds of the replay are
    dropped: the replay opens as it was recorded. Returns (kept, reasons for dropped ones)."""
    kept, dropped = [], []
    for c in cuts:
        if float(c["from"]) < start + head:
            dropped.append(f"{c['from']}-{c['to']}: inside the first {head:g}s of the replay")
        else:
            kept.append(c)
    return kept, dropped


def cap_cuts(cuts: list[dict], tier: str, length: float, cap: float) -> tuple[list[dict], str | None]:
    """If the cuts that would apply remove more than `cap` of the replay, something went wrong:
    keep only the 'safe' tier (and hand cuts). Returns (cuts, note or None)."""
    total = sum(float(c["to"]) - float(c["from"]) for c in active(cuts, tier))
    if length > 0 and total > cap * length:
        return ([c for c in cuts if c.get("tier") in ("safe", "hand")],
                f"cuts total {total / 60:.1f} min of {length / 60:.1f} (over {cap:.0%}); kept only 'safe' cuts")
    return cuts, None
