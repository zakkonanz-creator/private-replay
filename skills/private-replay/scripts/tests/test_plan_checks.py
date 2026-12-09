"""plan.json / trims.json validation in replay.py (no video):
python3 -m unittest discover -s skills/private-replay/scripts/tests"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay as R  # noqa: E402

CUES = [{"start": i * 10.0, "end": i * 10.0 + 9, "speaker": "", "text": t} for i, t in enumerate(
    ["Welcome everyone", "Hi Sam, good to see you", "Today we build a form", "Casey from Bright Bakery asked this"]
    + [f"teaching line {i}" for i in range(4, 40)])]
CFG = {**R.DEFAULT_CFG, "trim": dict(R.DEFAULT_CFG["trim"])}


class PlanChecks(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.work = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def plan(self, **kw):
        p = {"start_line": 0, "end_line": 39, "mutes": [], "attendee_shares": [], "private_screens": [], "hold": False}
        p.update(kw)
        (self.work / "plan.json").write_text(json.dumps(p))
        return R.load_plan(self.work, CUES, 400.0)

    def test_good_plan(self):
        p = self.plan(mutes=[{"line": 1, "words": "Sam", "kind": "name"},
                             {"line": 3, "words": "Bright Bakery", "kind": "business"}],
                      attendee_shares=[{"from": "1:00", "to": "1:30"}])
        self.assertEqual(p["start"], 0.0)
        self.assertEqual(p["end"], 400.0)                       # last line end + 2 s, capped at the video length
        self.assertEqual([m["line"] for m in p["mutes"]], [1, 3])
        self.assertEqual(p["mutes"][0]["start"], 9.7)           # line start - 0.3
        self.assertEqual(p["attendee_shares"], [[60.0, 90.0]])

    def test_words_must_be_in_the_line(self):
        with self.assertRaises(R.Stop) as e:
            self.plan(mutes=[{"line": 1, "words": "Robin", "kind": "name"}])
        self.assertEqual(e.exception.code, 2)
        self.assertIn("Robin", str(e.exception).replace("'robin'", "Robin"))

    def test_every_problem_listed(self):
        with self.assertRaises(R.Stop) as e:
            self.plan(mutes=[{"line": 99, "words": "x", "kind": "name"}, {"line": 1, "words": "Sam", "kind": "face"}],
                      extra=1, hold=True, private_screens=[{"from_line": 5, "to_line": 2}])
        msg = str(e.exception)
        for bit in ("unknown key 'extra'", "not a line id", "kind must be", "hold_reason", "private_screens[0]"):
            self.assertIn(bit, msg)

    def test_too_short(self):
        with self.assertRaises(R.Stop):
            self.plan(start_line=0, end_line=1)


class TrimChecks(unittest.TestCase):
    def test_only_approved_cuts_in_tier_apply(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            (work / "plan.json").write_text(json.dumps({"start_line": 0, "end_line": 39}))
            plan = R.load_plan(work, CUES, 400.0)
            (work / "trims.json").write_text(json.dumps({"cuts": [
                {"from_line": 2, "to_line": 4, "kind": "small-talk", "tier": "safe", "approved": True},       # in the opening
                {"from_line": 20, "to_line": 22, "kind": "repeat", "tier": "safe", "approved": True},
                {"from_line": 25, "to_line": 26, "kind": "tangent", "tier": "tighter", "approved": False},
                {"from_line": 28, "to_line": 29, "kind": "tangent", "tier": "tightest", "approved": True},
                {"from_line": 31, "to_line": 32, "kind": "dead-air", "tier": "safe"}],
                "hand": [["5:00", "5:10"]]}))
            tr = R.load_trims(work, CUES, plan, CFG)
            ids = [c["id"] for c in tr["apply"]]
            self.assertEqual(ids, [1, "h0"])
            self.assertTrue(any("no skeptic verdict" in n for n in tr["notes"]))
            self.assertTrue(any("first 120s" in d for d in tr["dropped"]))


if __name__ == "__main__":
    unittest.main()
