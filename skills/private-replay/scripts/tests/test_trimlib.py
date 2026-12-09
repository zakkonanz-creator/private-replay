"""Pure trim helpers (no video): python3 -m unittest discover -s skills/private-replay/scripts/tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trimlib as T  # noqa: E402


def cue(a, b, text="x"):
    return {"start": a, "end": b, "speaker": "Alex Host", "text": text}


class MergeRanges(unittest.TestCase):
    def test_sorts_joins_and_drops_empty(self):
        self.assertEqual(T.merge_ranges([[10, 20], [0, 5], [4, 6], [30, 30], [25, 22]]), [[0, 6], [10, 20]])

    def test_gap(self):
        self.assertEqual(T.merge_ranges([[0, 5], [5.4, 8]], gap=0.5), [[0, 8]])
        self.assertEqual(T.merge_ranges([[0, 5], [5.6, 8]], gap=0.5), [[0, 5], [5.6, 8]])

    def test_clip(self):
        self.assertEqual(T.clip_ranges([[-5, 3], [8, 20]], 0, 10), [[0, 3], [8, 10]])


class Convert(unittest.TestCase):
    def test_source_to_replay_and_back(self):
        src = [[150.0, 160.0], [90.0, 105.0], [990.0, 1200.0]]
        rep = T.to_replay(src, start=100.0, end=1000.0)
        self.assertEqual(rep, [[0.0, 5.0], [50.0, 60.0], [890.0, 900.0]])
        self.assertEqual(T.to_source(rep, 100.0, 1000.0), [[100.0, 105.0], [150.0, 160.0], [990.0, 1000.0]])

    def test_replay_to_final(self):
        cuts = [[10, 20], [30, 35]]
        self.assertEqual(T.replay_to_final(5, cuts), 5)
        self.assertIsNone(T.replay_to_final(15, cuts))
        self.assertEqual(T.replay_to_final(25, cuts), 15)
        self.assertEqual(T.replay_to_final(40, cuts), 25)


class Segments(unittest.TestCase):
    def test_keep_segments(self):
        self.assertEqual(T.keep_segments([[10, 20], [30, 35]], 60), [[0, 10], [20, 30], [35, 60]])
        self.assertEqual(T.keep_segments([], 60), [[0, 60]])

    def test_edges_and_slivers(self):
        self.assertEqual(T.keep_segments([[0, 10], [50, 70]], 60), [[10, 50]])
        self.assertEqual(T.keep_segments([[10, 20], [20.3, 30]], 60), [[0, 10], [30, 60]])   # 0.3 s sliver dropped
        self.assertEqual(T.keep_segments([[0, 60]], 60), [])

    def test_trimmed_length(self):
        self.assertEqual(T.trimmed_length([[10, 20], [30, 35]], 60), 45)
        self.assertEqual(T.trimmed_length([[10, 20], [15, 25]], 60), 45)   # overlaps merged

    def test_signature_stable(self):
        self.assertEqual(T.signature([[30, 35], [10, 20]]), T.signature([[10, 20], [30, 35]]))
        self.assertEqual(T.signature([]), "")


class Tiers(unittest.TestCase):
    def test_active(self):
        tr = [{"tier": "safe"}, {"tier": "tighter"}, {"tier": "tightest"}, {"tier": "hand"}]
        self.assertEqual([c["tier"] for c in T.active(tr, "safe")], ["safe", "hand"])
        self.assertEqual([c["tier"] for c in T.active(tr, "tighter")], ["safe", "tighter", "hand"])
        self.assertEqual(len(T.active(tr, "tightest")), 4)
        with self.assertRaises(ValueError):
            T.active(tr, "loose")

    def test_cap_keeps_only_safe(self):
        cuts = [{"from": 0, "to": 30, "tier": "safe"}, {"from": 40, "to": 90, "tier": "tighter"}]
        kept, note = T.cap_cuts(cuts, "tighter", 100, 0.45)
        self.assertEqual([c["tier"] for c in kept], ["safe"])
        self.assertIsNotNone(note)
        kept, note = T.cap_cuts(cuts, "tighter", 1000, 0.45)
        self.assertEqual(len(kept), 2)
        self.assertIsNone(note)


class Clean(unittest.TestCase):
    cues = [cue(0, 4), cue(4, 9), cue(9, 12), cue(20, 25), cue(25, 30), cue(30, 40)]

    def test_snaps_to_boundaries_and_pads(self):
        cuts, dropped = T.clean_cuts([{"from": 12.6, "to": 19.5, "tier": "safe", "kind": "dead-air"}], self.cues, 0, 40)
        self.assertEqual(dropped, [])
        self.assertEqual((cuts[0]["from"], cuts[0]["to"]), (12.1, 19.9))

    def test_drops_short_offgrid_overlap_badtier(self):
        raw = [{"from": 4, "to": 9, "tier": "safe"},          # 5 s -> 4.8 after pad: kept
               {"from": 9, "to": 12, "tier": "safe"},         # 3 s: too short
               {"from": 15.5, "to": 25, "tier": "safe"},      # 15.5 is 3.5 s from any boundary
               {"from": 4, "to": 12, "tier": "tighter"},      # overlaps the safe one
               {"from": 20, "to": 30, "tier": "wild"}]
        cuts, dropped = T.clean_cuts(raw, self.cues, 0, 40)
        self.assertEqual([(c["from"], c["to"]) for c in cuts], [(4.1, 8.9)])
        self.assertEqual(len(dropped), 4)

    def test_clipped_to_range(self):
        cuts, _ = T.clean_cuts([{"from": 3, "to": 9, "tier": "safe"}], self.cues, 4, 40)   # 3 snaps to the part start
        self.assertEqual((cuts[0]["from"], cuts[0]["to"]), (4.1, 8.9))


class HandCuts(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(T.parse_hand_cuts([[10, 20], [5, 12]]), [[5, 20]])
        self.assertEqual(T.parse_hand_cuts([{"from": "1:00", "to": "1:30.5"}]), [[60, 90.5]])
        self.assertEqual(T.parse_hand_cuts({"cuts": [["1:00:00", 3700]]}), [[3600, 3700]])
        with self.assertRaises(ValueError):
            T.parse_hand_cuts([[20, 10]])


class Head(unittest.TestCase):
    def test_no_auto_cut_in_the_opening(self):
        cuts = [{"from": 730, "to": 760}, {"from": 900, "to": 950}]
        kept, dropped = T.drop_head(cuts, 719.0)
        self.assertEqual(kept, [{"from": 900, "to": 950}])
        self.assertEqual(len(dropped), 1)


if __name__ == "__main__":
    unittest.main()
