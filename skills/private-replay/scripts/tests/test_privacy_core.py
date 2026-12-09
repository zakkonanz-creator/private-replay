"""privacy_core's pure helpers (no video, no OCR, no whisper):
python3 -m unittest discover -s skills/private-replay/scripts/tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import privacy_core as P  # noqa: E402

HOSTS = ["Alex", "Jordan", "Rivera"]


class Geometry(unittest.TestCase):
    def test_column_layout(self):
        # 2570x1084 with an empty strip left of x=322: crop it, keep the aspect, letterbox
        g = P.layout(2570, 1084, (322, 0, 2569, 1083))
        self.assertEqual(g["crop"], [2248, 1084, 322, 0])
        self.assertEqual(g["scale"], [1920, 926])
        self.assertEqual(g["pad"], 77)
        self.assertEqual(g["layout"], "column")
        self.assertEqual(g["tile"][0], 322 + 1927)
        self.assertEqual(P.geom_filter(g), "crop=2248:1084:322:0,scale=1920:926,pad=1920:1080:0:77:black,setsar=1")
        self.assertAlmostEqual(g["scale"][0] / g["scale"][1], 2248 / 1084, places=2)

    def test_overlay_layout(self):
        g = P.layout(1988, 1118, (0, 0, 1987, 1117), [1605, 0, 315, 180])
        self.assertEqual(g["layout"], "overlay")
        self.assertEqual(g["scale"], [1920, 1080])
        self.assertEqual(g["pad"], 0)
        self.assertEqual(P.tile_out(g)[0] // 10, 160)

    def test_to_out(self):
        g = P.layout(2570, 1084, (322, 0, 2569, 1083))
        x, y, w, h = P.to_out(g, 322, 0, 2248, 1084)
        self.assertEqual((x, y), (0, 76))
        self.assertTrue(1918 <= w <= 1920 and 926 <= h <= 930)
        self.assertNotIn("scale=1920:1080", P.geom_filter(g))


class Hosts(unittest.TestCase):
    def test_ocr_wobble_is_still_a_host(self):
        for t in ("Alex | Acme *", "Alex|Acme", "Jordan Rivra", "Jordan RiveraV", "Jordan Rivera/"):
            self.assertTrue(P.is_host(t, HOSTS), t)

    def test_attendees_are_not(self):
        for t in ("Sam Taylor", "K Morgan", "Casey | Bright Bakery", "Alexis", "Pat Lee", "Al"):
            self.assertFalse(P.is_host(t, HOSTS), t)

    def test_multi_word_host_needs_every_word(self):
        hosts = ["Jordan Rivera"]
        self.assertTrue(P.is_host("Jordan Rivera | Acme", hosts))
        self.assertFalse(P.is_host("Jordan Smith", hosts))      # another Jordan is an attendee

    def test_classify(self):
        texts = ["Jordan Rivera"] * 5 + ["Jordn Rivera"] + ["Sam Taylor"] * 3 + ["Dine"] + ["Alex | Acme"] * 4
        c = P.classify(texts, ["Alex", "Jordan Rivera"])
        self.assertEqual(c["Jordan Rivera"], "P")
        self.assertEqual(c["Jordn Rivera"], "P")       # one OCR glitch on a host never starts a blur
        self.assertEqual(c["Sam Taylor"], "A")
        self.assertEqual(c["Dine"], "U")               # seen once: not enough to blur
        self.assertEqual(c["Alex | Acme"], "P")

    def test_org_words_dropped(self):
        self.assertEqual(P.norm_name("Sam | Acme", frozenset({"acme"})), "sam")
        self.assertEqual(P.norm_name("Sam | Acme"), "sam acme")


class LabelText(unittest.TestCase):
    def _img(self, bg, box_val, text_val, x0, x1, w=840, h=80):
        a = np.full((h, w), bg, dtype="float32")
        a[10:70, x0:x1] = box_val
        a[30:50, x0 + 10:x1 - 10:3] = text_val
        return a

    def test_zoom_label_kept(self):
        a = self._img(120, 40, 255, 5, 300)
        boxes = [["Pat Lee", 6 / 840, 0.15, 290 / 840, 0.7]]
        self.assertEqual(P.label_text(boxes, 420, 40, a, 10.8, "L"), "Pat Lee")

    def test_share_text_dropped(self):
        a = self._img(230, 230, 40, 100, 350)                                   # dark text on a white slide
        self.assertEqual(P.label_text([["Dine", 108 / 840, 0.2, 200 / 840, 0.6]], 420, 40, a, 10.8, "L"), "")
        a = self._img(230, 230, 40, 5, 350)                                     # flush left, but not white-on-dark
        self.assertEqual(P.label_text([["https://docs.example.com", 0.007, 0.2, 0.4, 0.6]], 420, 40, a, 10.8, "L"), "")

    def test_camera_off_card(self):
        a = np.full((160, 900), 26, dtype="float32")
        a[60:100, 330:570] = 10
        a[70:90, 340:560:3] = 255
        self.assertEqual(P.label_text([["Sam Taylor", 330 / 900, 0.37, 240 / 900, 0.25]], 900, 160, a, 10.8, "C"), "Sam Taylor")
        self.assertEqual(P.label_text([["nt Studio Front Desk answer a local busir dles two phone calls.", 0.2, 0.37, 0.6, 0.25]],
                                      900, 160, a, 10.8, "C"), "")        # a sentence on a dark slide
        self.assertEqual(P.label_text([["Fa", 0.1, 0.4, 0.05, 0.2], ["Research", 0.3, 0.4, 0.1, 0.2],
                                       ["Memory", 0.6, 0.4, 0.1, 0.2]], 900, 160, a, 10.8, "C"), "")


class Spans(unittest.TestCase):
    def test_runs_and_bridges(self):
        s = list("UUAAAUUAAUUUUUUAAPPAA")
        sp = P.build_spans(s, 100.0)
        self.assertEqual(sp[0], [0.25, 4.75])      # bridged over 2 U
        self.assertTrue(sp[1][1] < 17 * 0.5)       # never into the host sample at 17
        self.assertTrue(sp[-1][0] > 18 * 0.5)      # after the last host sample
        self.assertEqual(len(sp), 3)

    def test_never_crosses_host(self):
        self.assertEqual(len(P.build_spans(list("AAPAA"), 10.0)), 2)
        for a, b in P.build_spans(list("AAPAA"), 10.0):
            self.assertFalse(a <= 1.0 <= b)

    def test_nothing_without_attendees(self):
        self.assertEqual(P.build_spans(list("UUPPUU"), 10.0), [])

    def test_unreadable_tile_fails_closed(self):
        self.assertEqual(P.promote_unreadable(list("PXXPXXXXXP")), list("PUUPAAAAAP"))

    def test_spans_from_samples(self):
        samples = ([{"L": "", "C": "", "T": "Alex | Acme", "tile_on": True}] * 6
                   + [{"L": "", "C": "", "T": "Sam Taylor", "tile_on": True}] * 6
                   + [{"L": "Pat Lee", "C": "", "T": "", "tile_on": False}] * 6)
        r = P.spans_from_samples(samples, ["L", "C", "T"], HOSTS, 9.0)
        self.assertEqual(len(r["tile_spans"]), 1)
        self.assertEqual(len(r["full_spans"]), 1)
        self.assertIn("sam taylor", r["guests_seen"])


class Mutes(unittest.TestCase):
    def test_targets(self):
        self.assertEqual(P.name_targets({"words": "Sam", "kind": "name"}), ["Sam"])
        self.assertEqual(P.name_targets({"words": "Casey Van Doren", "kind": "name"}), ["Casey", "Van", "Doren"])
        self.assertEqual(P.name_targets({"words": "Pat and Robin", "kind": "name"}), ["Pat", "Robin"])

    def test_word_hits(self):
        words = [("Sweet,", 0.2, 1.5), ("here,", 5.0, 5.2), ("Sam,", 5.21, 5.49), ("as", 5.5, 5.6)]
        self.assertEqual(P.word_hits(words, ["Sam"]), [(5.21, 5.49)])
        self.assertEqual(P.word_hits(words, ["Robin"]), [])
        self.assertEqual(P.word_hits([("same", 1, 1.2), ("thing", 1.3, 1.5)], ["Sam"]), [(1, 1.2)])   # 3-letter prefix rule
        self.assertEqual(P.word_hits([("late", 1, 1.2), ("again", 1.3, 1.5)], ["Nate"]), [])   # a rhyme is not the name
        words = [("thanks", 0, 0.4), ("Casey", 0.5, 0.8), ("Vandorn", 0.85, 1.3), ("for", 1.4, 1.5)]
        self.assertEqual(P.word_hits(words, ["Casey", "Van", "Doren"])[0], (0.5, 1.3))   # surname covered too
        self.assertEqual(P.word_hits([("BJ.", 1, 1.3), ("big", 2, 2.2)], ["BJ"]), [(1, 1.3)])

    def test_cluster_passes(self):
        # three whisper passes see one name at slightly different times -> one range
        self.assertEqual(P.cluster_hits([(100.07, 101.34), (99.78, 100.42), (100.0, 100.28)]), [(99.78, 101.34)])
        self.assertEqual(len(P.cluster_hits([(1, 1.5), (5, 5.5)])), 2)


class Screen(unittest.TestCase):
    def test_patterns(self):
        self.assertEqual(P.regex_hit("write to sam@bakery.test", []), "email")
        self.assertIsNone(P.regex_hit("help@example.com", ["example.com"]))
        self.assertEqual(P.regex_hit("call +1 (555) 010-4477", []), "phone")
        self.assertEqual(P.regex_hit("sk-abcdefghijklmnop1234", []), "key")
        self.assertEqual(P.regex_hit("app.test/doc/abc?sk=Zx81kLmQ2", []), "secret link")
        self.assertEqual(P.regex_hit("Password: hunter22", []), "password")
        self.assertIsNone(P.regex_hit("Add Claude to Chrome", []))

    def test_cluster_never_makes_a_screen_sized_box(self):
        rects = {f"100,{y},300,30": [[0, 10]] for y in range(0, 1000, 36)}   # a scrolling list
        out = P.cluster_rects(rects, limit=150)
        for k in out:
            x, y, w, h = map(int, k.split(","))
            self.assertLessEqual(w, P.MAX_BOX[0])
            self.assertLessEqual(h, P.MAX_BOX[1])

    def test_boxes_40px_apart_stay_apart(self):
        out = P.cluster_rects({"480,88,76,16": [[0, 240]], "424,144,308,16": [[160, 180]]})
        self.assertEqual(len(out), 2)                    # merging would blur both areas for 240 s

    def test_whole_picture_box_is_kept_apart(self):
        rects = {"0,76,1920,928": [[0, 10]], "100,100,200,30": [[0, 10]]}
        out = P.cluster_rects(rects)
        self.assertIn("0,76,1920,928", out)
        self.assertEqual(len(out), 2)

    def test_flag_match(self):
        link = "chat.example.test/doc/Ab12Cd34?sk=Zx81kLmQ2"
        self.assertEqual(P.flag_match("Open chat.example.test/doc/Ab12Cd34?sk=Zx81kLmQ2 now", [link]), (5, 5 + len(link)))
        self.assertIsNone(P.flag_match("Claude", ["claude.example.test/doc/Ab12Cd34?sk=Zx81kLmQ2"]))   # a short word inside a flag
        self.assertEqual(P.flag_match("Ab12Cd34?sk=Zx81kLmQ2", [link]), (0, 21))                     # OCR split the link
        self.assertIsNotNone(P.flag_match("Weekly plan (Rivr's nofes) v", ["River's notes"]))           # an OCR misread
        self.assertIsNone(P.flag_match("Weekly plan (Team copy) v", ["River's notes"]))

    def test_sub_box_keeps_to_the_words(self):
        x, y, w, h = P.sub_box("Invoice for Bright Bakery today", 100, 50, 310, 30, 12, 25)
        self.assertGreater(x, 100)
        self.assertLess(w, 200)

    def test_screen_rects_boxes_flagged_text_everywhere(self):
        g = P.layout(1920, 1080, (0, 0, 1919, 1079))
        readings = [{"id": 0, "t": 0, "until": 3, "items": [["Bright Bakery invoice", 100, 100, 200, 30], ["Settings", 500, 100, 80, 30]]},
                    {"id": 1, "t": 30, "until": 33, "items": [["Bright Bakery invoice", 100, 100, 200, 30]]}]
        rects, items = P.screen_rects(readings, ["Bright Bakery"], [], [], g, 60)
        self.assertEqual(len(items), 2)
        self.assertEqual(sum(len(v) for v in rects.values()), 2)


class Vtt(unittest.TestCase):
    def test_zoom_transcript_has_speakers(self):
        v = ("WEBVTT\n\n1\n00:00:01.000 --> 00:00:04.500\nAlex Host: Welcome in. Time: 4 pm.\n\n"
             "2\n00:00:05.000 --> 00:00:07.000\nSam Attendee: Thanks, glad to be here.\n")
        c = P.parse_vtt(v)
        self.assertEqual(c[0]["speaker"], "Alex Host")
        self.assertEqual(c[0]["text"], "Welcome in. Time: 4 pm.")
        self.assertEqual(c[0]["start"], 1.0)
        self.assertEqual(c[1]["speaker"], "Sam Attendee")

    def test_captions_colon_is_not_a_speaker(self):
        v = ("WEBVTT\n\n00:00:01.000 --> 00:00:04.500\nWelcome in, everyone.\n\n"
             "00:00:05.000 --> 00:00:07.000\nThe rule is simple: keep it short.\n\n"
             "00:00:07.000 --> 00:00:09.000\nLet's start.\n")
        c = P.parse_vtt(v)
        self.assertEqual(c[1]["speaker"], "")
        self.assertEqual(c[1]["text"], "The rule is simple: keep it short.")


if __name__ == "__main__":
    unittest.main()
