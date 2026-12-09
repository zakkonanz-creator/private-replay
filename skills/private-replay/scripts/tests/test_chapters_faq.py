"""Chapter and FAQ checks (no video): python3 -m unittest discover -s skills/private-replay/scripts/tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapters_faq as X  # noqa: E402
import trimlib as T  # noqa: E402

HOSTS = ["Alex", "Jordan Rivera"]
CHAT_OLD = ("00:01:05\tSam Attendee:\tIs the extension free?\n"
            "00:01:20\tAlex Host:\tYes. Guide: https://example.com/guide\n"
            "continued on a second line\n"
            "00:02:45\tSam Attendee:\tmy notes https://example.org/private-notes\n")
CHAT_NEW = ("00:01:05 From  Riley Guest  to  Everyone:\n\tWhat if it gets stuck?\n"
            "00:01:30 From  Jordan Rivera | Acme  to  Everyone:\n\tIt stops and asks. https://example.com/setup?step=2\n")


def cues(n=40, step=10.0, speaker=""):
    return [{"start": i * step, "end": i * step + 9, "speaker": speaker, "text": f"line {i}"} for i in range(n)]


class Chat(unittest.TestCase):
    def test_old_layout(self):
        c = X.parse_chat(CHAT_OLD)
        self.assertEqual(len(c), 3)
        self.assertEqual(c[1]["who"], "Alex Host")
        self.assertIn("second line", c[1]["text"])
        self.assertEqual(c[0]["t"], 65)

    def test_new_layout(self):
        c = X.parse_chat(CHAT_NEW)
        self.assertEqual([m["who"] for m in c], ["Riley Guest", "Jordan Rivera | Acme"])
        self.assertEqual(c[0]["text"], "What if it gets stuck?")

    def test_team(self):
        self.assertTrue(X.is_team("Alex Host", HOSTS, []))
        self.assertTrue(X.is_team("Morgan | Acme", HOSTS, ["Acme"]))
        self.assertFalse(X.is_team("Sam Attendee", HOSTS, ["Acme"]))

    def test_names(self):
        chat = X.parse_chat(CHAT_OLD + CHAT_NEW)
        names = X.attendee_names(chat, cues(speaker="Casey Lane"), HOSTS, [], extra=["Robin"])
        self.assertTrue({"sam", "attendee", "riley", "casey", "lane", "robin"} <= names)
        self.assertNotIn("alex", names)
        self.assertNotIn("jordan", names)


class Chapters(unittest.TestCase):
    def setUp(self):
        self.fc = X.final_cues(cues(), 0, 400, [[100, 150]], T.replay_to_final)

    def test_final_cues_skip_cut_lines(self):
        self.assertNotIn(120.0, [c["start"] for c in self.fc])
        self.assertEqual(self.fc[10]["f"], 100.0)      # the line at 150 s lands at 100 s

    def test_times_from_code(self):
        data = {"chapters": [{"line": 2, "title": "Welcome"}, {"line": 10, "title": "Setting up — the form"},
                             {"line": 12, "title": "Too close"}, {"line": 20, "title": "Q&A: wording"}]}
        ch, errors, notes = X.check_chapters(data, self.fc, 350, set())
        self.assertEqual(errors, [])
        self.assertEqual(ch[0]["t"], 0.0)                         # first chapter is 0:00
        self.assertEqual([c["title"] for c in ch], ["Welcome", "Setting up, the form", "Q&A: wording"])
        self.assertTrue(any("60 s" in n for n in notes))

    def test_errors(self):
        _, errors, _ = X.check_chapters({"chapters": [{"line": 999, "title": "x"}, {"line": 3, "title": "Ask Sam"}]},
                                        self.fc, 350, {"sam"})
        self.assertEqual(len(errors), 2)
        _, errors, _ = X.check_chapters({"wrong": []}, self.fc, 350, set())
        self.assertEqual(len(errors), 1)


class Faq(unittest.TestCase):
    def setUp(self):
        self.chat = X.parse_chat(CHAT_OLD)
        self.fc = X.final_cues(cues(), 0, 400, [], T.replay_to_final)
        self.names = X.attendee_names(self.chat, [], HOSTS, [])

    def test_checks(self):
        data = {"links": [{"url": "https://example.com/guide", "label": "Setup guide"},
                          {"url": "https://example.org/private-notes", "label": "Notes"},    # an attendee posted it
                          {"url": "https://example.com/made-up", "label": "Invented"}],
                "questions": [{"q": "Is it free?", "a": "Yes.", "refs": ["C0", "C1"]},
                              {"q": "What did Sam ask?", "a": "x", "refs": ["C0"]},       # a name
                              {"q": "Where?", "a": "Here.", "refs": ["C99"]},             # fake ref
                              {"q": "Help?", "a": "See https://example.com/other", "refs": ["T3"]}]}
        faq, dropped = X.check_faq(data, self.chat, self.fc, self.names, HOSTS, [])
        self.assertEqual([l["url"] for l in faq["links"]], ["https://example.com/guide"])
        self.assertEqual([q["q"] for q in faq["questions"]], ["Is it free?"])
        self.assertEqual(len(dropped), 5)

    def test_render(self):
        faq = {"links": [{"url": "https://example.com/a?b=1&c=2", "label": "A <b>"}], "questions": [{"q": "Q?", "a": "A.", "refs": []}]}
        self.assertIn("&amp;c=2", X.faq_html(faq))
        self.assertIn("A &lt;b&gt;", X.faq_html(faq))
        self.assertIn("[A <b>](https://example.com/a?b=1&c=2)", X.faq_md(faq))


if __name__ == "__main__":
    unittest.main()
