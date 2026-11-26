import unittest

import numpy as np

from pipeline.game import killfeed
from pipeline.schema import TimelineEvent, TimelineResult

CFG = {"x": 0, "y": 0, "w": 380, "h": 300, "right": 351, "pitch": 67, "band_h": 63, "icon": 43,
       "victim_dx": -50, "killer_dx": -134}


def band(img, y, color, x0=220):
    """오른쪽 끝 351 에 붙은 진영 색 띠 (BGR)."""
    img[y:y + 63, x0:351] = color


class BandsTest(unittest.TestCase):
    def test_finds_rows_and_splits_stacked_same_color(self):
        img = np.zeros((300, 380, 3), np.uint8)
        band(img, 20, (40, 40, 220))            # 빨강 한 줄
        band(img, 120, (220, 120, 30))          # 파랑 두 줄이 붙음
        band(img, 187, (220, 120, 30))
        got = sorted((s, (y0 + y1) // 2) for s, y0, y1 in killfeed.bands(img, CFG))
        self.assertEqual([s for s, _ in got], ["blue", "blue", "red"])
        centers = sorted(c for s, c in got if s == "blue")
        self.assertLess(abs(centers[0] - 151), 4)
        self.assertLess(abs(centers[1] - 218), 4)

    def test_ignores_bar_not_at_right_edge(self):
        img = np.zeros((300, 380, 3), np.uint8)
        band(img, 20, (40, 40, 220), x0=100)
        img[20:83, 251:351] = 0                 # 오른쪽 끝이 251 → 줄 아님
        self.assertEqual(killfeed.bands(img, CFG), [])


class MergeAssignTest(unittest.TestCase):
    def test_merge_same_row_and_assign_in_time_order(self):
        seen = [{"side": "red", "killer": "red_top", "victim": "blue_jungle", "score": 0.8, "t": 10.0},
                {"side": "red", "killer": "red_top", "victim": "blue_jungle", "score": 0.9, "t": 12.0},  # 같은 줄
                {"side": "red", "killer": "red_top", "victim": "blue_mid", "score": 0.9, "t": 15.5}]
        feed = killfeed.merge(seen, 8.0)
        self.assertEqual([(f["victim"], f["first"]) for f in feed], [("blue_jungle", 10.0), ("blue_mid", 15.5)])
        # 같은 선수가 5초 사이 두 번: 창이 겹쳐도 시간순으로 한 줄씩
        kills = [{"id": 1, "t": 10.5, "side": "red", "killer": "red_top"},
                 {"id": 2, "t": 16.0, "side": "red", "killer": "red_top"},
                 {"id": 3, "t": 30.0, "side": "red", "killer": "red_top"}]   # 맞는 줄 없음
        got = {k: v["victim"] for k, v in killfeed.assign(kills, feed, 1.0, 6.0).items()}
        self.assertEqual(got, {1: "blue_jungle", 2: "blue_mid"})


class ApplyTest(unittest.TestCase):
    def test_killfeed_overrides_victims_and_marks_source(self):
        from pipeline.game.timeline import apply_killfeed
        ev = lambda i, t, killer, victims: TimelineEvent(
            id=i, type="kill", team="red", start_sec=t, end_sec=t, value_before=0, value_after=1, source="opgg",
            players={"killer": [killer], **({"victims": victims} if victims else {})})
        tl = TimelineResult(events=[ev(1, 10.5, "HLE Zeus", None), ev(2, 40.0, "HLE Zeus", ["GEN Kin"])],
                            players={"red_top": "HLE Zeus", "blue_jungle": "GEN Canyon", "blue_top": "GEN Kin"},
                            source="opgg")
        feed = [{"side": "red", "killer": "red_top", "victim": "blue_jungle", "score": 0.9, "first": 10.0, "last": 14.0}]
        self.assertEqual(apply_killfeed(tl, feed, 1.0, 6.0), 1)
        self.assertEqual((tl.events[0].players["victims"], tl.events[0].victim_source), (["GEN Canyon"], "killfeed"))
        self.assertEqual((tl.events[1].players["victims"], tl.events[1].victim_source), (["GEN Kin"], "kda"))


if __name__ == "__main__":
    unittest.main()
