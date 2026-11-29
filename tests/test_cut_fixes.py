import unittest

from pipeline.game import cut_fixes


def seg(i, a, b, t_in, t_out, kind, gs=None, ge=None):
    return {"id": i, "start_sec": a, "end_sec": b, "transition_in": t_in, "transition_out": t_out, "kind": kind,
            "game_start": gs, "game_end": ge}


SEGMENTS = {
    "layout": "configs/lol/lck_2026.json",
    "transitions": [{"id": 1, "kind": "cut", "start_sec": 10.0, "end_sec": 10.0, "black": False},
                    {"id": 2, "kind": "wipe", "start_sec": 20.0, "end_sec": 21.0, "black": False},
                    {"id": 3, "kind": "cut", "start_sec": 30.0, "end_sec": 30.0, "black": False}],
    "segments": [seg(1, 0.0, 10.0, None, 1, "live", "01:00", "01:10"),
                 seg(2, 10.0, 20.0, 1, 2, "live", "01:10", "01:20"),
                 seg(3, 21.0, 30.0, 2, 3, "replay"),
                 seg(4, 30.0, 40.0, 3, None, "live", "01:40", "01:50")],
    "game": {"start_sec": 0.0, "end_sec": 40.0},
}


class ApplyTest(unittest.TestCase):
    def test_no_fixes_keeps_structure(self):
        out, info = cut_fixes.apply(SEGMENTS, [])
        self.assertEqual([(t["id"], t["start_sec"]) for t in out["transitions"]], [(1, 10.0), (2, 20.0), (3, 30.0)])
        self.assertEqual([(s["start_sec"], s["end_sec"], s["kind"]) for s in out["segments"]],
                         [(0.0, 10.0, "live"), (10.0, 20.0, "live"), (21.0, 30.0, "replay"), (30.0, 40.0, "live")])
        self.assertEqual(info, {"moved": 0, "removed": 0, "added": 0, "stale": 0, "overlap": 0})

    def test_move_remove_add_and_kind_by_overlap(self):
        fixes = [{"transition_id": 1, "orig_start_sec": 10.0, "orig_kind": "cut", "start_sec": 12.0},   # 옮김
                 {"transition_id": 3, "orig_start_sec": 30.0, "orig_kind": "cut", "removed": True},      # 전환 아님
                 {"transition_id": None, "start_sec": 35.0, "kind": "cut"}]                              # 추가
        out, info = cut_fixes.apply(SEGMENTS, fixes)
        self.assertEqual(info, {"moved": 1, "removed": 1, "added": 1, "stale": 0, "overlap": 0})
        self.assertEqual([(t["id"], t["kind"], t["start_sec"], t["end_sec"], t.get("source")) for t in out["transitions"]],
                         [(1, "cut", 12.0, 12.0, "human"), (2, "wipe", 20.0, 21.0, None), (3, "cut", 35.0, 35.0, "human")])
        got = [(s["start_sec"], s["end_sec"], s["transition_in"], s["transition_out"], s["kind"]) for s in out["segments"]]
        self.assertEqual(got, [(0.0, 12.0, None, 1, "live"), (12.0, 20.0, 1, 2, "live"),
                               (21.0, 35.0, 2, 3, "replay"),   # 21~30 replay 9초 > 30~35 live 5초
                               (35.0, 40.0, 3, None, "live")])
        self.assertEqual((out["segments"][0]["game_start"], out["segments"][0]["game_end"]), ("01:00", "01:20"))
        self.assertIsNone(out["segments"][2]["game_start"])
        self.assertEqual(SEGMENTS["transitions"][0]["start_sec"], 10.0)  # 원본은 그대로

    def test_stale_and_overlap_skipped(self):
        fixes = [{"transition_id": 2, "orig_start_sec": 20.5, "orig_kind": "wipe", "start_sec": 25.0},  # 원래 시각이 다름
                 {"transition_id": 1, "orig_start_sec": 10.0, "orig_kind": "dissolve", "removed": True},  # 종류가 다름
                 {"transition_id": None, "start_sec": 20.5, "end_sec": 20.8, "kind": "cut"}]           # wipe 와 겹침
        out, info = cut_fixes.apply(SEGMENTS, fixes)
        self.assertEqual((info["stale"], info["overlap"], info["added"]), (2, 1, 1))
        self.assertEqual(len(out["transitions"]), 3)

    def test_move_onto_another_cut_is_overlap(self):
        fixes = [{"transition_id": 1, "orig_start_sec": 10.0, "orig_kind": "cut", "start_sec": 30.0}]  # 3번 컷과 같은 시각
        out, info = cut_fixes.apply(SEGMENTS, fixes)
        self.assertEqual((info["moved"], info["overlap"]), (1, 1))
        self.assertEqual([t["start_sec"] for t in out["transitions"]], [20.0, 30.0])


if __name__ == "__main__":
    unittest.main()
