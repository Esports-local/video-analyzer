"""드라마 vlm 단계 (pipeline/drama/vlm.py): 프레임 시각, 응답 검사, 묶음 재사용, analyzer.json 에 붙이기. Gemini 는 가짜."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pipeline.drama import bundle, vlm
from tests.test_drama_bundle import META, make, stage


class FakeGemini:
    def __init__(self):
        self.calls = 0

    def generate_json_parts(self, system, parts, schema, **kw):
        self.calls += 1
        ids = [json.loads(p["text"])["cut_id"] for p in parts if "text" in p and p["text"].startswith("{")]
        keep = ids[:-1] if len(ids) > 1 else ids  # 여러 컷이면 마지막 컷을 일부러 빠뜨림 (다시 물으면 답함)
        cuts = [{"cut_id": i, "desc": "가경이 문을 연다" * 10, "action": "walk", "emotion": "odd", "intensity": 9,
                 "same_as_prev": i != ids[0]} for i in keep]
        return json.dumps({"cuts": cuts}), {"promptTokenCount": 100, "candidatesTokenCount": 10}


class VlmTest(unittest.TestCase):
    def test_frame_times(self):
        cut = lambda a, b: {"fields": {"from_sec": a, "to_sec": b}}
        p = vlm.DEFAULT_PARAMS
        self.assertEqual(vlm.frame_times(cut(0, 1.2), p), [0.6])            # 짧은 컷은 가운데 한 장
        self.assertEqual(vlm.frame_times(cut(10, 16), p), [11.0, 13.0, 15.0])  # 2초마다
        self.assertEqual(len(vlm.frame_times(cut(0, 60), p)), p["max_frames_per_cut"])

    def test_run_checks_reuses_and_bundles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep1"
            make(root)
            stage(root / "work", "header", {"show": {"name": "작품", "episode": 1, "overview": "줄거리"}, "cast": META["cast"]})
            gem = FakeGemini()
            with mock.patch.object(vlm, "_jpeg", return_value={"inlineData": {"mimeType": "image/jpeg", "data": "x"}}), \
                 mock.patch.object(vlm, "_frame_size", return_value=(448, 252)):
                out = json.loads(vlm.run(Path("ep1.mp4"), root, {"chunk_size": 2}, client=gem).read_text())["result"]
                self.assertEqual(gem.calls, 3)  # 컷 3개를 2개씩 + 빠진 컷 한 번 더
                vlm.run(Path("ep1.mp4"), root, {"chunk_size": 2}, client=gem)
                self.assertEqual(gem.calls, 3)  # 같은 묶음은 지난 응답
            d = bundle.build(root, META)
        c = out["cuts"]
        self.assertEqual(len(c[0]["desc"]), vlm.DESC_MAX)                # 40자로 자름
        self.assertEqual((c[0]["emotion"], c[0]["intensity"]), ("none", 3))  # 목록 밖 값 → none, 0~3
        self.assertEqual(c[1]["desc"][:3], "가경이")                       # 빠졌던 컷은 다시 물어 채움
        self.assertEqual(out["cuts_described"], 3)
        self.assertEqual(out["usage"]["calls"], 3)
        self.assertEqual(d["schema_version"], "3.4.0")
        self.assertEqual(d["segments"][0]["fields"]["vision"]["action"], "walk")
        self.assertEqual(d["header"]["vision"]["cuts_described"], 3)
        self.assertIn("[줄거리] 줄거리", vlm.show_text({"show": {"name": "작품", "overview": "줄거리"}}, {}))


if __name__ == "__main__":
    unittest.main()
