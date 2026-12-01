"""드라마 subtitles 단계 (pipeline/drama/subtitles.py): 한국어가 아닌 대사만, 점수 높은 읽기, analyzer.json 대사 칸. OCR 은 가짜."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from pipeline.drama import bundle, subtitles
from tests.test_drama_bundle import META, make


class FakeOcr:
    def __call__(self, img):
        t = float(img[0, 0, 0])  # read_roi 가짜가 시각을 첫 픽셀에 넣는다
        if t <= 20:
            return [([[0, 40], [100, 40], [100, 60], [0, 60]], "둘째 줄", 0.9),
                    ([[0, 0], [100, 0], [100, 20], [0, 20]], "첫 줄", 0.8),
                    ([[0, 70], [100, 70], [100, 90], [0, 90]], "i{∠131Y", 0.62)], None  # 반쪽 상자 → 버림
        return [([[0, 0], [1, 0], [1, 1], [0, 1]], "흐림", 0.3)], None  # 0.8 아래 조각은 버림


class SubtitlesTest(unittest.TestCase):
    def test_times(self):
        p = subtitles.DEFAULT_PARAMS
        self.assertEqual(subtitles.times(10.0, 10.8, p), [10.4])
        self.assertEqual(subtitles.times(10.0, 20.0, p), [13.0, 16.0, 18.5])

    def test_reads_non_korean_lines(self):
        fake_roi = lambda video, t, roi: np.full((4, 4, 3), int(t), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep1"
            make(root)  # 대사 1 은 ko, 대사 2 는 ja (19.7~21초)
            with mock.patch.object(subtitles, "read_roi", side_effect=fake_roi):
                out = json.loads(subtitles.run(Path("ep1.mp4"), root, engine=FakeOcr()).read_text())["result"]
            d = bundle.build(root, META)
        self.assertEqual([x["line_id"] for x in out["lines"]], [2])          # 한국어 대사는 안 읽음
        self.assertEqual(out["lines"][0]["text"], "첫 줄 둘째 줄")           # 위에서 아래로
        self.assertEqual(out["read"], 1)
        ja = d["segments"][1]["children"][0]["fields"]
        self.assertEqual((ja["subtitle"], ja["subtitle_score"]), ("첫 줄 둘째 줄", 0.85))
        self.assertNotIn("subtitle", d["segments"][0]["children"][0]["fields"])

    def test_padding_and_only_lines(self):
        seen = []
        class Ocr:
            def __call__(self, img):
                seen.append(img.shape)
                return [([[0, 0], [1, 0], [1, 1], [0, 1]], "새 자막", 0.99)], None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep1"
            make(root)
            (root / "work" / "subtitles.json").write_text(json.dumps(
                {"stage": "subtitles", "result": {"lines": [{"line_id": 2, "text": "옛 자막", "score": 0.9, "t": 20.0}], "read": 1}}))
            with mock.patch.object(subtitles, "read_roi", return_value=np.zeros((4, 4, 3), np.uint8)):
                kept = json.loads(subtitles.run(Path("ep1.mp4"), root, {"only_lines": [99]}, engine=Ocr()).read_text())["result"]
                redo = json.loads(subtitles.run(Path("ep1.mp4"), root, {"only_lines": [2]}, engine=Ocr()).read_text())["result"]
        self.assertEqual(kept["lines"][0]["text"], "옛 자막")   # 고른 줄이 아니면 지난 결과
        self.assertEqual(redo["lines"][0]["text"], "새 자막")
        self.assertEqual(seen[0][:2], (64, 64))                   # 4x4 + 둘레 30px


if __name__ == "__main__":
    unittest.main()
