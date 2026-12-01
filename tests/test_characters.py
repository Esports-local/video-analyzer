"""characters 단계 (드라마 등장인물): 군집화 · 배우 맞추기 · 결과 모양. 모델·영상은 쓰지 않는다 (가짜 얼굴)."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pipeline.drama import characters
from pipeline.schema import Segment


def unit(*v):
    a = np.zeros(512, np.float32)
    a[: len(v)] = v
    return a / np.linalg.norm(a)


A, B, C = unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)


class ClusterTest(unittest.TestCase):
    def test_groups_by_similarity_and_drops_small(self):
        emb = np.stack([A, unit(1, 0.1, 0), unit(1, -0.1, 0), B, unit(0.1, 1, 0), unit(0, 1, 0.1), unit(0, 0.1, 1), C])
        labels = characters.cluster(emb, np.ones(len(emb)), threshold=0.45, min_size=3)
        self.assertEqual(labels[:3], [labels[0]] * 3)
        self.assertEqual(labels[3:6], [labels[3]] * 3)
        self.assertNotEqual(labels[0], labels[3])
        self.assertEqual(labels[6:], [None, None])  # C 는 2개라 버림
        self.assertEqual(characters.cluster(np.zeros((0, 512), np.float32), np.zeros(0), 0.45, 3), [])


class MatchTest(unittest.TestCase):
    def test_best_cast_over_threshold(self):
        cast = np.stack([A, B])
        self.assertEqual(characters.match(unit(1, 0.2, 0), [10, 20], cast, 0.3)[0], 10)
        pid, score = characters.match(C, [10, 20], cast, 0.3)
        self.assertEqual((pid, round(score, 3)), (None, 0.0))  # 닮은 배우가 없으면 붙이지 않고 점수만
        self.assertEqual(characters.match(A, [], np.zeros((0, 512), np.float32), 0.3), (None, None))


def face(emb, score=0.9, box=(100, 100, 200, 220)):
    return SimpleNamespace(bbox=np.array(box, np.float32), det_score=score, normed_embedding=emb)


class MergeTest(unittest.TestCase):
    def test_same_actor_merged_and_relabeled(self):
        groups = [([0, 1, 2, 3, 4], None, 0.15),   # 얼굴은 가장 많지만 못 맞춤 → 뒤로
                  ([5, 6, 7], 10, 0.6),
                  ([8, 9], 20, 0.5),
                  ([10, 11], 10, 0.35)]           # 10 이 두 군집으로 갈라짐 → 합침
        out = characters.merge_by_person(groups)
        self.assertEqual([(len(i), p, s, c) for i, p, s, c in out],
                         [(5, 10, 0.6, 2), (2, 20, 0.5, 1), (5, None, 0.15, 1)])
        self.assertEqual(sorted(out[0][0]), [5, 6, 7, 10, 11])


class RunTest(unittest.TestCase):
    def test_result_shape_with_cast(self):
        segs = [Segment(id=1, start_sec=0.0, end_sec=3.0), Segment(id=2, start_sec=3.5, end_sec=10.0)]
        # 프레임 i = i초. 3초는 전환 구간(1번 끝 3.0 ~ 2번 시작 3.5)이라 건너뜀
        per_frame = {0: [face(A)], 1: [face(A)], 2: [face(A, 0.95)], 3: [face(B)], 4: [face(A), face(B)],
                     5: [face(B), face(A, 0.5)],               # 검출 점수가 낮은 A 는 버림
                     6: [face(B)], 7: [face(B, 0.9, (0, 0, 10, 10))]}  # 작은 얼굴은 버림
        frames = [np.zeros((1080, 1920, 3), np.uint8) for _ in range(8)]

        class App:
            def get(self, img):
                return per_frame[App.i]

        def frames_iter(*a, **k):
            for i, f in enumerate(frames):
                App.i = i
                yield f

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "work").mkdir()
            (work / "work" / "segments.json").write_text(json.dumps(
                {"stage": "segments", "episode": "x", "result": {"segments": [s.model_dump() for s in segs]}}))
            cast = [{"tmdb_person_id": 10, "photo_url": "http://p/a.jpg"}, {"tmdb_person_id": 20, "photo_url": "http://p/b.jpg"}]
            photos = {"http://p/a.jpg": A.tolist(), "http://p/b.jpg": None}  # b 는 사진에서 얼굴을 못 찾음
            with mock.patch.object(characters, "load_model", return_value=App()), \
                 mock.patch.object(characters, "frame_size", return_value=(1920, 1080)), \
                 mock.patch.object(characters.media, "iter_frames", frames_iter), \
                 mock.patch.object(characters, "photo_embedding", side_effect=lambda app, url: photos[url]) as dl, \
                 mock.patch.object(characters, "crop_thumb", return_value="data:image/jpeg;base64,eHg="), \
                 mock.patch.object(characters.time, "sleep"):
                params = {"sample_fps": 1.0, "cast": cast, "photo_cache": str(work / "shared" / "cast_photos.json")}
                path = characters.run(Path("v.mp4"), work, params)
                out = json.loads(path.read_text())
                again = json.loads(characters.run(Path("v.mp4"), work, params).read_text())  # 다른 회차처럼 같은 캐시로 한 번 더
            cache = json.loads((work / "shared" / "cast_photos.json").read_text())
            best = (work / "faces" / "F1" / "best.jpg").read_bytes()  # 썸네일은 파일로 (DB 에 이미지를 넣지 않는다)
            sample_files = sorted(p.name for p in (work / "faces" / "F1").glob("*.jpg"))

        r = out["result"]
        self.assertEqual(r["cast"], {"given": 2, "embedded": 1, "downloaded": 2})
        self.assertEqual(len(cache), 2)
        self.assertEqual(again["result"]["cast"]["downloaded"], 0)  # 같은 주소는 다시 안 받음 (얼굴 없는 사진도)
        self.assertEqual(dl.call_count, 2)
        f1, f2 = r["faces"]
        self.assertEqual((f1["id"], f1["count"], f1["segment_ids"], f1["scene_count"]), ("F1", 4, [1, 2], 2))
        self.assertEqual((f1["tmdb_person_id"], f1["best_time_sec"], f1["thumb_path"], f1["thumb_url"]), (10, 2.0, "faces/F1/best.jpg", None))
        self.assertEqual(best, b"xx")
        self.assertEqual([s["thumb_path"] for s in f1["samples"]], ["faces/F1/2.0.jpg", "faces/F1/4.0.jpg"])  # 장면마다 검출 점수가 가장 높은 한 장
        self.assertEqual(sample_files, ["2.0.jpg", "4.0.jpg", "best.jpg"])
        self.assertEqual((f2["id"], f2["count"], f2["segment_ids"], f2["tmdb_person_id"]), ("F2", 3, [2], None))
        self.assertEqual(f1["times"], [0.0, 1.0, 2.0, 4.0])  # 얼굴이 나온 시각 (말한 사람 정할 때 씀)
        self.assertEqual(out["params"]["cast_count"], 2)
        self.assertNotIn("cast", out["params"])  # 배우 목록은 결과 설정에 넣지 않음


class CropTest(unittest.TestCase):
    def test_crop_thumb(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("opencv 없음 (CI)")
        uri = characters.crop_thumb(np.full((1080, 1920, 3), 128, np.uint8), (0.4, 0.4, 0.5, 0.6), 64)
        self.assertTrue(uri.startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()
