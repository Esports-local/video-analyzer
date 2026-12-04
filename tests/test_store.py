"""결과 올리기 (pipeline/store.py): raw/<영상>/ 에 파일마다, 최종 analyzer.json 은 장르별 위치. 진짜 S3 는 안 부른다."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pipeline import genres, store


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def head_bucket(self, Bucket):
        return {}

    def upload_file(self, path, bucket, key, ExtraArgs=None):
        self.objects[key] = Path(path).read_bytes()

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[Key] = Body

    def get_paginator(self, name):
        fake = self

        class P:
            def paginate(self, Bucket, Prefix):
                yield {"Contents": [{"Key": k} for k in fake.objects if k.startswith(Prefix)]}
        return P()

    def delete_objects(self, Bucket, Delete):
        for o in Delete["Objects"]:
            self.objects.pop(o["Key"], None)


def write(root: Path, name: str, files: dict) -> Path:
    d = root / name
    for rel, data in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode())
    return d


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.s3 = FakeS3()
        self.patch = mock.patch.object(store, "client", return_value=self.s3)
        self.patch.start()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_drama_keys(self):
        d = write(Path(self.tmp.name), "ep1", {
            "analyzer.json": {"header": {"show": {"name": "100일의 거짓말", "episode": 1}}},
            "faces.json": {"faces": []}, "show.json": {}, "notes.json": {},
            "work/asr.json": {}, "work/job.log": b"log", "work/audio.wav": b"big",
            "faces/F1/5.0.jpg": b"jpg"})
        self.s3.objects["raw/ep1/faces/F9/old.jpg"] = b"old"  # 지난 분석의 얼굴
        m = store.publish(d, "drama")
        self.assertEqual(m["bundle_key"], "drama/100일의-거짓말/ep01/analyzer.json")
        keys = set(self.s3.objects)
        self.assertIn("drama/100일의-거짓말/ep01/analyzer.json", keys)
        for k in ("raw/ep1/faces.json", "raw/ep1/show.json", "raw/ep1/work/asr.json", "raw/ep1/work/job.log",
                  "raw/ep1/faces/F1/5.0.jpg", "raw/ep1/manifest.json"):
            self.assertIn(k, keys)
        self.assertNotIn("raw/ep1/work/audio.wav", keys)  # 큰 중간 파일은 안 올림
        self.assertNotIn("raw/ep1/notes.json", keys)      # 장르 옆 파일 목록에 없는 파일
        self.assertNotIn("raw/ep1/faces/F9/old.jpg", keys)
        self.assertNotIn("raw/ep1/analyzer.json", keys)   # analyzer.json 은 장르별 위치에만
        self.assertEqual(json.loads(self.s3.objects["raw/ep1/manifest.json"])["bundle_key"], m["bundle_key"])

    def test_lol_key_and_unsorted(self):
        h = {"context": {"match": {"league": "LCK", "name": "Grand final: GEN vs HLE", "year": 2026, "set": 1}}}
        self.assertEqual(genres.bundle_key("lol", h, "x"), "lol/lck/2026-grand-final-gen-vs-hle/set1/analyzer.json")
        self.assertEqual(genres.bundle_key("lol", {}, "game_1080"), "lol/_unsorted/game_1080/analyzer.json")

    def test_genres_file(self):
        store.publish_genres()
        body = json.loads(self.s3.objects["config/genres.json"])
        self.assertEqual([g["key"] for g in body["genres"]], ["lol", "drama"])


if __name__ == "__main__":
    unittest.main()
