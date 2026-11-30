"""장르별 요청: 장르 정의(pipeline/genres.py), 드라마 header 단계(pipeline/drama/header.py), /jobs 요청 모양."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pydantic import TypeAdapter, ValidationError

from api.jobs.schemas import JobCreate
from pipeline import genres
from pipeline.drama import characters
from pipeline.drama import header as drama_header
from pipeline.schema import DramaCastMember


class GenresTest(unittest.TestCase):
    def test_check_stages(self):
        genres.check("drama", ["header", "asr", "characters"])
        with self.assertRaises(ValueError):
            genres.check("drama", ["roi_ocr"])  # 드라마는 중계 화면 OCR 없음
        with self.assertRaises(ValueError):
            genres.check("lol", ["characters"])
        with self.assertRaises(ValueError):
            genres.check("variety", ["asr"])  # 예능은 뺐다

    def test_context_to_stage_params(self):
        lol = genres.stage_params("lol", {"match": 1, "set": 2, "terms_extra": [{"text": "룰러"}], "cut_fixes": []},
                                  {"asr": {"model": "medium"}})
        self.assertEqual(lol, {"header": {"match": 1, "set": 2}, "asr": {"terms_extra": [{"text": "룰러"}], "model": "medium"}})
        drama = genres.stage_params("drama", {"tmdb_query": "작품", "episode": 3}, None)
        self.assertEqual(drama, {"segments": {"layout": None}, "header": {"tmdb_query": "작품", "episode": 3}})
        self.assertEqual(genres.module_of("drama", "header"), "pipeline.drama.header")
        self.assertIsNone(genres.module_of("lol", "header"))


class JobSchemaTest(unittest.TestCase):
    adapter = TypeAdapter(JobCreate)

    def test_split_by_genre(self):
        lol = self.adapter.validate_python({"job_id": "a", "video": "g.mp4", "stages": ["asr"], "genre": "lol",
                                            "context": {"match": 1, "set": 2}})
        self.assertEqual((type(lol).__name__, lol.context.match), ("LolJob", 1))
        drama = self.adapter.validate_python({"job_id": "b", "video": "d.mp4", "stages": ["header"], "genre": "drama",
                                              "context": {"tmdb_query": "작품", "episode": 1}})
        self.assertEqual((type(drama).__name__, drama.context.tmdb_query), ("DramaJob", "작품"))

    def test_rejects_wrong_shape(self):
        bad = [
            {"genre": "drama", "context": {"match": 1, "tmdb_query": "x"}},  # 드라마에 LoL 칸
            {"genre": "variety", "context": {}},                             # 모르는 장르
            {"context": {}},                                                 # 장르 없음
        ]
        for body in bad:
            with self.assertRaises(ValidationError, msg=body):
                self.adapter.validate_python({"job_id": "c", "video": "v.mp4", "stages": ["asr"], **body})


class DramaHeaderTest(unittest.TestCase):
    def test_run_with_korean_names(self):
        responses = {
            "/search/tv": {"results": [{"id": 9, "name": "작품"}]},
            "/tv/9/aggregate_credits": {"cast": [
                {"id": 1, "name": "Kim A", "roles": [{"character": "Hero"}], "profile_path": "/a.jpg", "order": 0},
                {"id": 2, "name": "배우2", "roles": [{"character": "Friend"}], "profile_path": None, "order": 1}]},
        }

        def get(url, params=None, headers=None, timeout=None):
            return mock.Mock(status_code=200, json=lambda: responses[url.removeprefix(drama_header.BASE)])

        with tempfile.TemporaryDirectory() as tmp:
            work, names = Path(tmp) / "ep1", Path(tmp) / "names_ko.json"
            names.write_text(json.dumps({"9": {"cast": {"1": ["김에이", "주인공"]}}}), encoding="utf-8")
            with mock.patch.dict("os.environ", {"TMDB_ACCESS_TOKEN": "t"}), \
                 mock.patch.object(drama_header.httpx, "get", side_effect=get), \
                 mock.patch.object(drama_header, "NAMES_KO", names), \
                 mock.patch.object(drama_header.korean, "__defaults__", (names,)), \
                 mock.patch.object(drama_header.time, "sleep"):
                out = json.loads(drama_header.run(Path("ep1.mp4"), work, {"tmdb_query": "작품", "episode": 1}).read_text())
            self.assertEqual(characters.header_cast(work), [{"tmdb_person_id": 1, "photo_url": drama_header.PHOTO + "/a.jpg"}])
        r = out["result"]
        self.assertEqual(r["show"], {"query": "작품", "episode": 1, "tmdb_id": 9, "name": "작품"})
        self.assertEqual([(c["actor"], c["role"]) for c in r["cast"]], [("김에이", "주인공"), ("배우2", "Friend")])
        self.assertIsNone(r["error"])

    def test_no_key_keeps_going(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {}, clear=True):
            out = json.loads(drama_header.run(Path("ep1.mp4"), Path(tmp), {"tmdb_query": "작품"}).read_text())
        self.assertIn("TMDB_ACCESS_TOKEN", out["result"]["error"])
        self.assertEqual(out["result"]["cast"], [])

    def test_terms_from_header(self):
        h = {"show": {}, "cast": [{"actor": "김유정", "role": "이가경 / 금서희 (아역)"}, {"actor": "Kim A", "role": "사토 신이치"},
                                  {"actor": "이석", "role": "경찰 1"}]}
        self.assertEqual([(t["text"], t["kind"]) for t in drama_header.terms(h)],
                         [("이가경", "character"), ("금서희", "character"), ("김유정", "actor"), ("사토 신이치", "character")])

    def test_korean_table_in_repo_is_valid(self):
        table = json.loads(drama_header.NAMES_KO.read_text(encoding="utf-8"))
        cast = [DramaCastMember(tmdb_person_id=140335, actor="김유정", role="Lee Ga-kyung / Keum Seo-hee")]
        self.assertEqual(drama_header.korean(293607, cast)[0].role, "이가경 / 금서희")
        for show, entry in table.items():
            if not show.startswith("_"):
                self.assertTrue(all(isinstance(v, list) and len(v) == 2 for v in entry["cast"].values()), show)


if __name__ == "__main__":
    unittest.main()
