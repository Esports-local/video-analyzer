"""HTTP 서버 스모크 테스트. 분석 단계는 돌리지 않는다 (CI 에 torch 등을 설치하지 않음)."""

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from pipeline.stages import IMPLEMENTED, STAGES


class AppTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_genres_export(self):
        """장르 정의 한 곳(pipeline/genres.py) → MinIO config/genres.json (export). api·ui 는 이것만 읽는다."""
        from pipeline import genres

        body = genres.export()
        g = {x["key"]: x for x in body["genres"]}
        self.assertEqual(list(g), ["lol", "drama"])
        self.assertEqual(g["lol"]["stages"], ["header", "preprocess", "segments", "roi_ocr", "asr", "timeline", "context", "shorts"])
        self.assertEqual(g["drama"]["stages"], ["header", "preprocess", "segments", "asr", "subtitles", "characters", "voice", "vlm", "highlights"])
        self.assertEqual(g["drama"]["stage_info"]["header"]["label"], "작품·출연진")  # 장르가 바꾼 이름
        self.assertEqual(g["lol"]["stage_info"]["header"]["label"], "경기 정보")
        self.assertEqual([f["name"] for f in g["drama"]["form"]["fields"]], ["tmdb_query", "episode"])
        self.assertEqual((g["lol"]["apply_stages"], g["drama"]["apply_stages"]), (["context", "shorts"], ["vlm", "highlights"]))
        self.assertEqual((body["default"], body["default_upload"]), ("lol", "drama"))

    def test_job_exit_reason(self):
        """신호로 죽은 작업은 로그 끝 대신 그 사실을 (SIGKILL = 대개 메모리 부족, 12-04)."""
        import signal
        from types import SimpleNamespace
        from api.jobs import views as jv

        job = SimpleNamespace(current_stage="voice", log_path=Path("/nonexistent/job.log"))
        self.assertIn("메모리 부족", jv._exit_reason(job, -signal.SIGKILL))
        self.assertIn("voice 단계", jv._exit_reason(job, -signal.SIGKILL))
        self.assertIn("SIGSEGV", jv._exit_reason(job, -signal.SIGSEGV))
        self.assertEqual(jv._exit_reason(job, 1), "종료 코드 1 (voice 단계)")

    def test_health(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["stages"], list(STAGES))
        self.assertEqual(res.json()["implemented"], list(IMPLEMENTED))

    def test_openapi(self):
        """analyzer 는 작업 접수·조회만 한다 (원본 목록·재생, 장르 정의, 요청 글 해석은 12-04 api 로 옮김)."""
        paths = self.client.get("/openapi.json").json()["paths"]
        for path in ("/jobs", "/shorts"):
            self.assertTrue(any(p.startswith(path) for p in paths), path)
        for path in ("/videos", "/genres", "/shorts/query"):
            self.assertFalse(any(p.startswith(path) for p in paths), path)


if __name__ == "__main__":
    unittest.main()
