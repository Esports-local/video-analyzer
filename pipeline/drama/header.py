"""header 단계 (드라마): TMDB 로 작품·출연진을 찾아 work/header.json 을 만든다. 영상은 읽지 않는다.

설정 tmdb_query(작품 이름, TMDB 검색어)·episode(회차)는 요청 context 에서 온다 (pipeline/genres.py).
1. /search/tv 첫 결과 → 작품 {tmdb_id, name}
2. /tv/{id}/aggregate_credits → 출연진 전부 (전체 회차 기준, 출연 순서대로. 드라마 출연진은 많지 않아 자르지 않는다)
3. 한국어 이름 표 configs/drama/names_ko.json 이 있으면 배우·배역 이름을 바꾼다 (TMDB 는 배역을 영어로 주거나 비워 둠)
외부 요청은 1초에 한 번. TMDB 를 못 쓰면(키 없음·연결 실패·못 찾음) error 만 남기고 작업은 계속한다 (얼굴 묶기만 된다).
키: 환경변수 TMDB_ACCESS_TOKEN(읽기 토큰) 또는 TMDB_API_KEY, 언어 TMDB_LANGUAGE(기본 ko-KR).

다른 드라마 단계가 이 결과를 읽는다: characters(배우 사진 cast[].photo_url), asr(배역·배우 이름으로 고유명사 교정 terms),
analyzer.json 헤더(show·cast, pipeline/drama/bundle.py).

    python -m pipeline <영상> --genre drama --context '{"tmdb_query": "100일의 거짓말", "episode": 1}' --only header
"""

import json
import logging
import os
import re
import time
from pathlib import Path

import httpx

from pipeline.io import save_stage
from pipeline.schema import DramaCastMember, DramaHeaderResult

log = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx 가 요청 주소를 남기면 v3 키(api_key=)가 로그에 찍힌다

BASE = "https://api.themoviedb.org/3"
PHOTO = "https://image.tmdb.org/t/p/w185"
NAMES_KO = Path(__file__).resolve().parents[2] / "configs" / "drama" / "names_ko.json"
DEFAULT_PARAMS = {"tmdb_query": None, "episode": None, "season": 1, "interval_sec": 1.0}


def run(video: Path, work_dir: Path, params: dict | None = None) -> Path:
    """드라마 header 단계를 실행한다. 작품 이름(tmdb_query)이 없거나 TMDB 를 못 쓰면 error 만 남기고 계속한다
    (뒤 단계는 얼굴 묶기·받아쓰기만)."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    show = {"query": p["tmdb_query"], "episode": p["episode"]}
    if not p["tmdb_query"]:
        log.warning("[header] 작품 이름(tmdb_query)이 없어 TMDB 를 건너뜀")
        result = DramaHeaderResult(show=show, error="작품 이름(tmdb_query)이 없습니다")
        return save_stage(work_dir, "header", result, {k: v for k, v in p.items() if k != "interval_sec"})
    try:
        client = Tmdb(p["interval_sec"])
        found = client.find_show(p["tmdb_query"])
        if found is None:
            result = DramaHeaderResult(show=show, error=f"TMDB 에서 작품을 찾지 못함: {p['tmdb_query']}")
        else:
            show.update(found)
            show.update(client.about(found["tmdb_id"]))  # 작품 줄거리·장르 (vlm 단계가 작품 정보로 쓴다)
            if p["episode"]:
                show.update(client.episode(found["tmdb_id"], p["season"], p["episode"]))
            cast = korean(found["tmdb_id"], client.cast_of(found["tmdb_id"]))
            result = DramaHeaderResult(show=show, cast=cast)
            log.info("[header] %s %s회: 출연진 %d명 (사진 %d명)", found["name"], p["episode"], len(cast),
                     sum(1 for c in cast if c.photo_url))
    except TmdbError as e:
        log.warning("[header] TMDB 를 못 씀: %s", e)
        result = DramaHeaderResult(show=show, error=str(e))
    return save_stage(work_dir, "header", result, {k: v for k, v in p.items() if k != "interval_sec"})


class TmdbError(Exception):
    pass


class Tmdb:
    """TMDB 호출 (1초에 한 번, 동시에 부르지 않음: 단계 하나가 순서대로 부른다)."""

    def __init__(self, interval: float = 1.0):
        self.token = os.environ.get("TMDB_ACCESS_TOKEN", "")
        self.key = os.environ.get("TMDB_API_KEY", "")
        self.language = os.environ.get("TMDB_LANGUAGE", "ko-KR")
        self.interval, self.last = interval, 0.0
        if not (self.token or self.key):
            raise TmdbError("TMDB_ACCESS_TOKEN 또는 TMDB_API_KEY 가 없습니다")

    def get(self, path: str, **params) -> dict:
        wait = self.interval - (time.monotonic() - self.last)
        if wait > 0:
            time.sleep(wait)
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        if not self.token:
            params["api_key"] = self.key
        try:
            resp = httpx.get(BASE + path, params={"language": self.language, **params}, headers=headers, timeout=10)
        except httpx.HTTPError as e:
            raise TmdbError(f"TMDB 에 연결하지 못함: {e}") from e
        finally:
            self.last = time.monotonic()
        if resp.status_code != 200:
            raise TmdbError(f"TMDB 오류 {resp.status_code}")
        try:
            return resp.json()
        except ValueError as e:  # 200 인데 JSON 이 아님 (프록시 HTML 페이지 등)
            raise TmdbError("TMDB 응답이 JSON 이 아닙니다") from e

    def find_show(self, query: str) -> dict | None:
        """드라마(TV) 검색 첫 결과 {tmdb_id, name}."""
        hits = self.get("/search/tv", query=query).get("results") or []
        return {"tmdb_id": hits[0]["id"], "name": hits[0].get("name")} if hits else None

    def about(self, show_id: int) -> dict:
        """작품 줄거리·장르 {overview, genres}. 못 받으면 빈 값 (vlm 작품 정보일 뿐이라 출연진까지 실패시키지 않는다)."""
        try:
            d = self.get(f"/tv/{show_id}")
        except TmdbError as e:
            log.info("[header] 작품 줄거리를 못 받음: %s", e)
            return {"overview": None, "genres": []}
        return {"overview": (d.get("overview") or "").strip() or None, "genres": [g["name"] for g in d.get("genres") or []]}

    def episode(self, show_id: int, season: int, number: int) -> dict:
        """이번 회 제목·줄거리 {episode_title, episode_overview}. 회차가 없으면(404 등) 빈 값 (작품 정보는 그대로 씀)."""
        try:
            d = self.get(f"/tv/{show_id}/season/{season}/episode/{number}")
        except TmdbError as e:
            log.info("[header] %s시즌 %s회 정보를 못 받음: %s", season, number, e)
            return {"episode_title": None, "episode_overview": None}
        return {"episode_title": (d.get("name") or "").strip() or None,
                "episode_overview": (d.get("overview") or "").strip() or None}

    def cast_of(self, show_id: int) -> list[DramaCastMember]:
        """출연진 전부 (전체 회차 기준, 출연 순서대로)."""
        out = []
        for c in self.get(f"/tv/{show_id}/aggregate_credits").get("cast") or []:
            roles = c.get("roles") or [{}]
            out.append(DramaCastMember(tmdb_person_id=c["id"], actor=c.get("name") or "", role=roles[0].get("character") or "",
                                       order=c.get("order", 0),
                                       photo_url=PHOTO + c["profile_path"] if c.get("profile_path") else None))
        return out


def korean(show_id: int, cast: list[DramaCastMember], path: Path = NAMES_KO) -> list[DramaCastMember]:
    """한국어 이름 표가 있으면 배우·배역 이름을 바꾼다 (표에서 null 이면 TMDB 값 그대로)."""
    table = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}).get(str(show_id), {}).get("cast", {})
    out = []
    for c in cast:
        actor, role = table.get(str(c.tmdb_person_id)) or (None, None)
        out.append(c.model_copy(update={"actor": actor or c.actor, "role": role or c.role}))
    return out


def terms(header: dict) -> list[dict]:
    """asr 고유명사 교정에 쓸 배역·배우 이름 [{text, kind: character|actor}] (드라마 header 결과에서).
    "이가경 / 금서희" 는 나누고, "(아역)" 같은 괄호는 떼고, 한글 세 글자 이상만 (짧은 말은 일반 단어를 잘못 고친다)."""
    out, seen = [], set()
    for c in header.get("cast") or []:
        names = [(n, "character") for n in re.sub(r"\([^)]*\)", "", c.get("role") or "").split("/")]
        for text, kind in names + [(c.get("actor") or "", "actor")]:
            text = text.strip()
            if text not in seen and len(re.findall(r"[가-힣]", text)) >= 3 and re.fullmatch(r"[가-힣 ]+", text):
                seen.add(text)
                out.append({"text": text, "kind": kind})
    return out
