"""/jobs 요청·응답 모양 (api ↔ analyzer 연동 스펙). api 는 이 모양만 믿는다.

요청은 genre 로 갈린다 (pydantic 판별 필드). 장르마다 context 모양이 다르고, 모르는 칸이 있으면 422.
    lol:   context {match, set, terms_extra, cut_fixes}   (header 단계는 match·set 이 있어야 돈다)
    drama: context {tmdb_query, episode, cut_fixes, speaker_labels} (drama header 단계가 TMDB 로 작품·출연진을 찾는다, cut_fixes 는 vlm·highlights, speaker_labels 는 voice 단계)
장르마다 돌릴 수 있는 단계는 pipeline/genres.py (못 돌리는 단계는 400).
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class LolContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match: int | None = None          # op.gg 경기 번호 (header 단계)
    set: int | None = None            # 세트 번호 (header 단계)
    terms_extra: list[dict] = []      # 받아쓰기 고유명사 교정에 더할 선수·팀 이름 [{text, kind, name}]
    cut_fixes: list[dict] = []        # 사람이 고친 컷 (context 단계)


class DramaContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tmdb_query: str | None = None     # 작품 이름 (TMDB 검색어). header 단계에 필요
    episode: int | None = None        # 회차
    cut_fixes: list[dict] | None = None  # 사람이 고친 컷 (vlm · highlights 단계). 안 주면(null) 지난번 고친 컷 그대로, [] 면 고친 컷 없음
    speaker_labels: list[dict] | None = None  # 사람이 정한 말한 사람 [{start_sec, end_sec, speaker}] (voice 단계 이름표). null 이면 지난번 그대로


class JobBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    video: str                        # VIDEOS_ROOT 기준 파일 이름
    stages: list[str]
    params: dict[str, dict] = {}      # {단계: 설정} 설정 조정용 (pipeline --set 으로 넘김). 장르 정보는 context 로


class LolJob(JobBase):
    genre: Literal["lol"]
    context: LolContext = LolContext()


class DramaJob(JobBase):
    genre: Literal["drama"]
    context: DramaContext


JobCreate = Annotated[LolJob | DramaJob, Field(discriminator="genre")]


class JobState(BaseModel):
    job_id: str
    video: str
    genre: str
    work_name: str           # outputs/<work_name>/ (영상 파일 이름에서 확장자 뺀 것)
    stages: list[str]
    status: JobStatus
    current_stage: str | None = None
    elapsed_sec: float = 0.0
    error: str | None = None
    bundle_key: str | None = None  # 끝났을 때 이번 작업이 MinIO 에 쓴 analyzer.json (실행 폴더 <영상>/<4자리 해시>/, manifest bundle_key)
