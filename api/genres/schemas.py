"""/genres 응답 모양 (api ↔ analyzer 연동 스펙). api 는 이 모양만 믿는다.

장르마다 돌릴 수 있는 단계의 기준은 analyzer pipeline/genres.py 하나다 (12-01 통일).
api 는 이 응답을 DB 에 받아 두고 영상 상세 단계 목록·단계 검사·ui GET /genres 에 쓴다.
"""

from pydantic import BaseModel


class GenreInfo(BaseModel):
    key: str            # lol · drama
    stages: list[str]   # 이 장르에서 돌릴 수 있는 단계 (실행 순서, pipeline/stages.py STAGES 순)
