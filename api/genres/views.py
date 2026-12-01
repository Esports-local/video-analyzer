"""GET /genres: 장르마다 돌릴 수 있는 단계 (pipeline/genres.py 가 기준)."""

from fastapi import APIRouter

from api.genres.schemas import GenreInfo
from pipeline import genres
from pipeline.stages import STAGES

router = APIRouter()


@router.get("/genres", response_model=list[GenreInfo])
def list_genres():
    """장르 정의 [{key, stages}]. 단계는 실행 순서(STAGES 순)."""
    return [GenreInfo(key=k, stages=[s for s in STAGES if s in g["stages"]]) for k, g in genres.GENRES.items()]
