"""장르 정의: 장르마다 돌릴 수 있는 단계, 단계 모듈 바꾸기, 기본 설정, 요청 context → 단계 설정. 장르별 차이는 여기만 고친다.

요청(/jobs, CLI)은 genre 와 그 장르의 context 를 준다 (api/jobs/schemas.py 가 모양을 검사).
    lol:   {match, set, terms_extra, cut_fixes}  → header.match·set, asr.terms_extra, context.cut_fixes
    drama: {tmdb_query, episode, cut_fixes, speaker_labels} → header.tmdb_query·episode (드라마 header 단계가 TMDB 를 부른다),
                                                   vlm·highlights.cut_fixes, voice.labels
드라마의 다른 단계(characters 배우 사진, asr 이름 교정, analyzer.json 헤더)는 work/header.json 을 읽는다.
"""

GENRES: dict[str, dict] = {
    "lol": {
        "stages": ["header", "preprocess", "segments", "roi_ocr", "asr", "timeline", "context", "shorts"],
        "modules": {},
        "defaults": {},
    },
    "drama": {
        "stages": ["header", "preprocess", "segments", "asr", "subtitles", "characters", "voice", "vlm", "highlights"],
        "modules": {"header": "pipeline.drama.header"},  # TMDB 작품·출연진
        "defaults": {"segments": {"layout": None}},      # 화면 종류 규칙은 LoL 중계용 → 장면 나누기만
    },
}
DEFAULT_GENRE = "lol"


def check(genre: str, stages: list[str]) -> None:
    """장르에서 못 돌리는 단계가 있으면 ValueError."""
    if genre not in GENRES:
        raise ValueError(f"모르는 장르: {genre}")
    bad = [s for s in stages if s not in GENRES[genre]["stages"]]
    if bad:
        raise ValueError(f"{genre} 에서 돌릴 수 없는 단계: {bad}")


def module_of(genre: str, stage: str) -> str | None:
    """장르가 바꾼 단계 모듈 (없으면 None → 기본 모듈)."""
    return GENRES.get(genre, {}).get("modules", {}).get(stage)


def stage_params(genre: str, context: dict | None, params: dict | None) -> dict[str, dict]:
    """장르 기본 설정 < context 에서 온 설정 < 직접 준 params 순으로 합친 단계별 설정."""
    out: dict[str, dict] = {s: dict(v) for s, v in GENRES.get(genre, {}).get("defaults", {}).items()}
    for stage, values in _from_context(genre, context or {}).items():
        out.setdefault(stage, {}).update(values)
    for stage, values in (params or {}).items():
        out.setdefault(stage, {}).update(values)
    return out


def _from_context(genre: str, c: dict) -> dict[str, dict]:
    if genre == "lol":
        out: dict[str, dict] = {}
        if c.get("match") is not None or c.get("set") is not None:
            out["header"] = {"match": c.get("match"), "set": c.get("set")}
        if c.get("terms_extra"):
            out["asr"] = {"terms_extra": c["terms_extra"]}
        if c.get("cut_fixes"):
            out["context"] = {"cut_fixes": c["cut_fixes"]}
        return out
    if genre == "drama":
        out = {"header": {"tmdb_query": c.get("tmdb_query"), "episode": c.get("episode")}}
        if c.get("speaker_labels") is not None:  # 사람이 정한 말한 사람 → voice 이름표
            out["voice"] = {"labels": c["speaker_labels"]}
        if c.get("cut_fixes") is not None:  # 사람이 고친 컷 → 컷 설명·추천 장면 경계·analyzer.json 장면 (LoL 은 context)
            out["vlm"] = {"cut_fixes": c["cut_fixes"]}
            out["highlights"] = {"cut_fixes": c["cut_fixes"]}
        return out
    return {}
