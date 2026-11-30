"""analyzer.json 두 장르(LoL · 드라마) 헤더에 같이 넣는 것: 끝난 단계 목록, 실패한 단계, 장면 전환 목록.

api 는 analyzer.json 만 읽으므로 단계 화면(2번 stages)·컷 검수(19~22번)에 필요한 것을 여기서 넣는다.
"""

import json
from pathlib import Path


def load(work: Path, stage: str) -> dict | None:
    """work/<stage>.json 의 result. 파일이 없거나 실패(error)면 None."""
    path = work / f"{stage}.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8")).get("result")
    return None if (result or {}).get("error") else result


def _error(work: Path, stage: str) -> str | None:
    """단계 결과의 error (없거나 파일이 없으면 None)."""
    path = work / f"{stage}.json"
    if not path.exists():
        return None
    return (json.loads(path.read_text(encoding="utf-8")).get("result") or {}).get("error")


def stages_done(work: Path, names: list[str]) -> list[dict]:
    """결과가 있고 실패(error)가 아닌 단계 [{stage, elapsed_sec}] (names 순서).
    elapsed_sec 는 work/run_log.json 의 마지막 실행, 없으면 null. 실패한 단계는 stages_failed 에."""
    path = work / "run_log.json"
    log = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    elapsed = {x["stage"]: x.get("elapsed_sec") for x in log}
    return [{"stage": s, "elapsed_sec": elapsed.get(s)} for s in names
            if (work / f"{s}.json").exists() and not _error(work, s)]


def stages_failed(work: Path, names: list[str]) -> list[dict]:
    """결과 파일은 있지만 실패한 단계 [{stage, error}] (LoL op.gg 못 받음, 드라마 TMDB·LLM 못 씀 등). 화면에 이유를 보인다."""
    return [{"stage": s, "error": e} for s in names if (e := _error(work, s))]


_SIDE = ("start_sec", "end_sec", "kind", "game_start", "game_end")


def transitions(seg: dict | None) -> list[dict]:
    """segments 단계의 장면 전환 [{id, start_sec, end_sec, kind, black, before, after}] (컷 검수는 이 id 로 저장한다).
    before · after 는 그 전환 앞·뒤 segments 단계 구간 {start_sec, end_sec, kind, game_start, game_end} (없으면 null).
    analyzer.json 의 컷은 사람이 고친 컷(cut_fixes)이 반영돼 있어서, 컷 검수 화면은 이 원래 구간을 쓴다."""
    seg = seg or {}
    before = {s["transition_out"]: s for s in seg.get("segments") or [] if s.get("transition_out") is not None}
    after = {s["transition_in"]: s for s in seg.get("segments") or [] if s.get("transition_in") is not None}
    side = lambda s: {k: s.get(k) for k in _SIDE} if s else None
    return [{**{k: t.get(k) for k in ("id", "start_sec", "end_sec", "kind", "black")},
             "before": side(before.get(t.get("id"))), "after": side(after.get(t.get("id")))}
            for t in seg.get("transitions") or []]
