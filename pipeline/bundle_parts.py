"""analyzer.json 두 장르(LoL · 드라마) 헤더에 같이 넣는 것: 끝난 단계 목록, 장면 전환 목록.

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


def stages_done(work: Path, names: list[str]) -> list[dict]:
    """결과 파일이 있는 단계 [{stage, elapsed_sec}] (names 순서). elapsed_sec 는 work/run_log.json 의 마지막 실행, 없으면 null."""
    path = work / "run_log.json"
    log = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    elapsed = {x["stage"]: x.get("elapsed_sec") for x in log}
    return [{"stage": s, "elapsed_sec": elapsed.get(s)} for s in names if (work / f"{s}.json").exists()]


def transitions(seg: dict | None) -> list[dict]:
    """segments 단계의 장면 전환 [{id, start_sec, end_sec, kind, black}] (컷 검수는 이 id 로 저장한다)."""
    return [{k: t.get(k) for k in ("id", "start_sec", "end_sec", "kind", "black")} for t in (seg or {}).get("transitions") or []]
