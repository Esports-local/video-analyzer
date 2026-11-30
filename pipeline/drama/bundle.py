"""analyzer.json (드라마): 헤더(작품·출연진·이 회차 등장인물)와 바디(시간순 장면)로 나눈다.

    {schema_version,
     header:   {video_id, video_type: "drama", range, show, cast, characters, segment_types},
     segments: [cut{fields}]  시간순. 장면 안의 대사·나온 인물은 cut 안에 있다}

header.show       작품 {tmdb_id, name, episode} (api 가 bundle.show 로 넘김, 모르면 {})
header.cast       TMDB 출연진 전부 [{tmdb_person_id, actor, role, order}] (api 가 bundle.cast 로 넘김)
header.characters 배우를 맞춘 얼굴만 [{id, tmdb_person_id, score, scene_count, best_time_sec, thumb_url}].
                  못 맞춘 얼굴(단역·지나가는 사람)은 넣지 않는다 (원본은 work/characters.json)

cut.fields: from_sec · to_sec · transition_in(cut · dissolve · wipe, 영상 시작이면 None)
    lines       대사 {id, from_sec, to_sec, text, language, raw?, fixes?} (시작 시각이 든 장면)
    characters  이 장면에 나온 인물 id ["F2", …] (header.characters 에 있는 것만)
장면은 segments 단계의 컷이다. 시각이 장면 사이(전환 구간)면 바로 앞 장면, 첫 장면 앞이면 첫 장면에 넣는다.
"""

from datetime import datetime, timezone
from pathlib import Path

from pipeline.game.bundle import _attach, _line, _load

SEGMENT_TYPES = {
    "cut": {
        "description": "장면 전환(cut · dissolve · wipe) 사이의 연속 장면",
        "fields": {
            "from_sec": {"type": "float"}, "to_sec": {"type": "float"},
            "transition_in": {"type": "string", "description": "이 장면으로 들어온 전환 cut · dissolve · wipe (영상 시작이면 null)"},
            "lines": {"type": "list[object]", "description": "대사 {id, from_sec, to_sec, text, language, raw?, fixes?}"},
            "characters": {"type": "list[string]", "description": "이 장면에 나온 인물 id (header.characters, 배우를 맞춘 얼굴만)"},
        },
        "allowed_children": {},
    },
}


def build(work_dir: Path, meta: dict | None = None) -> dict:
    """드라마 단계 결과 → analyzer.json.

    Args:
        work_dir: 회차 작업 디렉터리 (work/ 아래 단계 결과).
        meta: api 가 넘긴 {show, cast}. 없으면 빈 값.
    """
    meta = meta or {}
    work = work_dir / "work"
    pre, seg = _load(work, "preprocess") or {}, _load(work, "segments") or {}
    asr, chars = _load(work, "asr") or {}, _load(work, "characters") or {}
    start = pre.get("range_start_sec") or 0.0
    segments = seg.get("segments") or []
    end = pre.get("duration_sec") or max((s["end_sec"] for s in segments), default=start)

    kinds = {t["id"]: t.get("kind") for t in seg.get("transitions") or []}
    segments = segments or [{"id": 1, "start_sec": start, "end_sec": end, "transition_in": None}]
    nodes = [{"id": f"cut-{s['id']}", "type": "cut",
              "fields": {"from_sec": s["start_sec"], "to_sec": s["end_sec"], "transition_in": kinds.get(s.get("transition_in")),
                         "lines": [], "characters": []},
              "children": []} for s in segments]

    lines = [{**_line(ln), "language": ln.get("language")} for ln in asr.get("lines", [])]
    _attach(nodes, lines, "lines", lambda ln: ln["from_sec"])

    faces = [f for f in chars.get("faces", []) if f.get("tmdb_person_id") is not None]
    by_cut = {n["id"]: n for n in nodes}
    for f in faces:  # 얼굴 수가 많은 순(F 번호 순)으로 장면에 넣는다
        for sid in f.get("segment_ids") or []:
            node = by_cut.get(f"cut-{sid}")
            if node:
                node["fields"]["characters"].append(f["id"])

    return {
        "schema_version": 1,
        "header": {
            "video_id": work_dir.name, "video_type": "drama", "range": {"from_sec": start, "to_sec": end},
            "show": meta.get("show") or {},
            "cast": [{k: c.get(k) for k in ("tmdb_person_id", "actor", "role", "order")} for c in meta.get("cast") or []],
            "characters": [{k: f.get(k) for k in ("id", "tmdb_person_id", "score", "scene_count", "best_time_sec", "thumb_url")}
                           for f in faces],
            "segment_types": SEGMENT_TYPES,
        },
        "segments": nodes,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
