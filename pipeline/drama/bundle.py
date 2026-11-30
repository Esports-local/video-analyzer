"""analyzer.json (드라마, schema_version 2): 헤더(작품·출연진·이 회차 등장인물)와 바디(장면 → 대사)로 나눈다.

    {schema_version: 2,
     header:   {video_id, video_type: "drama", range, show, cast, characters, segment_types},
     segments: [cut{fields, children: [line{fields}]}]  시간순,
     created_at}

header.show       작품 {tmdb_id, name, episode} (api 가 bundle.show 로 넘김, 모르면 {})
header.cast       TMDB 출연진 전부 [{tmdb_person_id, actor, role, order}] (api 가 한국어 이름 표를 적용해 bundle.cast 로 넘김)
header.characters 이 회차에 나온 인물 [{id, tmdb_person_id, actor, role, score, scene_count, thumb_url}].
                  배우를 맞춘 사람만 (못 맞춘 얼굴 = 단역은 넣지 않고 원본은 work/characters.json).
                  id 는 char-<TMDB 배우 id> 라 같은 배우는 회차가 달라도 같은 id

cut.fields   from_sec · to_sec · transition_in(cut · dissolve · wipe, 영상 시작이면 null) · characters(이 장면에 나온 인물 id)
line.fields  from_sec · to_sec · text · language (교정했으면 raw · fixes)
             speaker(말한 인물 id 또는 null) · speaker_score(0~1 또는 null) · speaker_source(face · voice · both 또는 null)
             on_screen(대사가 나오는 동안 화면에 있던 인물 id. characters 결과에 얼굴 등장 시각 times 가 있을 때만)
장면은 segments 단계의 컷이다. 대사는 시작 시각이 든 장면에, 장면 사이(전환 구간)면 바로 앞 장면, 첫 장면 앞이면 첫 장면에 넣는다.
말한 사람(speaker) 찾기는 아직 없다 (예정: 화면 인물 · 목소리 구분). 지금은 null.
"""

from datetime import datetime, timezone
from pathlib import Path

from pipeline.game.bundle import _load

SCHEMA_VERSION = 2

SEGMENT_TYPES = {
    "cut": {
        "description": "장면 전환(cut · dissolve · wipe) 사이의 연속 장면",
        "fields": {
            "from_sec": {"type": "float"}, "to_sec": {"type": "float"},
            "transition_in": {"type": "string", "description": "이 장면으로 들어온 전환 cut · dissolve · wipe (영상 시작이면 null)"},
            "characters": {"type": "list[string]", "description": "이 장면에 나온 인물 id (header.characters)"},
        },
        "allowed_children": {"line": None},
    },
    "line": {
        "description": "대사 한 줄 (받아쓰기)",
        "fields": {
            "from_sec": {"type": "float"}, "to_sec": {"type": "float"},
            "text": {"type": "string"}, "language": {"type": "string", "description": "ko · ja · en"},
            "raw": {"type": "string", "description": "고유명사 교정 전 원문 (교정했을 때만)"},
            "fixes": {"type": "list[object]", "description": "교정 내역 (교정했을 때만)"},
            "speaker": {"type": "string", "description": "말한 인물 id (header.characters), 모르면 null"},
            "speaker_score": {"type": "float", "description": "말한 사람 판단 확신 0~1, 모르면 null"},
            "speaker_source": {"type": "string", "description": "말한 사람을 정한 근거 face · voice · both, 모르면 null"},
            "on_screen": {"type": "list[string]", "description": "대사가 나오는 동안 화면에 있던 인물 id"},
        },
        "allowed_children": {},
    },
}


def char_id(tmdb_person_id: int) -> str:
    """인물 id. 같은 배우는 회차가 달라도 같은 id."""
    return f"char-{tmdb_person_id}"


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
    cast = [{k: c.get(k) for k in ("tmdb_person_id", "actor", "role", "order")} for c in meta.get("cast") or []]
    by_person = {c["tmdb_person_id"]: c for c in cast}

    faces = [f for f in chars.get("faces", []) if f.get("tmdb_person_id") is not None]
    characters = [{"id": char_id(f["tmdb_person_id"]), "tmdb_person_id": f["tmdb_person_id"],
                   "actor": by_person.get(f["tmdb_person_id"], {}).get("actor"),
                   "role": by_person.get(f["tmdb_person_id"], {}).get("role"),
                   **{k: f.get(k) for k in ("score", "scene_count", "thumb_url")}} for f in faces]

    kinds = {t["id"]: t.get("kind") for t in seg.get("transitions") or []}
    segments = segments or [{"id": 1, "start_sec": start, "end_sec": end, "transition_in": None}]
    cuts = [{"id": f"cut-{s['id']}", "type": "cut",
             "fields": {"from_sec": s["start_sec"], "to_sec": s["end_sec"],
                        "transition_in": kinds.get(s.get("transition_in")), "characters": []},
             "children": []} for s in segments]
    by_segment = {s["id"]: c for s, c in zip(segments, cuts)}
    for f in faces:  # 얼굴 수가 많은 사람 순으로 장면에 넣는다
        for sid in f.get("segment_ids") or []:
            if sid in by_segment:
                by_segment[sid]["fields"]["characters"].append(char_id(f["tmdb_person_id"]))

    for ln in sorted(asr.get("lines", []), key=lambda x: x["start_sec"]):
        _cut_at(cuts, ln["start_sec"])["children"].append(_line(ln, faces))

    return {
        "schema_version": SCHEMA_VERSION,
        "header": {"video_id": work_dir.name, "video_type": "drama", "range": {"from_sec": start, "to_sec": end},
                   "show": meta.get("show") or {}, "cast": cast, "characters": characters, "segment_types": SEGMENT_TYPES},
        "segments": cuts,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _cut_at(cuts: list[dict], t: float) -> dict:
    """시각 t 가 든 장면. 장면 사이면 바로 앞 장면, 첫 장면 앞이면 첫 장면."""
    target = cuts[0]
    for c in cuts:
        if c["fields"]["from_sec"] <= t:
            target = c
        else:
            break
    return target


def _line(ln: dict, faces: list[dict]) -> dict:
    fields = {"from_sec": ln["start_sec"], "to_sec": ln["end_sec"], "text": ln["text"], "language": ln.get("language")}
    if ln.get("raw"):
        fields["raw"], fields["fixes"] = ln["raw"], ln.get("fixes", [])
    fields.update(speaker=None, speaker_score=None, speaker_source=None, on_screen=_on_screen(faces, ln))
    return {"id": f"line-{ln['id']}", "type": "line", "fields": fields}


def _on_screen(faces: list[dict], ln: dict) -> list[str]:
    """대사 시간 안에 얼굴이 나온 인물 (characters 결과의 얼굴 등장 시각 times 가 있을 때만, 없으면 빈 목록)."""
    a, b = ln["start_sec"], ln["end_sec"]
    return [char_id(f["tmdb_person_id"]) for f in faces if any(a <= t <= b for t in f.get("times") or [])]
