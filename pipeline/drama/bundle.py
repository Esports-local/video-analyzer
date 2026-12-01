"""analyzer.json (드라마, schema_version "3.4.0"): 헤더(작품·출연진·이 회차 등장인물)와 바디(장면 → 대사)로 나눈다.

    {schema_version: "3.4.0",
     header:   {video_id, genre: "drama", range, show, cast, characters, vision, stages, transitions, highlights, segment_types},
     segments: [cut{fields, children: [line{fields}]}]  시간순,
     created_at}

header.show       작품 {tmdb_id, name, episode, query, genres, overview, episode_title, episode_overview}
                  (드라마 header 단계 결과 work/header.json, 모르면 {}. genres 부터는 3.4.0, vlm 단계가 작품 정보로 쓴다)
header.cast       TMDB 출연진 전부 [{tmdb_person_id, actor, role, order, photo_url}] (한국어 이름 표 적용, header 단계)
header.characters 이 회차에 나온 인물 [{id, tmdb_person_id, actor, role, score, scene_count, thumb_path}].
                  thumb_path: 대표 얼굴 jpg (outputs/<영상>/faces/F#/best.jpg, api 가 MinIO 에 올림). 옛 결과는 thumb_url(data URI)
                  배우를 맞춘 사람만 (못 맞춘 얼굴 = 단역은 넣지 않고 원본은 work/characters.json).
                  id 는 char-<TMDB 배우 id> 라 같은 배우는 회차가 달라도 같은 id.
                  samples (3.4.0): 장면마다 그 사람으로 묶인 얼굴 한 장 [{t, cut_id, thumb_path}] (얼굴 연결 확인용).
                  thumb_path 는 outputs/<영상>/ 기준 jpg 파일 (api 가 MinIO faces/ 에 올려 URL 로 준다). 옛 결과는 thumb_url(data URI)
header.stages      결과가 있고 실패하지 않은 단계 [{stage, elapsed_sec}] (run_log 의 걸린 시간, 3.1.0)
header.stages_failed 결과에 error 가 있는 단계 [{stage, error}] (TMDB·LLM 못 씀 등, 3.3.0)
header.transitions segments 단계 장면 전환 [{id, start_sec, end_sec, kind, black, before, after}] (컷 검수는 이 id 로, 3.1.0.
                   before·after 는 앞뒤 원래 구간 3.3.0)
header.vision      컷 설명을 만든 설정·사용량 {model, prompt_version, frame_every_sec, media_resolution, cuts_described, usage, error}
                   (vlm 단계, 없으면 null, 3.4.0)
header.highlights  추천 장면 [{id, rank, start_sec, end_sec, duration_sec, line_ids, cuts, characters, title, titles, reason,
                   source, warnings}] 순위 순 (highlights 단계, LLM. 없거나 실패면 [], 3.2.0)

cut.fields   from_sec · to_sec · transition_in(cut · dissolve · wipe, 영상 시작이면 null) · characters(이 장면에 나온 인물 id)
             vision (3.4.0, vlm 단계): {desc, action, emotion, intensity, same_as_prev, frames_sec}. 컷 시각이 vlm 때와 다르면 null
line.fields  from_sec · to_sec · text · language (교정했으면 raw · fixes)
             subtitle · subtitle_score (3.4.0, 한국어가 아닌 대사의 화면 한국어 자막, 읽었을 때만)
             speaker(말한 인물 id 또는 null) · speaker_score(0~1 또는 null) · speaker_source(face · voice · both 또는 null)
             on_screen(대사가 나오는 동안 화면에 있던 인물 id. characters 결과에 얼굴 등장 시각 times 가 있을 때만.
             얼굴 검사가 sample_fps 간격이라 대사 앞뒤로 검사 간격의 절반씩 넓혀 본다)
장면은 segments 단계의 컷이다. 사람이 고친 컷(cut_fixes, ui 컷 검수 → api 9번 → vlm · highlights 단계 설정)이 있으면
그것을 적용한 컷이다 (pipeline/game/cut_fixes.py, LoL 의 context 단계와 같은 방식). 고친 컷은 받은 단계가 work/cut_fixes.json
한 곳에 두고(save_cut_fixes), vlm · highlights · analyzer.json 이 모두 거기서 읽는다 (12-01: 전에는 highlights 결과에만 두어
vlm 만 돌리면 analyzer.json 과 컷이 어긋났다). header.transitions 는 원래 전환 그대로 (컷 검수가 이 id 로 저장).
고친 컷이면 장면에 나온 인물은 얼굴이 잡힌 시각(times)으로 정한다 (characters 의 segment_ids 는 원래 구간 번호라서). 대사는 시작 시각이 든 장면에, 장면 사이(전환 구간)면 바로 앞 장면, 첫 장면 앞이면 첫 장면에 넣는다.
말한 사람(speaker), 1차 화면 기준 (speaker_source face): 대사 중 화면에 맞춘 인물이 한 명뿐이고 단역(못 맞춘 얼굴)도
없으면 그 사람. speaker_score 는 대사 시간 동안 그 사람 얼굴이 보인 비율 (검사 횟수 기준, 0~1).
여럿이 나오거나 아무도 없으면 null (목소리 구분 voice 는 예정). 반응 숏(듣는 사람 얼굴)이면 틀릴 수 있다.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from pipeline.bundle_parts import load as _load, stages_done, stages_failed, transitions
from pipeline.genres import GENRES

SHOW_KEYS = ("tmdb_id", "name", "episode", "query", "genres", "overview", "episode_title", "episode_overview")
SCHEMA_VERSION = "3.4.0"  # analyzer.json 드라마 스키마 (semver, LoL 과 따로 관리)

SEGMENT_TYPES = {
    "cut": {
        "description": "장면 전환(cut · dissolve · wipe) 사이의 연속 장면",
        "fields": {
            "from_sec": {"type": "float"}, "to_sec": {"type": "float"},
            "transition_in": {"type": "string", "description": "이 장면으로 들어온 전환 cut · dissolve · wipe (영상 시작이면 null)"},
            "characters": {"type": "list[string]", "description": "이 장면에 나온 인물 id (header.characters)"},
            "vision": {"type": "object", "description": "화면 설명 (vlm 단계, Gemini): desc 한 줄 · action · emotion · "
                                                       "intensity 0~3 · same_as_prev · frames_sec. 없으면 null"},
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
            "subtitle": {"type": "string", "description": "한국어가 아닌 대사의 화면 한국어 자막 (subtitles 단계 OCR, 3.4.0). 없으면 칸이 없음"},
            "subtitle_score": {"type": "float", "description": "자막 OCR 점수 0~1"},
        },
        "allowed_children": {},
    },
}


def char_id(tmdb_person_id: int) -> str:
    """인물 id. 같은 배우는 회차가 달라도 같은 id."""
    return f"char-{tmdb_person_id}"


def build(work_dir: Path, meta: dict | None = None, cut_fixes: list[dict] | None = None) -> dict:
    """드라마 단계 결과 → analyzer.json.

    Args:
        work_dir: 회차 작업 디렉터리 (work/ 아래 단계 결과).
        meta: {show, cast}. 안 주면 work/header.json (드라마 header 단계 결과).
        cut_fixes: 사람이 고친 컷. 안 주면 work/cut_fixes.json (saved_cut_fixes).
    """
    work = work_dir / "work"
    if meta is None:
        h = _load(work, "header") or {}
        meta = {"show": {k: v for k, v in (h.get("show") or {}).items() if k in SHOW_KEYS},
                "cast": h.get("cast") or []}
    pre, seg = _load(work, "preprocess") or {}, _load(work, "segments") or {}
    asr, chars = _load(work, "asr") or {}, _load(work, "characters") or {}
    vlm = _load_result(work, "vlm")  # 실패(error)여도 설정·오류는 헤더에 남긴다
    subs = {s["line_id"]: s for s in (_load(work, "subtitles") or {}).get("lines") or [] if s.get("text")}
    start = pre.get("range_start_sec") or 0.0
    if cut_fixes is None:
        cut_fixes = saved_cut_fixes(work)
    fixed = None
    if seg and cut_fixes:
        from pipeline.game import cut_fixes as cf
        fixed, _ = cf.apply(seg, cut_fixes)
    cut_src = fixed or seg  # 장면은 고친 컷, header.transitions 는 원래 전환
    segments = cut_src.get("segments") or []
    end = pre.get("duration_sec") or max((s["end_sec"] for s in segments), default=start)
    cast = [{k: c.get(k) for k in ("tmdb_person_id", "actor", "role", "order", "photo_url")} for c in meta.get("cast") or []]
    by_person = {c["tmdb_person_id"]: c for c in cast}

    all_faces = chars.get("faces", [])
    faces = [f for f in all_faces if f.get("tmdb_person_id") is not None]
    extras = [f for f in all_faces if f.get("tmdb_person_id") is None]
    fps = chars.get("sample_fps") or 1.0
    characters = [{"id": char_id(f["tmdb_person_id"]), "tmdb_person_id": f["tmdb_person_id"],
                   "actor": by_person.get(f["tmdb_person_id"], {}).get("actor"),
                   "role": by_person.get(f["tmdb_person_id"], {}).get("role"),
                   **{k: f.get(k) for k in ("score", "scene_count")},
                   **({"thumb_path": f["thumb_path"]} if f.get("thumb_path") else {"thumb_url": f.get("thumb_url")})} for f in faces]

    kinds = {t["id"]: t.get("kind") for t in cut_src.get("transitions") or []}
    # vlm 은 컷 시각으로 붙인다 (컷 번호는 고친 컷이면 바뀐다). 시각이 다르면(vlm 뒤에 컷을 고침) 붙이지 않는다
    seen = {_span_key(c["from_sec"], c["to_sec"]): {k: c.get(k) for k in VISION_KEYS}
            for c in (vlm or {}).get("cuts") or []}
    segments = segments or [{"id": 1, "start_sec": start, "end_sec": end, "transition_in": None}]
    cuts = [{"id": f"cut-{s['id']}", "type": "cut",
             "fields": {"from_sec": s["start_sec"], "to_sec": s["end_sec"],
                        "transition_in": kinds.get(s.get("transition_in")), "characters": [],
                        "vision": seen.get(_span_key(s["start_sec"], s["end_sec"]))},
             "children": []} for s in segments]
    by_segment = {s["id"]: c for s, c in zip(segments, cuts)}
    for f in faces:  # 얼굴 수가 많은 사람 순으로 장면에 넣는다
        # 얼굴이 잡힌 시각(times)이 있으면 늘 시각으로 정한다: 고친 컷이든 아니든 같은 방식이어야
        # 컷 하나를 고쳤을 때 다른 컷의 인물이 바뀌지 않는다 (vlm 은 인물 이름이 바뀐 컷을 다시 묻는다)
        if f.get("times"):
            for c in cuts:
                if _hits(f, c["fields"]["from_sec"], c["fields"]["to_sec"] - 1e-6):
                    c["fields"]["characters"].append(char_id(f["tmdb_person_id"]))
            continue
        if fixed:  # 시각이 없는 옛 결과: 구간 번호가 바뀌었으므로 붙이지 않는다
            continue
        for sid in f.get("segment_ids") or []:
            if sid in by_segment:
                by_segment[sid]["fields"]["characters"].append(char_id(f["tmdb_person_id"]))

    for ln in sorted(asr.get("lines", []), key=lambda x: x["start_sec"]):
        node = _line(ln, faces, extras, fps)
        sub = subs.get(ln["id"])  # 한국어가 아닌 대사의 화면 한국어 자막 (subtitles 단계)
        # 읽은 시각이 이 대사 안일 때만 (asr 을 다시 돌리면 대사 번호가 새로 매겨져 예전 자막이 다른 대사를 가리킬 수 있다)
        if sub and sub.get("t") is not None and ln["start_sec"] - 0.05 <= sub["t"] <= ln["end_sec"] + 0.05:
            node["fields"].update(subtitle=sub["text"], subtitle_score=sub["score"])
        _cut_at(cuts, ln["start_sec"])["children"].append(node)
    for ch, f in zip(characters, faces):  # 얼굴 연결 확인용: 장면마다 한 장
        ch["samples"] = [{"t": s["t"], "cut_id": _cut_at(cuts, s["t"])["id"],
                          **({"thumb_path": s["thumb_path"]} if s.get("thumb_path") else {"thumb_url": s.get("thumb_url")})}
                         for s in f.get("samples") or []]

    return {
        "schema_version": SCHEMA_VERSION,
        "header": {"video_id": work_dir.name, "genre": "drama", "range": {"from_sec": start, "to_sec": end},
                   "show": meta.get("show") or {}, "cast": cast, "characters": characters,
                   "vision": {k: v for k, v in vlm.items() if k != "cuts"} if vlm else None,
                   "stages": stages_done(work, GENRES["drama"]["stages"]), "stages_failed": stages_failed(work, GENRES["drama"]["stages"]),
                   "transitions": transitions(seg),
                   "highlights": (_load(work, "highlights") or {}).get("candidates") or [], "segment_types": SEGMENT_TYPES},
        "segments": cuts,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


VISION_KEYS = ("desc", "action", "emotion", "intensity", "same_as_prev", "frames_sec")


def _span_key(a: float, b: float) -> tuple[float, float]:
    return round(float(a), 2), round(float(b), 2)


def _load_result(work: Path, stage: str) -> dict | None:
    """work/<stage>.json 의 result (error 가 있어도 돌려준다, 파일이 없으면 None)."""
    path = work / f"{stage}.json"
    return json.loads(path.read_text(encoding="utf-8")).get("result") if path.exists() else None


def save_cut_fixes(work_dir: Path, fixes: list[dict]) -> None:
    """사람이 고친 컷을 work/cut_fixes.json 에 둔다 (고친 컷을 받은 vlm · highlights 단계가 부른다)."""
    path = work_dir / "work" / "cut_fixes.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fixes, ensure_ascii=False), encoding="utf-8")


def saved_cut_fixes(work: Path) -> list[dict]:
    """지금 쓰는 사람이 고친 컷: work/cut_fixes.json. 없으면 예전 결과처럼 work/highlights.json params.cut_fixes, 그것도 없으면 []."""
    path = work / "cut_fixes.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")) or []
    old = work / "highlights.json"
    if not old.exists():
        return []
    return (json.loads(old.read_text(encoding="utf-8")).get("params") or {}).get("cut_fixes") or []


def _cut_at(cuts: list[dict], t: float) -> dict:
    """시각 t 가 든 장면. 장면 사이면 바로 앞 장면, 첫 장면 앞이면 첫 장면."""
    target = cuts[0]
    for c in cuts:
        if c["fields"]["from_sec"] <= t:
            target = c
        else:
            break
    return target


def _line(ln: dict, faces: list[dict], extras: list[dict], fps: float) -> dict:
    fields = {"from_sec": ln["start_sec"], "to_sec": ln["end_sec"], "text": ln["text"], "language": ln.get("language")}
    if ln.get("raw"):
        fields["raw"], fields["fixes"] = ln["raw"], ln.get("fixes", [])
    a, b = ln["start_sec"] - 0.5 / fps, ln["end_sec"] + 0.5 / fps  # 검사 간격의 절반씩 넓힘 (짧은 대사도 검사 한 번은 들어오게)
    seen = {char_id(f["tmdb_person_id"]): _hits(f, a, b) for f in faces}
    on_screen = [c for c, n in seen.items() if n]
    speaker = score = source = None
    if len(on_screen) == 1 and not any(_hits(f, a, b) for f in extras):
        speaker, source = on_screen[0], "face"
        score = round(min(1.0, seen[speaker] / max(1, round((b - a) * fps))), 2)
    fields.update(speaker=speaker, speaker_score=score, speaker_source=source, on_screen=on_screen)
    return {"id": f"line-{ln['id']}", "type": "line", "fields": fields}


def _hits(face: dict, a: float, b: float) -> int:
    """[a, b] 안에서 이 얼굴이 검사에 잡힌 횟수 (characters 결과의 times)."""
    return sum(1 for t in face.get("times") or [] if a <= t <= b)
