"""드라마 vlm 단계: 컷마다 화면에서 보이는 일을 한 줄로 적고 행동·분위기·강도를 붙인다 (Gemini, 이미지).

대사가 없는 행동(싸움·추격·포옹·우는 장면)도 하이라이트 재료가 되게 하려는 단계. 이미 분석된 결과(컷 · 대사 · 얼굴로 맞춘 인물)를
그대로 쓰고, 영상에서는 컷마다 프레임만 읽는다 (frame_every_sec 마다 한 장, 짧은 컷은 가운데 한 장).

- 컷은 analyzer.json 의 컷(사람이 고친 컷 cut_fixes 가 있으면 반영한 것)이다. 결과는 컷 시각으로 analyzer.json 에 붙는다.
- 연속 컷 chunk_size 개를 한 요청으로 보낸다. 묶음 경계에서 same_as_prev 를 판단하게 바로 앞 컷 하나를 참고로 같이 보낸다.
- 요청마다 앞에 작품 정보(작품·회차·장르·줄거리·이번 회 줄거리·이번 회 등장인물)를 붙인다 (header 단계 결과).
- 같은 묶음(프롬프트 버전·모델·컷 시각·대사·프레임 시각이 같음)은 지난 응답을 다시 쓴다 (work/vlm_llm.json).
  컷 검수로 컷을 고친 뒤 다시 돌리면 바뀐 컷이 든 묶음만 다시 묻는다.
- 이미지는 media_resolution LOW (한 장 280토큰), 생각 수준 low. 한 번에 한 요청 (429 는 llm.py 가 기다렸다 다시).
"""

import base64
import hashlib
import json
import logging
import math
from pathlib import Path

from pipeline import llm, media
from pipeline.io import save_stage, stage_path
from pipeline.schema import VlmCut, VlmResult

log = logging.getLogger(__name__)

PROMPT_VERSION = "v1"
ACTIONS = ["talk", "fight", "chase", "embrace", "cry", "shock", "walk", "look", "none"]
EMOTIONS = ["anger", "sad", "fear", "joy", "tension", "none"]
DESC_MAX = 40

DEFAULT_PARAMS = {
    "frame_every_sec": 2.0,     # 컷 안에서 이 간격마다 한 장 (짧은 컷은 가운데 한 장)
    "max_frames_per_cut": 6,    # 긴 컷도 이 이상은 안 보냄
    "frame_height": 252,        # 보낼 프레임 높이 (LOW 해상도라 크게 보내도 토큰은 같다, 전송량만 준다)
    "chunk_size": 20,           # 한 요청에 넣는 컷 수
    "use_llm": True,
    "llm_model": llm.DEFAULT_MODEL,
    "media_resolution": "MEDIA_RESOLUTION_LOW",
    "thinking_level": "low",
    "cut_fixes": None,          # 사람이 고친 컷. None 이면 지난 highlights 에 쓴 것 (drama/bundle.saved_cut_fixes)
}

SYSTEM_PROMPT = """너는 드라마 장면 기록 담당이다. 입력은 [작품 정보]와, 한 회차에서 연속된 컷 여러 개, 그리고 그 바로 앞 컷 하나(context)다.
컷마다 cut_id · t(시작 초) · d(길이 초) · who(얼굴로 확인된 배역 이름) · lines(그 컷 대사, 받아쓰기라 오타가 있음)와
그 컷에서 뽑은 이미지 1장 이상이 순서대로 온다. context 컷은 앞 상황을 아는 데만 쓰고 답에 넣지 않는다.

[컷마다 적을 것]
- desc: 화면에서 보이는 일을 한 줄로, 40자 이내. "누가 무엇을 한다" 꼴, 행동 중심.
  · 이미지에 없는 일은 쓰지 않는다. 대사는 상황을 이해하는 데만 쓰고 그대로 옮기지 않는다.
  · 이름은 who 에 있는 배역 이름만 쓴다. 모르는 사람은 보이는 대로 ("남자", "여자", "경찰", "아이").
  · 사람이 없으면 장소·사물을 적는다 ("비 내리는 골목", "책상 위 편지").
  · 1.5초보다 짧은 컷은 그 순간만 짧게 적는다 (반응 얼굴, 손, 물건 같은 인서트).
- action: 가장 두드러진 행동 하나.
  talk 대화 · fight 몸싸움 · chase 쫓거나 도망 · embrace 포옹·손잡기 · cry 우는 · shock 놀람 ·
  walk 걷기·이동 · look 바라보기·생각 · none 사람이 없거나 해당 없음
- emotion: 화면 분위기 하나. anger 분노 · sad 슬픔 · fear 두려움 · joy 기쁨·웃음 · tension 긴장 · none 평범
- intensity: 0 평범 · 1 약간 · 2 강함 · 3 매우 강함 (몸싸움, 비명, 눈물이 터지는 순간)
- same_as_prev: 바로 앞 컷(첫 컷은 context)과 같은 상황이 이어지면 true. 장소·사람·하던 일이 이어지면 같은 상황이다.

[주의]
- 애매하면 action · emotion 은 none, intensity 는 낮게. 과장하지 않는다.
- 입력의 모든 컷(context 제외)에 하나씩, 같은 순서로 답한다."""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {"cuts": {"type": "ARRAY", "items": {
        "type": "OBJECT",
        "properties": {"cut_id": {"type": "STRING"}, "desc": {"type": "STRING"},
                       "action": {"type": "STRING", "enum": ACTIONS}, "emotion": {"type": "STRING", "enum": EMOTIONS},
                       "intensity": {"type": "INTEGER"}, "same_as_prev": {"type": "BOOLEAN"}},
        "required": ["cut_id", "desc", "action", "emotion", "intensity", "same_as_prev"]}}},
    "required": ["cuts"],
}


def run(video: Path, work_dir: Path, params: dict | None = None, client=None) -> Path:
    """work/vlm.json 을 만든다. segments 결과가 있어야 한다 (대사·인물은 있으면 쓴다)."""
    from pipeline.drama import bundle

    p = {**DEFAULT_PARAMS, **(params or {})}
    if not stage_path(work_dir, "segments").exists():
        raise FileNotFoundError("vlm 은 work/segments.json 이 필요합니다 (segments 단계 먼저)")
    data = bundle.build(work_dir, cut_fixes=p["cut_fixes"])
    cuts = [c for c in data.get("segments") or [] if c.get("type") == "cut"]
    header = data.get("header") or {}
    names = {c["id"]: _name(c) for c in header.get("characters") or []}
    about = show_text(header, names)

    result = VlmResult(model=p["llm_model"], prompt_version=PROMPT_VERSION, frame_every_sec=p["frame_every_sec"],
                       media_resolution=p["media_resolution"])
    out = {c["id"]: VlmCut(cut_id=c["id"], from_sec=c["fields"]["from_sec"], to_sec=c["fields"]["to_sec"],
                           frames_sec=frame_times(c, p)) for c in cuts}
    if not p["use_llm"] or (client is None and not llm.available()):
        result.error = "GEMINI_API_KEY 가 없어 LLM 을 부르지 않음" if p["use_llm"] else "use_llm 꺼짐"
        result.cuts = list(out.values())
        return save_stage(work_dir, "vlm", result, _params(p))

    cache_path = work_dir / "work" / "vlm_llm.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    used: dict[str, dict] = {}
    usage = {"calls": 0, "reused": 0, "input_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0, "images": 0}
    gem = client or llm.Gemini(p["llm_model"])
    size = _frame_size(video, p["frame_height"])
    errors = []
    for start in range(0, len(cuts), p["chunk_size"]):
        chunk = cuts[start:start + p["chunk_size"]]
        context = cuts[start - 1] if start else None
        key = chunk_key(chunk, context, out, p, about)
        rec = cache.get(key)
        if rec and rec.get("raw"):
            usage["reused"] += 1
        else:
            rec = ask(gem, video, size, chunk, context, out, names, about, p)
            usage["calls"] += 1
            for k, src in (("input_tokens", "promptTokenCount"), ("output_tokens", "candidatesTokenCount"),
                           ("thoughts_tokens", "thoughtsTokenCount")):
                usage[k] += rec["usage"].get(src) or 0
            usage["images"] += rec["images"]
        used[key] = rec
        missing = apply_answer(rec.get("raw"), chunk, out)
        if rec.get("error"):
            errors.append(rec["error"])
        elif missing:  # 답이 빠진 컷만 한 번 더 묻는다 (앞 컷을 참고로)
            log.info("vlm: %s~%s 묶음에서 답이 빠진 컷 %d개 → 다시 물음", chunk[0]["id"], chunk[-1]["id"], len(missing))
            again = [c for c in chunk if c["id"] in missing]
            prev = {c["id"]: cuts[i - 1] if i else None for i, c in enumerate(cuts)}
            rkey = chunk_key(again, prev[again[0]["id"]], out, p, about)
            rec2 = cache.get(rkey) if (cache.get(rkey) or {}).get("raw") else None
            if rec2 is None:
                rec2 = ask(gem, video, size, again, prev[again[0]["id"]], out, names, about, p)
                usage["calls"] += 1
                for k, src in (("input_tokens", "promptTokenCount"), ("output_tokens", "candidatesTokenCount"),
                               ("thoughts_tokens", "thoughtsTokenCount")):
                    usage[k] += rec2["usage"].get(src) or 0
                usage["images"] += rec2["images"]
            used[rkey] = rec2
            apply_answer(rec2.get("raw"), again, out)
        log.info("vlm: 컷 %d/%d%s", min(start + p["chunk_size"], len(cuts)), len(cuts), " (지난 응답)" if rec is cache.get(key) else "")
    cache_path.write_text(json.dumps(used, ensure_ascii=False, indent=1), encoding="utf-8")  # 지금 컷에 쓴 것만 남긴다

    result.cuts = list(out.values())
    result.cuts_described = sum(1 for c in result.cuts if c.desc)
    result.usage = usage
    if errors:
        result.error = f"{len(errors)}개 묶음 실패: {errors[0]}"
    log.info("vlm: 설명 %d/%d컷, 호출 %d (재사용 %d), 토큰 입력 %d · 출력 %d · 생각 %d", result.cuts_described, len(cuts),
             usage["calls"], usage["reused"], usage["input_tokens"], usage["output_tokens"], usage["thoughts_tokens"])
    return save_stage(work_dir, "vlm", result, _params(p))


def _params(p: dict) -> dict:
    return {k: v for k, v in p.items() if k != "cut_fixes"} | {"prompt_version": PROMPT_VERSION,
                                                              "cut_fixes": len(p["cut_fixes"] or [])}


def _name(c: dict) -> str:
    """배역 이름 "이가경 / 금서희" → "이가경" (없으면 배우)."""
    return ((c.get("role") or c.get("actor") or "").split("/")[0]).strip()


def show_text(header: dict, names: dict[str, str]) -> str:
    """요청마다 앞에 붙이는 작품 정보 (header.show · header.characters)."""
    s = header.get("show") or {}
    rows = [f"[작품] {s.get('name') or s.get('query') or '알 수 없음'}"
            + (f" {s['episode']}회" if s.get("episode") else "")
            + (f" · 장르: {', '.join(s['genres'])}" if s.get("genres") else "")]
    if s.get("overview"):
        rows.append(f"[줄거리] {s['overview']}")
    if s.get("episode_overview"):
        rows.append(f"[이번 회{' ' + s['episode_title'] if s.get('episode_title') else ''}] {s['episode_overview']}")
    people = [f"{names[c['id']]}({c.get('actor')})" for c in header.get("characters") or [] if names.get(c["id"])]
    if people:
        rows.append("[이번 회 등장인물] " + ", ".join(people))
    return "\n".join(rows)


def frame_times(cut: dict, p: dict) -> list[float]:
    """컷 안에서 보낼 프레임 시각: frame_every_sec 마다 한 장(구간 가운데), 짧은 컷은 가운데 한 장, 최대 max_frames_per_cut."""
    a, b = cut["fields"]["from_sec"], cut["fields"]["to_sec"]
    n = max(1, min(p["max_frames_per_cut"], round((b - a) / p["frame_every_sec"])))
    step = (b - a) / n
    return [round(a + step * (k + 0.5), 2) for k in range(n)]


def _lines(cut: dict, names: dict[str, str]) -> list[str]:
    out = []
    for ln in cut.get("children") or []:
        f = ln.get("fields") or {}
        who = names.get(f.get("speaker") or "")
        text = f.get("subtitle") or f.get("text") or ""  # 한국어가 아닌 대사는 화면 한국어 자막 (subtitles 단계)
        out.append(f"{who}: {text}" if who else text)
    return out


def _cut_text(cut: dict, names: dict[str, str], label: str = "") -> str:
    f = cut["fields"]
    who = [names[c] for c in f.get("characters") or [] if names.get(c)]
    info = {"cut_id": cut["id"], "t": round(f["from_sec"], 1), "d": round(f["to_sec"] - f["from_sec"], 1),
            "who": who, "lines": _lines(cut, names)}
    return f"{label}{json.dumps(info, ensure_ascii=False)}"


def chunk_key(chunk: list[dict], context: dict | None, out: dict[str, VlmCut], p: dict, about: str) -> str:
    """묶음이 같으면 같은 키 (프롬프트·모델·해상도·작품 정보·컷 시각·대사·프레임 시각)."""
    body = [PROMPT_VERSION, p["llm_model"], p["media_resolution"], about, SYSTEM_PROMPT,
            context and [context["fields"]["from_sec"], context["fields"]["to_sec"]]]
    body += [[c["fields"]["from_sec"], c["fields"]["to_sec"], _lines(c, {}), out[c["id"]].frames_sec] for c in chunk]
    return hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()[:16]


def ask(gem, video: Path, size: tuple[int, int], chunk: list[dict], context: dict | None, out: dict[str, VlmCut],
        names: dict[str, str], about: str, p: dict) -> dict:
    """한 묶음을 Gemini 에 묻는다 → {raw, usage, images, error}."""
    parts, images = [{"text": about + "\n\n컷 목록이 이어진다."}], 0
    if context:
        parts.append({"text": _cut_text(context, names, "[context] ")})
        img = _jpeg(video, size, sum(context["fields"][k] for k in ("from_sec", "to_sec")) / 2)
        if img:
            parts.append(img)
            images += 1
    for c in chunk:
        parts.append({"text": _cut_text(c, names)})
        for t in out[c["id"]].frames_sec:
            img = _jpeg(video, size, t)
            if img:
                parts.append(img)
                images += 1
    rec = {"raw": None, "usage": {}, "images": images, "error": None, "cuts": [c["id"] for c in chunk]}
    try:
        rec["raw"], rec["usage"] = gem.generate_json_parts(SYSTEM_PROMPT, parts, RESPONSE_SCHEMA,
                                                           media_resolution=p["media_resolution"],
                                                           thinking_level=p["thinking_level"])
    except Exception as e:  # 연결 실패·키 오류·잘못된 요청
        rec["error"] = f"LLM 호출 실패: {e}"
        return rec
    if llm.parse_json(rec["raw"]) is None:
        rec["error"] = "응답을 읽지 못함"
    return rec


def apply_answer(raw: str | None, chunk: list[dict], out: dict[str, VlmCut]) -> list[str]:
    """응답 → 컷마다 값 (코드 검사: 없는 컷 무시, 목록 밖 값은 none, intensity 0~3, desc 40자). 답이 빠진 컷 id 를 돌려준다."""
    answers = {a.get("cut_id"): a for a in ((llm.parse_json(raw or "") or {}).get("cuts") or []) if isinstance(a, dict)}
    missing = []
    for c in chunk:
        a = answers.get(c["id"])
        if not a or not str(a.get("desc") or "").strip():
            missing.append(c["id"])
            continue
        v = out[c["id"]]
        v.desc = str(a["desc"]).strip()[:DESC_MAX]
        v.action = a.get("action") if a.get("action") in ACTIONS else "none"
        v.emotion = a.get("emotion") if a.get("emotion") in EMOTIONS else "none"
        try:
            v.intensity = min(3, max(0, int(a.get("intensity") or 0)))
        except (TypeError, ValueError):
            v.intensity = 0
        v.same_as_prev = bool(a.get("same_as_prev"))
    return missing


def _frame_size(video: Path, height: int) -> tuple[int, int]:
    s = media.video_stream(media.probe(video))
    w, h = int(s["width"]), int(s["height"])
    return (round(w * height / h / 2) * 2, height) if height < h else (w, h)


def _jpeg(video: Path, size: tuple[int, int], t: float) -> dict | None:
    """시각 t 의 프레임 → Gemini inlineData (jpeg base64). 못 읽으면 None."""
    import cv2

    frame = media.read_frame_at(video, t, *size)  # 컷 시각은 원본 기준 (구간 분석이어도)
    if frame is None:
        return None
    ok, buf = cv2.imencode(".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
    return {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(buf.tobytes()).decode()}} if ok else None
