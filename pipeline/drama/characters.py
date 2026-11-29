"""characters 단계 (드라마): 영상 속 얼굴을 찾아 같은 사람끼리 묶고(F1, F2 …), TMDB 배우 사진과 맞춘다.

1. segments 결과의 구간 안에서 sample_fps 로 프레임을 읽는다 (전환 구간은 건너뜀).
2. InsightFace buffalo_l: 얼굴 검출(SCRFD) → 정렬 → 임베딩(ArcFace, 512차원 정규화).
   det_score < min_det_score 이거나 얼굴 높이 < min_face_px 이면 버린다.
3. 코사인 유사도로 군집화 (drama 브랜치 faces 단계와 같은 방식, cluster): 검출 점수 높은 얼굴부터 가장 가까운
   군집에 넣고(유사도 ≥ cluster_threshold) 없으면 새 군집, 이후 중심끼리 가까운 군집을 합친다.
   얼굴 수 < min_cluster_size 인 군집은 버린다. 라벨은 얼굴 수가 많은 순서로 F1, F2 …
4. 설정 cast([{tmdb_person_id, photo_url}], api 가 TMDB 출연진을 넘김)가 있으면 배우 사진을 받아(1초에 한 장)
   얼굴 임베딩을 만들고, 군집 중심과 가장 닮은 배우를 붙인다 (score ≥ min_match 일 때만). 받은 사진 임베딩은
   work/characters_cast.json 에 두고 다시 돌릴 때 같은 주소는 받지 않는다.
5. 군집마다 대표 얼굴(검출 점수 가장 높은) 썸네일을 data URI(jpeg)로 결과에 넣는다 (얼굴 이미지 파일 서버가 없어서).

입력: work/segments.json. 출력: work/characters.json (CharactersResult). api 가 drama.Face 로 옮긴다 (23·24번).
모델: buffalo_l 사전학습 가중치는 비상업 연구용 라이선스. 이미지 빌드 때 INSIGHTFACE_ROOT(/opt/insightface)에 받아 둔다.
"""

import base64
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from pipeline import media
from pipeline.io import load_stage, save_stage
from pipeline.schema import CharacterFace, CharactersResult, Segment, SegmentsResult

log = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "sample_fps": 1.0,           # 초당 읽을 프레임 수 (CPU 검출이 프레임당 0.1초 안팎이라 1fps)
    "frame_height": None,        # None 이면 원본 해상도 (작은 얼굴까지 잡기 위해)
    "det_size": 640,             # 검출 모델 입력 크기
    "min_det_score": 0.6,
    "min_face_px": 40,           # 원본 프레임에서 얼굴 높이가 이보다 작으면 버림
    "cluster_threshold": 0.45,   # 같은 사람으로 볼 코사인 유사도
    "min_cluster_size": 3,       # 얼굴 수가 이보다 적은 군집은 버림 (지나가는 사람)
    "cast": [],                  # 배우 사진 [{tmdb_person_id, photo_url}] (api 가 TMDB 출연진을 넘긴다)
    "min_match": 0.3,            # 배우 사진과 이 이상 닮아야 tmdb_person_id 를 붙인다
    "thumb_px": 128,             # 썸네일 높이
    "photo_interval_sec": 1.0,   # 배우 사진 받는 간격 (외부 요청은 1초에 한 번)
}


def run(video: Path, work_dir: Path, params: dict | None = None) -> Path:
    """characters 단계를 실행한다.

    Args:
        video: 원본 영상 경로.
        work_dir: 작업 디렉터리. work/segments.json 이 있어야 한다.
        params: DEFAULT_PARAMS 를 덮어쓸 설정.

    Returns:
        work/characters.json 경로.

    Raises:
        FileNotFoundError: segments 단계를 아직 돌리지 않음.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    segments = load_stage(work_dir, "segments", SegmentsResult).result.segments
    app = load_model(p["det_size"])
    w, h = frame_size(video, p["frame_height"])

    found, embeddings, thumbs = [], [], []  # found: (segment_id, 시각, bbox 0~1, det_score), thumbs: 그 프레임에서 자른 썸네일
    t0 = time.monotonic()
    for i, frame in enumerate(media.iter_frames(video, w, h, p["sample_fps"])):
        t = media.START_SEC + i / p["sample_fps"]
        seg = segment_at(segments, t)
        if seg is None:
            continue
        for face in app.get(np.ascontiguousarray(frame[:, :, ::-1])):  # RGB → BGR
            x1, y1, x2, y2 = (float(v) for v in face.bbox)
            if face.det_score < p["min_det_score"] or (y2 - y1) * (1080 / h) < p["min_face_px"]:
                continue
            bbox = (max(x1 / w, 0.0), max(y1 / h, 0.0), min(x2 / w, 1.0), min(y2 / h, 1.0))
            found.append((seg.id, round(t, 3), bbox, float(face.det_score)))
            embeddings.append(face.normed_embedding.astype(np.float32))
            # 썸네일은 검출한 바로 그 프레임에서 자른다 (나중에 시각으로 다시 읽으면 fps 필터 시각과 어긋나 움직이는 장면에서 빗나감)
            thumbs.append(crop_thumb(frame, bbox, p["thumb_px"]))
    log.info("characters: 얼굴 %d개 (%.0f초)", len(found), time.monotonic() - t0)

    emb = np.stack(embeddings) if embeddings else np.zeros((0, 512), np.float32)
    labels = cluster(emb, np.array([f[3] for f in found]), p["cluster_threshold"], p["min_cluster_size"])
    groups: dict[int, list[int]] = {}
    for i, label in enumerate(labels):
        if label is not None:
            groups.setdefault(label, []).append(i)

    cast_ids, cast_emb, cast_info = cast_embeddings(app, p["cast"], work_dir, p["photo_interval_sec"])
    faces = []
    for label in sorted(groups):
        idx = groups[label]
        best = max(idx, key=lambda i: found[i][3])
        person, score = match(centroid(emb[idx]), cast_ids, cast_emb, p["min_match"])
        _, t, bbox, _ = found[best]
        faces.append(CharacterFace(
            id=f"F{label}", count=len(idx), segment_ids=sorted({found[i][0] for i in idx}),
            scene_count=len({found[i][0] for i in idx}), best_time_sec=t, best_bbox=tuple(round(v, 4) for v in bbox),
            thumb_url=thumbs[best], tmdb_person_id=person,
            score=None if score is None else round(score, 3)))
    log.info("characters: 등장인물 %d명, 배우 맞춤 %d명", len(faces), sum(1 for f in faces if f.tmdb_person_id))
    result = CharactersResult(sample_fps=p["sample_fps"], detections=len(found), faces=faces, cast=cast_info)
    return save_stage(work_dir, "characters", result, {k: v for k, v in p.items() if k != "cast"} | {"cast_count": len(p["cast"])})


def load_model(det_size: int):
    """InsightFace buffalo_l 의 검출·인식 모델만 CPU 로 불러온다 (INSIGHTFACE_ROOT 에서 읽음).

    Returns:
        FaceAnalysis. app.get(BGR 이미지) 로 얼굴 목록 (bbox · det_score · normed_embedding).
    """
    import warnings

    from insightface.app import FaceAnalysis

    warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")
    app = FaceAnalysis(name="buffalo_l", root=os.environ.get("INSIGHTFACE_ROOT", "~/.insightface"),
                       allowed_modules=["detection", "recognition"], providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    return app


def frame_size(video: Path, height: int | None) -> tuple[int, int]:
    """읽을 프레임 크기 (너비·높이 짝수). height 가 None 이면 원본."""
    s = media.video_stream(media.probe(video))
    w, h = int(s["width"]), int(s["height"])
    if height and height < h:
        w, h = round(w * height / h / 2) * 2, height
    return w, h


def segment_at(segments: list[Segment], t: float) -> Segment | None:
    """시각 t 가 든 segment (전환 구간이면 None)."""
    for s in segments:
        if s.start_sec <= t < s.end_sec:
            return s
    return None


def centroid(emb: np.ndarray) -> np.ndarray:
    """정규화한 평균 임베딩."""
    c = emb.mean(axis=0)
    return c / (np.linalg.norm(c) or 1.0)


def match(face: np.ndarray, ids: list[int], cast: np.ndarray, min_match: float) -> tuple[int | None, float | None]:
    """군집 중심과 가장 닮은 배우.

    Returns:
        (배우 tmdb_person_id 또는 None, 가장 높은 코사인 유사도 또는 None). 배우 사진이 없으면 (None, None),
        유사도가 min_match 미만이면 (None, 유사도).
    """
    if not ids:
        return None, None
    sims = cast @ face
    j = int(np.argmax(sims))
    score = float(sims[j])
    return (ids[j] if score >= min_match else None), score


def cast_embeddings(app, cast: list[dict], work_dir: Path, interval: float) -> tuple[list[int], np.ndarray, dict]:
    """배우 사진 → 얼굴 임베딩. 사진에서 가장 큰 얼굴을 쓴다. 받은 결과는 work/characters_cast.json 에 둔다.

    Returns:
        (얼굴을 찾은 배우 id 목록, (K, 512) 임베딩, {given, embedded}).
    """
    cache_path = work_dir / "work" / "characters_cast.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    ids, rows, last = [], [], 0.0
    for c in cast:
        url, pid = c.get("photo_url"), c.get("tmdb_person_id")
        if not url or pid is None:
            continue
        if url not in cache:
            wait = interval - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            cache[url] = photo_embedding(app, url)
            last = time.monotonic()
        if cache[url] is not None:
            ids.append(int(pid))
            rows.append(np.asarray(cache[url], np.float32))
    if cast:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    emb = np.stack(rows) if rows else np.zeros((0, 512), np.float32)
    return ids, emb, {"given": sum(1 for c in cast if c.get("photo_url")), "embedded": len(ids)}


def photo_embedding(app, url: str) -> list[float] | None:
    """배우 사진 한 장 → 가장 큰 얼굴의 임베딩. 못 받았거나 얼굴이 없으면 None."""
    import cv2
    import httpx

    try:
        resp = httpx.get(url, timeout=10, follow_redirects=True)
        resp.raise_for_status()
    except httpx.HTTPError as e:
        log.warning("characters: 배우 사진을 받지 못함 %s (%s)", url, e)
        return None
    img = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR)
    faces = app.get(img) if img is not None else []
    if not faces:
        return None
    big = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return [round(float(v), 6) for v in big.normed_embedding]


def crop_thumb(frame: np.ndarray, bbox: tuple, px: int, pad: float = 0.25) -> str | None:
    """RGB 프레임에서 bbox(0~1) 얼굴을 정사각형으로 잘라 jpeg data URI 로."""
    import cv2

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox[0] * w, bbox[1] * h, bbox[2] * w, bbox[3] * h
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    c, d = int(min(cx + side / 2, w)), int(min(cy + side / 2, h))
    if c <= a or d <= b:
        return None
    crop = cv2.resize(frame[b:d, a:c][:, :, ::-1], (px, px), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def cluster(emb: np.ndarray, scores: np.ndarray, threshold: float, min_size: int) -> list[int | None]:
    """얼굴 임베딩을 코사인 유사도로 군집화한다 (drama 브랜치 pipeline/faces.py 와 같다).

    1. 검출 점수가 높은 얼굴부터, 가장 가까운 군집 중심과의 유사도가 threshold 이상이면 그 군집에 넣고
       아니면 새 군집을 만든다.
    2. 중심끼리 유사도가 threshold 이상인 군집을 가장 가까운 쌍부터 합친다.

    Args:
        emb: (N, D) 정규화된 임베딩.
        scores: (N,) 검출 점수.
        threshold: 같은 사람으로 볼 코사인 유사도.
        min_size: 이보다 얼굴 수가 적은 군집은 라벨을 붙이지 않는다.

    Returns:
        얼굴마다 군집 번호 (1부터, 얼굴 수가 많은 순) 또는 None.
    """
    n = len(emb)
    if n == 0:
        return []
    emb = emb.astype(np.float32, copy=False)
    assign = np.full(n, -1, dtype=np.int64)
    sums = np.zeros_like(emb)
    cent = np.zeros_like(emb)
    k = 0
    for i in np.argsort(-scores, kind="stable"):
        e = emb[i]
        if k:
            sims = cent[:k] @ e
            j = int(np.argmax(sims))
            if sims[j] >= threshold:
                assign[i] = j
                sums[j] += e
                cent[j] = sums[j] / np.linalg.norm(sums[j])
                continue
        assign[i] = k
        sums[k] = e
        cent[k] = e / np.linalg.norm(e)
        k += 1

    alive = np.ones(k, dtype=bool)
    sim = cent[:k] @ cent[:k].T
    np.fill_diagonal(sim, -np.inf)
    best_idx = sim.argmax(axis=1)
    best_val = sim[np.arange(k), best_idx]
    while k > 1:
        a = int(np.argmax(best_val))
        if best_val[a] < threshold:
            break
        b = int(best_idx[a])
        sums[a] += sums[b]
        cent[a] = sums[a] / np.linalg.norm(sums[a])
        assign[assign == b] = a
        alive[b] = False
        sim[b, :] = -np.inf
        sim[:, b] = -np.inf
        best_val[b] = -np.inf
        row = cent[:k] @ cent[a]
        row[~alive] = -np.inf
        row[a] = -np.inf
        sim[a, :] = row
        sim[:, a] = row
        stale = alive & ((best_idx == a) | (best_idx == b))
        stale[a] = True
        for r in np.flatnonzero(stale):
            best_idx[r] = int(np.argmax(sim[r]))
            best_val[r] = sim[r, best_idx[r]]
        better = alive & (row > best_val)
        best_idx[better] = a
        best_val[better] = row[better]

    counts = np.bincount(assign, minlength=k)
    order = [c for c in np.argsort(-counts, kind="stable") if alive[c] and counts[c] >= min_size]
    rank = {int(c): r + 1 for r, c in enumerate(order)}
    return [rank.get(int(a)) for a in assign]
