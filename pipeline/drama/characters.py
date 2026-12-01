"""characters 단계 (드라마): 영상 속 얼굴을 찾아 같은 사람끼리 묶고(F1, F2 …), TMDB 배우 사진과 맞춘다.

1. segments 결과의 구간 안에서 sample_fps 로 프레임을 읽는다 (전환 구간은 건너뜀).
2. InsightFace buffalo_l: 얼굴 검출(SCRFD) → 정렬 → 임베딩(ArcFace, 512차원 정규화).
   det_score < min_det_score 이거나 얼굴 높이 < min_face_px 이면 버린다.
3. 코사인 유사도로 군집화 (drama 브랜치 faces 단계와 같은 방식, cluster): 검출 점수 높은 얼굴부터 가장 가까운
   군집에 넣고(유사도 ≥ cluster_threshold) 없으면 새 군집, 이후 중심끼리 가까운 군집을 합친다.
   얼굴 수 < min_cluster_size 인 군집은 버린다. 라벨은 얼굴 수가 많은 순서로 F1, F2 …
4. 배우 사진(드라마 header 단계 결과 work/header.json 의 cast, 설정 cast 로 직접 줄 수도 있음)이 있으면 배우 사진을 받아(1초에 한 장)
   얼굴 임베딩을 만들고, 군집 중심과 가장 닮은 배우를 붙인다 (score ≥ min_match 일 때만). 받은 사진 임베딩은
   회차끼리 같이 쓰는 캐시(기본 outputs/_cache/cast_photos.json, 사진 주소 기준)에 두고, 같은 드라마의 다른 회차나
   다시 돌릴 때 같은 주소는 받지 않는다 (새로 추가된 배우 사진만 받음). 못 맞춘 얼굴도 결과에는 남기고 거르기는 api 가 한다.
   같은 배우로 맞춘 군집은 한 사람으로 합치고(merge_by_person), 라벨은 사람 기준으로 다시 붙인다 (배우를 맞춘 사람 먼저).
5. 군집마다 대표 얼굴(검출 점수 가장 높은) 썸네일을 data URI(jpeg)로 결과에 넣는다 (얼굴 이미지 파일 서버가 없어서).
6. 사람마다 얼굴이 나온 시각 times(sample_fps 간격)를 남긴다. analyzer.json 에서 대사 중 화면에 있던 인물·말한 사람을 정할 때 쓴다.

입력: work/segments.json. 출력: work/characters.json (CharactersResult). api 가 drama.Face 로 옮긴다 (23·24번).
모델: buffalo_l 사전학습 가중치는 비상업 연구용 라이선스. 이미지 빌드 때 INSIGHTFACE_ROOT(/opt/insightface)에 받아 둔다.
"""

import base64
import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np

from pipeline import media
from pipeline.io import load_stage, save_stage
from pipeline.schema import CharacterFace, CharactersResult, FaceSample, Segment, SegmentsResult

log = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "sample_fps": 1.0,           # 초당 읽을 프레임 수 (CPU 검출이 프레임당 0.1초 안팎이라 1fps)
    "frame_height": None,        # None 이면 원본 해상도 (작은 얼굴까지 잡기 위해)
    "det_size": 640,             # 검출 모델 입력 크기
    "min_det_score": 0.6,
    "min_face_px": 40,           # 원본 프레임에서 얼굴 높이가 이보다 작으면 버림
    "cluster_threshold": 0.45,   # 같은 사람으로 볼 코사인 유사도
    "min_cluster_size": 3,       # 얼굴 수가 이보다 적은 군집은 버림 (지나가는 사람)
    "cast": [],                  # 배우 사진 [{tmdb_person_id, photo_url}]. 비우면 work/header.json(드라마 header 단계)의 출연진
    "min_match": 0.4,            # 배우 사진과 이 이상 닮아야 tmdb_person_id 를 붙인다 (1화: 맞춘 얼굴 0.43~0.70, 못 맞춘 얼굴 0.26 이하)
    "thumb_px": 128,             # 썸네일 높이
    "sample_px": 80,             # 얼굴 연결 확인용 썸네일 높이 (장면마다 한 장, analyzer.json 에 들어가므로 작게)
    "max_samples": 60,           # 한 사람의 확인용 썸네일 최대 수 (장면이 더 많으면 고르게 고름)
    "photo_interval_sec": 1.0,   # 배우 사진 받는 간격 (외부 요청은 1초에 한 번)
    "photo_cache": None,         # 배우 사진 임베딩 캐시 파일. None 이면 <work_dir 의 상위>/_cache/cast_photos.json (회차끼리 같이 씀)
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
    if not p["cast"]:
        p["cast"] = header_cast(work_dir)
    segments = load_stage(work_dir, "segments", SegmentsResult).result.segments
    app = load_model(p["det_size"])
    w, h = frame_size(video, p["frame_height"])

    found, embeddings, thumbs, small = [], [], [], []  # found: (segment_id, 시각, bbox 0~1, det_score), thumbs·small: 그 프레임에서 자른 썸네일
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
            small.append(crop_thumb(frame, bbox, p["sample_px"]))
    log.info("characters: 얼굴 %d개 (%.0f초)", len(found), time.monotonic() - t0)

    emb = np.stack(embeddings) if embeddings else np.zeros((0, 512), np.float32)
    labels = cluster(emb, np.array([f[3] for f in found]), p["cluster_threshold"], p["min_cluster_size"])
    groups: dict[int, list[int]] = {}
    for i, label in enumerate(labels):
        if label is not None:
            groups.setdefault(label, []).append(i)

    cache_path = Path(p["photo_cache"]) if p["photo_cache"] else work_dir.parent / "_cache" / "cast_photos.json"
    cast_ids, cast_emb, cast_info = cast_embeddings(app, p["cast"], cache_path, p["photo_interval_sec"])
    shutil.rmtree(work_dir / "faces", ignore_errors=True)  # 예전 확인용 썸네일 파일 (다시 돌리면 새로 쓴다)
    people = merge_by_person(
        [(groups[label], *match(centroid(emb[groups[label]]), cast_ids, cast_emb, p["min_match"])) for label in sorted(groups)])
    faces = []
    for n, (idx, person, score, clusters) in enumerate(people, 1):
        best = max(idx, key=lambda i: found[i][3])
        _, t, bbox, _ = found[best]
        faces.append(CharacterFace(
            id=f"F{n}", count=len(idx), segment_ids=sorted({found[i][0] for i in idx}),
            scene_count=len({found[i][0] for i in idx}), best_time_sec=t, best_bbox=tuple(round(v, 4) for v in bbox),
            thumb_path=write_jpeg(work_dir, f"faces/F{n}/best.jpg", thumbs[best]), tmdb_person_id=person,
            score=None if score is None else round(score, 3), clusters=clusters,
            times=sorted({found[i][1] for i in idx}),
            samples=face_samples(idx, found, small, p["max_samples"], work_dir, f"F{n}")))
    log.info("characters: 등장인물 %d명, 배우 맞춤 %d명", len(faces), sum(1 for f in faces if f.tmdb_person_id))
    result = CharactersResult(sample_fps=p["sample_fps"], detections=len(found), faces=faces, cast=cast_info)
    return save_stage(work_dir, "characters", result, {k: v for k, v in p.items() if k != "cast"} | {"cast_count": len(p["cast"])})


def header_cast(work_dir: Path) -> list[dict]:
    """드라마 header 단계 결과의 배우 사진 [{tmdb_person_id, photo_url}]. 없거나 TMDB 를 못 썼으면 빈 목록."""
    path = work_dir / "work" / "header.json"
    result = json.loads(path.read_text(encoding="utf-8")).get("result") or {} if path.exists() else {}
    return [{"tmdb_person_id": c["tmdb_person_id"], "photo_url": c["photo_url"]}
            for c in result.get("cast") or [] if c.get("photo_url")]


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


def merge_by_person(groups: list[tuple[list[int], int | None, float | None]]) -> list[tuple[list[int], int | None, float | None, int]]:
    """같은 배우로 맞춘 군집을 한 사람으로 합치고, 사람 기준으로 다시 순서를 매긴다.

    한 사람의 얼굴이 조명·각도 때문에 군집 여러 개로 갈라지는 경우가 있어서, 배우를 맞춘 뒤 합친다.
    점수는 합친 군집 중 가장 높은 값. 순서는 배우를 맞춘 사람 먼저(얼굴 수 많은 순), 못 맞춘 군집은 그 뒤(얼굴 수 많은 순).

    Args:
        groups: 군집마다 (얼굴 번호 목록, 배우 tmdb_person_id 또는 None, 점수 또는 None).

    Returns:
        사람마다 (얼굴 번호 목록, 배우 또는 None, 점수 또는 None, 합친 군집 수). 라벨 F1, F2 … 는 이 순서.
    """
    merged: dict[int, list] = {}
    unmatched = []
    for idx, person, score in groups:
        if person is None:
            unmatched.append((list(idx), None, score, 1))
        elif person in merged:
            m = merged[person]
            m[0] += idx
            m[2] = max(m[2], score)
            m[3] += 1
        else:
            merged[person] = [list(idx), person, score, 1]
    by_count = lambda g: -len(g[0])  # noqa: E731
    return sorted((tuple(m) for m in merged.values()), key=by_count) + sorted(unmatched, key=by_count)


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


def cast_embeddings(app, cast: list[dict], cache_path: Path, interval: float) -> tuple[list[int], np.ndarray, dict]:
    """배우 사진 → 얼굴 임베딩. 사진에서 가장 큰 얼굴을 쓴다. 받은 결과는 cache_path 에 사진 주소 기준으로 둔다
    (회차끼리 같이 쓰는 캐시라 처음 보는 주소만 받는다).

    Returns:
        (얼굴을 찾은 배우 id 목록, (K, 512) 임베딩, {given, embedded, downloaded}).
    """
    cache = read_cache(cache_path)
    new = {}
    ids, rows, last = [], [], 0.0
    for c in cast:
        url, pid = c.get("photo_url"), c.get("tmdb_person_id")
        if not url or pid is None:
            continue
        if url not in cache:
            wait = interval - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            cache[url] = new[url] = photo_embedding(app, url)
            last = time.monotonic()
        if cache[url] is not None:
            ids.append(int(pid))
            rows.append(np.asarray(cache[url], np.float32))
    if new:
        write_cache(cache_path, new)
    emb = np.stack(rows) if rows else np.zeros((0, 512), np.float32)
    return ids, emb, {"given": sum(1 for c in cast if c.get("photo_url")), "embedded": len(ids), "downloaded": len(new)}


def read_cache(path: Path) -> dict:
    """사진 임베딩 캐시 {주소: 임베딩 또는 None}. 없거나 깨졌으면 빈 캐시."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_cache(path: Path, new: dict) -> None:
    """새로 받은 사진 임베딩을 캐시에 더한다. 다른 회차 작업이 그사이 쓴 내용을 다시 읽어 합치고, 임시 파일 → 교체로 쓴다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = {**read_cache(path), **new}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(merged), encoding="utf-8")
    os.replace(tmp, path)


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


def face_samples(idx: list[int], found: list[tuple], small: list[str | None], limit: int,
                 work_dir: Path | None = None, label: str = "F") -> list[FaceSample]:
    """한 사람으로 묶인 얼굴에서 장면(segment)마다 검출 점수가 가장 높은 한 장 → 얼굴 연결 확인용.
    장면이 limit 보다 많으면 시간순으로 고르게 고른다.
    work_dir 를 주면 썸네일을 파일 outputs/<영상>/faces/<label>/<시각>.jpg 로 쓰고 thumb_path 에 그 상대 경로를 둔다
    (api 가 MinIO 에 올려 URL 로 준다. analyzer.json · DB 에 이미지를 글자로 넣지 않는다, 12-01)."""
    best: dict[int, int] = {}
    for i in idx:
        sid = found[i][0]
        if sid not in best or found[i][3] > found[best[sid]][3]:
            best[sid] = i
    picks = sorted(best.values(), key=lambda i: found[i][1])
    if limit < 2:  # 1장이면 가운데 하나, 0 이하면 없음 (고르게 고르는 식은 limit - 1 로 나눈다)
        picks = [picks[len(picks) // 2]] if limit == 1 and picks else []
    elif len(picks) > limit:
        picks = [picks[round(k * (len(picks) - 1) / (limit - 1))] for k in range(limit)]
    if work_dir is None:
        return [FaceSample(t=found[i][1], segment_id=found[i][0], thumb_url=small[i]) for i in picks]
    return [FaceSample(t=found[i][1], segment_id=found[i][0],
                       thumb_path=write_jpeg(work_dir, f"faces/{label}/{found[i][1]:.1f}.jpg", small[i])) for i in picks]


def write_jpeg(work_dir: Path, rel: str, data_uri: str | None) -> str | None:
    """crop_thumb 의 data URI → outputs/<영상>/<rel> jpg 파일. 쓴 상대 경로 (못 쓰면 None)."""
    try:
        data = base64.b64decode(data_uri.split(",", 1)[1], validate=True) if data_uri and "," in data_uri else None
    except ValueError:
        data = None
    if not data:
        return None
    path = work_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return rel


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
