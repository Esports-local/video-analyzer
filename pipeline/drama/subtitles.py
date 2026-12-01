"""드라마 subtitles 단계: 한국어가 아닌 대사(일본어 등)의 화면 한국어 자막을 읽는다 (로컬 OCR, LLM 없음).

받아쓰기는 일본어 대사를 자주 틀린다 ("ありがとう、鈴木知恵役官"). 방송에는 이미 한국어 자막이 박혀 있으므로
("고맙네, 스즈키 통역관") 번역하지 않고 그 자막을 읽는다.

- 대상: asr 결과에서 language 가 ko 가 아닌 대사.
- 대사 안 몇 시각(sample_points)의 화면 아래 자막 영역(roi, 1920x1080 기준)을 잘라 RapidOCR 로 읽고,
  점수가 가장 높은 읽기를 고른다. 자막이 여러 줄이면 위에서 아래로 잇는다.
- 글자 인식 모델은 PP-OCRv5 한국어(korean_PP-OCRv5_mobile_rec, Apache-2.0, ONNX 변환본). 이미지 빌드 때 /opt/rapidocr-korean 에 받는다.
- 자막이 아닌 글(간판·화면 안내)이 같은 자리에 뜰 수도 있다. 지금은 따로 거르지 않는다 (12-01 결정, 나중에).
결과 work/subtitles.json: 대사마다 {line_id, text, score, t}. analyzer.json 대사 칸 subtitle · subtitle_score 로 들어간다.
"""

import logging
import os
import subprocess
from pathlib import Path

import numpy as np

from pipeline.bundle_parts import load
from pipeline.io import save_stage
from pipeline.schema import SubtitleLine, SubtitlesResult

log = logging.getLogger(__name__)

MODEL_DIR = Path(os.environ.get("RAPIDOCR_KOREAN_DIR", "/opt/rapidocr-korean"))

DEFAULT_PARAMS = {
    "roi": [240, 930, 1680, 1060],   # 자막 영역 x1, y1, x2, y2 (1920x1080 기준, 100일의 거짓말 tvN 자막 자리)
    "sample_points": [0.3, 0.6, 0.85],  # 대사 길이 비율로 읽을 시각 (짧은 대사는 가운데 한 번)
    "short_sec": 1.2,                # 이보다 짧은 대사는 가운데 한 번만
    "min_score": 0.8,                # 조각(글자 상자)마다 이보다 낮은 점수는 버림 (맞은 읽기 0.95 안팎, 틀린 읽기 0.75 아래)
    "pad_px": 30,                    # 자른 자막 띠 둘레 검은 여백. 띠 끝에 붙은 둘째 줄을 위치 찾기가 반만 잡는 문제 (12-01)
    "languages": None,               # 읽을 대사 언어. None 이면 ko 가 아닌 것 전부
    "only_lines": None,              # 이 대사 id 만 다시 읽고 나머지는 지난 결과를 둔다 (None 이면 전부)
}


def run(video: Path, work_dir: Path, params: dict | None = None, engine=None) -> Path:
    """work/subtitles.json 을 만든다. asr 결과가 있어야 한다."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    asr = load(work_dir / "work", "asr")
    if asr is None:
        raise FileNotFoundError("subtitles 는 work/asr.json 이 필요합니다 (asr 단계 먼저)")
    langs = p["languages"]
    targets = [ln for ln in asr.get("lines") or []
               if (ln.get("language") in langs if langs else bool(ln.get("language")) and ln.get("language") != "ko")]
    engine = engine or load_engine()
    previous = {x["line_id"]: x for x in (load(work_dir / "work", "subtitles") or {}).get("lines") or []}
    only = set(p["only_lines"] or [])
    out = []
    for ln in targets:
        if only and ln["id"] not in only and ln["id"] in previous:  # 다시 읽지 않는 줄은 지난 결과 그대로
            out.append(SubtitleLine(**previous[ln["id"]]))
            continue
        best = None
        for t in times(ln["start_sec"], ln["end_sec"], p):
            img = read_roi(video, t, p["roi"])
            if img is None:
                continue
            text, score = read_text(engine, img, p["min_score"], p["pad_px"])
            if text and (best is None or score > best[1]):
                best = (text, score, t)
        out.append(SubtitleLine(line_id=ln["id"], text=best[0] if best else None,
                                score=round(best[1], 3) if best else None, t=best[2] if best else None))
    found = sum(1 for x in out if x.text)
    log.info("subtitles: 한국어가 아닌 대사 %d줄 중 자막 읽음 %d줄", len(out), found)
    return save_stage(work_dir, "subtitles", SubtitlesResult(lines=out, read=found), p)


def times(a: float, b: float, p: dict) -> list[float]:
    """대사 안에서 자막을 읽을 시각."""
    if b - a < p["short_sec"]:
        return [round((a + b) / 2, 3)]
    return [round(a + (b - a) * r, 3) for r in p["sample_points"]]


def load_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(rec_model_path=str(MODEL_DIR / "rec.onnx"), rec_keys_path=str(MODEL_DIR / "dict.txt"),
                    rec_img_shape=[3, 48, 320])  # PP-OCRv5 는 높이 48


def read_roi(video: Path, t: float, roi: list[int]) -> np.ndarray | None:
    """시각 t 프레임을 1920x1080 으로 맞춘 뒤 roi 만 잘라 BGR 로."""
    x1, y1, x2, y2 = roi
    w, h = x2 - x1, y2 - y1
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                          "-vf", f"scale=1920:1080,crop={w}:{h}:{x1}:{y1}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3) if len(raw) == w * h * 3 else None


def read_text(engine, img: np.ndarray, min_score: float = 0.0, pad: int = 0) -> tuple[str, float]:
    """자막 영역 → (위에서 아래로 이은 글, 남긴 조각의 평균 점수). 점수가 min_score 아래인 조각은 버린다.
    pad: 둘레에 붙일 검은 여백 (자막 배경이 검어서 이어진 것처럼 보인다). 글이 없으면 ("", 0)."""
    if pad:
        img = np.pad(img, ((pad, pad), (pad, pad), (0, 0)))
    res, _ = engine(img)
    rows = [r for r in res or [] if r[1].strip() and r[2] >= min_score]
    if not rows:
        return "", 0.0
    rows.sort(key=lambda r: (min(pt[1] for pt in r[0]), min(pt[0] for pt in r[0])))
    return " ".join(r[1].strip() for r in rows), float(np.mean([r[2] for r in rows]))
