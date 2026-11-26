"""킬 피드로 킬당한 선수 찾기 (timeline 단계가 op.gg 킬마다 쓴다, LLM 없음).

중계 화면 오른쪽 미니맵 위에 킬마다 한 줄이 뜬다: 도움 아이콘들 → 킬한 챔피언 ⚔ 죽은 챔피언.
op.gg 는 킬한 선수만 주고(죽은 선수 필드가 없다, 2026-11-26 GraphQL 확인), 화면 KDA 는 한타 중 화면이
양옆 선수 패널로 바뀌면 사라져 누가 누구를 잡았는지 모른다. 킬 피드는 한 줄에 짝이 같이 있다.

찾는 법 (좌표는 레이아웃 파일의 killfeed, 1920x1080 기준)
- 영상 전체를 읽지 않는다. op.gg 킬 시각 before~after 초만 sample_fps 로 잘라 킬 피드 영역만 읽는다.
- 줄: 죽은 챔피언 칸 뒤에 킬한 진영 색 띠(빨강·파랑)가 깔린다. 띠는 왼쪽으로 옅어지는 그라데이션이라
  폭이 일정하지 않다(91~145px). 그래서 오른쪽 끝(right)이 맞는 가로 막대만 줄로 보고, 칸은 오른쪽 끝과
  띠의 세로 중심에서 잰다. 같은 색 줄이 위아래로 붙으면 한 덩어리로 잡히므로 줄 간격(pitch)으로 나눈다.
- 칸: 띠 안 오른쪽 = 죽은 챔피언, 띠 바로 왼쪽 = 킬한 챔피언. 이 경기 챔피언 Data Dragon 초상화와 상관값으로
  맞춘다 (킬한 칸은 띠 색 진영 5명, 죽은 칸은 상대 5명만 후보). min_score 아래면 챔피언이 아닌 줄
  (포탑·몬스터·처형)로 보고 버린다. 도움 칸은 읽지 않는다 (쓰는 곳이 없다).
- 같은 (진영, 킬한, 죽은) 줄이 merge_sec 안에 다시 보이면 한 줄 (줄은 몇 초 떠 있고 위로 밀린다).
- op.gg 킬을 시간순으로, 같은 진영·같은 킬한 챔피언이고 [시각-before, 시각+after] 에 처음 뜬 줄 중 가장 이른
  것에 붙인다. 한 줄은 한 킬에만 (같은 선수가 몇 초 사이 두 번 잡아도 갈린다).

LCK 2026 결승 1세트 26킬: 26/26 (KDA 로 알던 8킬은 모두 같음, 한타 18킬은 KDA 의 죽은 사람 집합과 같음).
킬 피드가 뜬 시각 - op.gg 시각은 대부분 -0.5초.
"""

import logging
import subprocess
import tempfile
from pathlib import Path

import cv2
import httpx
import numpy as np

from pipeline.header import ddragon

log = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "sample_fps": 2.0,     # 줄은 몇 초 떠 있으므로 초당 2장이면 충분하다
    "before_sec": 1.0,     # op.gg 킬 시각 앞뒤로 볼 범위
    "after_sec": 6.0,
    "min_score": 0.5,      # 챔피언 초상화와의 상관값이 이보다 낮으면 챔피언 칸이 아니다
    "merge_sec": 8.0,      # 같은 줄이 이 안에 다시 보이면 하나
}
OPPONENT = {"blue": "red", "red": "blue"}
HSV = {"red": [((0, 110, 80), (10, 255, 255)), ((170, 110, 80), (180, 255, 255))],
       "blue": [((95, 110, 80), (125, 255, 255))]}


def icons(header: dict, cache_dir: Path) -> dict[str, tuple[str, np.ndarray]]:
    """{슬롯(진영_포지션): (챔피언 id, BGR 초상화)}. 초상화는 cache_dir 에 받아 둔다.

    Raises:
        httpx.HTTPError: Data Dragon 요청 실패.
    """
    version = (header.get("source") or {}).get("ddragon_version") or ddragon.version_for("")
    by_name = {c.get("name"): c["id"] for c in ddragon.champions(version).values()}
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for p in header.get("players") or []:
        cid = by_name.get((p.get("champion") or {}).get("name"))
        if not cid:
            continue
        path = cache_dir / f"{version}_{cid}.png"
        if not path.exists():
            res = httpx.get(f"{ddragon.BASE}/cdn/{version}/img/champion/{cid}.png", timeout=ddragon.TIMEOUT)
            res.raise_for_status()
            path.write_bytes(res.content)
        out[f"{p['side']}_{p['role']}"] = (cid, cv2.imread(str(path)))
    return out


def score(crop: np.ndarray, icon: np.ndarray) -> float:
    """칸(약 43px) 안에서 초상화(가장자리 10% 잘라 칸보다 6px 작게)를 조금씩 움직여 가장 잘 맞는 상관값."""
    h, w = crop.shape[:2]
    m = int(icon.shape[0] * 0.1)
    t = cv2.resize(icon[m:-m, m:-m], (w - 6, h - 6), interpolation=cv2.INTER_AREA)
    return float(cv2.matchTemplate(crop, t, cv2.TM_CCOEFF_NORMED).max())


def best(crop: np.ndarray, faces: dict[str, tuple[str, np.ndarray]], side: str) -> tuple[str | None, float]:
    """그 진영 선수 중 가장 잘 맞는 (슬롯, 상관값)."""
    scored = [(score(crop, img), slot) for slot, (_, img) in faces.items() if slot.startswith(side + "_")]
    if not scored:
        return None, 0.0
    s, slot = max(scored)
    return slot, s


def bands(img: np.ndarray, cfg: dict) -> list[tuple[str, int, int]]:
    """킬 피드 영역 그림에서 줄 → [(킬한 진영, 띠 위 y, 띠 아래 y)]."""
    right, pitch = cfg["right"] - cfg["x"], cfg["pitch"]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = []
    for side, ranges in HSV.items():
        mask = sum((cv2.inRange(hsv, lo, hi) for lo, hi in ranges), np.zeros(img.shape[:2], np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, w, h, _ in stats[1:]:
            if abs(x + w - right) > 10 or not 55 <= w <= 190 or not 45 <= h <= 80 + pitch * 3:
                continue
            n = max(1, round((h + pitch - cfg["band_h"]) / pitch))  # 같은 색 줄이 붙으면 줄 간격으로 나눈다
            out += [(side, int(y + k * h / n), int(y + (k + 1) * h / n)) for k in range(n)]
    return out


def read_rows(img: np.ndarray, cfg: dict, faces: dict, min_score: float) -> list[dict]:
    """한 장에서 읽은 킬 줄 [{side, killer, victim, score}] (슬롯). 챔피언이 아닌 줄은 뺀다."""
    right, s = cfg["right"] - cfg["x"], cfg["icon"]
    rows = []
    for side, y0, y1 in bands(img, cfg):
        cy = (y0 + y1) // 2
        top = cy - s // 2
        vx, kx = right + cfg["victim_dx"], right + cfg["killer_dx"]
        victim, killer = img[top:top + s, vx:vx + s], img[top:top + s, kx:kx + s]
        if victim.shape[:2] != (s, s) or killer.shape[:2] != (s, s):
            continue
        k, ks = best(killer, faces, side)
        v, vs = best(victim, faces, OPPONENT[side])
        if k and v and ks >= min_score and vs >= min_score:
            rows.append({"side": side, "killer": k, "victim": v, "score": round(min(ks, vs), 3)})
    return rows


def scan(video: Path, times: list[float], cfg: dict, faces: dict, p: dict) -> list[dict]:
    """op.gg 킬 시각 주변만 잘라 읽고, 같은 줄을 합친 킬 피드 [{side, killer, victim, score, first, last}]."""
    seen = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, t in enumerate(sorted(times)):
            start = max(0.0, t - p["before_sec"])
            pattern = Path(tmp) / f"k{i:03d}_%03d.png"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video),
                            "-t", f"{p['before_sec'] + p['after_sec']:.3f}",
                            "-vf", f"fps={p['sample_fps']},crop={cfg['w']}:{cfg['h']}:{cfg['x']}:{cfg['y']}",
                            str(pattern)], check=True)
            for j, f in enumerate(sorted(Path(tmp).glob(f"k{i:03d}_*.png"))):
                at = round(start + j / p["sample_fps"], 3)
                seen += [{**r, "t": at} for r in read_rows(cv2.imread(str(f)), cfg, faces, p["min_score"])]
    return merge(seen, p["merge_sec"])


def merge(seen: list[dict], merge_sec: float) -> list[dict]:
    """같은 (진영, 킬한, 죽은) 줄이 merge_sec 안에 다시 보이면 하나로. 처음 뜬 시각 first."""
    feed: list[dict] = []
    for r in sorted(seen, key=lambda r: r["t"]):
        key = (r["side"], r["killer"], r["victim"])
        same = next((f for f in feed if (f["side"], f["killer"], f["victim"]) == key and r["t"] - f["last"] <= merge_sec),
                    None)
        if same:
            same["last"], same["score"] = r["t"], max(same["score"], r["score"])
        else:
            feed.append({"side": r["side"], "killer": r["killer"], "victim": r["victim"], "score": r["score"],
                         "first": r["t"], "last": r["t"]})
    return feed


def assign(kills: list[dict], feed: list[dict], before: float, after: float) -> dict[int, dict]:
    """op.gg 킬 [{id, t, side, killer(슬롯)}] → {id: 킬 피드 줄}. 시간순으로, 한 줄은 한 킬에만."""
    used, out = set(), {}
    for k in sorted(kills, key=lambda k: k["t"]):
        cand = [i for i, f in enumerate(feed) if i not in used and (f["side"], f["killer"]) == (k["side"], k["killer"])
                and k["t"] - before <= f["first"] <= k["t"] + after]
        if cand:
            i = min(cand, key=lambda i: feed[i]["first"])
            used.add(i)
            out[k["id"]] = feed[i]
    return out
