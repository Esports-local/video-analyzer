# esports-analyzer

LoL 중계 분석 → 숏폼 프로젝트의 **분석 파이프라인**. 중계 영상에서 경기 정보 · 화면 OCR · 해설 받아쓰기로 시간별 경기 데이터를 만들고, 숏폼 후보를 고르고, 숏폼을 렌더한다. esports-api 가 HTTP(:8001)로 부른다.

**하지 않는 일**: 결과 저장·검수·화면은 esports-api / esports-ui. 이 레포는 결과를 `outputs/<영상>/` 파일로만 남긴다.

## 세 레포
| 레포 | 역할 | 포트 |
|---|---|---|
| **esports-analyzer** (여기) | 분석 파이프라인 (영상 → 경기 데이터 → 숏폼 렌더), FastAPI | :8001 |
| [esports-api](https://github.com/Esports-local/esports-api) | 저장 · 검수 · 숏폼 요청, ui 에 데이터 제공 | :8002 |
| [esports-ui](https://github.com/Esports-local/esports-ui) | 화면 (Django 템플릿, DB 없음) | :8000 |

ui → api → analyzer 순서로만 부른다. 같이 띄우는 compose 는 esports-api 에 있다.

## 기준 문서
- 계획·결정·지금까지 결과: [`docs/PLAN.md`](docs/PLAN.md) (세 레포 공통 기준, 6장이 레포 연동)
- api ↔ analyzer 요청·응답 모양: `api/<엔드포인트>/schemas.py`
- 단계별 상세 동작·파라미터·작업 규칙: [`CLAUDE.md`](CLAUDE.md)

## 단계 (`pipeline/stages.py`, 결과는 `outputs/<영상>/work/<단계>.json`)
| 단계 | 내용 |
|---|---|
| header | op.gg 경기·세트 + Data Dragon → 팀·선수·챔피언·밴·결과, op.gg 세트 기록(킬·오브젝트 시각). 영상 안 읽음 |
| preprocess | 영상 정보, 16kHz wav |
| segments | 장면 전환(cut · dissolve · wipe, TransNetV2) + 구간별 화면 종류(live · replay · …) + 경기 구간 |
| roi_ocr | 화면 고정 영역 OCR (시간·KDA·골드·팀 킬·타워 …) → 같은 값이 이어진 구간 |
| asr | faster-whisper 해설 받아쓰기 + 고유명사 교정 |
| timeline | 경기 이벤트. op.gg 가 있으면 킬·오브젝트는 op.gg, 킬당한 선수는 킬 피드 아이콘 매칭(없으면 KDA), 타워는 화면 숫자 |
| context | 시계(영상 초 ↔ 경기 시각), 구간, 이벤트 태그(first_blood · multikill · teamfight), 초 단위 신호 |
| shorts | 숏폼 후보: 컷을 해설로 이어 장면으로 묶고 킬·오브젝트 있는 장면을 고름, 이벤트별 클립. 순위·제목은 LLM(Gemini) + 코드 검사 |

끝나면 `outputs/<영상>/analyzer.json`(시간순 트리)으로 묶는다. LLM 은 shorts 순위·제목과 모음 요청 글 해석(`pipeline/shorts/query.py`)에만 쓴다.

숏폼 렌더(`pipeline/shorts/render.py`)는 단계가 아니라 요청마다: 고른 구간 → 1080x1920 mp4 (위 제목, 가운데 중계 화면, 설명 자막, BGM) → `outputs/<영상>/shorts/<key>.mp4`.

화면 좌표(1920x1080 기준)는 레이아웃 파일 하나에: `configs/lol/lck_2026.json`(LCK, 화면 종류 규칙·킬 피드 포함) · `worlds_2026.json`. header 리그로 `layouts.json`에서 고른다.

## HTTP (:8001, `api/`)
| 경로 | 내용 |
|---|---|
| `GET /videos`, `GET /videos/{name}/file` | 원본 영상 목록 · 파일(Range, 브라우저 재생용) |
| `POST /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel` | 파이프라인 실행 (한 번에 하나, `params`로 단계 설정 덮어쓰기) |
| `POST /shorts`, `GET /shorts/{key}` | 숏폼 렌더 접수(줄 세움) · 상태 |
| `POST /shorts/query` | 모음 요청 글 → 조건 (LLM) |

작업 기록은 메모리에만 있어 서버를 다시 띄우면 사라진다 (결과 파일은 남음).

## 실행
보통은 `esports-api`에서 `docker compose up`으로 같이 띄우고 ui 의 "영상 추가"에서 분석한다. 직접 돌릴 때:
```
docker compose exec analyzer python -m unittest discover -s tests          # 테스트 (esports-api 폴더에서)
python -m pipeline /data/game.mp4 --only header,preprocess,segments,roi_ocr,asr,timeline,context,shorts \
  --set header.match=32655 --set header.set=1 [--start-sec 900 --max-sec 600]
```

중계 영상은 연구용으로 로컬에서만 쓰고 레포에 올리지 않는다 (`*.mp4`, `data/`, `outputs/`는 git 제외).
