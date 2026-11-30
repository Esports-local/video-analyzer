# e스포츠 중계 번역 + 화면 OCR — 프로젝트 계획

세 레포(`video-analyzer` · `video-api` · `video-ui`)의 기준 문서. 이 파일은 `video-analyzer/docs/PLAN.md`에 둔다.
종목은 **리그 오브 레전드(LoL)**, 번역 방향은 **한국어 중계 → 영어**.
이전 주제(드라마 스토리 예측)는 각 레포의 `drama` 브랜치에 있다.

## 1. 목표

e스포츠 중계를 **음성만으로 번역하면 선수명·팀명·챔피언명·스킬명이 자주 틀린다.**
화면에 이미 나와 있는 글자를 OCR로 읽어 번역 프롬프트에 넣으면 이 오역이 얼마나 줄어드는지 측정한다.

1. 음성만으로 번역했을 때 생기는 고유명사 오역 사례를 모으고, **화면 정보로 바로잡을 수 있는 사례**를 골라 유형별 케이스셋을 만든다
2. 화면 글자(OCR)를 번역 프롬프트에 넣었을 때 오역이 얼마나 줄어드는지 측정한다
3. 영상을 모델에 직접 넣는 방식(VLM)과 비교해서, **어떤 화면 구성·상황에서 효과가 큰지** 분석한다

## 2. 실험 조건

같은 대사(ASR 결과)를 같은 번역 모델로 조건만 바꿔 번역한다. ASR 결과는 모든 조건에 같은 것을 쓴다.

| 조건 | 번역 입력 | 비고 |
|---|---|---|
| A | ASR 대사 (앞뒤 2줄 포함) | 기준선 |
| B | A + 그 시점 화면 OCR (팀, 선수 10명, 킬, KDA, 게임 시간) | 이 연구의 제안 방식 |
| C | A + 그 시점 영상 프레임 | VLM |
| B+ (선택) | A + 경기 정보(화면 밖 정답 자료) | 정보가 완벽할 때의 상한 |
| B' (선택) | LLM 없이 규칙으로 이름만 치환 | 비교 기준 |

- 번역 모델: Gemini (텍스트·이미지·영상을 다 받아서 A·B·C를 한 모델로 맞출 수 있음). 모델·프롬프트·온도는 조건 간 고정
- 오역 원인을 **ASR 단계(이름을 잘못 들음)**와 **번역 단계(들었지만 잘못 옮김)**로 나눠 기록한다
- 주의: LLM이 유명 선수(T1 등)를 이미 알고 있어 조건 A에서도 이름을 고친다. 잘 알려지지 않은 대상(덜 유명한 선수·챔피언·스킬)을 따로 집계한다

## 3. 데이터

- 영상: 중계 화면 녹화본 (OBS, 1920x1080 권장). **연구용으로 로컬에서만 쓰고 재배포하지 않는다** (`*.mp4`, `*.mov`, `data/`, `outputs/`는 git 제외)
  - 지금: Worlds 2026 4강 BLG vs T1 2세트 — 한국어 해설 17분, 영어 해설 10분
  - 영어 해설은 고유명사 표기 참고용 (문장 단위 대응 번역본은 아님)
- 경기 정보: analyzer `header` 단계가 만든다 (api 는 op.gg 를 부르지 않고 결과만 저장·제공)
- 경기 이벤트(11-23): VOD 라 op.gg 세트 기록이 이미 있으므로 킬·오브젝트는 op.gg 를 원천으로 쓴다 (timeline). 화면 OCR 은 경기 시계(동기화)·화면 종류·킬당한 선수/도움·타워 시각·팀 골드·동기화 검증만. op.gg 가 없으면 화면 숫자 방식으로 대신
  - op.gg 경기 페이지(`esports.op.gg/matches/<번호>`)의 페이지 안 JSON: 경기·팀·스코어·세트 영상 링크
  - 세트별 진영·선수·챔피언·밴·승자: op.gg 세트 정보(`/matches/graphql` GetGameByMatch, 경기 페이지 HTML에는 없음). 챔피언 번호 → 이름·스킬은 Riot Data Dragon
  - 피어리스(LCK·LPL·MSI·Worlds, 2025년 이후): 앞 세트 픽은 이 세트에서 못 고르는 챔피언으로 헤더에 넣는다
- 챔피언 한국어 ↔ 영어: Riot Data Dragon (`ko_KR` / `en_US`)

## 4. 파이프라인 (video-analyzer)

```
영상 ─▶ preprocess ─▶ asr ──────────────────────┐
          │                                      ▼
          └──▶ roi_ocr (영역 OCR → 구간) ──▶ translate (A/B/C) ─▶ evaluate
                                                 ▲
                              영상 프레임 (C) ───┘
```

| 단계 | 내용 | 상태 |
|---|---|---|
| header | 경기 기본 정보 (op.gg + Data Dragon, 영상 안 읽음, `match`·`set` 설정) → `work/header.json` | 완료 |
| preprocess | 영상 정보, VFR 점검, 16kHz wav | 완료 |
| segments | 장면 전환 (cut · dissolve · wipe, TransNetV2) + 화면 종류 (live · replay · postgame · countdown · draft · break) + 경기 구간 | LCK 규칙 완료 |
| roi_ocr | 고정 영역 OCR (RapidOCR 인식만) → 같은 값이 이어진 구간 | 완료 (실제 영상 확인) |
| asr | faster-whisper (Silero VAD) → 대사 | 완료 (실제 영상 확인) |
| highlights | 드라마: LLM(Gemini, 회차당 1번)이 대사 전체를 읽고 추천 장면(대사 범위)·제목 3개·순위를 고름 → 코드가 검사(없는 대사·순서·겹침은 버림, 제목 규칙, 컷 경계로 넓힘) → `work/highlights.json`, 기록 `work/highlights_llm.json`. analyzer.json `header.highlights` | 구현 (11-30 「100일의 거짓말」 1화 6분: 장면 3개, 18초) |
| characters | 드라마: 얼굴 찾기·묶기 (InsightFace buffalo_l, segments 구간 1fps) → F1, F2 … + TMDB 배우 사진과 맞추기 (api 가 `cast` 를 넘김) → `work/characters.json` | 구현 (실제 드라마 영상 확인 전) |
| translate | 조건별 번역 (Gemini) | 지움 (git 기록) |
| evaluate | 고유명사 오역 판정, 조건별 집계 | 예정 |

### 레이아웃 설정 (`configs/lol/<대회>.json`, 리그로 자동 선택 `configs/lol/layouts.json`)
`rois`(roi_ocr 영역)와 `screens`(segments 화면 종류 규칙, LCK 만)를 한 파일에 둔다. 영역 하나에 `tag`, `slot`, `kind`, `ocr_roi` [x1, y1, x2, y2] (1920x1080 기준), `ocr_scale`, `char_map`, `allowed_text`,
`validation` (`regex`, `min_confidence`), `static`(경기 중 안 바뀌는 값: 5초 이어지면 확정).
템플릿 게이트는 쓰지 않는다. 리플레이·캠 화면은 검증(허용 문자·형식·신뢰도)에서 걸러진다.

### 결과 (`outputs/<영상명>/work/`)
- `roi_ocr.json`: `runs[]` = {tag, slot, kind, text, raw, start_sec, end_sec, conf, samples}
- `asr.json`: `lines[]` = {id, start_sec, end_sec, speaker, language, text}
- `characters.json`: `faces[]` = {id(F1…), count, scene_count, segment_ids, best_time_sec, best_bbox, thumb_url(data URI), tmdb_person_id, score(코사인)}, `cast` {given, embedded}. 배우 사진 임베딩 캐시 `characters_cast.json`
- `run_log.json`: 단계별 시간·메모리

### api 에 넘기는 결과 (`outputs/<영상명>/analyzer.json`)
api 는 analyzer 결과 중 `analyzer.json` 하나만 읽는다 (단계 파일 `work/*.json` 은 analyzer 안에서만 쓴다). 분석이 끝날 때마다 장르에 맞게 다시 만든다.
- `schema_version`: 장르별 semver (LoL `2.2.0` · 드라마 `3.3.0`). 칸 이름 변경·삭제 = major, 칸 추가 = minor. api 는 (header.genre, 지금 앞자리)가 아니면 읽지 않는다 (`video-api/domain/common/bundle.py` `SUPPORTED`), 분석을 다시 돌려 새로 만든다
- header 공통: `genre` · `range` · `stages`(결과가 있고 실패하지 않은 단계와 걸린 시간) · `stages_failed`(실패한 단계와 이유) · `transitions`(segments 장면 전환, 컷 검수 id, 앞뒤 원래 구간 before·after). 중간 단계가 실패해도 다시 만든다
- LoL header: `context`(op.gg 경기 정보) · `players` · `screen`(화면 OCR runs) · `shorts`(clips · candidates) · `timeline_events` / segments: phase → cut(events · lines · state · signals)
- 드라마 header: `show` · `cast`(사진 주소 포함) · `characters`(배우를 맞춘 사람, id `char-<배우 id>`) · `highlights`(추천 장면, 3.2.0) / segments: cut → line(speaker · on_screen)

## 5. 평가와 케이스셋

- 정답: 대사마다 등장하는 고유명사의 영문 정식 표기 (`name`). 경기 정보 + 화면 OCR로 만들고 사람이 확인
- 지표: 고유명사 정확도, A 대비 B·C의 오역 감소율, 오역 원인(ASR / 번역) 비율
- 분석 축: 종류(선수·팀·챔피언·스킬) · 화면 상태(경기 / 리플레이 / 캠) · 화면 근거 유무
- 화면 근거로 쓸 수 있는 사건: 선수별 KDA 변화(누가 언제 죽었나) + 포지션 → 챔피언, 죽은 챔피언 초상화(흑백·부활 시간)

| 유형 | 예 | 화면 근거 |
|---|---|---|
| 선수명 | 케리아 → "캐리아", Xun → "Shun" | 선수 이름 칸 (글자) |
| 팀명 | 티원 → "티언" | 팀 칸 (글자) |
| 챔피언명 | 키아나 → "오브로키아나" | 아이콘뿐 (C나 경기 정보 필요) |
| 스킬·아이템명 | 공식 명칭 대신 직역 | 아이콘뿐 |

## 6. 레포와 연동

| 레포 | 역할 |
|---|---|
| video-analyzer | 분석 파이프라인 (FastAPI는 임시) |
| video-api | 경기 정보(op.gg)·세트 영상·분석 결과 저장, ui에 제공 (Django + DRF, 로컬 sqlite) |
| video-ui | 세트 영상 목록, 대사 검수, 화면 OCR 구간, 컷(장면 전환 확인), 숏폼(추천 장면·조건으로 모음·미리보기·재생), 원본 JSON 화면 (Django 템플릿) |
| dev-workflow | 세 레포에서 쓰는 Claude Code 플러그인 `esports-dev`(스킬 9개)와 스킬 선택 평가·설명 자동 개선·분류. 연구 주제와는 별개 |

- ui → api 스펙: [스펙 시트 spec_sheet_lol](https://docs.google.com/spreadsheets/d/1ktzJNw1eFwdPfRUiwNkzmhVgz8ZyxqiYMk721m9E6C8)
  - 1 `GET /games` · 2 `GET /games/{id}` · 3 `/screen` · 4 `/lines` · 5 `/analysis` · 8 `POST /games`(영상 등록 + 분석) · 9 `/analyze` · 10 `/cancel` · 12 `GET /sources` · 13 `POST /lines/{line_id}/review`(대사 검수: 고친 문장·O/X, 고친 문장으로 번역) · 14 `GET /games/{id}/events`(경기 이벤트 전부 + 해설 기준 클립·선수·리플레이, 추천 장면 scenes) · 18 `POST /games/{id}/shorts/query`(모음 요청 글 → 조건, LLM) · 19 `GET /games/{id}/cuts/reviews`·20 `POST /games/{id}/cuts/{transition_id}/review`(장면 전환 검수 통과·불통 + 수정: 시각·종류·전환 아님)·21 `POST /games/{id}/cuts`(놓친 전환 추가)·22 `POST /games/{id}/cuts/added/{added_id}/remove` — 수정·추가는 9번으로 context 를 다시 돌릴 때 analyzer `context.cut_fixes`로 넘어가 숏폼에 반영 · 15 `POST /games/{id}/shorts`(숏폼 만들기 `{segments, title}` 또는 `{event_ids}`, 같은 요청은 기존 숏폼) · 16 `GET /games/{id}/shorts` · 17 `GET /shorts/{id}`(상태·재생 주소) (구현) · 6·7 `/cases` (평가 단계 후)
  - `/skills` (스펙 시트 번호 없음): 스킬 사용 기록·선택 평가. ui `/skills/` 화면이 읽고, dev-workflow 의 훅·`evals/run.py`·`evals/worker.py`가 보낸다
- api → analyzer (`api/*/schemas.py`): `GET /videos`(원본 영상, 1920x1080·소리 있는 것만 selectable) · `GET /videos/{name}/file`(원본 영상 파일, Range. 브라우저가 직접 받는다: api 는 이 주소를 `MAIN_PUBLIC_URL` 기준으로 2번 `video_url`에 넣는다) · `POST /jobs`(파이프라인 실행, 한 번에 하나. 장르별 요청 `{job_id, video, stages, genre, context, params}`: genre `lol` → context `{match, set, terms_extra, cut_fixes}`, `drama` → `{tmdb_query, episode}`. 모르는 장르·칸은 422, 장르에서 못 돌리는 단계는 400. params 는 설정 조정용) · `GET /jobs/{id}` · `POST /jobs/{id}/cancel` · `POST /shorts/query`(모음형 요청 글 → 조건, LLM) · `POST /shorts`(숏폼 렌더 접수, 다른 렌더가 돌고 있으면 줄 세움) · `GET /shorts/{key}`
  - api 는 세트 영상을 조회할 때 analyzer 작업 상태를 묻고, 끝났으면 결과 폴더(`outputs/<이름>/work/`)를 읽어 저장한다
  - 큐는 아직 없다. analyzer 컨테이너를 다시 띄우면 진행 중이던 작업 기록이 사라진다
  - 숏폼: api 가 key(입력 해시: 구간·제목·이벤트·화면 구성 버전)와 위 제목 줄·설명 자막(이벤트로 틀을 채움)을 정해 analyzer 에 렌더를 맡기고, 조회할 때 상태를 묻는다. 끝나면 analyzer 결과 폴더의 mp4(`outputs/<이름>/shorts/<key>.mp4`)를 MinIO `shorts/<key>.mp4`(공개 읽기)로 올린다. analyzer 를 다시 띄워 기록이 없으면(404) 같은 내용으로 다시 맡긴다
- 실행: `video-api`에서 `docker compose up` (ui :8000 + api :8002 + analyzer :8001 + MinIO)

## 7. 지금까지 결과

- roi_ocr: 경기 화면 32장에서 35개 영역 모두 정상, 리플레이 화면은 통과 0. 17분 영상 12분 (CPU)
- asr (small, CPU): 17분 영상 13분. 선수명 오류 다수 (케리아 8/8 "캐리아", 티원 → "티언", 페이즈·쉰은 한 번도 못 잡음). 영어 해설도 Xun → "Shun", Bin → "Ben"
- 번역 테스트 (gemini-3.8-flash, 20줄): 고유명사 A 30/31, B 30/31, C 31/31. 유명 선수는 LLM이 이미 알아서 A에서도 고침. 키아나(아이콘뿐)는 C만 맞힘

## 8. 미정

- OCR 결과를 프롬프트에 넣는 범위 (대사 앞뒤 몇 초, 어떤 영역까지)
- ASR 모델 크기 (small → large-v3-turbo), 맥 GPU(mlx) 사용 여부
- 실시간 지연 측정 (로컬 심서버) 여부
- 비교 종목·다른 화면 구성 추가 (과제 3의 "어떤 종목·화면 구성")

## 9. 다음 할 일

- [x] 대사 검수: ASR 원문을 사람이 고치면 고친 문장으로 번역 (ui 검수 화면, api `LineReview`, analyzer `text_overrides`)

1. [ ] 챔피언: 시작 화면 선수 카드 OCR
2. [ ] translate 전체 대사 실행 (A·B → C)
3. [ ] 케이스셋: 대사 ↔ 화면 OCR 시간 맞추기, 이름 오류 후보 자동 추출, 검수 (api `/cases`)
4. [ ] evaluate: 조건별·유형별 집계
5. [ ] 다른 종목·화면 구성 영상 추가
