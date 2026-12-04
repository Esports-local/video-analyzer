"""분석 결과를 MinIO(S3 호환)에 올린다. analyzer 의 일은 여기서 끝난다 (api 는 MinIO 에서 읽는다, 12-04).

버킷 구조 (버킷 S3_BUCKET, 기본 vod):
    raw/<영상 이름>/                중간 결과를 파일마다 따로
        work/<단계>.json, work/job.log   단계 결과·실행 기록 (audio.wav 같은 큰 중간 파일은 안 올림)
        <옆 파일>.json                   드라마 show · faces · cuts · highlights · run (장르 정의 side_files)
        scene_index.json                 검색용 장면 목록 (있으면)
        faces/<F#>/<시각>.jpg            드라마 얼굴 썸네일
        manifest.json                    {genre, bundle_key, files, uploaded_at} — api 는 이것으로 analyzer.json 위치를 안다
    lol/<리그>/<경기>/<세트>/<영상>/analyzer.json · drama/<작품>/<회차>/<영상>/analyzer.json   최종 analyzer.json 하나 (genres.bundle_key), 다시 올리면 이전 것은 같은 폴더 history/<UTC 시각>.json
    shorts/<key>.mp4                숏폼 (api/shorts 워커가 올림)
    config/genres.json              장르 정의 (genres.export, 서버 시작할 때)

로컬 outputs/<영상>/ 은 작업 공간으로 그대로 둔다 (단계를 다시 돌릴 때 읽음).
설정은 환경변수 S3_ENDPOINT_URL · S3_ACCESS_KEY · S3_SECRET_KEY · S3_BUCKET · S3_REGION (api 와 같은 이름).
S3_ENDPOINT_URL 이 없으면 꺼진 것으로 보고 올리지 않는다 (CLI 로 로컬에서만 돌릴 때).

    python -m pipeline.store outputs/<영상>    # 이미 있는 결과를 올린다
    python -m pipeline.store --genres          # 장르 정의만 올린다
"""

import json
import logging
import mimetypes
import os
import sys
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

from pipeline import genres

log = logging.getLogger(__name__)

WORK_SUFFIXES = {".json", ".log"}  # work/ 에서 올리는 파일 (audio.wav 등 큰 중간 파일은 빼고)


def enabled() -> bool:
    return bool(os.environ.get("S3_ENDPOINT_URL"))


def bucket() -> str:
    return os.environ.get("S3_BUCKET", "vod")


@cache
def client():
    import boto3
    from botocore.client import Config

    return boto3.client(
        "s3", endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ.get("S3_ACCESS_KEY", "minioadmin"),
        aws_secret_access_key=os.environ.get("S3_SECRET_KEY", "minioadmin"),
        region_name=os.environ.get("S3_REGION", "us-east-1"),
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}, connect_timeout=5, read_timeout=60,
                      retries={"max_attempts": 3, "mode": "standard"}))


def ensure_bucket() -> None:
    from botocore.exceptions import ClientError

    try:
        client().head_bucket(Bucket=bucket())
    except ClientError:
        client().create_bucket(Bucket=bucket())


def put_file(path: Path, key: str, content_type: str | None = None) -> None:
    ctype = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if path.suffix == ".json":
        ctype = "application/json"
    client().upload_file(str(path), bucket(), key, ExtraArgs={"ContentType": ctype})


def put_json(data, key: str) -> None:
    body = json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8")
    client().put_object(Bucket=bucket(), Key=key, Body=body, ContentType="application/json")


def raw_prefix(work_name: str) -> str:
    return f"raw/{work_name}/"


def raw_files(work_dir: Path, genre: str) -> list[Path]:
    """raw/<영상>/ 에 올릴 파일 (work_dir 기준 상대 경로로 키를 만든다)."""
    files = [p for p in sorted((work_dir / "work").glob("*")) if p.is_file() and p.suffix in WORK_SUFFIXES]
    names = [*genres.GENRES.get(genre, {}).get("side_files", []), "scene_index"]
    files += [work_dir / f"{n}.json" for n in names if (work_dir / f"{n}.json").is_file()]
    if (work_dir / "faces").is_dir():
        files += [p for p in sorted((work_dir / "faces").rglob("*.jpg")) if p.is_file()]
    return files


def publish(work_dir: Path, genre: str) -> dict:
    """work_dir(outputs/<영상>)의 결과를 올린다: 중간 결과 → raw/<영상>/, analyzer.json → 장르별 위치, manifest.

    다시 올리면 같은 키는 덮어쓴다. 단 최종 analyzer.json 은 덮기 전에 같은 폴더 history/<UTC 시각>.json 으로 복사해 남긴다
    (12-04, api 는 늘 최신 analyzer.json 만 읽는다). 얼굴 썸네일은 다시 분석하면 바뀌므로 raw/<영상>/faces/ 를 먼저 지운다.
    돌려주는 값 = manifest {genre, work_name, bundle_key, raw_prefix, files, uploaded_at}.
    """
    work_dir = Path(work_dir)
    work_name = work_dir.name
    bundle_path = work_dir / "analyzer.json"
    data = json.loads(bundle_path.read_text(encoding="utf-8")) if bundle_path.exists() else {}
    key = genres.bundle_key(genre, data.get("header") or {}, work_name)
    prefix = raw_prefix(work_name)
    ensure_bucket()
    publish_genres()  # 시작할 때 못 썼어도(저장소가 늦게 뜸) 분석이 끝날 때마다 다시 쓴다
    if (work_dir / "faces").is_dir():
        delete_prefix(prefix + "faces/")
    uploaded = []
    for path in raw_files(work_dir, genre):
        rel = path.relative_to(work_dir).as_posix()
        put_file(path, prefix + rel)
        uploaded.append(rel)
    if data:
        keep_previous(key)
        put_file(bundle_path, key)
    manifest = {"genre": genre, "work_name": work_name, "bundle_key": key if data else None, "raw_prefix": prefix,
                "files": uploaded, "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    put_json(manifest, prefix + "manifest.json")
    (work_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("MinIO 에 올림: %s (%d개) · %s", prefix, len(uploaded), key)
    return manifest


def keep_previous(key: str) -> str | None:
    """key 에 이미 파일이 있으면 같은 폴더 history/<UTC 시각>.json 으로 복사한다. 복사한 key (없었으면 None)."""
    from botocore.exceptions import ClientError

    c = client()
    try:
        c.head_object(Bucket=bucket(), Key=key)
    except ClientError:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = f"{key.rsplit('/', 1)[0]}/history/{stamp}.json"
    c.copy_object(Bucket=bucket(), Key=dest, CopySource={"Bucket": bucket(), "Key": key})
    return dest


def delete_prefix(prefix: str) -> None:
    s3 = client()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket(), Prefix=prefix):
        keys = [{"Key": o["Key"]} for o in page.get("Contents") or []]
        if keys:
            s3.delete_objects(Bucket=bucket(), Delete={"Objects": keys})


def publish_genres() -> None:
    """장르 정의를 config/genres.json 에 쓴다 (api 가 읽는다)."""
    ensure_bucket()
    put_json(genres.export(), "config/genres.json")


def publish_short(path: Path, key: str) -> str:
    """숏폼 mp4 → shorts/<key>.mp4. 저장 키를 돌려준다."""
    storage_key = f"shorts/{key}.mp4"
    put_file(path, storage_key, "video/mp4")
    return storage_key


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not enabled():
        sys.exit("S3_ENDPOINT_URL 이 없어 올릴 수 없습니다")
    if argv == ["--genres"]:
        publish_genres()
        print("config/genres.json")
        return
    from pipeline.stages import _job

    for arg in argv:
        work_dir = Path(arg)
        genre, _ = _job(work_dir, None, None)
        print(json.dumps(publish(work_dir, genre), ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
