# 로컬(CPU)용. GPU 서버용은 CUDA 베이스 이미지로 별도 작성 예정
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 숏폼 자막용 한글 글꼴 (pip 층 뒤에 두어 글꼴만 바꿀 때 패키지를 다시 받지 않게)
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-nanum \
    && rm -rf /var/lib/apt/lists/*

# InsightFace 얼굴 모델(buffalo_l, 비상업 연구용)을 이미지에 미리 받아 둔다 (characters 단계, 검출·인식만 남김)
ENV INSIGHTFACE_ROOT=/opt/insightface
RUN python -c "from insightface.app import FaceAnalysis; \
FaceAnalysis(name='buffalo_l', root='/opt/insightface', allowed_modules=['detection', 'recognition'])" \
    && rm -f /opt/insightface/models/*.zip \
       /opt/insightface/models/buffalo_l/1k3d68.onnx \
       /opt/insightface/models/buffalo_l/2d106det.onnx \
       /opt/insightface/models/buffalo_l/genderage.onnx

# 드라마 subtitles 단계: 한국어 글자 인식 모델 (PP-OCRv5 korean_mobile_rec, Apache-2.0, ONNX 변환본).
# 받는 곳은 Hugging Face monkt/paddleocr-onnx 의 한 커밋으로 고정하고 sha256 으로 확인한다
ENV RAPIDOCR_KOREAN_DIR=/opt/rapidocr-korean
RUN python - <<'PY'
import hashlib, os, urllib.request
REV = "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65"
FILES = {"rec.onnx": "322f140154c820fcb83c3d24cfe42c9ec70dd1a1834163306a7338136e4f1eaa",
         "dict.txt": "a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7"}
os.makedirs("/opt/rapidocr-korean", exist_ok=True)
for name, sha in FILES.items():
    url = f"https://huggingface.co/monkt/paddleocr-onnx/resolve/{REV}/languages/korean/{name}"
    data = urllib.request.urlopen(url, timeout=120).read()
    assert hashlib.sha256(data).hexdigest() == sha, f"{name} sha256 다름"
    open(f"/opt/rapidocr-korean/{name}", "wb").write(data)
PY

COPY . .

EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
