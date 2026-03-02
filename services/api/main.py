from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel
import httpx
import io
import os
from typing import List

# Сообщение, когда TTS-сервис недоступен (контейнер не запущен или ещё стартует)
TTS_UNAVAILABLE_MSG = (
    "Сервис синтеза речи недоступен. Убедитесь, что контейнер TTS запущен: "
    "docker-compose ps (должен быть xttsv2_tts). При первом запуске TTS может долго загружать модель."
)
TTS_SERVICE_URL = os.getenv("TTS_SERVICE_URL", "http://tts:9000")


SUPPORTED_LANGUAGES: List[dict] = [
    {"code": "en", "name": "English"},
    {"code": "es", "name": "Spanish"},
    {"code": "fr", "name": "French"},
    {"code": "de", "name": "German"},
    {"code": "it", "name": "Italian"},
    {"code": "pt", "name": "Portuguese"},
    {"code": "pl", "name": "Polish"},
    {"code": "tr", "name": "Turkish"},
    {"code": "ru", "name": "Russian"},
    {"code": "nl", "name": "Dutch"},
    {"code": "cs", "name": "Czech"},
    {"code": "ar", "name": "Arabic"},
    {"code": "zh-cn", "name": "Chinese (Simplified)"},
    {"code": "ja", "name": "Japanese"},
    {"code": "hu", "name": "Hungarian"},
    {"code": "ko", "name": "Korean"},
    {"code": "hi", "name": "Hindi"},
    {"code": "custom", "name": "My fine-tuned voice"},
]


class SynthesizeRequest(BaseModel):
    text: str
    language: str
    use_custom_speaker: bool
    speed: float = 1.0  # 0.5–2.0, скорость речи


app = FastAPI(title="XTTSv2 Web API")

static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    index_path = os.path.join(static_dir, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/languages")
async def get_languages():
    return JSONResponse({"languages": SUPPORTED_LANGUAGES})


@app.get("/api/speaker-status")
async def speaker_status():
    """Проверка: загружен ли образец голоса на TTS."""
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{TTS_SERVICE_URL}/speaker-status", timeout=10.0)
        resp.raise_for_status()
        return JSONResponse(resp.json())
    except (httpx.ConnectError, httpx.ConnectTimeout) as e:
        # TTS не запущен или ещё не готов — не падаем, отдаём «голос не загружен»
        return JSONResponse({"uploaded": False, "size_bytes": 0, "tts_available": False})


@app.post("/api/upload-voice")
async def upload_voice(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    filename = file.filename or "audio.wav"
    files = {"file": (filename, io.BytesIO(content), file.content_type or "audio/wav")}
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(f"{TTS_SERVICE_URL}/upload-voice", files=files, timeout=120.0)
        if not resp.is_success:
            detail = resp.text
            try:
                data = resp.json()
                if "detail" in data:
                    detail = data["detail"] if isinstance(data["detail"], str) else str(data["detail"])
            except Exception:
                pass
            raise HTTPException(status_code=resp.status_code, detail=detail)
        return JSONResponse(resp.json())
    except HTTPException:
        raise
    except httpx.HTTPStatusError as e:
        # TTS вернул 4xx/5xx (например при старом коде с raise_for_status)
        detail = e.response.text
        try:
            data = e.response.json()
            if "detail" in data:
                detail = data["detail"] if isinstance(data["detail"], str) else str(data["detail"])
        except Exception:
            pass
        raise HTTPException(status_code=e.response.status_code, detail=detail)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise HTTPException(status_code=503, detail=TTS_UNAVAILABLE_MSG)


@app.post("/api/synthesize")
async def synthesize(req: SynthesizeRequest):
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(f"{TTS_SERVICE_URL}/synthesize", json=req.dict(), timeout=None)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise HTTPException(status_code=503, detail=TTS_UNAVAILABLE_MSG)

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    return StreamingResponse(
        resp.aiter_bytes(),
        media_type=resp.headers.get("content-type", "audio/wav"),
        headers={"Content-Disposition": resp.headers.get("Content-Disposition", 'attachment; filename="output.wav"')},
    )

