from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel
import httpx
import os
from typing import List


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


@app.post("/api/upload-voice")
async def upload_voice(file: UploadFile = File(...)):
    files = {"file": (file.filename, await file.read(), file.content_type or "audio/wav")}
    async with httpx.AsyncClient() as client:
        resp = await client.post(f"{TTS_SERVICE_URL}/upload-voice", files=files, timeout=120.0)
    resp.raise_for_status()
    return JSONResponse(resp.json())


@app.post("/api/synthesize")
async def synthesize(req: SynthesizeRequest):
    async with httpx.AsyncClient() as client:
        resp = await client.post(f"{TTS_SERVICE_URL}/synthesize", json=req.dict(), timeout=None)

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    return StreamingResponse(
        resp.aiter_bytes(),
        media_type=resp.headers.get("content-type", "audio/wav"),
        headers={"Content-Disposition": resp.headers.get("Content-Disposition", 'attachment; filename="output.wav"')},
    )

