from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List
import os
import shutil
import uuid
import wave
import struct

import torch
import numpy as np
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts


XTTS_MODEL_NAME = os.getenv("XTTS_MODEL_NAME", "tts_models/multilingual/multi-dataset/xtts_v2")
XTTS_USE_GPU = os.getenv("XTTS_USE_GPU", "false").lower() == "true"
MOCK_TTS = os.getenv("MOCK_TTS", "false").lower() == "true"
XTTS_MODEL_DIR = os.getenv(
    "XTTS_MODEL_DIR",
    "/root/.local/share/tts/tts_models--multilingual--multi-dataset--xtts_v2",
)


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
]

CUSTOM_SPEAKER_PATH = "/data/custom_speaker.wav"


class SynthesizeRequest(BaseModel):
    text: str
    language: str
    use_custom_speaker: bool = False


app = FastAPI(title="XTTSv2 TTS Service")

xtts_model: Xtts | None = None
xtts_config: XttsConfig | None = None


def get_xtts_model() -> tuple[Xtts, XttsConfig]:
    global xtts_model, xtts_config
    if xtts_model is None or xtts_config is None:
        if not os.path.exists(os.path.join(XTTS_MODEL_DIR, "config.json")):
            raise RuntimeError(f"XTTS config.json not found in {XTTS_MODEL_DIR}")
        cfg = XttsConfig()
        cfg.load_json(os.path.join(XTTS_MODEL_DIR, "config.json"))
        model = Xtts.init_from_config(cfg)
        model.load_checkpoint(cfg, checkpoint_dir=XTTS_MODEL_DIR, eval=True)
        if XTTS_USE_GPU and torch.cuda.is_available():
            model = model.cuda()
        xtts_model, xtts_config = model, cfg
    return xtts_model, xtts_config


def write_silence_wav(path: str, seconds: float = 1.0, sample_rate: int = 24000) -> None:
    frames = int(seconds * sample_rate)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        silence_frame = struct.pack("<h", 0)
        wf.writeframes(silence_frame * frames)


def split_text_into_chunks(text: str, max_chars: int = 220) -> List[str]:
    """
    Делим текст на куски по символам, чтобы каждый был короче ~220 символов.
    Ограничение XTTS в 400 токенов по опыту примерно соответствует ~250 символам,
    так что 220 даёт безопасный запас.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + max_chars, n)
        # стараемся резать по ближайшему разделителю предложения/слова
        split_pos = max(
            text.rfind(sep, start, end)
            for sep in [". ", "! ", "? ", "; ", ", ", " "]
        )
        if split_pos == -1 or split_pos <= start + max_chars // 2:
            split_pos = end
        chunk = text[start:split_pos].strip()
        if chunk:
            chunks.append(chunk)
        start = split_pos

    return chunks


def normalize_audio(audio: np.ndarray, target_level: float = 0.95) -> np.ndarray:
    """
    Нормализует аудио до target_level, чтобы избежать клиппинга и выровнять громкость.
    """
    if len(audio) == 0:
        return audio
    max_val = np.abs(audio).max()
    if max_val > 0:
        scale = target_level / max_val
        audio = audio * scale
    return audio


def add_fade(audio: np.ndarray, fade_samples: int = 240) -> np.ndarray:
    """
    Добавляет плавное затухание в начале и конце сегмента для плавной склейки.
    """
    if len(audio) < fade_samples * 2:
        return audio
    fade_in = np.linspace(0, 1, fade_samples)
    fade_out = np.linspace(1, 0, fade_samples)
    audio[:fade_samples] *= fade_in
    audio[-fade_samples:] *= fade_out
    return audio


@app.get("/languages")
def get_languages():
    languages = SUPPORTED_LANGUAGES.copy()
    if os.path.exists(CUSTOM_SPEAKER_PATH):
        languages.append({"code": "custom", "name": "My fine-tuned voice"})
    return {"languages": languages}


@app.post("/upload-voice")
async def upload_voice(file: UploadFile = File(...)):
    os.makedirs(os.path.dirname(CUSTOM_SPEAKER_PATH), exist_ok=True)
    with open(CUSTOM_SPEAKER_PATH, "wb") as out_file:
        shutil.copyfileobj(file.file, out_file)
    return {"status": "ok"}


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")

    # XTTS-v2 — обязательно работаем от загруженного голоса (speaker_wav),
    # иначе многоголосовая модель требует имени встроенного спикера.
    if not os.path.exists(CUSTOM_SPEAKER_PATH):
        raise HTTPException(status_code=400, detail="Custom speaker not uploaded")

    speaker_wav = CUSTOM_SPEAKER_PATH
    language = req.language if req.language != "custom" else "en"

    output_dir = "/tmp/xtts_outputs"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{uuid.uuid4().hex}.wav")

    if MOCK_TTS:
        write_silence_wav(output_path, seconds=1.0)
    else:
        model, cfg = get_xtts_model()
        text_chunks = split_text_into_chunks(req.text, max_chars=220)
        audio_segments: List[np.ndarray] = []
        sample_rate = 24000
        pause_duration = 0.15  # пауза 150мс между сегментами
        pause_samples = int(sample_rate * pause_duration)

        for i, chunk in enumerate(text_chunks):
            outputs = model.synthesize(
                chunk,
                cfg,
                speaker_wav=speaker_wav,
                language=language,
            )
            # XTTS returns numpy array or dict with 'wav'
            if isinstance(outputs, dict):
                segment = outputs.get("wav")
                if segment is None:
                    segment = outputs.get("audio")
            else:
                segment = outputs

            if segment is None:
                raise HTTPException(status_code=500, detail="XTTS returned no audio for a text chunk")

            segment_np = np.asarray(segment, dtype=np.float32)
            if segment_np.ndim > 1:
                # приводим к моно, если вдруг несколько каналов
                segment_np = segment_np.mean(axis=-1)

            # нормализуем каждый сегмент отдельно
            segment_np = normalize_audio(segment_np, target_level=0.95)

            # добавляем плавное затухание для плавной склейки
            segment_np = add_fade(segment_np, fade_samples=240)

            audio_segments.append(segment_np)

            # добавляем короткую паузу между сегментами (кроме последнего)
            if i < len(text_chunks) - 1:
                pause = np.zeros(pause_samples, dtype=np.float32)
                audio_segments.append(pause)

        if not audio_segments:
            raise HTTPException(status_code=500, detail="XTTS returned no audio segments")

        audio = np.concatenate(audio_segments)

        # финальная нормализация всего аудио
        audio = normalize_audio(audio, target_level=0.95)

        # save at 24kHz
        import soundfile as sf  # type: ignore

        sf.write(output_path, audio, sample_rate)

    return FileResponse(output_path, media_type="audio/wav", filename="output.wav")

