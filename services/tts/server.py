from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import List
import gc
import os
import shutil
import uuid
import wave
import struct

import torch
import numpy as np

# PyTorch 2.6+ по умолчанию weights_only=True; чекпоинты TTS содержат кастомные классы — нужен weights_only=False
# Патчим load_fsspec в TTS.utils.io, чтобы он передавал weights_only=False
import TTS.utils.io
_orig_load_fsspec = TTS.utils.io.load_fsspec
def _load_fsspec_allow_legacy(path, map_location=None, cache=True, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load_fsspec(path, map_location=map_location, cache=cache, **kwargs)
TTS.utils.io.load_fsspec = _load_fsspec_allow_legacy

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts


XTTS_MODEL_NAME = os.getenv("XTTS_MODEL_NAME", "tts_models/multilingual/multi-dataset/xtts_v2")
XTTS_USE_GPU = os.getenv("XTTS_USE_GPU", "false").lower() == "true"
MOCK_TTS = os.getenv("MOCK_TTS", "false").lower() == "true"
XTTS_MODEL_DIR = os.getenv(
    "XTTS_MODEL_DIR",
    "/root/.local/share/tts/tts_models--multilingual--multi-dataset--xtts_v2",
)

# Параметры качества синтеза (для улучшения натуральности и выразительности голоса)
XTTS_TEMPERATURE = float(os.getenv("XTTS_TEMPERATURE", "0.75"))  # 0.65-0.85: ниже = стабильнее, выше = выразительнее
XTTS_TOP_P = float(os.getenv("XTTS_TOP_P", "0.85"))
XTTS_TOP_K = int(os.getenv("XTTS_TOP_K", "50"))
XTTS_REPETITION_PENALTY = float(os.getenv("XTTS_REPETITION_PENALTY", "5.0"))  # 2.0-10.0: выше = меньше повторов
XTTS_LENGTH_PENALTY = float(os.getenv("XTTS_LENGTH_PENALTY", "1.0"))
XTTS_SPEED = float(os.getenv("XTTS_SPEED", "1.0"))  # 0.5-2.0: скорость речи
XTTS_ENABLE_TEXT_SPLITTING = os.getenv("XTTS_ENABLE_TEXT_SPLITTING", "true").lower() == "true"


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
    speed: float | None = None  # 0.5–2.0, из UI; если None — из XTTS_SPEED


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
            try:
                model = model.cuda()
                print(f"XTTS loaded on GPU: {torch.cuda.get_device_name(0)}", flush=True)
            except RuntimeError as e:
                err = str(e)
                if "no kernel image is available" in err or "device(s) is/are busy or unavailable" in err or "not compatible" in err:
                    print(
                        "GPU not supported or unavailable with this PyTorch build. Running on CPU. "
                        "For RTX 5060 Ti use: docker compose build --build-arg TORCH_CUDA=cu128 tts --no-cache",
                        flush=True,
                    )
                else:
                    raise
        elif XTTS_USE_GPU and not torch.cuda.is_available():
            print("XTTS_USE_GPU=true but CUDA not available — running on CPU", flush=True)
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


@app.get("/speaker-status")
def speaker_status():
    """Проверка: загружен ли образец голоса (для отладки и UI)."""
    exists = os.path.exists(CUSTOM_SPEAKER_PATH)
    size = os.path.getsize(CUSTOM_SPEAKER_PATH) if exists else 0
    return {"uploaded": exists and size > 0, "size_bytes": size if exists else 0}


def _validate_speaker_wav(path: str) -> None:
    """Проверяет, что аудио не пустое и не тишина (иначе XTTS выдаст Max=0.0 min=0.0)."""
    try:
        import soundfile as sf  # noqa: PLC0415
        # soundfile читает WAV и много других форматов; всегда моно/стерео в float
        data, _ = sf.read(path, dtype="float32", always_2d=False)
        if data.size == 0:
            raise HTTPException(
                status_code=400,
                detail="Файл голоса пустой. Загрузите WAV с записью речи (минимум ~6 секунд).",
            )
        peak = np.abs(np.asarray(data, dtype=np.float32)).max()
        if peak < 1e-5:
            raise HTTPException(
                status_code=400,
                detail="Файл голоса — тишина или почти тишина. Запишите образец с речью (минимум ~6 секунд).",
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Не удалось прочитать аудио: {e}. Используйте WAV/MP3/OGG с записью речи.",
        ) from e


@app.post("/upload-voice")
async def upload_voice(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    os.makedirs(os.path.dirname(CUSTOM_SPEAKER_PATH), exist_ok=True)
    with open(CUSTOM_SPEAKER_PATH, "wb") as out_file:
        out_file.write(content)
    if not os.path.exists(CUSTOM_SPEAKER_PATH) or os.path.getsize(CUSTOM_SPEAKER_PATH) == 0:
        raise HTTPException(status_code=500, detail="Failed to save speaker file")
    # Не проверяем содержимое при загрузке — сохраняем любой непустой файл. Проверка при синтезе.
    return {"status": "ok", "size_bytes": len(content)}


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")

    # XTTS-v2 — обязательно работаем от загруженного голоса (speaker_wav),
    # иначе многоголосовая модель требует имени встроенного спикера.
    if not os.path.exists(CUSTOM_SPEAKER_PATH):
        raise HTTPException(status_code=400, detail="Custom speaker not uploaded")
    _validate_speaker_wav(CUSTOM_SPEAKER_PATH)

    speaker_wav = CUSTOM_SPEAKER_PATH
    language = req.language if req.language != "custom" else "en"

    output_dir = "/tmp/xtts_outputs"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{uuid.uuid4().hex}.wav")

    if MOCK_TTS:
        write_silence_wav(output_path, seconds=1.0)
    else:
        try:
            model, cfg = get_xtts_model()
        except RuntimeError as e:
            if "config.json not found" in str(e) or "not found" in str(e).lower():
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Модель XTTS не найдена. При первом запуске контейнера модель загружается автоматически — "
                        "подождите 2–5 минут и обновите страницу. Либо установите MOCK_TTS=true для теста без модели."
                    ),
                ) from e
            raise
        text_chunks = split_text_into_chunks(req.text, max_chars=220)
        audio_segments: List[np.ndarray] = []
        sample_rate = 24000
        pause_duration = 0.15  # пауза 150мс между сегментами
        pause_samples = int(sample_rate * pause_duration)

        cuda_kernel_error_msg = (
            "Ваша видеокарта не поддерживается этой сборкой PyTorch. "
            "Пересоберите образ с другим CUDA: docker compose build --build-arg TORCH_CUDA=cu118 tts (старые GPU) "
            "или --build-arg TORCH_CUDA=cu124 tts (RTX 40xx), или --build-arg TORCH_CUDA=cu128 tts (RTX 50xx). Либо задайте XTTS_USE_GPU=false для рендера на CPU."
        )
        for i, chunk in enumerate(text_chunks):
            try:
                speed = req.speed if req.speed is not None else XTTS_SPEED
                speed = max(0.5, min(2.0, float(speed)))
                outputs = model.synthesize(
                    chunk,
                    cfg,
                    speaker_wav=speaker_wav,
                    language=language,
                    temperature=XTTS_TEMPERATURE,
                    top_p=XTTS_TOP_P,
                    top_k=XTTS_TOP_K,
                    repetition_penalty=XTTS_REPETITION_PENALTY,
                    length_penalty=XTTS_LENGTH_PENALTY,
                    speed=speed,
                    enable_text_splitting=XTTS_ENABLE_TEXT_SPLITTING,
                )
            except RuntimeError as e:
                if "no kernel image is available" in str(e):
                    raise HTTPException(status_code=503, detail=cuda_kernel_error_msg) from e
                raise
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

        # Очистка памяти после генерации: освобождаем кэш GPU и подсказываем GC
        del audio_segments
        del audio
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    # Отдаём файл потоком и удаляем временный файл после отправки
    def iter_file_and_cleanup():
        try:
            with open(output_path, "rb") as f:
                yield from f
        finally:
            try:
                os.unlink(output_path)
            except OSError:
                pass

    return StreamingResponse(
        iter_file_and_cleanup(),
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="output.wav"'},
    )

