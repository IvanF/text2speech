#!/usr/bin/env python3
"""
При первом запуске контейнера загружает модель XTTS v2 через API TTS
(гарантирует правильную структуру и все файлы, включая LFS). Затем запускает uvicorn.
"""
import os
import subprocess
import sys

XTTS_MODEL_DIR = os.getenv(
    "XTTS_MODEL_DIR",
    "/root/.local/share/tts/tts_models--multilingual--multi-dataset--xtts_v2",
)
CONFIG_PATH = os.path.join(XTTS_MODEL_DIR, "config.json")
MODEL_PTH = os.path.join(XTTS_MODEL_DIR, "model.pth")


def main():
    if not os.path.exists(CONFIG_PATH) or not os.path.exists(MODEL_PTH):
        if os.path.exists(XTTS_MODEL_DIR) and not os.path.exists(MODEL_PTH):
            # Неполная загрузка (например, только config с Hugging Face) — удаляем, чтобы TTS скачал заново
            import shutil
            print("Removing incomplete model directory...", flush=True)
            shutil.rmtree(XTTS_MODEL_DIR, ignore_errors=True)
        print("XTTS model not found or incomplete. Downloading via TTS API (may take several minutes)...", flush=True)
        os.environ.setdefault("COQUI_TOS_AGREED", "1")
        # Отдельный процесс: TTS скачает модель в кэш и загрузит в память, затем процесс завершится
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from TTS.api import TTS; TTS('tts_models/multilingual/multi-dataset/xtts_v2')",
                ],
                env=os.environ,
                check=True,
                timeout=1800,  # 30 min
            )
            print("XTTS model download complete.", flush=True)
        except subprocess.TimeoutExpired:
            print("Download timed out. Server will start; synthesis may return 503.", flush=True)
        except subprocess.CalledProcessError as e:
            print(f"Download failed (exit {e.returncode}). Server will start; synthesis may return 503.", flush=True)
        except Exception as e:
            print(f"Download failed: {e}. Server will start; synthesis may return 503.", flush=True)
    else:
        print("XTTS model already present.", flush=True)

    # Количество воркеров для параллельной обработки запросов (по умолчанию 2)
    workers = int(os.getenv("UVICORN_WORKERS", "2"))
    os.execvp("uvicorn", ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "9000", "--workers", str(workers)])


if __name__ == "__main__":
    main()
