"""Telegram bot front-end for the lab 5 TTS pipeline.

Run:
    export TELEGRAM_BOT_TOKEN="123456:ABC..."
    python bot.py
"""
import asyncio
import io
import logging
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

# Принудительно используем IPv4, так как на сервере нет маршрутизации IPv6
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from tts_pipeline import TTSPipeline

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

RUN_DIR = Path(__file__).resolve().parent.parent / "lab4_acoustic" / "runs" / "pitch_energy_300"
DEVICE = os.getenv("TTS_DEVICE", "cuda")

logger.info("Загрузка TTSPipeline из %s на устройство %s...", RUN_DIR, DEVICE)
PIPELINE = TTSPipeline(run_dir=RUN_DIR, device=DEVICE)
_ = PIPELINE("Прогрев модели.")
HAS_FFMPEG = shutil.which("ffmpeg") is not None
logger.info("TTSPipeline готов к работе (ffmpeg=%s)", HAS_FFMPEG)


def wav_to_ogg_bytes(wav_path: Path) -> bytes | None:
    """Конвертирует WAV в OGG/Opus для отправки как голосовое сообщение в Telegram."""
    if not HAS_FFMPEG:
        return None
    ogg_path = wav_path.with_suffix(".ogg")
    res = subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-c:a", "libopus", "-b:a", "48k", str(ogg_path)],
        capture_output=True,
    )
    if res.returncode == 0 and ogg_path.exists():
        return ogg_path.read_bytes()
    return None


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = (
        "Привет! Я синтезатор речи (FastSpeech2 + HiFi-GAN, корпус RUSLAN).\n\n"
        "Отправь мне любой текст на русском языке — я озвучу его и покажу время генерации (RTF).\n\n"
        "Поддерживается управление паузами (SSML-теги):\n"
        '• <code>Казнить &lt;pause type="normal"&gt; нельзя, &lt;pause type="none"&gt; помиловать.</code>'
    )
    await update.message.reply_html(msg)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (update.message.text or "").strip()
    if not text:
        return

    use_markup = "<pause" in text
    status_msg = await update.message.reply_text("Синтезирую речь...")

    try:
        wav, timings = await asyncio.to_thread(PIPELINE, text, use_markup)

        if len(wav) == 0 or timings.audio_seconds <= 0:
            await status_msg.edit_text(
                "Не удалось озвучить этот текст: после очистки и нормализации не осталось "
                "произносимых русских слов (возможно, введены только спецсимволы или латиница)."
            )
            return

        caption = (
            f"Длительность: {timings.audio_seconds:.2f} с | "
            f"Время синтеза: {timings.total * 1000:.0f} мс | "
            f"RTF: {timings.rtf:.4f}"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "speech.wav"
            PIPELINE.save(wav, wav_path)

            ogg_bytes = wav_to_ogg_bytes(wav_path)
            if ogg_bytes:
                await update.message.reply_voice(
                    voice=io.BytesIO(ogg_bytes),
                    caption=caption,
                )
            else:
                await update.message.reply_audio(
                    audio=wav_path.open("rb"),
                    filename="synthesized.wav",
                    caption=caption,
                )

        await status_msg.delete()

    except Exception as exc:
        logger.exception("Ошибка при синтезе текста: %r", text)
        await status_msg.edit_text(f"Произошла ошибка при синтезе: {exc}")


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Не задана переменная окружения TELEGRAM_BOT_TOKEN!")

    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    logger.info("Telegram-бот запущен и ждёт сообщений...")
    app.run_polling()


if __name__ == "__main__":
    main()
