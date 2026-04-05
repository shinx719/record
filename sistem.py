import os
import queue
import threading
from pathlib import Path

import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel


os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


# =========================
# НАСТРОЙКИ
# =========================
DEVICE_KEYWORDS = ["B1", "Voicemeeter Out", "Voicemeeter Output"]
SAMPLERATE = 16000
CHANNELS = 1
WAV_FILE = "discord_record.wav"
TXT_FILE = "discord_transcript.txt"
MODEL_SIZE = "small"      # tiny, base, small, medium, large-v3 \ качество 
LANGUAGE = "ru"          # язык
COMPUTE_TYPE = "float32" # совместимость


# =========================
# ПОИСК УСТРОЙСТВА
# =========================
def find_input_device():
    devices = sd.query_devices()

    print("Доступные устройства:\n")
    for i, dev in enumerate(devices):
        print(
            f"{i}: {dev['name']} | "
            f"input={dev['max_input_channels']} | "
            f"output={dev['max_output_channels']}"
        )

    for keyword in DEVICE_KEYWORDS:
        for i, dev in enumerate(devices):
            name = dev["name"].lower()
            if keyword.lower() in name and dev["max_input_channels"] > 0:
                print(f"\nНайдено устройство для записи: {i} -> {dev['name']}")
                return i

    return None


# =========================
# ЗАПИСЬ АУДИО
# =========================
def record_audio(device_id, output_file):
    audio_queue = queue.Queue()
    stop_event = threading.Event()

    def callback(indata, frames, time, status):
        if status:
            print("Audio status:", status)
        audio_queue.put(indata.copy())

    def wait_for_stop():
        input("\nНажми Enter, чтобы остановить запись...\n")
        stop_event.set()

    stopper = threading.Thread(target=wait_for_stop, daemon=True)
    stopper.start()

    print("Запись началась...")
    print(f"Запись сохраняется в файл: {output_file}")

    with sf.SoundFile(
        output_file,
        mode="w",
        samplerate=SAMPLERATE,
        channels=CHANNELS
    ) as wav_file:
        with sd.InputStream(
            samplerate=SAMPLERATE,
            device=device_id,
            channels=CHANNELS,
            callback=callback
        ):
            while not stop_event.is_set():
                try:
                    data = audio_queue.get(timeout=0.2)
                    wav_file.write(data)
                except queue.Empty:
                    pass

    print("Запись завершена.")


# =========================
# РАСШИФРОВКА АУДИО
# =========================
def transcribe_audio(audio_file, text_file):
    print("\nНачинаю загрузку модели Whisper...")
    print("При первом запуске это может занять некоторое время.")

    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="float32")
    print("Модель загружена.")

    print("Начинаю распознавание речи...")
    segments, info = model.transcribe(audio_file, language=LANGUAGE)
    print("Распознавание завершено, сохраняю текст...")

    total_words = 0
    found_any = False

    with open(text_file, "w", encoding="utf-8") as f:
        for segment in segments:
            found_any = True
            text = segment.text.strip()

            if not text:
                continue

            line = f"[{segment.start:.2f} - {segment.end:.2f}] {text}"
            print(line)
            f.write(line + "\n")

            total_words += len(text.split())

        if not found_any:
            print("Сегменты речи не найдены.")
            f.write("Сегменты речи не найдены.\n")

        f.write(f"\nОбщее количество слов: {total_words}\n")

    print(f"\nГотово. Текст сохранён в: {text_file}")
    print(f"Общее количество слов: {total_words}")


# =========================
# ОСНОВНАЯ ФУНКЦИЯ
# =========================
def main():
    wav_path = Path(WAV_FILE)
    txt_path = Path(TXT_FILE)

    device_id = find_input_device()
    if device_id is None:
        print("\nНе удалось автоматически найти устройство Voicemeeter.")
        print("Проверь, что в Voicemeeter включён B1.")
        print("И что Discord выводит звук в Voicemeeter Input.")
        return

    record_audio(device_id, str(wav_path))

    if not wav_path.exists():
        print("Файл записи не найден.")
        return

    transcribe_audio(str(wav_path), str(txt_path))


if __name__ == "__main__":
    main()