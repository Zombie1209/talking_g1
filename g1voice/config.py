import os
from pathlib import Path

MODELS = Path(os.environ.get("MODELS_DIR", Path.home() / "models"))

# audio
# Devices are picked on the dashboard and remembered; G1_MIC / G1_SPK (substring of name, or "browser")
# override that for one run.
MIC_DEVICE = os.environ.get("G1_MIC")
SPK_DEVICE = os.environ.get("G1_SPK")
PREFERRED_MIC = "Samsung"                       # used when nothing else was chosen
DEVICE_FILE = MODELS / "devices.json"
SAMPLE_RATE = 16000
HW_RATE = 48000                                 # native rate of the USB headset
FRAME = 512                                     # silero frame at 16 kHz (32 ms)

# VAD / endpointing
VAD_THRESHOLD = 0.5
MIC_MIN_DBFS = float(os.environ["G1_MIC_MIN_DBFS"]) if "G1_MIC_MIN_DBFS" in os.environ else None
END_SILENCE_MS = 900
MIN_SPEECH_MS = 250
PRE_ROLL_MS = 300
MAX_UTTERANCE_S = 25

# STT
STT_KK = MODELS / "stt" / "kk-turbo"
STT_GENERIC = MODELS / "stt" / "turbo"
GIGAAM_DIR = MODELS / "stt" / "gigaam-multilingual"
KK_STT = os.environ.get("G1_KK_STT", "auto")  # auto, gigaam (required), or whisper
SHORT_LID_S = 3.0       # cross-check even a confident language prediction on brief replies
LANGS = ("kk", "ru", "en")
STT_BEAM = 1
LID_SURE = 0.9          # below this detection probability, and with Kazakh plausible, try both models
LID_KK_PLAUSIBLE = 0.1
LID_KK_BONUS = 0.3      # log-probability head start for the Kazakh transcript in that comparison

# TTS. Per language: "<file under models/tts>.onnx[#speaker]" (Piper) or "supertonic:<voice>" (ru/en only,
# voices F1-F5, M1-M5; better prosody to some ears but about 10x slower than Piper on this CPU).
# Override per run with G1_VOICE_KK / G1_VOICE_RU / G1_VOICE_EN.
TTS_DIR = MODELS / "tts"
KK_PIPER_VOICE = "kk/kk_KZ-issai-high.onnx#0"   # speakers 0-5
RU_PIPER_VOICE = "ru/ru_RU-ruslan-medium.onnx"
EN_PIPER_VOICE = "en/en_US-bryce-medium.onnx"
# Per-voice Piper pacing: (length_scale, comma_pause_ms)
PIPER_PACING = {
    KK_PIPER_VOICE: (1.12, 160),
    RU_PIPER_VOICE: (1.12, 160),
    EN_PIPER_VOICE: (0.75, 120),
}
VOICES = {lang: os.environ.get(f"G1_VOICE_{lang.upper()}", default) for lang, default in {
    "kk": KK_PIPER_VOICE,
    "ru": RU_PIPER_VOICE,
    "en": EN_PIPER_VOICE,
}.items()}
SUPERTONIC_STEPS = 5                            # more = cleaner, slower

# LLM (llama-server, OpenAI-compatible)
LLM_URL = os.environ.get("G1_LLM_URL", "http://127.0.0.1:8080/v1/chat/completions")
HISTORY_TURNS = 6
MAX_TOKENS = 200
SYSTEM_PROMPT = (
    "You are a friendly voice assistant inside a Unitree G1 robot. "
    "Always answer in the same language the user spoke (Kazakh, Russian or English). "
    "Keep answers short, 1-3 sentences, plain spoken text without markdown, lists or emojis. "
    "If you are unsure or do not know something, say so briefly instead of guessing."
)
# added to the latest user message only (not kept in history)
REPLY_TAG = {
    "kk": "(Қазақша жауап бер, шетел сөздерін де кириллицамен жаз.)",
    "ru": "(Ответь по-русски.)",
    "en": "(Answer in English.)",
}
WEB_PORT = int(os.environ.get("G1_WEB_PORT", 8000))
HALF_DUPLEX = True    # ignore the mic while the robot is speaking
