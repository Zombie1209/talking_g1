import os
from pathlib import Path

MODELS = Path(os.environ.get("MODELS_DIR", Path.home() / "models"))

# audio
MIC_DEVICE = os.environ.get("G1_MIC")          # substring of device name, None = system default
SPK_DEVICE = os.environ.get("G1_SPK")
SAMPLE_RATE = 16000
HW_RATE = 48000                                 # native rate of the USB headset
FRAME = 512                                     # silero frame at 16 kHz (32 ms)

# VAD / endpointing
VAD_THRESHOLD = 0.5
END_SILENCE_MS = 600
MIN_SPEECH_MS = 250
PRE_ROLL_MS = 300
MAX_UTTERANCE_S = 25

# STT
STT_KK = MODELS / "stt" / "kk-turbo"
STT_GENERIC = MODELS / "stt" / "turbo"
LANGS = ("kk", "ru", "en")

# TTS
VOICES = {
    "kk": MODELS / "tts" / "kk" / "kk_KZ-issai-high.onnx",
    "ru": MODELS / "tts" / "ru" / "ru_RU-irina-medium.onnx",
    "en": MODELS / "tts" / "en" / "en_US-lessac-medium.onnx",
}

# LLM (llama-server, OpenAI-compatible)
LLM_URL = os.environ.get("G1_LLM_URL", "http://127.0.0.1:8080/v1/chat/completions")
HISTORY_TURNS = 6
MAX_TOKENS = 200
SYSTEM_PROMPT = (
    "You are a friendly voice assistant inside a Unitree G1 robot. "
    "Always answer in the same language the user spoke (Kazakh, Russian or English). "
    "Keep answers short, 1-3 sentences, plain spoken text without markdown, lists or emojis."
)
WEB_PORT = int(os.environ.get("G1_WEB_PORT", 8000))
HALF_DUPLEX = True    # ignore the mic while the robot is speaking
