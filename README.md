# talking_g1
Fully local speaking model for G1 unitree. Runs entirely on the Jetson AGX Orin, no internet needed after setup.

Pipeline: microphone -> Silero VAD -> faster-whisper (GPU) -> KazLLM-8B (llama.cpp, GPU) -> Piper TTS -> headphones.
Speaks Kazakh, Russian and English and answers in the language it was spoken to.

## Start

```bash
~/talking_g1/talking_g1/scripts/start.sh
```

Wait for `[ready] dashboard: http://127.0.0.1:8000` (about 30-60 s while models load), then talk.
Open **http://127.0.0.1:8000** to watch what it hears, how the answer is generated, and the timings.

Tips:
- Pause about a second after a sentence so it knows you finished.
- It ignores the mic while it speaks, so wait for the reply to end before talking.
- Very short utterances ("hi") can be misdetected; full sentences work best.
- The first run after boot is slower while models load into memory.

## Stop

Press **Ctrl+C** in the terminal running `start.sh`, or from any terminal:

```bash
~/talking_g1/talking_g1/scripts/stop.sh
```

## Check that it is running

```bash
curl -s http://127.0.0.1:8080/health    # LLM server, expect {"status":"ok"}
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/   # dashboard, expect 200
```

Logs: `~/models/app.log` (assistant, if started in the background) and `~/models/llm_server.log` (LLM).

## Using it from your laptop

On the laptop, forward the dashboard port and keep that connection open:

```bash
ssh -L 8000:127.0.0.1:8000 <user>@<jetson-address>
```

Open http://127.0.0.1:8000, choose **This browser** as microphone and speaker, press **Connect browser audio**
and allow the microphone. Use headphones. Browsers only allow the microphone on `127.0.0.1`/`localhost` (or HTTPS),
so go through the tunnel rather than the Jetson's address.

## Audio devices

Pick the microphone and speaker in the menus on the dashboard; the choice is remembered in `~/models/devices.json`.
The bar next to the microphone menu shows whether it picks up sound. Open a menu again to find a newly plugged
device. Entries marked "(direct)" are opened without PulseAudio (the Samsung headset has to be used this way for
input). With no saved choice the Samsung headset is used if present, otherwise the browser.

For one run, override with a part of the device name or `browser`:

```bash
G1_MIC="Maono" G1_SPK="browser" scripts/start.sh
```

Bluetooth headsets must be in headset (HSP/HFP) mode to provide a microphone.

## Voices

Set the defaults in `VOICES` (`g1voice/config.py`) or override for one run:

```bash
G1_VOICE_RU=ru/ru_RU-dmitri-medium.onnx G1_VOICE_EN=supertonic:F1 G1_VOICE_KK="kk/kk_KZ-issai-high.onnx#3" scripts/start.sh
```

Piper voices are `.onnx` files under `~/models/tts` (Kazakh has speakers `#0` to `#5`).
`supertonic:F1`-`F5` / `M1`-`M5` are Supertonic 3 voices (Russian and English only, OpenRAIL-M license). They need
`pip install supertonic`, download about 400 MB on first use, and take a few times longer to start speaking.
Listening samples, if generated, are in `~/models/bench/voices`.

## STT benchmark

```bash
source scripts/env.sh
~/venvs/g1/bin/python -m g1voice.bench_stt --fetch 50   # once: 50 FLEURS clips per language into ~/models/bench
~/venvs/g1/bin/python -m g1voice.bench_stt              # WER/CER, language detection, speed per language
```

Test your own recordings with `--data DIR`, where `DIR/manifest.tsv` has one `file<TAB>kk|ru|en<TAB>reference text`
per line. `-v` prints each transcript, `--json FILE` saves the results.
`--clip 1.0` keeps only the first second of speech in each clip, to test language detection on short utterances.

## How it works

[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains each stage and has a study plan with exercises.

## Settings

All in `g1voice/config.py`: end-of-speech silence (`END_SILENCE_MS`), system prompt (`SYSTEM_PROMPT`),
conversation memory (`HISTORY_TURNS`, default 6 turns), reply length (`MAX_TOKENS`), dashboard port (`G1_WEB_PORT`).

## Layout

| Path | What |
|---|---|
| `g1voice/` | the assistant (VAD, STT, TTS, LLM client, dashboard, main loop) |
| `scripts/start.sh`, `scripts/stop.sh` | start / stop everything |
| `scripts/run_llm.sh`, `scripts/run_app.sh` | start the LLM server / the assistant separately |
| `scripts/00_system_setup.sh`, `01_download_public_models.sh` | one-time setup (see below) |

Installed outside the repo: models in `~/models`, Python 3.10 env in `~/venvs/g1`,
llama.cpp in `~/src/llama.cpp`, CUDA CTranslate2 in `~/ct2`.

## Troubleshooting

- **Nothing heard**: check the dashboard state changes to `hearing` when you speak. If not, check the microphone menu and its level bar.
- **Nothing played**: check the speaker menu. In a browser, press **Connect browser audio** first.
- **Port 8080 or 8000 busy**: run `scripts/stop.sh`, then start again.
- **Slow Kazakh speech recognition**: expected to be the weakest part; the Kazakh Whisper model is in `~/models/stt/kk-turbo`.
- **Out of disk**: models and builds use about 45 GB of the 57 GB eMMC.

## Rebuilding from scratch (notes)

Needs JetPack 5 (CUDA 11.4). Scripts `00_system_setup.sh` (CUDA/cuDNN, needs sudo) and
`01_download_public_models.sh` cover the system and Whisper/Piper models. Also required:
Python 3.10 env, CTranslate2 built with CUDA for sm_87 (the pip wheel is CPU-only on aarch64),
llama.cpp built with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87`, and the gated KazLLM GGUF
(`issai/LLama-3.1-KazLLM-1.0-8B-GGUF4`, needs a HuggingFace login). Python 3.10 comes from Miniforge, not apt.
