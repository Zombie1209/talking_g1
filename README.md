# talking_g1

A local voice assistant for the Unitree G1, developed on a Jetson AGX Orin 64 GB.
It listens and replies in Kazakh, Russian, and English. Once the models are
installed, speech recognition, reply generation, and playback run without
internet access.

**Status:** Work in progress. Audio has been tested on the Jetson with a wired
USB-C headset and through the browser dashboard. The assistant has yet to run
on the Unitree G1 itself.

```text
Microphone → Silero VAD → Whisper / GigaAM → llama.cpp → Piper → Speaker
```

## Quick start

From the repository root on a configured Jetson:

```bash
./scripts/start.sh
```

Wait for the `[ready]` message, then open the
[dashboard](http://127.0.0.1:8000/). It shows the microphone level, recognized
text, streamed replies, and timing. Model loading can take tens of seconds.

Pause briefly after speaking and wait for the assistant to finish before
speaking again. The default end-of-speech pause is 900 ms. Very short replies
can be assigned the wrong language.

Press **Ctrl+C** in the launch terminal to stop the assistant. The launcher
also stops the LLM server if it started that server. To stop both processes,
run `./scripts/stop.sh`. The stop script matches local `llama-server` processes
by name, so use the launch terminal if you run other llama.cpp services.

### Use a laptop microphone and speakers

Run this on your laptop and leave the SSH connection open:

```bash
ssh -N -L 8000:127.0.0.1:8000 USER@JETSON_ADDRESS
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) on the laptop. Select
**This browser** for the microphone and speaker, click **Connect browser audio**,
and allow microphone access. Headphones help prevent the reply from feeding
back into the microphone.

### Use Jetson audio devices

Choose devices in the dashboard or set `G1_MIC` and `G1_SPK` for one run.
Both accept a device name or a substring, as well as `browser`. The dashboard
saves selections in `~/models/devices.json` by default. A matching Samsung
headset is preferred for input when there is no saved or explicit choice.
For the tested Samsung USB-C headset, use the **(direct)** input and PulseAudio
output.

### Reduce background chatter

```bash
G1_MIC_MIN_DBFS=-38 ./scripts/start.sh
```

The microphone level floor is off by default. When enabled, quiet speech cannot
start or extend a turn. The assistant keeps quiet syllables within the turn and
up to 160 ms after the last speech above the floor. Browser audio requests
automatic gain control off in this mode.

Start at `-38` dBFS. Try `-34` if background talk still extends replies or
`-42` if your own quieter words get cut off. The floor works best when your
voice is louder than the background. It cannot separate voices speaking over
one another at similar levels.

## Models and voices

### Speech recognition

Stock Whisper large-v3-turbo detects the language and handles Russian and
English. The default `G1_KK_STT=auto` uses
[GigaAM multilingual int8](https://huggingface.co/i2z1/gigaam-multilingual-ctc-onnx-int8)
on the CPU when installed. It handles Kazakh and cross-checks short or uncertain
inputs. The Kazakh Whisper fine-tune provides fallback recognition.

Set `G1_KK_STT=gigaam` to require GigaAM or `G1_KK_STT=whisper` to use the
original two-Whisper pipeline.

### Language model

The default is [KazLLM-8B](https://huggingface.co/issai/LLama-3.1-KazLLM-1.0-8B-GGUF4).
The launcher expects its GGUF at
`~/models/llm/checkpoints_llama8b_031224_18900-Q4_K_M.gguf`.
Set `G1_LLM_MODEL` to use another compatible GGUF. The launcher uses a 4096-token
context and disables thinking for spoken replies.

For example, after downloading the text-only
[Qwen3.5-4B-Kazakh Q4_K_M weights](https://huggingface.co/mradermacher/Qwen3.5-4B-Kazakh-GGUF)
to a path of your choice:

```bash
G1_LLM_MODEL=/path/to/Qwen3.5-4B-Kazakh.Q4_K_M.gguf ./scripts/start.sh
```

Stop the previous server before switching. The launcher reuses a healthy server
on port 8080 and reports the active model at startup. Explicit integer
multiplication and supported Kazakh square questions are calculated locally.

### Speech synthesis

| Language | Default Piper voice |
| --- | --- |
| Kazakh | ISSAI, speaker `#0` |
| Russian | Ruslan |
| English | Bryce |

Override a voice for one run with `G1_VOICE_KK`, `G1_VOICE_RU`, or
`G1_VOICE_EN`. Use the path relative to `~/models/tts` and append `#speaker`
for a multi-speaker model:

```bash
G1_VOICE_KK="kk/kk_KZ-issai-high.onnx#3" ./scripts/start.sh
```

Kazakh playback spells out numbers and applies pronunciation aliases for names
such as `Unitree G1`. The dashboard shows the original text. Voice pacing is
configured in [g1voice/config.py](g1voice/config.py). Russian and English can
also use Supertonic 3 with the optional `supertonic` package and a voice such
as `supertonic:F1`. Its first run downloads the model.

## Jetson setup

The development setup uses JetPack 5 (L4T 35.4.1), CUDA 11.4, and Miniforge
Python 3.10. A clean installation on a second Jetson has not been verified.

| Component | Expected location |
| --- | --- |
| Python environment | `~/venvs/g1` |
| CUDA build of CTranslate2 | `~/ct2` |
| CUDA build of llama.cpp | `~/src/llama.cpp/build/bin/llama-server` |
| Model files | `~/models` |

- Keep the custom CUDA build of CTranslate2 when installing faster-whisper.
  The aarch64 pip wheel runs on the CPU. Build llama.cpp with
  `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87`.
- The Python environment uses NumPy, SciPy, sounddevice, ONNX Runtime,
  faster-whisper, Piper TTS, and Lingua. The older
  [system setup script](scripts/00_system_setup.sh) lists Jetson system
  packages and tries to install Python through a PPA. The tested Python
  environment was created with Miniforge.
- Run `./scripts/01_download_public_models.sh` to get Whisper, GigaAM, and the
  default Piper voices. For GigaAM, also install its runtime:

  ```bash
  ~/venvs/g1/bin/python -m pip install --only-binary=:all: --no-deps \
    sherpa-onnx==2.0.4 sherpa-onnx-core==2.0.4
  ```

- Download the LLM GGUF separately. KazLLM requires Hugging Face access and
  its model card lists a CC BY-NC 4.0 license. Check each model's upstream
  terms before redistributing its weights. Check disk space before downloading
  or building.

## Benchmark speech recognition

```bash
source scripts/env.sh
~/venvs/g1/bin/python -m g1voice.bench_stt --fetch 50
~/venvs/g1/bin/python -m g1voice.bench_stt
```

The first command downloads 50 [FLEURS](https://huggingface.co/datasets/google/fleurs)
clips per language into `~/models/bench/fleurs` by default. The benchmark
reports word and character error rates, language identification accuracy,
and decoding latency.

Use `--clip 1.0` to check language identification on short clips. Use
`--data DIR` for your own recordings. Put the relative audio path, language
(`kk`, `ru`, or `en`), and reference text in `DIR/manifest.tsv`, separated by
tabs. Use `-v` to show transcripts and `--json FILE` to save results.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| The dashboard stays on `listening` | Check device selection and microphone level. If using a level floor, try a lower value. |
| The dashboard transcribes you but playback is silent | Check the speaker selection. For browser audio, reconnect after an assistant restart. |
| The LLM server fails to start | Check the GGUF path and `~/models/llm_server.log`. |
| You selected a different GGUF but replies seem unchanged | Check the `active LLM model` line. Stop the reused server before relaunching. |

Check both local services from the Jetson:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/
```

[How it works](docs/HOW_IT_WORKS.md) describes the pipeline and has exercises
for exploring each stage. The assistant source is in [g1voice/](g1voice/),
and the launch and setup scripts are in [scripts/](scripts/).
