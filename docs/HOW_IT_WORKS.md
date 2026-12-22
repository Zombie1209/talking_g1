# How the G1 voice assistant works

## 1. Big picture

This project is a fully local voice assistant for a Unitree G1 robot. It runs on a Jetson AGX Orin 64GB computer with no internet needed after setup. It understands and speaks Kazakh (`kk`), Russian (`ru`), and English (`en`), and answers in the language you used.

Every spoken turn moves through five stages in a straight line:

```mermaid
flowchart LR
    Mic["Microphone (48 kHz)"] --> Audio["Downsample (16 kHz)"]
    Audio --> VAD["Silero VAD (CPU)"]
    VAD --> STT["faster-whisper (GPU)"]
    STT --> LLM["KazLLM-8B (GPU)"]
    LLM --> TTS["Piper TTS (CPU)"]
    TTS --> Spk["Speaker (48 kHz)"]
```

1. **Audio capture** reads sound from a headset, PulseAudio, or a web browser and converts it to a standard format.
2. **Speech detection (VAD)** listens to small slices of audio and decides when you start and stop talking.
3. **Speech recognition (STT)** turns your recorded speech into text and detects which language you spoke.
4. **Language model (LLM)** generates a short spoken reply, word-piece by word-piece.
5. **Speech synthesis (TTS)** turns each sentence of the reply into audio and sends it to the speaker.

A main loop in `g1voice/app.py` connects all five stages. A small local web server in `g1voice/web.py` shows live status, transcripts, and timings at `http://127.0.0.1:8000`. All tunable settings live in `g1voice/config.py`.

---

## 2. How each part works

### Digital audio

**What it does.** Sound is a continuous wave in the air. A microphone turns it into numbers by measuring the wave thousands of times per second. That rate is the **sample rate**, measured in **Hertz (Hz)**.

This assistant captures audio from the Jetson hardware at **48,000 Hz** (48 kHz), stereo (two channels). Inside the code, it takes one channel (**mono**), filters it, and shrinks it to **16,000 Hz** (16 kHz). Each sample becomes a **float32** number between `-1.0` and `1.0`. Audio moves through the pipeline in small chunks called **frames** of 512 samples (32 milliseconds at 16 kHz).

For playback, the reverse happens. Speech synthesis outputs mono audio at its own sample rate. `Player.put` resamples it up to 48 kHz, converts each number to a 16-bit integer (**int16** **PCM**, raw uncompressed audio), duplicates it into two channels, and streams it to the speaker.

**Why it is done this way.** On this Jetson, asking the Linux sound driver (**ALSA**, Advanced Linux Sound Architecture) for 16 kHz mono directly produced noise. The USB headset runs natively at 48 kHz. So the code captures at 48 kHz and drops 2 out of every 3 samples (**decimation** by a factor of `_K = 3`).

Before dropping samples, it runs an 8th-order Butterworth **low-pass filter** (cutting off above 7,200 Hz). Without that filter, high frequencies fold down into audible distortion (**aliasing**). The filter keeps its internal state (`self.zi`) between frames so there are no clicks at frame edges.

**Where to read.**
- `g1voice/config.py`: `SAMPLE_RATE`, `HW_RATE`, `FRAME`.
- `g1voice/audio.py`: `Mic.__init__`, `Mic.open`, `Mic._hw`, `Mic._read`, `Mic.feed_browser`, `Player.put`.

---

### Speech detection (VAD and endpointing)

**What it does.** **VAD** stands for Voice Activity Detection. It answers one yes/no question for every 32 ms frame: is someone speaking right now?

This project uses **Silero VAD** (`silero_vad_v6.onnx`), a small neural network stored in **ONNX** (Open Neural Network Exchange) format and run on the CPU with `onnxruntime`. For each 512-sample frame, `StreamingVAD.prob` feeds the frame plus a 64-sample overlap from the previous frame, updates its internal memory (`h` and `c`), and outputs a speech probability between `0.0` and `1.0`.

**Endpointing** turns that stream of probabilities into one complete utterance:
- A frame counts as speech when its probability is at least `VAD_THRESHOLD` (`0.5`).
- While waiting for speech, a short ring buffer keeps the last `PRE_ROLL_MS` (`300` ms) of audio (**pre-roll**). When speech starts, that buffer is included so the first syllable is not clipped off.
- Once speech is active, `END_SILENCE_MS` (`900` ms) of continuous non-speech ends the utterance.
- Utterances with less than `MIN_SPEECH_MS` (`250` ms) of speech are thrown away to ignore clicks or coughs.
- Any utterance is cut off at `MAX_UTTERANCE_S` (`25` s).

**Why it is done this way.** Running Whisper on continuous silence wastes GPU time and causes fake transcripts. Running Silero VAD on one CPU thread keeps it lightweight and avoids PyTorch. Capping utterances at 25 seconds guarantees every recording fits inside one 30-second Whisper window.

**Where to read.**
- `g1voice/vad.py`: `StreamingVAD.prob`, `Endpointer.push`, `Endpointer.reset`.
- `g1voice/config.py`: `VAD_THRESHOLD`, `END_SILENCE_MS`, `MIN_SPEECH_MS`, `PRE_ROLL_MS`, `MAX_UTTERANCE_S`.

---

### Speech recognition (Whisper, two models, language ID, WER/CER)

**What it does.** **STT** (Speech-to-Text) turns a recorded utterance into text and a language code (`kk`, `ru`, or `en`).

The assistant uses **Whisper**, an encoder-decoder neural network. The **encoder** turns audio into a **mel-spectrogram** (a picture of sound frequencies over time) and compresses it into a numeric representation. The **decoder** reads that representation and writes out text one piece at a time.

It runs via **faster-whisper**, which uses **CTranslate2** (a fast C++ inference engine built here with CUDA for the Orin GPU, using 16-bit floats, `float16`). Two models are loaded at startup:
- `self.generic` (`~/models/stt/turbo`): stock Whisper `large-v3-turbo`, used for language detection and for Russian and English.
- `self.kk` (`~/models/stt/kk-turbo`): a Kazakh fine-tune of Whisper turbo, used for Kazakh.

**Kazakh recognition.** With the optional GigaAM assets installed, the CPU recognizer checks Kazakh candidates, utterances up to three seconds, and uncertain language predictions. The app uses its Cyrillic transcription when Whisper predicts Kazakh or the text contains Kazakh-specific letters. Alternating Latin and Cyrillic letters inside a word can signal a faulty transcript. The Kazakh Whisper fine-tune can retry those utterances. The Kazakh and Russian words in a code-switched sentence can otherwise pass through together.

**Whisper language-ID and fallback rules in `stt.py`.** When an utterance arrives, `STT.transcribe` runs `self.generic`'s encoder once (`_encode`) and computes language probabilities (`_probs`). If GigaAM is unavailable or its result is inconclusive, Whisper uses these rules:
1. It keeps only `kk`, `ru`, and `en`, and adds the probabilities of six related Turkic languages (`tr`, `tt`, `uz`, `az`, `ba`, `tk`) into `kk`. Then it rescales the three numbers to sum to `1.0`.
2. If the top language is below `LID_SURE` (`0.9`) **and** Kazakh probability is at least `LID_KK_PLAUSIBLE` (`0.1`), the detector is unsure. Both models decode the audio (`self.kk` as Kazakh, `self.generic` as the stronger of Russian or English). Each gets an average **log-probability** score (how confident the model was in its own words; closer to `0` is better). Kazakh wins if `kk_score > score - LID_KK_BONUS` (`0.3`).
3. Otherwise, the top language wins directly: `self.kk` encodes and decodes Kazakh, or `self.generic` decodes Russian/English.

Decoding uses `STT_BEAM = 1` (**greedy search**: pick the single best next piece at each step, which is fastest). `_decode` also filters out silent/empty results (`no_speech_prob > 0.6` and `score < -1.0`) and catches repetition loops using `zlib` compression ratio (`> 2.4` on outputs over 100 bytes), retrying with `model.transcribe` if the decoder got stuck.

**WER and CER.** `g1voice/bench_stt.py` measures accuracy using **Word Error Rate (WER)** and **Character Error Rate (CER)**. Both use **edit distance**: the smallest number of insertions, deletions, and substitutions needed to turn the model's output into the reference text, divided by the reference length. Lower is better. Before scoring, `normalize` lowercases text, turns `ё` into `е`, drops punctuation, and collapses spaces. The benchmark also reports **Real-Time Factor (RTF)**, which is compute time divided by audio length (below `1.0` means faster than real time).

**Why it is done this way.** Stock Whisper handles Russian and English well, but struggles on Kazakh, so a Kazakh fine-tune is needed. One encoder pass costs about 0.6 s on the Orin, so reusing `self.generic`'s encoder output for both language detection and Russian/English decoding cuts latency in half for those languages. Stock Whisper also confuses short Kazakh clips with Turkish, Uzbek, or Tatar, which is why related Turkic probabilities are folded into `kk` and why uncertain clips let both models compete.

**Where to read.**
- `g1voice/stt.py`: `STT._encode`, `STT._probs`, `STT._decode`, `STT.transcribe`.
- `g1voice/bench_stt.py`: `normalize`, `edit_distance`, `errors`, `summarize`.
- `g1voice/config.py`: `STT_KK`, `STT_GENERIC`, `STT_BEAM`, `LID_SURE`, `LID_KK_PLAUSIBLE`, `LID_KK_BONUS`.

---

### The language model (tokens, quantization, history, reply tag, streaming)

**What it does.** The **LLM** (Large Language Model) is **KazLLM-8B** (an 8-billion-parameter model based on Llama 3.1), run by `llama-server` from **llama.cpp** on the GPU. `g1voice/llm.py` talks to it over local HTTP (`http://127.0.0.1:8080/v1/chat/completions`).

- **Tokens.** LLMs do not read raw letters or whole sentences directly. They split text into **tokens** (common words or word pieces). `MAX_TOKENS = 200` caps each reply so answers stay brief.
- **Quantization.** Model weights are usually 16-bit numbers. This project uses a 4-bit **quantized** file in **GGUF** format (`LLama-3.1-KazLLM-1.0-8B-GGUF4`). Storing each weight in 4 bits cuts memory use and speeds up generation on the Jetson.
- **History and system prompt.** `build_messages` starts every request with `SYSTEM_PROMPT` (telling the model it is a friendly G1 robot, to keep replies to 1–3 plain spoken sentences without markdown or emojis). Then it appends the last `HISTORY_TURNS = 6` turns (up to 12 user and assistant messages).
- **The reply-language tag.** `build_messages` appends a short instruction from `REPLY_TAG`—`(Қазақша жауап бер, шетел сөздерін де кириллицамен жаз.)`, `(Ответь по-русски.)`, or `(Answer in English.)`—to the latest user message only. That tag is never saved into `history`.
- **Streaming.** `stream_chat` sends `stream: True` (with `temperature: 0.45` and `top_p: 0.9`, which control randomness). The server sends back tokens one by one as soon as they are computed, instead of waiting for the full reply.

**Why it is done this way.** Without `REPLY_TAG`, an LLM with multilingual history tends to stay in the language of earlier turns even after you switch languages. Keeping the tag out of saved history stops old tags from piling up. Streaming lets the next stage (speech synthesis) begin while the LLM is still thinking.

**Where to read.**
- `g1voice/llm.py`: `build_messages`, `stream_chat`.
- `g1voice/config.py`: `LLM_URL`, `HISTORY_TURNS`, `MAX_TOKENS`, `SYSTEM_PROMPT`, `REPLY_TAG`.

---

### Speech synthesis (Piper, phonemes, sentence chunking, voice routing)

**What it does.** **TTS** (Text-to-Speech) turns reply text into spoken audio.

The default engine is **Piper**, a fast neural TTS system running ONNX voice models on the CPU. One voice is loaded per language (`kk_KZ-issai-high.onnx#0`, `ru_RU-ruslan-medium.onnx`, `en_US-bryce-medium.onnx`; Kazakh has speakers `#0` through `#5`). An optional engine, **Supertonic 3** (`supertonic:F1`–`M5`), can be selected for Russian or English via environment variables, though it has no Kazakh voice and runs about 10x slower on this CPU.

- **Phonemes and text cleaning.** Piper converts written text into **phonemes** (the basic sound units of a language) and turns those phonemes into a waveform. Symbols like `*`, `#`, `_`, or emojis confuse pronunciation, so `clean()` strips them before synthesis.
- **Sentence chunking.** `sentences()` in `g1voice/llm.py` watches the incoming LLM token stream and emits a chunk as soon as it sees a sentence ending (`.`, `!`, `?`, `…` followed by whitespace) or a newline. For long sentences without punctuation, it also splits at `, ` (comma plus space, keeping decimals like `2,7` intact) once the buffer passes 50 characters on the first chunk, or 160 characters on later chunks.
- **Voice routing.** Before speaking each chunk, `TTS.guess_lang` checks which voice should read it:
  1. If the user's language is `"kk"`, it stays on `"kk"` so foreign/Latin words do not switch mid-reply to the English speaker (Kazakh playback uses pronunciation aliases and a phonetic Cyrillic fallback).
  2. Otherwise, if there are no Cyrillic letters, it picks `"en"` (if Latin letters are present) or falls back to the user's language.
  3. If Kazakh-only letters (`әғқңөұүһі`) make up more than 4% of the Cyrillic letters, it picks `"kk"`. (The 4% threshold prevents a single Kazakh name inside a Russian sentence from switching voices.)
  4. If the user's language was `"ru"`, it keeps `"ru"`; otherwise it asks the `lingua` statistical language detector, defaulting to `"ru"`.

**Why it is done this way.** Waiting for the LLM to finish all 1–3 sentences before speaking would add seconds of awkward silence. Splitting on the first sentence or comma lets the robot start talking early. Voice routing prevents a Russian voice from trying to read Kazakh letters (or vice versa) if the LLM slips into another language.

**Where to read.**
- `g1voice/tts.py`: `clean`, `TTS._load`, `TTS.guess_lang`, `TTS.synth`.
- `g1voice/llm.py`: `sentences`.
- `g1voice/config.py`: `VOICES`, `SUPERTONIC_STEPS`.

---

### The glue (latency budget, half-duplex, audio devices, browser audio, dashboard events)

**What it does.** `g1voice/app.py`, `g1voice/audio.py`, and `g1voice/web.py` tie the models together into a responsive, interactive loop.

- **Latency budget.** From the moment you finish speaking to the first sound out of the speaker, time is spent in five places:
  1. **Endpointing pause:** 900 ms (`END_SILENCE_MS`) while VAD confirms you stopped talking.
  2. **STT:** encoding and decoding your speech on the GPU.
  3. **LLM first chunk:** time to first token (**TTFT**) plus enough tokens to reach the first sentence end or early comma.
  4. **TTS first chunk:** synthesizing that first chunk on the CPU.
  5. **Playback buffer:** 60 ms in `pacat` (or network + browser buffer delay).
  The dashboard's `first audio after speech end` chip measures steps 2 through 4 (starting right after endpointing finishes). At startup, `stt.warmup()` and `tts.warmup()` run dummy inputs so the first real turn does not stall on lazy model initialization.

- **Half-duplex.** **Half-duplex** means only one side talks at a time (like a walkie-talkie). With `HALF_DUPLEX = True`, the main loop ignores microphone frames while `player.busy` is true. `Player.busy` stays true until the queued audio finishes playing plus a safety tail (`0.3` s for local PulseAudio, `0.8` s for browser audio). Once playback finishes, `mic.drain()` throws away any buffered mic frames and `ep.reset()` clears the VAD state.

- **Audio devices.** `audio.py` supports three device types:
  - `alsa:<name>`: direct hardware capture via **PortAudio** (`sounddevice`). Used for the Samsung USB headset input.
  - `pulse:<name>`: **PulseAudio** (Linux's sound mixer) via `parec` for capture and `pacat` for playback (`pulse:` means the default output). PortAudio could not see the headset output, so playback always uses `pacat` locally.
  - `browser`: the microphone and speaker of a laptop or phone viewing the dashboard.
  At startup, `choose_devices` checks `G1_MIC`/`G1_SPK` environment variables, then `~/models/devices.json` (saved by the dashboard), then `PREFERRED_MIC` (`"Samsung"`), then falls back to `"browser"`. `list_devices` scans ALSA hardware in a child Python process so newly plugged USB devices show up without breaking an active audio stream.

- **Browser audio.** When you forward port 8000 over SSH (`ssh -L 8000:127.0.0.1:8000 ...`) and click **Connect browser audio**, the page uses the **Web Audio API** (`AudioContext` + `getUserMedia` with browser echo cancellation and auto-gain) to capture your laptop mic, downsample it to 16 kHz `int16`, and POST chunks to `/audio`. Only one tab can own browser audio at a time: the latest to `/claim` it wins, and the older tab's next `/audio` POST gets HTTP `409`, so it stops capturing. The browser also pauses sending mic audio while it is playing robot audio (`playUntil + 0.2`). For safety, `web.py` binds only to `127.0.0.1`, checks the `Host` header to block **DNS rebinding** attacks, and requires a custom `X-G1: 1` header on POST requests.

- **Dashboard events.** `web.py` serves a single-page HTML dashboard using Python's standard library only. Live updates flow from the Jetson to the browser over **Server-Sent Events (SSE)** on `/events`, a one-way HTTP stream with a `: ping` keepalive every 15 seconds. Events update the state pill (`listening`, `hearing`, `transcribing`, `thinking`, `speaking`, `off`), the mic level bar (every 0.2 s), live streamed tokens, timing chips, logs, and base64-encoded browser playback audio.

**Why it is done this way.** Without half-duplex (and without local echo cancellation), the microphone would pick up the robot's own voice and trap it in an endless conversation with itself. Browser audio lets you test the Jetson remotely over SSH without plugging a headset into the Jetson.

**Where to read.**
- `g1voice/app.py`: `main`, `switch`.
- `g1voice/audio.py`: `list_devices`, `choose_devices`, `Mic`, `Player`.
- `g1voice/web.py`: `Bus.emit`, `Bus.send_audio`, `Bus.serve`, `PAGE`.

---

## 3. Measurements and limits

The results below are from prior project benchmarks on the Jetson and FLEURS.

### Measured performance

| What was measured | Value | Conditions |
|---|---|---|
| Startup model load | ~30–60 s | First run after boot is slower |
| Disk usage | about 5.5 GB free of 57 GB eMMC (26 November 2026) | Models and builds combined |
| Whisper encoder pass | ~0.6 s | On Jetson AGX Orin |
| STT latency (`ru` / `en`) | ~0.7 s | Synthetic speech, no mic, LLM running |
| STT latency (`kk`) | ~1.3–1.5 s | Synthetic speech, no mic, LLM running |
| First audio after speech end (`ru` / `en`) | ~1.1–2.2 s | Synthetic speech, no mic, LLM running (`kk` is slower) |
| LLM generation speed | ~24 tok/s | KazLLM-8B on `llama-server` |
| Supertonic 3 TTS (optional) | ~10x slower than Piper, ~400 MB download | On this CPU; `ru`/`en` only |

### STT accuracy on FLEURS (50 read clips per language)

| Language | Full-clip WER | Full-clip LID | Clipped to 0.6 s LID | Clipped to 1.0 s LID |
|---|---|---|---|---|
| Kazakh (`kk`) | 10.5% | 50/50 | 68% | 72% |
| Russian (`ru`) | 3.5% | 50/50 | 84% | 84% |
| English (`en`) | 4.4% | 50/50 | 96% | 100% |
| Overall | — | 150/150 | — | — |

### Known limits and what is untested

- **No barge-in or local echo cancellation:** you cannot interrupt the assistant while it speaks; you must wait for the reply to finish.
- **Short utterances:** very short words (like "hi") can be misdetected; full sentences work best. Short-utterance language detection has not been measured on real short replies.
- **Real speech and headset STT:** WER and language detection have not been measured on the headset microphone or on spontaneous (non-read) speech.
- **Hardware and robot integration:** the Unitree G1 robot and G1 speakers are not integrated or tested yet. The Maono wireless mic, Bluetooth audio, and the Samsung headset's PulseAudio input source are untested.
- **UI and browser audio:** browser audio works in the owner's laptop browser (confirmed once, not measured). The dashboard device menu has not been tested with any USB device.
- **Operations and tests:** there is no automated test suite and no autostart on boot.
- **Voices:** default voices are still provisional until chosen from `~/models/bench/voices`. TurkicTTS and XTTS have not been tried (both require PyTorch).

---

## 4. Study plan

Work through these stages in order. Each stage builds on the previous one and ends with a small experiment on this project. Settings are read at startup, so run `scripts/stop.sh` and then `scripts/start.sh` after changing one.

### Stage 1: Digital audio and filtering
- **What to learn:** Sample rates, bit depth (int16 vs. float32), mono vs. stereo, aliasing, and why you low-pass filter before downsampling.
- **Read:** [The Scientist and Engineer's Guide to Digital Signal Processing](https://dspguide.com) (chapters on sampling and filters) and the [Hugging Face Audio Course](https://huggingface.co/learn/audio-course) (Unit 1: Working with audio data).
- **Hands-on exercise:** Start the assistant (`scripts/start.sh`) and open `http://127.0.0.1:8000`. Talk into the mic and watch the green level bar next to the Microphone menu. With a headset plugged into the Jetson and chosen as "(direct)", `cat /proc/asound/card*/pcm0c/sub0/status` should show `RUNNING`. Read `Mic._hw` in `g1voice/audio.py` and trace how `HW_RATE` (48,000) becomes `SAMPLE_RATE` (16,000).

### Stage 2: Neural networks and voice activity detection
- **What to learn:** What a neural network is, how weights and activations work, and how a stateful streaming VAD scores short audio frames.
- **Read / watch:** [3Blue1Brown: Neural Networks](https://www.3blue1brown.com/topics/neural-networks) and the [Silero VAD repository](https://github.com/snakers4/silero-vad).
- **Hands-on exercise:** In `g1voice/config.py`, change `END_SILENCE_MS` from `600` to `1200`, restart with `scripts/start.sh`, and watch the status pill (`listening` → `hearing` → `transcribing`) on the dashboard. Notice how much longer it waits after you stop speaking. Then try `300` and see how easily a brief mid-sentence pause cuts you off. Change it back to `600` when done.

### Stage 3: Speech recognition (Whisper, CTranslate2, and WER/CER)
- **What to learn:** Mel-spectrograms, encoder-decoder speech models, greedy vs. beam decoding, and how WER/CER measure transcription errors.
- **Read:** [Whisper paper (Robust Speech Recognition via Large-Scale Weak Supervision)](https://arxiv.org/abs/2212.04356) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
- **Hands-on exercise:** Run the STT benchmark on a small subset with verbose output:
  ```bash
  source scripts/env.sh
  ~/venvs/g1/bin/python -m g1voice.bench_stt --limit 10 -v
  ```
  Then run it again with `--clip 1.0`. Compare `LID`, `WER`, `CER`, `med s`, and `RTF` across `kk`, `ru`, and `en`, and look at which clipped Kazakh sentences get misdetected.

### Stage 4: Transformers and tokenization
- **What to learn:** How Transformer attention works, how text is split into subword tokens, and how chat history + system prompts steer an LLM.
- **Read:** [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) and [Hugging Face Tokenizer Summary](https://huggingface.co/docs/transformers/tokenizer_summary).
- **Hands-on exercise:** In `g1voice/config.py`, temporarily lower `MAX_TOKENS` from `200` to `30`, restart, and ask a broad question. Watch the reply cut off early on the dashboard. Next, test `HISTORY_TURNS = 1`, tell it your name, talk about something else, then ask your name: it should no longer know. (Do not use `0`: the code would then keep everything.) Restore both values afterward.

### Stage 5: Running local LLMs and quantization
- **What to learn:** How large language models are trained and sampled (temperature, top-p), why 4-bit quantization shrinks models onto a Jetson, and how `llama.cpp` serves tokens over HTTP.
- **Read / watch:** [Andrej Karpathy: Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) and [llama.cpp](https://github.com/ggml-org/llama.cpp).
- **Hands-on exercise:** While the assistant is running, check `curl -s http://127.0.0.1:8080/health` and inspect `tail -50 ~/models/llm_server.log` right after speaking a turn. Match the log timings with the `LLM first token` and `LLM speed` chips on the dashboard.

### Stage 6: Speech synthesis (Piper and phonemes)
- **What to learn:** How text is converted to phonemes, how neural TTS generates audio waveforms from phonemes, and why streaming sentence-by-sentence lowers perceived latency.
- **Read:** [Piper TTS (piper1-gpl)](https://github.com/OHF-Voice/piper1-gpl) and [Speech and Language Processing (Jurafsky & Martin)](https://web.stanford.edu/~jurafsky/slp3/) (chapters on speech synthesis and speech recognition).
- **Hands-on exercise:** Override a voice for one run without editing `config.py`:
  ```bash
  G1_VOICE_KK="kk/kk_KZ-issai-high.onnx#3" scripts/start.sh
  ```
  Speak in Kazakh and listen to speaker `#3` compared to the default `#0`. Watch the `Raw log` section on the dashboard to see `speak/kk:` lines arrive sentence by sentence as the LLM streams.

### Stage 7: Browser audio and live web dashboards
- **What to learn:** How browsers capture and play PCM audio with the Web Audio API, and how Server-Sent Events push live updates over plain HTTP.
- **Read:** [MDN: Web Audio API](https://developer.mozilla.org/en-US/docs/Web/API/Web_Audio_API) and [MDN: Server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events).
- **Hands-on exercise:** From your laptop, open an SSH tunnel (`ssh -L 8000:127.0.0.1:8000 <user>@<jetson-address>`), visit `http://127.0.0.1:8000`, pick **This browser** for microphone and speaker, and press **Connect browser audio** (with headphones on). Open the browser's Developer Tools → Network tab and watch the long-lived `/events` SSE stream alongside the steady `/audio` POST requests.

### Stage 8: Going deeper (building models from scratch)
- **What to learn:** Backpropagation, building a small language model in Python from scratch, and reading the original Transformer paper.
- **Read / code:** [Andrej Karpathy: Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) and [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- **Hands-on exercise:** Measure STT accuracy on your own voice instead of FLEURS. Record a few short clips in Kazakh, Russian, or English, put them in a folder with a `manifest.tsv` (`file<TAB>kk|ru|en<TAB>reference text`), and run:
  ```bash
  source scripts/env.sh
  ~/venvs/g1/bin/python -m g1voice.bench_stt --data /path/to/your_clips -v
  ```
  Compare your real-speech WER and language detection against the FLEURS numbers in Section 3.
