# parleys
# Metal TTS Chatbot — Continuous Audio (Mac M-series, incl. M4)

A fast, local **Text-to-Speech + Chatbot** with **truly continuous audio** playback:

- **LLM chat** via any OpenAI-compatible API (OpenRouter/OpenAI).
- **Two TTS backends**:
  - **Parler-TTS** (Metal-friendly, style controllable).
  - **XTTS v2** (Coqui) for **voice cloning** from a short reference clip.
- **Continuous audio** pushed as PCM frames over **WebSocket**; played with a **WebAudio AudioWorklet** (no janky WAV swapping).
- **Built for Apple Silicon** (M1–M4) with PyTorch **MPS/Metal**.

## Demo UI
- Chat window
- “🔊 Connect Audio” (one-time browser gesture, then the bot speaks as it types)
- TTS backend switcher (Parler ↔ XTTS)
- Upload/record reference audio for **cloning** (XTTS)
- Adjustable audio frame size (latency/CPU tradeoff)

---

## Requirements

- macOS on Apple Silicon (M1–M4).
- Conda (or Mamba) with **conda-forge** channel.
- Python 3.10–3.12 recommended.

> MPS/Metal is automatic with PyTorch on Apple Silicon. We also enable CPU fallback for ops that aren’t implemented on MPS.

---

## Quick Start (conda-forge)

### 1) Create the environment

Using **mamba** (faster):
```bash
mamba env create -f environment.yml
mamba activate metal-tts
