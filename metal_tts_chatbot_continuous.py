#!/usr/bin/env python3
import os, re, time, threading, asyncio
from typing import List, Tuple, Optional, Set

import numpy as np
import torch
import soundfile as sf

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import gradio as gr

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration

# Coqui XTTS v2 (voice cloning)
try:
    from TTS.api import TTS as CoquiTTS
except Exception:
    CoquiTTS = None

# OpenAI-compatible client (OpenAI or OpenRouter)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None


SENTENCE_END = re.compile(r'([.!?…]+[\)"\]]?\s+)|(\n{2,})')  # rough sentence ends


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class WebSocketAudioHub:
    """
    Tracks connected websocket clients and broadcasts PCM frames (float32 LE) + metadata.
    We send small binary frames: [header + payload] format kept trivial:
      - First frame of a stream session: b"RATE:<int>\n"
      - Then raw float32 little-endian samples in fixed-size chunks.
    Clients use an AudioWorklet to resample to the AudioContext sample rate if needed.
    """
    def __init__(self):
        self.clients: Set[WebSocket] = set()
        self.lock = asyncio.Lock()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        async with self.lock:
            self.clients.add(ws)

    async def disconnect(self, ws: WebSocket):
        async with self.lock:
            if ws in self.clients:
                self.clients.remove(ws)

    async def broadcast_rate(self, rate: int):
        msg = f"RATE:{rate}\n".encode("utf-8")
        await self._broadcast(msg)

    async def broadcast_pcm(self, pcm_f32le: bytes):
        await self._broadcast(pcm_f32le)

    async def _broadcast(self, data: bytes):
        async with self.lock:
            dead = []
            for ws in list(self.clients):
                try:
                    await ws.send_bytes(data)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                await self.disconnect(ws)


class MetalTTSChatContinuous:
    """
    Chatbot with truly continuous audio:
      - Streams tokens from an OpenAI-compatible backend
      - Chunks text to sentences
      - Synthesizes each sentence and streams PCM frames over a WebSocket
      - Browser plays with an AudioWorklet (gapless, continuous)
    Supports:
      - Parler-TTS (fast, Metal-friendly, style via description)
      - XTTS v2 (optional voice cloning from a short reference audio)
    """

    def __init__(
        self,
        tts_backend: str = "parler",   # "parler" | "xtts"
        parler_model_id: str = "parler-tts/parler-tts-mini-v1",
        parler_voice_desc: str = (
            "A clear female voice with a neutral American accent, calm and friendly tone, "
            "moderate speaking speed and pitch, studio-quality recording."
        ),
        xtts_model_id: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        xtts_ref_audio: Optional[str] = None,  # path to a short reference clip for cloning
        chat_model: Optional[str] = None,
        system_prompt: str = "You are a helpful, concise assistant.",
        ws_hub: Optional[WebSocketAudioHub] = None,
        frame_ms: int = 20,            # audio frame size to stream (ms)
    ):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.device = get_device()

        # Chat backend
        self.chat_model = chat_model or os.getenv("CHAT_MODEL") or (
            "openrouter/auto" if os.getenv("OPENAI_BASE_URL", "").startswith("https://openrouter.ai") else "gpt-4o-mini"
        )
        self.system_prompt = system_prompt
        self.client = None
        self._init_chat_client()

        # TTS
        self.tts_backend = tts_backend
        self.parler_model_id = parler_model_id
        self.parler_voice_desc = parler_voice_desc
        self._parler_model = None
        self._parler_tok = None
        self._parler_sr = 24000

        self.xtts_model_id = xtts_model_id
        self.xtts_ref_audio = xtts_ref_audio
        self._xtts = None
        self._xtts_sr = 24000

        # Streaming
        self.ws_hub = ws_hub or WebSocketAudioHub()
        self.frame_ms = frame_ms

    # ---------- Chat client ----------
    def _init_chat_client(self):
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        if OpenAI and api_key:
            self.client = OpenAI(api_key=api_key, base_url=base_url)

    def stream_chat_tokens(self, history: List[Tuple[str, str]], user_msg: str):
        """Yield tokens as they arrive. If no client, fallback to a single echo."""
        if self.client is None:
            yield f"(local echo) {user_msg}"
            return
        messages = [{"role": "system", "content": self.system_prompt}]
        for u, a in history:
            if u: messages.append({"role": "user", "content": u})
            if a: messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": user_msg})

        try:
            with self.client.chat.completions.stream(
                model=self.chat_model, messages=messages, temperature=0.7
            ) as stream:
                for event in stream:
                    if event.type == "token":
                        yield event.token
        except Exception as e:
            yield f"\n(chat backend error: {e})"

    # ---------- TTS loaders ----------
    def _ensure_parler(self):
        if self._parler_model is not None:
            return
        snapshot_download(repo_id=self.parler_model_id, resume_download=True)
        self._parler_model = ParlerTTSForConditionalGeneration.from_pretrained(
            self.parler_model_id
        ).to(self.device)
        self._parler_tok = AutoTokenizer.from_pretrained(self.parler_model_id)
        self._parler_sr = getattr(self._parler_model.config, "sampling_rate", 24000)

    def _ensure_xtts(self):
        if self._xtts is not None:
            return
        if CoquiTTS is None:
            raise RuntimeError("Coqui TTS not installed. pip install TTS")
        dev = "mps" if self.device == "mps" else ("cuda" if self.device == "cuda" else "cpu")
        self._xtts = CoquiTTS(self.xtts_model_id, gpu=(dev != "cpu"))
        self._xtts_sr = 24000

    # ---------- TTS synth ----------
    @torch.inference_mode()
    def _parler_tts(self, text: str, desc: Optional[str]) -> Tuple[int, np.ndarray]:
        self._ensure_parler()
        d = (desc or self.parler_voice_desc).strip()
        input_ids = self._parler_tok(d, return_tensors="pt").input_ids.to(self.device)
        prompt_ids = self._parler_tok(text.strip(), return_tensors="pt").input_ids.to(self.device)
        wav = self._parler_model.generate(
            input_ids=input_ids, prompt_input_ids=prompt_ids, do_sample=True
        )
        audio = wav.detach().cpu().numpy().squeeze().astype(np.float32)
        return self._parler_sr, audio

    def _xtts_tts(self, text: str, ref_audio: Optional[str]) -> Tuple[int, np.ndarray]:
        self._ensure_xtts()
        speaker_wav = ref_audio or self.xtts_ref_audio
        if not speaker_wav or not os.path.exists(speaker_wav):
            audio = self._xtts.tts(text=text, language="en")
        else:
            audio = self._xtts.tts(text=text, language="en", speaker_wav=speaker_wav)
        audio = np.asarray(audio, dtype=np.float32)
        return self._xtts_sr, audio

    def synthesize(self, text: str, desc: Optional[str], ref_audio: Optional[str]) -> Tuple[int, np.ndarray]:
        if self.tts_backend == "xtts":
            return self._xtts_tts(text, ref_audio)
        return self._parler_tts(text, desc)

    # ---------- Streaming helpers ----------
    @staticmethod
    def split_sentences(buffer: str):
        out, last = [], 0
        for m in SENTENCE_END.finditer(buffer + " "):
            end = m.end()
            sent = buffer[last:end].strip()
            if sent:
                out.append(sent)
            last = end
        remainder = buffer[last:].strip()
        return out, remainder

    async def stream_audio_frames(self, sr: int, audio: np.ndarray):
        """Send audio as fixed-size frames over WebSocket."""
        # announce (or re-announce) rate at the start of a sentence stream
        await self.ws_hub.broadcast_rate(sr)
        frame_samples = max(1, int(sr * self.frame_ms / 1000.0))
        # ensure contiguous float32 little-endian
        a = np.asarray(audio, dtype=np.float32).tobytes()
        # stream in chunks of frame_samples
        sample_bytes = 4  # float32
        stride = frame_samples * sample_bytes
        for i in range(0, len(a), stride):
            await self.ws_hub.broadcast_pcm(a[i:i+stride])

    # ---------- Orchestration: token -> sentences -> TTS -> frames ----------
    def run_dialog_stream(self, history: List[Tuple[str, str]], user_msg: str,
                          parler_desc: str, ref_audio_path: Optional[str]) -> str:
        """
        Runs streaming in a background thread (so Gradio UI stays responsive).
        Returns the final assistant text (non-streamed best-effort).
        """
        # 1) Start a background event loop for audio streaming
        loop = asyncio.new_event_loop()
        t = threading.Thread(target=loop.run_forever, daemon=True)
        t.start()

        full_text = ""
        buffer = ""

        # 2) Iterate tokens; as sentences close, TTS them and push frames
        for tok in self.stream_chat_tokens(history, user_msg):
            full_text += tok
            buffer += tok
            complete, remainder = self.split_sentences(buffer)
            # If we have complete sentences, synthesize and stream all but the last (keep tail as remainder)
            if complete:
                if remainder:
                    sentences_to_say = complete[:-1]
                    buffer = remainder
                else:
                    sentences_to_say = complete
                    buffer = ""
                for sent in sentences_to_say:
                    try:
                        sr, audio = self.synthesize(sent, parler_desc, ref_audio_path)
                        asyncio.run_coroutine_threadsafe(self.stream_audio_frames(sr, audio), loop)
                    except Exception as e:
                        # annotate but keep going
                        full_text += f"\n(TTS error: {e})"

        # 3) After stream ends, speak any tail
        tail = buffer.strip()
        if tail:
            try:
                sr, audio = self.synthesize(tail, parler_desc, ref_audio_path)
                asyncio.run_coroutine_threadsafe(self.stream_audio_frames(sr, audio), loop)
            except Exception as e:
                full_text += f"\n(TTS error: {e})"

        # 4) Optionally, get a clean final message (non-stream) for history
        if self.client is None:
            return f"(local echo) {user_msg}"
        try:
            messages = [{"role": "system", "content": self.system_prompt}]
            for u, a in history:
                if u: messages.append({"role": "user", "content": u})
                if a: messages.append({"role": "assistant", "content": a})
            messages.append({"role": "user", "content": user_msg})
            resp = self.client.chat.completions.create(
                model=self.chat_model, messages=messages, temperature=0.7
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return full_text or "(no text returned)"

    # ---------- Gradio UI ----------
    def build_gradio(self):
        bot = self

        with gr.Blocks(title="Metal TTS Chatbot — Continuous Audio") as demo:
            gr.Markdown(
                "## Metal TTS Chatbot — Continuous Audio\n"
                "Click **Connect Audio** once (browser gesture) to allow playback. "
                "The bot will **stream tokens** and **speak continuously** as it generates.\n"
                "_Tip: Safari/iOS needs the Connect button first due to autoplay policies._"
            )

            # Chat widgets
            chatbot = gr.Chatbot(type="messages", label="Chat")
            user_in = gr.Textbox(label="Your message", placeholder="Ask me anything…", scale=4)

            with gr.Accordion("TTS Settings", open=False):
                tts_backend = gr.Radio(choices=["parler", "xtts"], value=self.tts_backend, label="TTS backend")
                parler_model = gr.Dropdown(
                    choices=["parler-tts/parler-tts-mini-v1", "parler-tts/parler-tts-mini-jenny-30H"],
                    value=self.parler_model_id,
                    label="Parler model",
                )
                voice_desc = gr.Textbox(label="Parler voice description", value=self.parler_voice_desc)
                xtts_model = gr.Dropdown(
                    choices=["tts_models/multilingual/multi-dataset/xtts_v2"],
                    value=self.xtts_model_id,
                    label="XTTS model (voice cloning)",
                )
                xtts_ref = gr.Audio(
                    label="Reference voice (WAV/MP3 short sample)",
                    type="filepath",
                    sources=["upload", "microphone"]
                )
                frame_ms = gr.Slider(5, 100, value=self.frame_ms, step=5, label="Audio frame size (ms)")

            with gr.Accordion("Chat Settings", open=False):
                sys_prompt = gr.Textbox(label="System prompt", value=self.system_prompt)
                chat_model_dd = gr.Textbox(label="Chat model id", value=self.chat_model)

            # Continuous audio player (custom WebAudio via AudioWorklet over WebSocket)
            player_html = gr.HTML(self._audio_player_html())

            # Handlers
            def on_submit(user_text, history, backend, parler_id, desc, xtts_id, xtts_ref_path, fms, sys_p, chat_m):
                # Apply runtime config
                bot.tts_backend = backend
                bot.parler_model_id = parler_id
                bot.parler_voice_desc = desc
                bot.xtts_model_id = xtts_id
                bot.xtts_ref_audio = xtts_ref_path
                bot.frame_ms = int(fms)
                bot.system_prompt = sys_p
                bot.chat_model = chat_m or bot.chat_model

                # Run streaming dialog (TTS + WS) in this call
                final_text = bot.run_dialog_stream(history, user_text, desc, xtts_ref_path)

                # Update chat history
                new_hist = history + [[user_text, final_text]]
                return new_hist, ""

            user_in.submit(
                on_submit,
                inputs=[user_in, chatbot, tts_backend, parler_model, voice_desc, xtts_model, xtts_ref,
                        frame_ms, sys_prompt, chat_model_dd],
                outputs=[chatbot, user_in],
            )

        return demo

    # ---------- WebAudio / JS front-end ----------
    def _audio_player_html(self) -> str:
        """
        Minimal HTML+JS player:
          - Button to connect to ws://<host>/audio-stream (user gesture)
          - AudioContext + AudioWorklet that buffers PCM (float32) frames
          - Resamples to context.sampleRate with simple linear interpolation (okay quality)
        """
        return r"""
<div style="display:flex; gap:12px; align-items:center; margin:8px 0;">
  <button id="connect-audio" style="padding:8px 12px; border-radius:10px;">🔊 Connect Audio</button>
  <span id="audio-status">Disconnected</span>
</div>
<script>
(() => {
  let ws = null;
  let ctx = null;
  let node = null;
  let inputRate = 24000;

  const statusEl = document.getElementById('audio-status');
  const btn = document.getElementById('connect-audio');

  // Inline AudioWorklet as a Blob so we don't need a separate file
  const workletCode = `
  class PCMPlayerProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this.buffer = [];
      this.readIndex = 0;
      this.inputRate = 24000;
      this.targetRate = sampleRate;
      this.port.onmessage = (e) => {
        const msg = e.data;
        if (msg.type === 'rate') {
          this.inputRate = msg.rate || 24000;
        } else if (msg.type === 'pcm') {
          this.buffer.push(msg.data); // Float32Array
        }
      };
    }

    // Simple linear resampler
    _resampleLinear(src, srcRate, dstRate) {
      if (srcRate === dstRate) return src;
      const ratio = srcRate / dstRate;
      const dstLen = Math.floor(src.length / ratio);
      const dst = new Float32Array(dstLen);
      for (let i = 0; i < dstLen; i++) {
        const pos = i * ratio;
        const i0 = Math.floor(pos);
        const i1 = Math.min(i0 + 1, src.length - 1);
        const frac = pos - i0;
        dst[i] = src[i0] * (1 - frac) + src[i1] * frac;
      }
      return dst;
    }

    process(_, outputs) {
      const outL = outputs[0][0];
      const need = outL.length;
      let filled = 0;

      while (filled < need) {
        if (this.buffer.length === 0) {
          // no data: output silence
          for (let k = filled; k < need; k++) outL[k] = 0.0;
          return true;
        }
        const chunk = this.buffer[0];
        const remain = need - filled;

        // resample chunk to context rate if needed
        const r = this._resampleLinear(chunk, this.inputRate, sampleRate);

        const take = Math.min(remain, r.length);
        outL.set(r.subarray(0, take), filled);
        filled += take;

        if (take < r.length) {
          // push back leftover (rare due to frame sizing)
          const leftover = r.subarray(take);
          this.buffer[0] = leftover;
        } else {
          this.buffer.shift();
        }
      }
      return true;
    }
  }
  registerProcessor('pcm-player', PCMPlayerProcessor);
  `;

  async function connect() {
    if (ws) return;
    statusEl.textContent = 'Connecting...';

    if (!ctx) {
      ctx = new (window.AudioContext || window.webkitAudioContext)();
      const blob = new Blob([workletCode], { type: 'text/javascript' });
      const url = URL.createObjectURL(blob);
      await ctx.audioWorklet.addModule(url);
      node = new AudioWorkletNode(ctx, 'pcm-player');
      node.connect(ctx.destination);
    }

    // Build ws URL relative to current host
    const proto = (location.protocol === 'https:') ? 'wss' : 'ws';
    const wsUrl = `${proto}://${location.host}/audio-stream`;
    ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';

    ws.onopen = () => {
      statusEl.textContent = 'Connected';
      if (ctx.state === 'suspended') ctx.resume();
    };
    ws.onclose = () => {
      statusEl.textContent = 'Disconnected';
      ws = null;
    };
    ws.onerror = () => {
      statusEl.textContent = 'Error (see console)';
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data === 'string') {
        // in case server sends control as text
        if (ev.data.startsWith('RATE:')) {
          const rate = parseInt(ev.data.split(':')[1]);
          inputRate = rate || 24000;
          node.port.postMessage({ type: 'rate', rate: inputRate });
        }
        return;
      }
      const buf = ev.data;
      // it could be either the RATE header (text) or raw float32 bytes
      // If binary, assume Float32 PCM
      const f32 = new Float32Array(buf);
      node.port.postMessage({ type: 'pcm', data: f32 }, [f32.buffer]);
    };
  }

  btn.addEventListener('click', () => {
    connect();
  });
})();
</script>
        """

# ------------------------ App wiring (FastAPI + Gradio) ------------------------

hub = WebSocketAudioHub()
bot = MetalTTSChatContinuous(ws_hub=hub)

fastapi_app = FastAPI()

@fastapi_app.websocket("/audio-stream")
async def audio_stream(ws: WebSocket):
    await hub.connect(ws)
    try:
        while True:
            # We don't expect messages from the client; just keep connection open
            await ws.receive_text()
    except WebSocketDisconnect:
        await hub.disconnect(ws)

# Build Gradio UI and mount it at "/"
demo = bot.build_gradio()
fastapi_app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(fastapi_app, host="0.0.0.0", port=port)
