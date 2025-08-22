#!/usr/bin/env python3
import os, re, time, queue, threading
from typing import List, Optional, Tuple, Generator

import numpy as np
import torch
import soundfile as sf
import gradio as gr

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration
from dotenv import load_dotenv


# Coqui TTS (XTTS v2)
try:
    from TTS.api import TTS as CoquiTTS
except Exception:
    CoquiTTS = None

# OpenAI-compatible client (OpenAI or OpenRouter)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None


SENTENCE_END = re.compile(r'([.!?…]+[\)"\]]?\s+)|(\n{2,})')


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class MetalTTSChatbot:
    """
    Streaming chatbot with two TTS backends:
      - Parler-TTS: fast, controllable via description (great on Metal).
      - XTTS v2: optional voice cloning from a short reference audio (wav/mp3).
    Streams text tokens and speaks as sentences complete.
    """

    def __init__(
        self,
        tts_backend: str = "parler",  # "parler" | "xtts"
        parler_model_id: str = "parler-tts/parler-tts-mini-v1",
        parler_voice_desc: str = (
            "A clear female voice with a neutral American accent, calm and friendly tone, "
            "moderate speaking speed and pitch, studio-quality recording with very low background noise."
        ),
        xtts_model_id: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        xtts_ref_audio: Optional[str] = None,  # path to a short reference wav/mp3 for cloning
        chat_model: Optional[str] = None,
        system_prompt: str = "You are a helpful, concise assistant.",
        chunk_ms: int = 1400,   # when chunking synthesized audio for finer-grained streaming
    ):
        load_dotenv() # load environment variables from .env file
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.device = get_device()

        # Chat backend
        self.chat_model = chat_model or os.getenv("CHAT_MODEL") or (
            "openrouter/auto" if os.getenv("OPENAI_BASE_URL", "").startswith("https://openrouter.ai") else "gpt-4o-mini"
        )
        self.system_prompt = system_prompt
        self.client = None
        self._init_chat_client()

        # TTS settings / lazy-loaded models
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

        self.chunk_ms = chunk_ms

    # -------- Chat client ----------
    def _init_chat_client(self):
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")  # OpenRouter/OpenAI compatible
        if OpenAI and api_key:
            self.client = OpenAI(api_key=api_key, base_url=base_url)

    # -------- TTS loaders ----------
    def _ensure_parler(self):
        if self._parler_model is not None:
            return
        snapshot_download(repo_id=self.parler_model_id, resume_download=True)
        self._parler_model = ParlerTTSForConditionalGeneration.from_pretrained(self.parler_model_id).to(self.device)
        self._parler_tok = AutoTokenizer.from_pretrained(self.parler_model_id)
        self._parler_sr = getattr(self._parler_model.config, "sampling_rate", 24000)

    def _ensure_xtts(self):
        if self._xtts is not None:
            return
        if CoquiTTS is None:
            raise RuntimeError("Coqui TTS not installed. Run: pip install TTS")
        # Coqui handles device internally (use mps if available)
        dev = "mps" if self.device == "mps" else ("cuda" if self.device == "cuda" else "cpu")
        self._xtts = CoquiTTS(self.xtts_model_id, gpu=dev != "cpu")
        # xtts default rate is 24000
        self._xtts_sr = 24000

    # -------- Chat streaming (tokens) ----------
    def stream_chat(self, history: List[Tuple[str, str]], user_msg: str) -> Generator[str, None, None]:
        """
        Yields assistant text chunks as they arrive (OpenAI-compatible API).
        Falls back to a single-shot echo if no client is configured.
        """
        if self.client is None:
            yield f"(local echo) {user_msg}"
            return

        messages = [{"role": "system", "content": self.system_prompt}]
        for u, a in history:
            if u:
                messages.append({"role": "user", "content": u})
            if a:
                messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": user_msg})

        try:
            with self.client.chat.completions.stream(
                model=self.chat_model,
                messages=messages,
                temperature=0.7,
            ) as stream:
                for event in stream:
                    if event.type == "token":
                        yield event.token
                    elif event.type == "message":
                        # final completion is available in event.message (not needed here)
                        pass
        except Exception as e:
            yield f"\n(chat backend error: {e})"

    # -------- TTS synthesizers ----------
    @torch.inference_mode()
    def _parler_tts(self, text: str, desc: Optional[str]) -> Tuple[int, np.ndarray]:
        self._ensure_parler()
        d = (desc or self.parler_voice_desc).strip()
        prompt = text.strip()
        input_ids = self._parler_tok(d, return_tensors="pt").input_ids.to(self.device)
        prompt_ids = self._parler_tok(prompt, return_tensors="pt").input_ids.to(self.device)
        wav = self._parler_model.generate(input_ids=input_ids, prompt_input_ids=prompt_ids, do_sample=True)
        audio = wav.detach().cpu().numpy().squeeze().astype(np.float32)
        return self._parler_sr, audio

    def _xtts_tts(self, text: str, ref_audio: Optional[str]) -> Tuple[int, np.ndarray]:
        self._ensure_xtts()
        speaker_wav = ref_audio or self.xtts_ref_audio
        if not speaker_wav or not os.path.exists(speaker_wav):
            # fall back to default multilingual voice if no ref provided
            audio = self._xtts.tts(text=text, language="en")
        else:
            audio = self._xtts.tts(text=text, speaker_wav=speaker_wav, language="en")
        audio = np.asarray(audio, dtype=np.float32)
        return self._xtts_sr, audio

    def synthesize(self, text: str, desc: Optional[str], ref_audio: Optional[str]) -> Tuple[int, np.ndarray]:
        if self.tts_backend == "xtts":
            return self._xtts_tts(text, ref_audio)
        # default
        return self._parler_tts(text, desc)

    # -------- Helpers ----------
    @staticmethod
    def split_on_sentences(buffer: str) -> Tuple[List[str], str]:
        """
        Returns (complete_sentences, remainder)
        """
        out, last = [], 0
        for m in SENTENCE_END.finditer(buffer + " "):
            end = m.end()
            sent = buffer[last:end].strip()
            if sent:
                out.append(sent)
            last = end
        remainder = buffer[last:].strip()
        return out, remainder

    def chunk_audio(self, audio: np.ndarray, sr: int) -> List[np.ndarray]:
        if self.chunk_ms <= 0:
            return [audio]
        chunk_samples = max(1, int(sr * self.chunk_ms / 1000.0))
        return [audio[i:i+chunk_samples] for i in range(0, len(audio), chunk_samples)]

    # -------- Gradio UI (streaming) ----------
    def gradio_ui(self):
        bot = self

        with gr.Blocks(title="Metal TTS Chatbot (Streaming)") as demo:
            gr.Markdown("## Metal TTS Chatbot (Streaming)\n"
                        "Streams text tokens and **speaks sentence-by-sentence** with Parler-TTS or cloned voice (XTTS v2).")

            with gr.Row():
                chatbot = gr.Chatbot(type="messages", label="Chat")
            with gr.Row():
                user_in = gr.Textbox(label="Your message", placeholder="Ask me anything…", scale=4)

            with gr.Accordion("TTS Settings", open=False):
                tts_backend = gr.Radio(choices=["parler", "xtts"], value=self.tts_backend, label="TTS backend")
                parler_model = gr.Dropdown(
                    choices=[
                        "parler-tts/parler-tts-mini-v1",
                        "parler-tts/parler-tts-mini-jenny-30H",
                    ],
                    value=self.parler_model_id,
                    label="Parler model",
                )
                voice_desc = gr.Textbox(
                    label="Parler voice description",
                    value=self.parler_voice_desc,
                )
                xtts_model = gr.Dropdown(
                    choices=[
                        "tts_models/multilingual/multi-dataset/xtts_v2",
                    ],
                    value=self.xtts_model_id,
                    label="XTTS model (voice cloning)",
                )
                xtts_ref = gr.Audio(
                    label="Reference voice (short sample for cloning, WAV/MP3)",
                    type="filepath",
                    sources=["upload", "microphone"]
                )
                stream_audio = gr.Checkbox(value=True, label="Stream audio sentence-by-sentence")

            with gr.Accordion("Chat Settings", open=False):
                sys_prompt = gr.Textbox(label="System prompt", value=self.system_prompt)
                chat_model_dd = gr.Textbox(label="Chat model (OpenRouter/OpenAI id)", value=self.chat_model)

            audio_out = gr.Audio(label="Assistant voice (streamed)", streaming=True, autoplay=True, interactive=False, type="filepath")

            # --- streaming handler as generator ---
            def handle_submit(user_text, chat_state, backend, parler_id, desc, xtts_id, xtts_ref_file, do_stream, sys_p, chat_m):
                # Update runtime config from UI
                bot.tts_backend = backend
                bot.parler_model_id = parler_id
                bot.parler_voice_desc = desc
                bot.xtts_model_id = xtts_id
                bot.xtts_ref_audio = xtts_ref_file
                bot.system_prompt = sys_p
                bot.chat_model = chat_m or bot.chat_model

                # placeholders for yielding
                running_reply = ""
                chat_state = chat_state + [[user_text, ""]]

                # Thread-safe queue to send audio file paths (we write rolling temp files)
                audio_paths_q: "queue.Queue[str]" = queue.Queue()

                # Worker to synth sentences to audio chunks and enqueue rolling wav files
                def tts_worker():
                    sentence_buffer = ""
                    for token in bot.stream_chat(history=chat_state[:-1], user_msg=user_text):
                        # Stream text to UI
                        nonlocal running_reply
                        running_reply += token
                        # sentence segmentation
                        if do_stream:
                            complete, remainder = bot.split_on_sentences(running_reply)
                            # keep last unfinished in running buffer
                            if complete:
                                # keep the very last as remainder; synth others
                                sentence_to_keep = remainder
                                sentences_to_say = complete[:-1] if remainder else complete
                            else:
                                sentence_to_keep = running_reply
                                sentences_to_say = []
                            # Synthesize any complete sentences
                            for sent in sentences_to_say:
                                try:
                                    sr, audio = bot.synthesize(sent, desc, xtts_ref_file)
                                    # write rolling temp file
                                    ts = int(time.time() * 1000)
                                    path = f"stream_{ts}.wav"
                                    sf.write(path, audio, sr)
                                    audio_paths_q.put(path)
                                except Exception as e:
                                    # ignore TTS errors per-sentence; append note
                                    running_reply += f"\n(TTS error: {e})"
                            running_reply = sentence_to_keep  # keep remainder for next tokens
                        yield None  # allow UI to update message text fast

                    # After stream ends, synthesize remainder if any
                    rem = running_reply.strip()
                    if rem:
                        try:
                            sr, audio = bot.synthesize(rem, desc, xtts_ref_file)
                            ts = int(time.time() * 1000)
                            path = f"stream_{ts}.wav"
                            sf.write(path, audio, sr)
                            audio_paths_q.put(path)
                        except Exception as e:
                            pass
                    # signal done
                    audio_paths_q.put("__DONE__")

                # Launch the streaming TTS/text thread
                t = threading.Thread(target=lambda: [x for x in tts_worker()], daemon=True)
                t.start()

                # Now yield UI updates: update chatbot text progressively + swap audio as paths arrive
                displayed_text = ""
                collected_text = ""
                audio_path_current = None

                # While the worker is running, poll the queue and update components
                while True:
                    try:
                        item = audio_paths_q.get(timeout=0.05)
                    except queue.Empty:
                        # Update the displayed text from running_reply best-effort
                        # (We can’t easily read it from the thread; instead, show the collected text from streaming)
                        # For a cleaner UX, we just skip intermediate text updates here
                        # and wait for audio chunks. If desired, you can wire a shared var.
                        pass
                    else:
                        if item == "__DONE__":
                            break
                        # Set audio to the latest chunk (autoplay on)
                        audio_path_current = item
                        # Update chat bubble text to include everything we’ve spoken so far
                        # Load text attempted: we can’t read thread-local 'running_reply' easily,
                        # so after finish we’ll fill the final text. During streaming we keep prior text.
                        chat_state[-1][1] = (chat_state[-1][1] or "")  # no-op; visual keeps last
                        yield chat_state, audio_path_current, gr.update(value="")
                # Final pass: get full text using a non-stream call (best effort) for pretty chat history
                # If the API supports retrieving the final content, we could store it in stream_chat.
                # Here, do a one-shot completion to reconstruct (optional); or just use the spoken text.
                # Simpler: join history + user_text one-shot (not streaming) to fetch final message:
                final_answer = ""
                if bot.client is None:
                    final_answer = f"(local echo) {user_text}"
                else:
                    try:
                        msgs = [{"role": "system", "content": bot.system_prompt}]
                        for u, a in chat_state[:-1]:
                            if u:
                                msgs.append({"role": "user", "content": u})
                            if a:
                                msgs.append({"role": "assistant", "content": a})
                        msgs.append({"role": "user", "content": user_text})
                        resp = bot.client.chat.completions.create(
                            model=bot.chat_model, messages=msgs, temperature=0.7
                        )
                        final_answer = resp.choices[0].message.content.strip()
                    except Exception as e:
                        final_answer = "(finalization error; see streamed audio)"

                chat_state[-1][1] = final_answer
                return chat_state, audio_path_current, gr.update(value="")

            user_in.submit(
                handle_submit,
                inputs=[user_in, chatbot, tts_backend, parler_model, voice_desc, xtts_model, xtts_ref,
                        stream_audio, sys_prompt, chat_model_dd],
                outputs=[chatbot, audio_out, user_in],
            )

        return demo


if __name__ == "__main__":
    app = MetalTTSChatbot()
    app.gradio_ui().launch()
