"""Local, turn-based speech. Keep audio and conversation state out of the replay cache."""

import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from piper import PiperVoice
from piper.config import PiperConfig
from scipy.signal import resample_poly
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

SYSTEM = (
    "You are Chert, a friendly conversational AI on a live video call. "
    "Speak English. Answer the user directly in one short, natural sentence, "
    "under twenty words. No lists, stage directions, emojis or formatting."
)


class PromptVoice:
    def __init__(self):
        root = Path.home() / "chert-study-inputs/talk"
        path = root / "voice/en_US-lessac-medium.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.voice = PiperVoice(
            config=PiperConfig.from_dict(
                json.loads(Path(str(path) + ".json").read_text())
            ),
            session=ort.InferenceSession(
                str(path), options, providers=["CPUExecutionProvider"]
            ),
        )

    def speak(self, text):
        chunks = [c.audio_float_array for c in self.voice.synthesize(text)]
        if not chunks:
            raise ValueError("Empty voice output")
        data = resample_poly(
            np.concatenate(chunks), 48000, self.voice.config.sample_rate
        )
        return (np.clip(data, -1, 1) * 30000).astype("<i2")


class Conversation(PromptVoice):
    def __init__(self):
        super().__init__()
        root = Path.home() / "chert-study-inputs/talk"
        self.processor = WhisperProcessor.from_pretrained(root / "asr")
        self.asr = WhisperForConditionalGeneration.from_pretrained(
            root / "asr", dtype=torch.float16, device_map="cuda:0"
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(root / "chat")
        self.chat = AutoModelForCausalLM.from_pretrained(
            root / "chat", dtype=torch.bfloat16, device_map="cuda:0"
        ).eval()

    @torch.inference_mode()
    def listen(self, pcm):
        audio = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        features = self.processor(
            audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        ids = self.asr.generate(
            features.input_features.to("cuda", torch.float16),
            attention_mask=features.attention_mask.cuda(),
            max_new_tokens=128,
            do_sample=False,
            num_beams=1,
        )
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    @torch.inference_mode()
    def reply(self, history, text):
        messages = [{"role": "system", "content": SYSTEM}]
        for question, answer in history:
            messages.append({"role": "user", "content": question})
            messages.append({"role": "assistant", "content": answer})
        messages.append({"role": "user", "content": text})
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        out = self.chat.generate(
            **inputs,
            max_new_tokens=56,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        answer = self.tokenizer.decode(
            out[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        answer = " ".join(answer.replace("*", "").split())
        return (
            re.split(r"(?<=[.!?])\s", answer, maxsplit=1)[0]
            or "Could you say that again?"
        )
