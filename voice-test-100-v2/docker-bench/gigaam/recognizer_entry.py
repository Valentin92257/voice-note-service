"""Run the Docker benchmark bot with GigaAM as its speech recognizer."""
import asyncio
import os

import gigaam
from gigaam.onnx_utils import infer_onnx, load_onnx
from hydra.utils import instantiate
import torch

import bot_entry


MODEL = "v4_rnnt"
ASSETS = "/gigaam-onnx"
SAMPLE_RATE = 16000
LONG_FORM_SECONDS = 30


class GigaAMRecognizer:
    def __init__(self, _name):
        threads = int(os.environ["STT_THREADS"])
        self.head = os.environ.get("GIGAAM_HEAD", "e2e")
        settings = {"provider": "CPUExecutionProvider", "num_threads": threads}
        self.sessions, self.config = load_onnx(ASSETS, MODEL, **settings)
        self.vad = load_onnx(ASSETS, "vad", **settings)
        self.preprocessor = instantiate(self.config.preprocessor)

    @torch.inference_mode()
    def decode(self, audio_path):
        waveform = gigaam.load_audio(audio_path)
        long_form = len(waveform) > LONG_FORM_SECONDS * SAMPLE_RATE
        data = [audio_path] if long_form else [waveform]
        outputs = infer_onnx(
            data, self.config, self.sessions, preprocessor=self.preprocessor,
            vad=self.vad if long_form else None, language="ru", batch_size=4,
            progress=False,
        )
        return {head: entries[0] for head, entries in outputs.items()}

    def transcribe(self, audio_path):
        return {"text": self.decode(audio_path)[self.head]}


if __name__ == "__main__":
    asyncio.run(bot_entry.main(GigaAMRecognizer))
