"""Benchmark-only entry point around the production aiogram router."""
import asyncio
from contextvars import ContextVar
import ctypes
import json
from dataclasses import asdict
import logging
import os
from pathlib import Path
from time import monotonic

from aiohttp import ClientSession
import httpx
import torch
import whisper
from aiogram import BaseMiddleware, Bot, Dispatcher
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.fsm.storage.memory import MemoryStorage, SimpleEventIsolation

from bot.handlers.note_confirmation_handler import NoteConfirmationHandler
from bot.handlers.note_edit_handler import NoteEditHandler
from bot.handlers.voice_handler import VoiceHandler
from bot.main import build_router
from bot.services.crm_service import CRMError, CRMService
from bot.services.note_extraction_service import NoteExtractionService
from bot.services.speech_to_text_service import SpeechToTextService
from bot.services.telegram_service import TelegramService
from extractor.app.extractor import extract_text_with_metrics
from common import BOT_TOKEN, FIRST_CHAT, TG_BASE, cases


chat = ContextVar("chat")
measurement = ContextVar("extraction_measurement")


class Telemetry:
    def __init__(self, session):
        self.session = session

    async def emit(self, event, at=None, **details):
        async with self.session.post(
            f"{TG_BASE}/bench/telemetry",
            json={"chat_id": chat.get(), "event": event, "at": monotonic() if at is None else at, **details},
        ) as response:
            response.raise_for_status()


class CaseMiddleware(BaseMiddleware):
    def __init__(self, telemetry):
        self.telemetry = telemetry

    async def __call__(self, handler, event, data):
        user_message = event.message or event.callback_query
        if user_message is None or user_message.from_user is None:
            return await handler(event, data)
        local = chat.set(user_message.from_user.id)
        try:
            if event.message:
                await self.telemetry.emit("voice_received")
            return await handler(event, data)
        finally:
            chat.reset(local)


def load_whisper(name):
    filename = "large-v3-turbo.pt" if name == "turbo" else f"{name}.pt"
    weights = Path("/weights") / filename
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model = whisper.Whisper(whisper.ModelDimensions(**checkpoint["dims"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    return model.eval()


class TimedSpeech:
    def __init__(self, speech, telemetry):
        self.speech = speech
        self.telemetry = telemetry
        self.lock = asyncio.Lock()

    async def transcribe(self, audio):
        queued = monotonic()
        async with self.lock:
            started = monotonic()
            try:
                text = await self.speech.transcribe(audio)
            except Exception as error:
                await self.telemetry.emit("stt_error", at=monotonic(), seconds=monotonic()-started,
                                          queue_s=started-queued, error=type(error).__name__)
                raise
            ended = monotonic()
        await self.telemetry.emit("stt", at=ended, seconds=ended-started, queue_s=started-queued, text=text)
        return text


def extract_with_measurement(text):
    fields, metrics = extract_text_with_metrics(text)
    measurement.get().update(asdict(metrics))
    return fields


class TimedExtraction:
    def __init__(self, telemetry):
        self.telemetry = telemetry
        self.extraction = NoteExtractionService(extract_fn=extract_with_measurement)
        self.lock = asyncio.Lock()

    async def extract(self, text):
        queue = monotonic()
        metrics = {}
        local = measurement.set(metrics)
        try:
            async with self.lock:
                start = monotonic()
                try:
                    note = await self.extraction.extract(text)
                except Exception as error:
                    end = monotonic()
                    await self.telemetry.emit("qwen_error", at=end, queue_s=start-queue,
                                              seconds=end-start, error=type(error).__name__)
                    raise
                end = monotonic()
        finally:
            measurement.reset(local)
        await self.telemetry.emit("qwen", at=end, seconds=end-start, queue_s=start-queue,
                                  fields=note.to_dict(), can_send=note.can_be_sent_to_crm, **metrics)
        return note


class RecordingTransport(httpx.AsyncBaseTransport):
    response_details = ContextVar("crm_response")

    async def handle_async_request(self, request):
        async with httpx.AsyncHTTPTransport() as transport:
            response = await transport.handle_async_request(request)
            await response.aread()
            payload = response.json()
            self.response_details.get().update(
                at=monotonic(), client_id=payload.get("client_id"),
                requested_phone=json.loads(request.content)["client_phone"],
            )
            return response


class TimedCRM(CRMService):
    def __init__(self, telemetry):
        self.telemetry = telemetry
        super().__init__(transport=RecordingTransport())

    async def create_note(self, note, *, user_phone=None):
        observed = {}
        local = RecordingTransport.response_details.set(observed)
        started = monotonic()
        result = "saved"
        try:
            await super().create_note(note, user_phone=user_phone)
        except CRMError as error:
            result = error.code
            raise
        except Exception as error:
            result = type(error).__name__
            raise
        finally:
            ended = observed.pop("at", monotonic())
            await self.telemetry.emit("crm", at=ended, seconds=ended-started, outcome=result, **observed)
            RecordingTransport.response_details.reset(local)


async def main(load_model=load_whisper):
    logging.basicConfig(level=logging.WARNING)
    torch.set_num_threads(int(os.environ["STT_THREADS"]))
    torch.set_num_interop_threads(1)
    name = os.environ["WHISPER_MODEL"]
    start = monotonic()
    model = load_model(name)
    print(f"STT_LOADED {name} {monotonic()-start:.3f}", flush=True)
    session = AiohttpSession(api=TelegramAPIServer.from_base(TG_BASE))
    bot = Bot(token=BOT_TOKEN, session=session)
    async with ClientSession() as tracer:
        telemetry = Telemetry(tracer)
        dispatcher = Dispatcher(storage=MemoryStorage(), events_isolation=SimpleEventIsolation())
        dispatcher.update.outer_middleware(CaseMiddleware(telemetry))
        telegram = TelegramService(bot)
        speech = TimedSpeech(SpeechToTextService(model_name=name, model=model), telemetry)
        extractor = TimedExtraction(telemetry)
        bindings = {FIRST_CHAT + int(key): "79991234567" for key in cases()}
        dispatcher.include_router(build_router(
            telegram, VoiceHandler(telegram, speech, extractor),
            NoteConfirmationHandler(telegram, TimedCRM(telemetry), bindings),
            NoteEditHandler(telegram), bindings,
        ))
        try:
            await dispatcher.start_polling(bot, polling_timeout=3)
        finally:
            await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
