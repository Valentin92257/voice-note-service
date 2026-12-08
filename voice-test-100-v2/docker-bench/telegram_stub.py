"""Minimal local Telegram Bot API; delivers real aiogram voice and callback updates."""
import asyncio
from collections import deque
import json
from pathlib import Path
from time import monotonic, time

from aiohttp import web

from common import BOT_USER, DATASET, FIRST_CHAT, cases


class Telegram:
    def __init__(self):
        self.rows = cases()
        self.updates = deque()
        self.changed = asyncio.Event()
        self.events = {}
        self.messages = {}
        self.chat_case = {}
        self.confirmed = set()
        self.next_update = 100
        self.next_message = 1000

    def event(self, key, event, **fields):
        self.events.setdefault(key, []).append({"event": event, "at": monotonic(), **fields})

    def enqueue(self, **payload):
        self.updates.append({"update_id": self.next_update, **payload})
        self.next_update += 1
        self.changed.set()

    async def submit(self, request):
        key = (await request.json())["case"]
        row = self.rows[key]
        chat_id = FIRST_CHAT + int(key)
        if key in self.events:
            raise web.HTTPConflict()
        self.chat_case[chat_id] = key
        user = {"id": chat_id, "is_bot": False, "first_name": "Synthetic agent"}
        chat = {"id": chat_id, "type": "private", "first_name": user["first_name"]}
        audio = DATASET / row["audio"]
        self.event(key, "submitted")
        self.enqueue(message={
            "message_id": self.next_message,
            "date": int(time()),
            "chat": chat,
            "from": user,
            "voice": {
                "file_id": key, "file_unique_id": key, "duration": int(row["duration_seconds"]),
                "mime_type": "audio/ogg", "file_size": audio.stat().st_size,
            },
        })
        self.next_message += 1
        return web.json_response({"case": key})

    async def telemetry(self, request):
        body = await request.json()
        key = self.chat_case[body.pop("chat_id")]
        event = body.pop("event")
        self.events[key].append({"event": event, **body})
        return web.json_response({"ok": True})

    async def get_events(self, request):
        return web.json_response(self.events)

    async def fetch_file(self, request):
        name = request.match_info["name"]
        row = self.rows.get(Path(name).stem)
        if row is None or Path(row["audio"]).name != Path(name).name:
            raise web.HTTPNotFound()
        return web.FileResponse(DATASET / row["audio"])

    async def api(self, request):
        method = request.match_info["method"].lower()
        data = await request.post()
        if method == "getme":
            result = BOT_USER
            self.ready = True
        elif method in {"deletewebhook", "answercallbackquery", "deletemessage", "sendchataction"}:
            result = True
        elif method == "getupdates":
            offset = int(data.get("offset", "0"))
            while self.updates and self.updates[0]["update_id"] < offset:
                self.updates.popleft()
            if not self.updates:
                self.changed.clear()
                try:
                    await asyncio.wait_for(self.changed.wait(), 2)
                except TimeoutError:
                    pass
            result = list(self.updates)[:100]
        elif method == "getfile":
            key = str(data["file_id"])
            file = DATASET / self.rows[key]["audio"]
            result = {"file_id": key, "file_unique_id": key, "file_path": file.name, "file_size": file.stat().st_size}
            self.event(key, "get_file")
        elif method in {"sendmessage", "editmessagetext", "editmessagereplymarkup"}:
            result = self.message(method, data)
        else:
            print(f"Unsupported Telegram method {method}", flush=True)
            return web.json_response({"ok": False, "error_code": 404, "description": "Unsupported method"}, status=404)
        return web.json_response({"ok": True, "result": result})

    def message(self, method, data):
        chat_id = int(data["chat_id"])
        key = self.chat_case[chat_id]
        if method == "sendmessage":
            message_id = self.next_message
            self.next_message += 1
        else:
            message_id = int(data["message_id"])
        prior = self.messages.get(message_id, {})
        text = str(data.get("text", prior.get("text", "")))
        result = {
            "message_id": message_id, "date": int(time()), "chat": {"id": chat_id, "type": "private"},
            "from": BOT_USER, "text": text,
        }
        markup = json.loads(data["reply_markup"]) if data.get("reply_markup") else {}
        self.messages[message_id] = result
        if markup.get("inline_keyboard"):
            result["reply_markup"] = markup
        buttons = [button.get("callback_data", "") for row in markup.get("inline_keyboard", []) for button in row]
        confirm = next((button for button in buttons if button.startswith("note:confirm:")), None)
        if confirm and key not in self.confirmed:
            self.confirmed.add(key)
            self.event(key, "preview")
            self.enqueue(callback_query={
                "id": f"confirm-{key}", "from": {"id": chat_id, "is_bot": False, "first_name": "Synthetic agent"},
                "chat_instance": str(chat_id), "message": result, "data": confirm,
            })
            self.event(key, "confirmed")
        elif not confirm and any(button.startswith("note:edit:") for button in buttons) and key not in self.confirmed:
            self.event(key, "preview_without_confirm")
        return result

    async def health(self, _request):
        return web.json_response({"bot_polling": getattr(self, "ready", False)})


if __name__ == "__main__":
    stub = Telegram()
    app = web.Application()
    app.router.add_post("/bench/submit", stub.submit)
    app.router.add_post("/bench/telemetry", stub.telemetry)
    app.router.add_get("/bench/events", stub.get_events)
    app.router.add_get("/bench/health", stub.health)
    app.router.add_get("/file/bot{token}/{name}", stub.fetch_file)
    app.router.add_post("/bot{token}/{method}", stub.api)
    web.run_app(app, host="0.0.0.0", port=8081, access_log=None)
