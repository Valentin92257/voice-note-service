"""Run the repository's speech, extraction and CRM services on the local test set."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import secrets
import sys
from time import perf_counter

import httpx

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT.parent))

from bot.services.crm_service import CRMError, CRMService
from bot.services.note_extraction_service import NoteExtractionService
from bot.services.speech_to_text_service import SpeechToTextService
from mock_crm.app import create_app


async def evaluate(rows, output, speech, extraction):
    key, password = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    fixtures = json.loads((KIT / "fixtures.json").read_text(encoding="utf-8"))
    app = create_app(api_key=key, view_password=password, fixtures=fixtures)
    transport = httpx.ASGITransport(app=app)
    # The injected transport routes every CRM request directly to the local app.
    crm = CRMService("http://mock-crm:8000/client/add-note", key, transport=transport)

    async with httpx.AsyncClient(transport=transport, base_url="http://mock-crm:8000") as viewer:
        for case in rows:
            result = {"id": case["id"], "audio": case["audio"]}
            started = perf_counter()
            stage = "stt"
            try:
                result["transcript"] = await speech.transcribe((KIT / case["audio"]).read_bytes())
                stage = "extraction"
                note = await extraction.extract(result["transcript"])
                result["fields"] = note.to_dict()
                result["crm"] = "missing_required_fields"
                if note.can_be_sent_to_crm:
                    stage = "crm"
                    try:
                        await crm.create_note(note, user_phone="79991234567")
                    except CRMError as exc:
                        result["crm"] = exc.code
                    else:
                        result["crm"] = "saved"
                        result["seconds_to_crm"] = round(perf_counter() - started, 3)
                        response = await viewer.get("/api/notes", auth=("viewer", password))
                        response.raise_for_status()
                        result["client_id"] = response.json()["notes"][-1]["client_id"]
                expected = case["expected_crm"]
                result["crm_ok"] = (
                    result["crm"] == "missing_required_fields" if expected == "no_note" else
                    result["crm"] == expected and result.get("client_id") == case["expected_client_id"]
                )
            except Exception as exc:
                result["error"] = {"stage": stage, "type": type(exc).__name__, "detail": str(exc)}
                result["crm_ok"] = False
            result["elapsed_seconds"] = round(perf_counter() - started, 3)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            status = result.get("crm", result.get("error", {}).get("stage"))
            print(f'{case["id"]}: {status} ({result["elapsed_seconds"]:.1f} s)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("WHISPER_MODEL", "large"))
    parser.add_argument("--id", nargs="+", help="case IDs, for example 001 091 098")
    parser.add_argument("--output", type=Path, required=True, help="new JSONL result file")
    args = parser.parse_args()
    rows = [json.loads(line) for line in (KIT / "references.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.id:
        requested = set(args.id)
        unknown = requested - {row["id"] for row in rows}
        if unknown:
            parser.error(f"unknown IDs: {', '.join(sorted(unknown))}")
        rows = [row for row in rows if row["id"] in requested]
    with args.output.open("x", encoding="utf-8") as output:
        asyncio.run(evaluate(rows, output, SpeechToTextService(args.model), NoteExtractionService()))


if __name__ == "__main__":
    main()
