"""Submit real simulated voice events and save independent per-case timings."""
import argparse
import asyncio
import json
from pathlib import Path
from time import monotonic

from aiohttp import ClientSession

from common import TG_BASE, cases


def build_row(key, events, limit):
    stage = {entry["event"]: entry for entry in events}
    submitted = stage["submitted"]["at"]
    stt = stage.get("stt", stage.get("stt_error", {}))
    qwen = stage.get("qwen", stage.get("qwen_error", {}))
    if "crm" in stage:
        completed = stage["crm"]
        outcome = completed["outcome"]
    elif "preview_without_confirm" in stage:
        completed = stage["preview_without_confirm"]
        outcome = "no_note"
    elif "qwen_error" in stage or "stt_error" in stage:
        completed = qwen if "qwen_error" in stage else stt
        outcome = completed["event"]
    elif monotonic()-submitted >= limit:
        completed = {"at": submitted+limit}
        outcome = "timeout"
    else:
        return None
    return {
        "id": key, "outcome": outcome, "received_s": stage.get("voice_received", {}).get("at", submitted)-submitted,
        "transcript": stt.get("text"), "stt_seconds": stt.get("seconds"), "stt_queue_s": stt.get("queue_s"),
        "fields": qwen.get("fields"), "qwen_seconds": qwen.get("seconds"), "qwen_queue_s": qwen.get("queue_s"),
        "qwen_prompt_tokens": qwen.get("prompt_tokens"), "qwen_completion_tokens": qwen.get("completion_tokens"),
        "qwen_prompt_tokens_per_second": qwen.get("prompt_tokens_per_second"),
        "qwen_completion_tokens_per_second": qwen.get("completion_tokens_per_second"),
        "crm_seconds": completed.get("seconds") if "crm" in stage else None,
        "client_id": completed.get("client_id"), "requested_phone": completed.get("requested_phone"),
        "error": completed.get("error"), "elapsed_s": completed["at"]-submitted,
        "events": events,
    }


async def main(args):
    refs = cases()
    selected = args.ids or [key for key in refs if key != "101"]
    assert len(set(selected)) == len(selected) and all(key in refs for key in selected)
    pending = list(selected)
    active = set()
    async with ClientSession() as session:
        async with session.get(f"{TG_BASE}/bench/health") as response:
            assert (await response.json())["bot_polling"]
        with Path(args.output).open("x") as output:
            while pending or active:
                batch = []
                while pending and len(active)+len(batch) < args.parallel and (not args.waves or not active):
                    batch.append(pending.pop(0))
                async def submit(key):
                    async with session.post(f"{TG_BASE}/bench/submit", json={"case":key}) as response:
                        response.raise_for_status()
                    active.add(key)
                if batch:
                    await asyncio.gather(*(submit(key) for key in batch))
                async with session.get(f"{TG_BASE}/bench/events") as response:
                    response.raise_for_status()
                    traces = await response.json()
                for key in sorted(active):
                    if key not in traces:
                        continue
                    row = build_row(key, traces[key], args.deadline)
                    if not row:
                        continue
                    row["admitted_to_crm"] = row["outcome"] == "saved"
                    expected = refs[key]["expected_crm"]
                    row["expected_crm"] = expected
                    row["expected_client_id"] = refs[key]["expected_client_id"]
                    row["crm_ok"] = row["outcome"] == expected and (
                        expected != "saved" or row["client_id"] == row["expected_client_id"]
                    )
                    row["duration_s"] = refs[key]["duration_seconds"]
                    row["condition"] = refs[key]["condition"]
                    print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                    print(f"{key} {row['outcome']} correct={row['crm_ok']} {row['elapsed_s']:.2f}s", flush=True)
                    active.remove(key)
                if active:
                    await asyncio.sleep(0.35)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/output/cases.jsonl")
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--deadline", type=float, default=600)
    parser.add_argument("--waves", action="store_true")
    parser.add_argument("--ids", nargs="+")
    asyncio.run(main(parser.parse_args()))
