"""Run the GigaAM comparison with its own results and the existing Telegram/CRM lab."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_matrix import DATASET, Plan, prepare_long, run


PLANS = (
    Plan("smoke-gigaam-v4-rnnt-q8-8cpu-14g", "gigaam-v4-rnnt", "8", 4, 4, 6144, 7936,
         ["002", "004", "066", "091", "094", "098"], 3, False),
    Plan("full-gigaam-v4-rnnt-q8-8cpu-14g", "gigaam-v4-rnnt", "8", 4, 4, 6144, 7936,
         [], 3, False, long_probe=True),
)
QWEN_WEIGHTS = {
    "0.6": "Qwen3-0.6B-Q8_0.gguf",
    "4": "Qwen3-4B-Q4_K_M.gguf",
    "8": "Qwen3-8B-Q4_K_M.gguf",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--image", default="voice-capacity-gigaam-v4:e9bbf2e")
    parser.add_argument("--results", type=Path, default=DATASET/"results"/"docker-gigaam-v4")
    parser.add_argument("--only", choices=("smoke", "full"))
    parser.add_argument("--head", choices=("e2e", "raw"), default="e2e")
    parser.add_argument("--qwen", choices=tuple(QWEN_WEIGHTS), nargs="+", default=["8"])
    parser.add_argument("--skip-long-probe", action="store_true")
    args = parser.parse_args()
    results = args.results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    models = args.models.resolve()
    onnx = args.onnx.resolve()
    for path in (onnx/"v4_rnnt.yaml", onnx/"vad.yaml",
                 *(models/"qwen"/QWEN_WEIGHTS[size] for size in args.qwen)):
        if not path.is_file():
            parser.error(f"Missing model artifact: {path}")
    extra = models.parent/"extra"
    prepare_long(extra)
    info = subprocess.check_output(
        ["docker", "info", "--format", "{{.OSType}} {{.Architecture}} CPUs={{.NCPU}} memory_bytes={{.MemTotal}}"],
        text=True,
    )
    (results/"host.txt").write_text(info)
    if int(info.split("memory_bytes=")[1]) < 13 * 1024**3:
        parser.error("The comparison profile needs Docker Desktop configured for 14 GiB")
    with (results/"progress.log").open("a") as progress:
        for size in dict.fromkeys(args.qwen):
            for base in PLANS:
                if args.only and not base.name.startswith(args.only + "-"):
                    continue
                head_suffix = "-raw" if args.head == "raw" else ""
                plan = replace(base, name=base.name.replace("-q8", f"{head_suffix}-q{size}", 1),
                               whisper=f"gigaam-v4-rnnt{head_suffix}", qwen=size,
                               long_probe=base.long_probe and size == "8" and not args.skip_long_probe)
                run(plan, models, extra, results, progress, compose_override=HERE/"compose.yaml",
                    extra_env={"GIGAAM_IMAGE": args.image, "GIGAAM_ONNX_DIR": str(onnx),
                               "GIGAAM_HEAD": args.head, "QWEN_FILE": QWEN_WEIGHTS[size]})
                metadata = json.loads((results/plan.name/"run.json").read_text())
                if metadata["error"]:
                    raise SystemExit(f"{plan.name} failed: {metadata['error']}")
                if plan.ids:
                    rows = [json.loads(line) for line in (results/plan.name/"cases.jsonl").read_text().splitlines()]
                    if len(rows) != len(plan.ids) or any(row["transcript"] is None for row in rows):
                        raise SystemExit("GigaAM failed to transcribe a smoke-test recording")


if __name__ == "__main__":
    main()
