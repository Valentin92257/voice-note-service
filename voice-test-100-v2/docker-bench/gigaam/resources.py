"""Measure CPU and RAM profiles for GigaAM raw + Qwen3-8B on the CRM lab."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from report import read_jsonl
from run_matrix import DATASET, Plan, prepare_long, run


RESULTS = DATASET / "results" / "docker-gigaam-resources"
CPU_SPLITS = {4: (2, 2), 6: (2, 4), 8: (4, 4)}
RAM_SPLITS = {8: (2560, 5376), 10: (3584, 6400), 12: (4608, 7424), 14: (6144, 7936)}
PROFILES = [(8, 14), (8, 10), (6, 12), (6, 10), (4, 10), (6, 8), (4, 8)]
# Two identical waves of six. Each wave includes a long recording.
SCREEN_IDS = "001 002 026 068 091 094 006 017 052 069 098 100".split()


def configured_plan(cpu, ram, *, full):
    stt_cpu, qwen_cpu = CPU_SPLITS[cpu]
    stt_mib, qwen_mib = RAM_SPLITS[ram]
    kind = "full" if full else "screen"
    return Plan(f"{kind}-{cpu}cpu-{ram}g", "gigaam-v4-rnnt-raw", "8", stt_cpu, qwen_cpu,
                stt_mib, qwen_mib, [] if full else SCREEN_IDS, 3 if full else 6, not full)


def run_and_read(plan, models, onnx, extra, progress, image):
    run(plan, models, extra, RESULTS, progress, compose_override=HERE / "compose.yaml",
        extra_env={"GIGAAM_IMAGE": image, "GIGAAM_ONNX_DIR": str(onnx), "GIGAAM_HEAD": "raw"})
    folder = RESULTS / plan.name
    result = json.loads((folder / "run.json").read_text())
    if result["error"]:
        engine = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                                capture_output=True, timeout=15)
        if engine.returncode:
            raise RuntimeError(f"Docker became unavailable during {plan.name}; stopping the matrix")
    return result, read_jsonl(folder / "cases.jsonl")


def passed(result, rows, expected_rows):
    if result["error"] or len(rows) != expected_rows:
        return False
    positives = [r for r in rows if r["expected_crm"] == "saved"]
    timely = sum(r["crm_ok"] and r["elapsed_s"] <= 300 for r in positives)
    wrong_writes = any(r["outcome"] == "saved" and not r["crm_ok"] for r in rows)
    return bool(positives) and timely * 5 >= len(positives) * 4 and not wrong_writes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--image", default="voice-capacity-gigaam-v4:e9bbf2e")
    args = parser.parse_args()
    models, onnx = args.models.resolve(), args.onnx.resolve()
    for path in (onnx / "v4_rnnt.yaml", onnx / "vad.yaml", models / "qwen" / "Qwen3-8B-Q4_K_M.gguf"):
        if not path.is_file():
            parser.error(f"Missing model: {path}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    extra = models.parent / "extra"
    prepare_long(extra)
    host = subprocess.check_output(
        ["docker", "info", "--format", "{{.OSType}} {{.Architecture}} CPUs={{.NCPU}} memory_bytes={{.MemTotal}}"],
        text=True,
    )
    (RESULTS / "host.txt").write_text(host)
    if int(host.split("memory_bytes=")[1]) < 13 * 1024**3:
        parser.error("The reference profile needs Docker Desktop configured for 14 GiB")

    def measure(profile, *, full):
        return run_and_read(configured_plan(*profile, full=full), models, onnx, extra, progress, args.image)

    eligible = []
    full_profiles = []
    selected = None
    with (RESULTS / "progress.log").open("a") as progress:
        for profile in PROFILES:
            result, rows = measure(profile, full=False)
            if profile != (8, 14) and passed(result, rows, len(SCREEN_IDS)):
                eligible.append(profile)
        ordered = sorted(eligible, key=lambda profile: (profile[1], profile[0]))
        for profile in ordered:
            full_profiles.append(profile)
            result, rows = measure(profile, full=True)
            if passed(result, rows, 100):
                selected = profile
                break
        for comparison in ((6, 10), (8, 10), (6, 12)):
            if comparison in eligible and comparison not in full_profiles:
                full_profiles.append(comparison)
                measure(comparison, full=True)
                break
    (RESULTS / "selection.json").write_text(json.dumps({
        "screen_order": PROFILES, "eligible": ordered, "full_profiles": full_profiles,
        "lowest_passing_full_profile": selected,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
