"""Run one isolated Docker project at a time and persist each case as it finishes."""
import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
from threading import Event, Thread
from time import monotonic, sleep, time

BENCH = Path(__file__).resolve().parent
DATASET = BENCH.parent
REPO = DATASET.parent
RESULTS = DATASET / "results" / "docker-cpu"
POLL = "from urllib.request import urlopen; import json; "
CHECKS = {
    "telegram": POLL+'assert json.load(urlopen("http://localhost:8081/bench/health",timeout=2)) is not None',
    "bot": POLL+'assert json.load(urlopen("http://localhost:8081/bench/health",timeout=2))["bot_polling"]',
    "llama": POLL+'assert json.load(urlopen("http://llama:8080/health",timeout=2))["status"]=="ok"',
    "mock-crm": POLL+'assert json.load(urlopen("http://mock-crm:8000/health",timeout=2)) is not None',
}
PROJECT = "voice-v2-cpu"
SENTINELS = ("telegram", "mock-crm", "bot", "llama")
SHORT = "001 002 003 004 011 016 025 026 051 052".split()


@dataclass
class Plan:
    name: str
    whisper: str
    qwen: str
    stt_cpu: int
    qwen_cpu: int
    stt_mib: int
    qwen_mib: int
    ids: list[str]
    parallel: int
    waves: bool
    long_probe: bool = False


def full(w, q, long_probe=False):
    splits = {("small", "8"): (3072, 11008), ("turbo", "8"): (6144, 7936)}
    stt_mib, qwen_mib = splits.get((w, q), (8192, 5888))
    return Plan(f"full-{w}-q{q}-8cpu-14g", w, q, 4, 4, stt_mib, qwen_mib, [], 3, False, long_probe)


def capacity(w, q, cpu, ram, long_probe=False):
    sizes = {14: (8192, 5888), 12: (6144, 5888), 8: (3072, 4864)}
    stt, qwen = sizes[ram]
    if (w, q) == ("small", "8") and ram >= 12:
        stt, qwen = 3072, ram*1024-3072-256
    return Plan(f"burst-{w}-q{q}-{cpu}cpu-{ram}g", w, q, cpu//2, cpu//2, stt, qwen, SHORT, 5, True, long_probe)


PLANS = [
    full("small","4"), capacity("small","4",4,8), capacity("small","4",8,14),
    full("turbo","4"), capacity("turbo","4",8,14,True), capacity("turbo","4",6,14),
    capacity("turbo","4",8,12), capacity("turbo","4",4,8),
    full("large-v3","8"), capacity("large-v3","8",8,14,True),
    capacity("large-v3","8",6,14), capacity("large-v3","8",8,12), capacity("large-v3","8",4,8),
    full("large-v3","4"),
    full("small","8"), capacity("small","8",8,14), capacity("small","8",6,12),
    full("turbo","8",True),
]


def prepare_long(extra):
    extra.mkdir(exist_ok=True)
    if (extra/"case.json").is_file() and (extra/"101.ogg").is_file():
        return
    refs=[json.loads(line) for line in (DATASET/"references.jsonl").read_text().splitlines()]
    case=next(row.copy() for row in refs if row["id"]=="069")
    audio=extra/"101.ogg"
    subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-y","-i",str(DATASET/case["audio"]),
                    "-af","atempo=0.55","-c:a","libopus","-b:a","32k",str(audio)],check=True)
    duration=float(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration",
                    "-of","default=nw=1:nk=1",str(audio)],text=True))
    case.update(id="101", audio="/extra/101.ogg", duration_seconds=round(duration,2), condition="длинная запись около 5 минут")
    assert 240 < duration <= 300
    (extra/"case.json").write_text(json.dumps(case,ensure_ascii=False)+"\n")


def inspect():
    fields = {}
    for service in SENTINELS:
        out=subprocess.run(["docker","inspect","-f","{{json .State}}",f"{PROJECT}-{service}-1"],text=True,capture_output=True)
        fields[service]=json.loads(out.stdout) if out.returncode==0 else {}
    return fields


def run(plan, models, extra, publish, progress, *, compose_override=None, extra_env=None):
    folder = publish / plan.name
    if (folder/"run.json").is_file():
        return
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"cases.jsonl").exists():
        raise FileExistsError(f"Partial previous run preserved in {folder}")
    env = {
        **os.environ, "BENCH_DIR":str(BENCH), "DATA_DIR":str(DATASET), "REPO_DIR":str(REPO),
        "MODELS_DIR":str(models), "EXTRA_DIR":str(extra), "RUN_DIR":str(folder),
        "WHISPER_MODEL":plan.whisper, "QWEN_FILE":f"Qwen3-{plan.qwen}B-Q4_K_M.gguf",
        "STT_THREADS":str(plan.stt_cpu), "QWEN_THREADS":str(plan.qwen_cpu),
        "STT_MEMORY":f"{plan.stt_mib}m", "QWEN_MEMORY":f"{plan.qwen_mib}m",
    }
    prefix=["docker","compose","--env-file","/dev/null","-p",PROJECT,"-f",str(BENCH/"compose.yaml")]
    if extra_env:
        env.update(extra_env)
    if compose_override:
        prefix.extend(["-f", str(compose_override)])

    def compose(*args, **kwargs):
        return subprocess.run([*prefix,*args],env=env,**kwargs)

    def wait_ready(service, max_wait=120):
        start=monotonic()
        while monotonic()-start<max_wait:
            state=inspect()[service]
            if state.get("Status") in {"exited","dead"}:
                raise RuntimeError(f"{service} exited ({state.get('ExitCode')}, OOM={state.get('OOMKilled')})")
            check=compose("exec","-T","telegram","python","-c",CHECKS[service],capture_output=True,timeout=10)
            if check.returncode==0:
                boot[service]=round(monotonic()-start,2)
                return
            sleep(1)
        raise RuntimeError(f"{service} did not become ready")

    def sample(stop):
        targets=[f"{PROJECT}-{service}-1" for service in SENTINELS]
        try:
            proc=subprocess.Popen(["docker","stats","--format","{{json .}}",*targets],
                                  stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
        except OSError:
            return
        try:
            with (folder/"docker-stats.jsonl").open("a") as sink:
                for line in proc.stdout:
                    if stop.is_set():
                        break
                    try:
                        sample=json.loads(line)
                    except ValueError:
                        continue
                    print(json.dumps({"at":time(),**sample}),file=sink,flush=True)
        finally:
            proc.terminate()
            proc.wait()

    def launch_cases(outfile, ids, parallel, waves):
        args=["exec","-T","telegram","python","/bench/client.py","--parallel",str(parallel),
              "--deadline","600","--output",f"/output/{outfile}"]
        if waves:
            args.append("--waves")
        if ids:
            args.extend(["--ids",*ids])
        with (folder/"runner.log").open("a") as log:
            proc=subprocess.Popen([*prefix,*args],env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                while proc.poll() is None:
                    sleep(2)
                    states=inspect()
                    failed=[(n,s.get("ExitCode"),s.get("OOMKilled")) for n,s in states.items()
                            if s.get("Status") in {"exited","dead"}]
                    if failed:
                        raise RuntimeError(f"Containers stopped during test: {failed}")
                if proc.returncode:
                    raise RuntimeError(f"Telegram benchmark exited {proc.returncode}; see runner.log")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()

    boot = {}
    state = {}
    stop = Event()
    sampler = None
    error = None
    started = monotonic()
    print(f"START {plan.name}",file=progress,flush=True)
    try:
        compose("down","--timeout","5",check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        compose("up","--no-build","-d","telegram","mock-crm","bot",check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        wait_ready("telegram")
        wait_ready("mock-crm")
        wait_ready("bot")
        compose("up","--no-build","-d","llama",check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        wait_ready("llama")
        sampler=Thread(target=sample,args=(stop,),daemon=True)
        sampler.start()
        launch_cases("cases.jsonl",plan.ids,plan.parallel,plan.waves)
        if plan.long_probe:
            launch_cases("long.jsonl",["101"],1,False)
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        error=str(exc)
    finally:
        stop.set()
        state=inspect()
        with (folder/"containers.log").open("w") as log:
            compose("logs","--tail","80",stdout=log,stderr=subprocess.STDOUT)
        compose("down","--timeout","5",stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if sampler:
            sampler.join(5)
        record={**asdict(plan),"boot_s":boot,"container_states":state,"error":error,
                "wall_s":round(monotonic()-started,2)}
        (folder/"run.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n")
        print(f"END {plan.name}: {error or 'complete'}",file=progress,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--only",nargs="+")
    parser.add_argument("--results",type=Path,default=RESULTS)
    args=parser.parse_args()
    args.results.mkdir(parents=True,exist_ok=True)
    extra=args.models.parent/"extra"
    prepare_long(extra)
    with (args.results/"progress.log").open("a") as progress:
        if not (args.results/"host.txt").exists():
            run_info=subprocess.run(["docker","info","--format","{{.OSType}} {{.Architecture}} CPUs={{.NCPU}} memory_bytes={{.MemTotal}}"],text=True,capture_output=True,check=True)
            (args.results/"host.txt").write_text(run_info.stdout)
        for plan in PLANS:
            if args.only is None or plan.name in args.only:
                run(plan,args.models.resolve(),extra.resolve(),args.results.resolve(),progress)


if __name__ == "__main__":
    main()
