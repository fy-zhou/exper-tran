"""Resume the local baseline study under a persistent wall-clock deadline."""
import argparse
import fcntl
import json
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from primary_ml_cka.baselines.protocol import atomic

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[2]
OUT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")
STATE = OUT / "baseline_closeout_10h"
SMOKE = {
    "craft_224": "craft_crossvlad50_smoke_evaluation/summary.json",
    "tlm_ic": "tlm_ic_crossvlad50_smoke_evaluation/summary.json",
    "mi_fgsm": "mi_fgsm_crossvlad50_smoke_evaluation/summary.json",
    "pgd": "pgd_crossvlad50_smoke_evaluation/summary.json",
}
REGISTERED_OWNERS = ("kdd-v2-next", "kdd-v2-overlap", "kdd-v2-crossvlad85", "kdd-v2-llava30",
                     "kdd-missing-smokes")


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def no_gpu_users():
    reply = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=15
    )
    return not reply.strip()


def existing_session(name):
    return subprocess.run(["tmux", "has-session", "-t", "=" + name], capture_output=True,
                          timeout=10).returncode == 0


def targets_complete(data, expected):
    targets = data.get("targets", {})
    return len(targets) == 3 and all(row.get("N") == expected for row in targets.values())


def completed():
    image = targets_complete(read(OUT / "m_attack_v2_50_imagenet150_evaluation/summary.json"), 150)
    cross = targets_complete(read(OUT / "m_attack_v2_50_crossvlad85_evaluation/summary.json"), 85)
    promoted = [m for m in SMOKE if targets_complete(
        read(OUT / f"{m}_crossvlad50_formal_evaluation/summary.json"), 85)]
    # The archive uses the same frozen question set and approved historical quality rubric.
    llava = [str(p.parent.name) for p in [
        OUT / "m_attack_v2_50_llava30_quality_packets/official_quality_summary.json",
        OUT / "apgd_llava50_formal_quality_packets/official_quality_summary.json",
        OUT / "attackvlm_mfii_llava50_formal_quality_packets/official_quality_summary.json",
    ] if targets_complete(read(p), 90)]
    return {
        "ImageNet": {"complete": 5 + image, "goal": 6},
        "CrossVLAD": {"complete": 3 + cross + len(promoted), "goal": 6, "new_formal": promoted},
        "LLaVA": {"complete": 4 + len(llava), "goal": 6, "new_matched_scores": llava,
                  "V2_quality_packets": read(OUT / "m_attack_v2_50_llava30_quality_packets/status.json"),
                  "APGD_quality_packets": read(OUT / "apgd_llava50_formal_quality_packets/status.json")},
    }


def smoke_passed(data):
    """Development-only screen, recorded as candidate admission evidence."""
    return targets_complete(data, 10) and sum(
        r["hits"] - r["clean_hits"] >= 5 for r in data["targets"].values()
    ) >= 2


def estimate(path, remaining, default):
    files = sorted(path.glob("attacks/*/receipt.json"), key=lambda p: p.stat().st_mtime)
    samples = [read(f).get("seconds") for f in files[-10:]]
    timings = [n for n in samples if isinstance(n, (int, float)) and n > 0]
    return int(remaining * (statistics.median(timings) if timings else default))


def discover(topic, reason, method):
    """Record candidate papers after a failed screen. Never execute unreviewed upstream code."""
    params = urlencode({"query.bibliographic": topic, "filter": "type:journal-article",
                        "rows": 6, "select": "title,DOI,URL,published"})
    result = {"method": method, "reason": reason, "query": topic, "status": "MANUAL_SOURCE_REVIEW"}
    try:
        request = Request("https://api.crossref.org/works?" + params,
                          headers={"User-Agent": "KDD baseline literature audit"})
        with urlopen(request, timeout=15) as response:
            result["papers"] = json.load(response)["message"]["items"]
    except Exception as exc:
        result["error"] = str(exc)
    atomic(STATE / "discovery" / f"{method}.json", result)


class Closeout:
    def __init__(self, started, deadline, authorized_judge=False):
        self.authorized_judge = authorized_judge
        self.started = started
        self.deadline = deadline
        self.state_file = STATE / "status.json"
        self.attempts = read(self.state_file).get("attempts", {})

    def status(self, stage, **details):
        value = {"started": self.started, "deadline": self.deadline, "at": time.time(),
                 "remaining_seconds": max(0, round(self.deadline - time.time())),
                 "stage": stage, "results": completed(), "attempts": self.attempts, **details}
        atomic(self.state_file, value)
        return value

    def available(self, reserve=0):
        return self.deadline - time.time() > reserve

    def job(self, label, argv, env=None):
        prior = self.attempts.get(label)
        if prior and prior.get("state") == "failed":
            return False
        if not self.available(120):
            self.status("DEADLINE_RESERVE", deferred=label)
            return False
        log = STATE / f"{label}.log"
        self.attempts[label] = {"state": "running", "log": str(log)}
        self.status("RUNNING", job=label)
        with log.open("a") as output:
            proc = subprocess.Popen(argv, cwd=REPO, env=env, stdout=output, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                while proc.poll() is None and self.available(60):
                    self.status("RUNNING", job=label, pid=proc.pid)
                    time.sleep(20)
            finally:
                if proc.poll() is None:
                    import os
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
        self.attempts[label].update(state=("ok" if proc.returncode == 0 else
                                          "deadline" if not self.available(60) else "failed"),
                                    exit=proc.returncode)
        self.status("JOB_FINISHED", job=label)
        return proc.returncode == 0

    def wait_existing(self):
        while self.available(120):
            owners = [name for name in REGISTERED_OWNERS if existing_session(name)]
            if not owners and no_gpu_users():
                return True
            self.status("USING_REGISTERED_OWNERS", active=owners)
            time.sleep(25)
        return False

    def cross(self):
        import os
        florence = {**os.environ, "PYTHONPATH": "/ephemeral/kdd2027-next/craft-compat:" + os.environ["PYTHONPATH"]}
        entry = str(TOOLS / "run_crossvlad_candidate.py")
        for method, summary in SMOKE.items():
            if completed()["CrossVLAD"]["complete"] >= 6 or not self.available(120):
                break
            file = OUT / summary
            if method == "craft_224" and not file.is_file():
                worked = self.job("craft_generate", [sys.executable, str(TOOLS / "craft_crossvlad_smoke.py"),
                                                      "--mode", "gpu-smoke"], florence)
                if worked:
                    self.job("craft_evaluate", [sys.executable, str(TOOLS / "evaluate_craft_crossvlad.py")])
            elif not file.is_file():
                worked = self.job(f"{method}_smoke_generate", [sys.executable, entry, method, "smoke", "generate"],
                                  florence if method == "tlm_ic" else None)
                if worked:
                    self.job(f"{method}_smoke_evaluate", [sys.executable, entry, method, "smoke", "evaluate"])
            scores = read(file)
            if not smoke_passed(scores):
                discover("CrossVLAD targeted object replacement image captioning transfer Florence",
                         "smoke missing or fewer than two target families with a +5/10 net effect", method)
                self.status("CROSSVLAD_SCREEN_REJECTED", method=method)
                continue
            smoke_dir = (OUT / "craft_crossvlad50_smoke" if method == "craft_224"
                         else OUT / f"{method}_crossvlad50_smoke")
            formal = OUT / f"{method}_crossvlad50_formal"
            remaining = 85 - max(10, len(list(formal.glob("attacks/*/receipt.json"))))
            required = estimate(smoke_dir, remaining, 30) + remaining * 65 + 600
            if not self.available(required):
                self.status("DEFERRED_BY_MEASURED_ETA", method=method, required_seconds=required)
                continue
            worked = self.job(f"{method}_formal_generate", [sys.executable, entry, method, "formal", "generate"],
                              florence if method in {"craft_224", "tlm_ic"} else None)
            if worked:
                self.job(f"{method}_formal_evaluate", [sys.executable, entry, method, "formal", "evaluate"])

    def llava(self):
        smoke = OUT / "apgd_llava50_smoke_evaluation/summary.json"
        if not smoke.is_file():
            worked = self.job("apgd_generate", [sys.executable, str(TOOLS / "apgd_llava_smoke.py"),
                                                 "--mode", "gpu-smoke"])
            if worked:
                self.job("apgd_evaluate", [sys.executable, str(TOOLS / "evaluate_apgd_llava.py")])
        data = read(smoke)
        passes = targets_complete(data, 30) and sum(
            p["clean_mean"] - p["adv_mean"] >= .03 for p in data["targets"].values()
        ) >= 2
        if passes and not (OUT / "apgd_llava50_formal_quality_packets/status.json").is_file():
            remaining = 30 - max(10, len(list((OUT / "apgd_llava50_formal").glob("attacks/*/receipt.json"))))
            if self.available(estimate(OUT / "apgd_llava50_smoke", remaining, 70) + remaining * 245 + 480):
                entry = [sys.executable, str(TOOLS / "run_apgd_llava30.py")]
                if self.job("apgd_formal_generate", [*entry, "generate"]):
                    self.job("apgd_formal_evaluate", [*entry, "evaluate"])
        elif not passes:
            discover("visual question answering image-only adversarial transfer open ended VQA APGD VQAttack",
                     "APGD task smoke missing or local diagnostic did not pass", "apgd")
            fallback = [sys.executable, str(TOOLS / "run_mfii_llava.py")]
            probe = OUT / "attackvlm_mfii_llava50_smoke_evaluation/summary.json"
            if not probe.is_file() and self.available(1500):
                if self.job("mfii_llava_smoke_generate", [*fallback, "smoke", "generate"]):
                    self.job("mfii_llava_smoke_evaluate", [*fallback, "smoke", "evaluate"])
            data = read(probe)
            passed = targets_complete(data, 30) and sum(
                row["clean_mean"] - row["adv_mean"] >= .03 for row in data["targets"].values()
            ) >= 2
            if passed and self.available(3000):
                quality = OUT / "attackvlm_mfii_llava50_formal_quality_packets/status.json"
                if not quality.is_file() and self.job("mfii_llava_formal_generate", [*fallback, "formal", "generate"]):
                    self.job("mfii_llava_formal_evaluate", [*fallback, "formal", "evaluate"])
            elif probe.is_file() and not passed:
                discover("image-only VQA robustness answer quality semantic targeted transfer public implementation",
                         "MF-ii local diagnostic did not pass", "mfii_llava")
        self.status("LLAVA_MATCHED_JUDGE_PENDING")

    def judge(self):
        if not self.authorized_judge:
            return
        roots = [
            OUT / "m_attack_v2_50_llava30_quality_packets",
            OUT / "apgd_llava50_formal_quality_packets",
            OUT / "attackvlm_mfii_llava50_formal_quality_packets",
        ]
        for folder in roots:
            if folder.joinpath("cases.json").is_file() and not folder.joinpath("official_quality_summary.json").is_file():
                self.job("judge_" + folder.name, [sys.executable, str(TOOLS / "score_closeout_llava.py"),
                         str(folder), "--deadline-utc-epoch", str(self.deadline), "--authorized-luna-medium"])

    def run(self):
        if self.wait_existing():
            if not targets_complete(read(OUT / "m_attack_v2_50_imagenet150_evaluation/summary.json"), 150):
                self.job("resume_v2_imagenet", ["bash", str(TOOLS / "run_v2_benchmarks.sh"), "imagenet150"])
            if not targets_complete(read(OUT / "m_attack_v2_50_crossvlad85_evaluation/summary.json"), 85):
                self.job("resume_v2_crossvlad", ["bash", str(TOOLS / "run_v2_crossvlad85.sh")])
            if not (OUT / "m_attack_v2_50_llava30_quality_packets/status.json").is_file():
                self.job("resume_v2_llava", ["bash", str(TOOLS / "run_v2_llava30.sh")])
            self.llava()
            self.cross()
            self.judge()
        result = completed()
        ok = all(v["complete"] >= v["goal"] for v in result.values())
        stage = "COMPLETE" if ok else ("DEADLINE_PARTIAL" if not self.available(120) else "PARTIAL")
        print(json.dumps(self.status(stage), indent=2))
        return 0 if ok else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--authorized-luna-medium", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(json.dumps({"state": read(STATE / "status.json"), "current": completed()}, indent=2))
        return 0
    if not 0 < args.hours <= 24:
        parser.error("deadline must be between zero and 24 hours")
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = read(STATE / "status.json")
        now = time.time()
        started, deadline = (old["started"], old["deadline"]) if old else (now, now + args.hours * 3600)
        return Closeout(started, deadline, args.authorized_luna_medium).run()


if __name__ == "__main__":
    raise SystemExit(main())
