"""Admit bounded generation alongside the currently pinned ImageNet worker."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import digest, sha, valid_receipt

REPO = Path(__file__).resolve().parents[3]
OUT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")
ARCHIVE = OUT.parent / "kdd2027_baseline_reproduction"
IMAGENET = OUT / "m_attack_v2_50_imagenet150"
SCOPE = ("crossvlad85", "llava30")
CAP_GIB = 8


def command(pid):
    return Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")


def start_time(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def check_incumbent(pid, started):
    args = command(pid)
    if (start_time(pid) != started
            or b"scripts/kdd2027/prepared/prepare_or_generate.py" not in args
            or os.fsencode(IMAGENET) not in args or b"--generate" not in args):
        raise RuntimeError("ImageNet generation lease is no longer active.")
    pending = 150 - len(list(IMAGENET.glob("attacks/*/receipt.json")))
    if pending < 8:
        raise RuntimeError(f"ImageNet evaluation reserve reached: {pending} images remaining.")
    return pending


def telemetry():
    def query(*args):
        return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                       text=True, timeout=10).strip()
    free = int(query("--query-gpu=memory.free"))
    apps = {int(row.split(",")[0]) for row in query("--query-compute-apps=pid").splitlines() if row}
    return free, apps


def paths(scope):
    return OUT / f"m_attack_v2_50_{scope}", OUT / f"m_attack_v2_{scope}_packet.json"


@contextlib.contextmanager
def admission(pid, started):
    import torch

    check_incumbent(pid, started)
    free, _ = torch.cuda.mem_get_info()
    if free < (CAP_GIB + 16) * 2**30:
        raise RuntimeError("Overlap VRAM reserve unavailable.")
    _, capacity = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(CAP_GIB * 2**30 / capacity)
    yield


def worker(scope, pid, started, limit):
    import prepare_or_generate as generator

    run, packet = paths(scope)
    lock = json.loads((run / "method_lock.json").read_text())
    if (lock["packet_sha256"] != sha(packet) or lock["steps"] != 50
            or lock["precision"] != "bf16_unquantized"):
        raise ValueError("Overlap worker requires the existing locked 50-step packet.")
    original_validate = generator.validate_packet

    def missing(packet_data, method):
        rows = original_validate(packet_data, method)
        taken = 0
        for row in rows:
            check_incumbent(pid, started)
            path = run / "attacks" / digest(row["image_id"])[:18] / "receipt.json"
            if valid_receipt(path, digest([lock, row])):
                continue
            if taken == limit:
                return
            taken += 1
            yield row

    # Delegate only the main exclusive lock already held by the verified
    # ImageNet generation process. This worker has its own per-scope writer lock.
    original_flock = fcntl.flock

    def delegated_flock(handle, operation):
        fd = handle if isinstance(handle, int) else handle.fileno()
        if os.readlink(f"/proc/self/fd/{fd}") == str(ARCHIVE / "reproduction_owner.lock"):
            check_incumbent(pid, started)
            return
        original_flock(handle, operation)

    generator.validate_packet = lambda packet_data, method: list(missing(packet_data, method))
    campaign.gpu_owner = lambda _output: admission(pid, started)
    fcntl.flock = delegated_flock
    sys.argv = [generator.__file__, "--method", "m_attack_v2", "--steps", "50", "--generate",
                "--packet", str(packet), "--output", str(run), "--cache", "/ephemeral/kdd2027-next/hf-cache"]
    generator.main()


def supervise(pid, started):
    jobs = {}
    with (OUT / "v2_overlap_owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            while True:
                check_incumbent(pid, started)
                free, active = telemetry()
                if active - {pid, *(proc.pid for proc in jobs.values())}:
                    raise RuntimeError(f"Unexpected GPU process: {sorted(active)}")
                for scope, proc in list(jobs.items()):
                    status = proc.poll()
                    if status is not None:
                        del jobs[scope]
                        if status:
                            raise RuntimeError(f"{scope} exited {status}")
                for scope in SCOPE:
                    run, _ = paths(scope)
                    expected = 85 if scope == "crossvlad85" else 30
                    if scope in jobs or len(list(run.glob("attacks/*/receipt.json"))) == expected:
                        continue
                    if free < (CAP_GIB + 16) * 1024:
                        break
                    with (OUT / f"m_attack_v2_50_{scope}_overlap.log").open("a") as log:
                        child = subprocess.Popen(
                            [sys.executable, __file__, str(pid), "--started", started,
                             "--worker", scope, "--limit", "5"], stdout=log, stderr=subprocess.STDOUT,
                        )
                    jobs[scope] = child
                    free -= CAP_GIB * 1024
                    print(f"ADMITTED {scope} PID {child.pid} cap {CAP_GIB} GiB", flush=True)
                    time.sleep(4)
                if not jobs:
                    return
                time.sleep(8)
        finally:
            for proc in jobs.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in jobs.values():
                proc.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incumbent", type=int)
    parser.add_argument("--started")
    parser.add_argument("--worker", choices=SCOPE)
    parser.add_argument("--limit", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    started = args.started or start_time(args.incumbent)
    if args.worker:
        worker(args.worker, args.incumbent, started, args.limit)
    else:
        supervise(args.incumbent, started)


if __name__ == "__main__":
    main()
