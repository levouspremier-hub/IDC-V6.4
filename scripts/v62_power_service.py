"""Run the registered two-seed continuation on AC, across WSL boots."""

import fcntl
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scripts.ranked_experiment import atomic_json
from scripts.ranked_train_inputs import ROOT
from scripts.v62_boot_resume import ORIGINAL, ORIGINAL_SHA, read, sha

PREFIX = "v62_power19"
AC = Path("/sys/class/power_supply/AC1/online")


def on_ac(path=AC):
    try:
        return path.read_text().strip() == "1"
    except OSError:
        return False


def run_on_ac(cmd, power=on_ac, interval=2):
    while not power():
        time.sleep(interval)
    child = subprocess.Popen(cmd, start_new_session=True)
    active = True
    while child.poll() is None:
        online = power()
        if online != active:
            try:
                os.killpg(child.pid, signal.SIGCONT if online else signal.SIGSTOP)
            except ProcessLookupError:
                break
            active = online
            print("AC restored, continuing" if active else "AC unavailable, paused", flush=True)
        time.sleep(interval)
    if child.wait() != 0:
        raise RuntimeError(f"Training workflow command failed ({child.returncode}): {cmd}")


def status(folder):
    p = folder / "manifest.json"
    return read(p)["status"] if p.is_file() else None


def archive(folder):
    partial = Path(tempfile.mkdtemp(prefix=folder.name + "_interrupted_", dir=folder.parent))
    folder.rename(partial / folder.name)


def workflow():
    runs = ROOT / "runs"
    for seed in (0, 1):
        name = f"{PREFIX}_s{seed}"
        folder = runs / name
        audit = folder.with_name(name + "_audit")
        if seed == 0 and not folder.exists():
            if sha(ORIGINAL / "boundary.pt") != ORIGINAL_SHA:
                raise ValueError("historical seed-0 boundary changed")
            with tempfile.TemporaryDirectory(dir=runs, prefix=".v62-bootstrap-") as temp:
                copy = Path(temp) / name
                shutil.copytree(ORIGINAL, copy)
                copy.rename(folder)
        if status(folder) != "success":
            if status(folder) == "failed":
                raise RuntimeError(f"Recorded training failure: {folder}")
            if seed == 1 and folder.exists() and not (folder / "resumed.pt").exists():
                archive(folder)
            args = (
                ["--restart"]
                if folder.exists()
                else ["--parent", "/srv/idc/training/joint-ppo18/runs/joint_ppo_18_s1"]
            )
            run_on_ac(
                [
                    sys.executable,
                    "-m",
                    "scripts.train_v6_joint",
                    "--seed",
                    str(seed),
                    "--run",
                    name,
                    *args,
                ]
            )
        if status(audit) != "success":
            if status(audit) == "failed":
                raise RuntimeError(f"Recorded audit failure: {audit}")
            if audit.exists():
                archive(audit)
            run_on_ac(
                [
                    sys.executable,
                    "-m",
                    "scripts.audit_v62_continuation",
                    "--source",
                    name,
                    "--run",
                    audit.name,
                ]
            )
        if not read(audit / "report.json").get("verification_passed"):
            raise ValueError(f"Independent audit incomplete: {audit}")
    atomic_json(runs / (PREFIX + "_workflow_exit.json"), dict(stage="complete", exit_code=0))


if __name__ == "__main__":
    os.chdir(ROOT)
    if ROOT.parent != Path("/srv/idc/training"):
        raise RuntimeError("campus host only")
    with (ROOT / "runs" / (PREFIX + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        workflow()
