"""Supervisor: watches the run, fixes what can be fixed automatically, and stops early when a stage is
scientifically wrong, so problems surface in minutes instead of after hours.

Every 10 minutes:
  1. Stage checks (scripts/gates.py). A FAIL stops the run at once (controller + SLURM jobs) and
     writes slurm_logs/SUPERVISOR_STOPPED.txt with the reason.
  2. If the controller has stopped and work is left, the cause is read from its log:
       - scheduler hiccups (sbatch/slurm messages)       -> restart
       - OUT_OF_MEMORY / TIMEOUT of a step               -> raise that step's memory (x1.5, max 200 GB)
                                                            or time (x2, max 3 days), restart
       - a Python error (Traceback) in a step's log      -> stop with a report (code fix needed)
       - the same step failing after 3 restarts          -> stop with a report
  3. When everything is done: final check + results bundle, slurm_logs/SUPERVISOR_DONE.txt.
State: slurm_logs/supervisor_status.txt (shown by `bash run.sh status`).

It never edits code or data; it only restarts, adjusts SLURM resources, or stops.

usage: started by `bash run.sh go`; manual: nohup python scripts/supervisor.py &
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from origovar.util import load_config  # noqa: E402

LOGS = ROOT / "slurm_logs"
CTRL_LOG = LOGS / "origovar_controller.out"
STATUS = LOGS / "supervisor_status.txt"
STATE = LOGS / "supervisor_state.json"
PID = LOGS / "supervisor.pid"
INTERVAL = int(os.environ.get("ORIGOVAR_SUPERVISOR_INTERVAL", 600))
MAX_RESTARTS = 8
MEM_CAP, RT_CAP = 200000, 4320
TRANSIENT = re.compile(r"sbatch failed|Unexpected message|slurm_load_jobs|Socket timed out|"
                       r"Unable to contact slurm|Communication connection failure|Invalid job id", re.I)

cfg = load_config("config/config.yaml")
OUT = Path(cfg["outdir"])


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def sh(cmd, timeout=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=ROOT,
                       executable="/bin/bash")
    return p.returncode, p.stdout + p.stderr


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"restarts": 0, "overrides": {}, "fail_counts": {}, "log_offset": 0, "history": []}


def save_state(st):
    STATE.write_text(json.dumps(st, indent=1))


def note(st, msg):
    st["history"].append(f"{now()}  {msg}")
    st["history"] = st["history"][-40:]


def controller_running():
    rc, out = sh("ps -u $USER -o cmd | grep '[s]nakemake -s workflow/Snakefile --profile'")
    return rc == 0 and out.strip() != ""


def write_status(st, gates_txt, extra=""):
    rc, q = sh("squeue -u $USER -h | wc -l")
    prog = ""
    if CTRL_LOG.exists():
        m = re.findall(r"(\d+) of (\d+) steps \(([\d.]+%)\) done", CTRL_LOG.read_text(errors="ignore"))
        if m:
            prog = f"{m[-1][0]} of {m[-1][1]} steps ({m[-1][2]})"
    L = [f"supervisor  {now()}  (checks every {INTERVAL // 60} min)",
         f"controller  {'running' if controller_running() else 'not running'}   progress {prog or '-'}   "
         f"jobs in queue {q.strip()}",
         f"restarts    {st['restarts']}/{MAX_RESTARTS}   resource changes "
         + (", ".join(f"{k}: {v}" for k, v in st["overrides"].items()) or "none"),
         "", "stage checks:", gates_txt.rstrip() or "  (no stage finished yet)", ""]
    if extra:
        L += [extra, ""]
    L += ["recent actions:"] + [f"  {h}" for h in st["history"][-10:]]
    STATUS.write_text("\n".join(L) + "\n")


def stop_run(st, reason, details):
    sh("pkill -u $USER -f 'snakemake -s workflow/Snakefile --profile'")
    time.sleep(20)
    sh("pkill -9 -u $USER -f 'snakemake -s workflow/Snakefile --profile'")
    sh("squeue -u $USER -h -o '%i %j' | awk '$2 !~ /^origovar_diag/ {print $1}' | xargs -r scancel")
    note(st, f"STOPPED: {reason}")
    save_state(st)
    txt = (f"The supervisor stopped the run at {now()}.\n\nREASON: {reason}\n\n{details}\n\n"
           "Finished steps are kept. Fix the problem described here; after the fix, `bash run.sh go` continues.\n")
    (LOGS / "SUPERVISOR_STOPPED.txt").write_text(txt)
    write_status(st, "", f"STOPPED: {reason}  -> see slurm_logs/SUPERVISOR_STOPPED.txt")
    sys.exit(0)


def rule_resources():
    """Current mem_mb/runtime per rule, from the Snakefile + config (plus earlier overrides)."""
    snk = (ROOT / "workflow" / "Snakefile").read_text()
    R = cfg["slurm"]
    out = {}
    for m in re.finditer(r"^rule (\w+):(.*?)(?=^rule |\Z)", snk, re.S | re.M):
        k = re.search(r'res\("(\w+)"\)', m.group(2))
        if k and k.group(1) in R:
            out[m.group(1)] = {"mem_mb": int(R[k.group(1)]["mem_mb"]), "runtime": int(R[k.group(1)]["runtime"])}
        else:
            mm = re.search(r"mem_mb=max\(R\[\"(\w+)\"\]\[\"mem_mb\"\], (\d+)\)", m.group(2))
            if mm:
                out[m.group(1)] = {"mem_mb": max(int(R[mm.group(1)]["mem_mb"]), int(mm.group(2))),
                                   "runtime": int(R[mm.group(1)]["runtime"])}
    return out


def failures(text):
    """(rule, slurm_status, message, rule_log) for every 'Error in rule' block."""
    res = []
    for b in re.split(r"\n(?=\[[A-Z][a-z]{2} [A-Z][a-z]{2} )", text):
        m = re.search(r"Error in rule (\w+):", b)
        if not m:
            continue
        msg = re.search(r"message: (.*)", b)
        stt = re.search(r"SLURM status is: '(\w+)'", b)
        lg = re.search(r"log: (\S+?\.log)", b)
        res.append((m.group(1), stt.group(1) if stt else "", msg.group(1).strip() if msg else "",
                    lg.group(1) if lg else ""))
    return res


def tail(path, n=25):
    try:
        lines = [l for l in Path(path).read_text(errors="ignore").splitlines()
                 if l.strip() and not re.match(r"\s+at ", l)]
        return "\n".join(lines[-n:])
    except OSError:
        return "(log not found)"


def work_left():
    rc, out = sh("bash -c 'source scripts/env.sh && ov_activate && "
                 "snakemake -s workflow/Snakefile -n --quiet rules 2>&1'", timeout=1800)
    if "Nothing to be done" in out:
        return False, out
    return True, out


def restart(st, why):
    if st["restarts"] >= MAX_RESTARTS:
        stop_run(st, f"the run stopped {st['restarts']} times; not restarting again",
                 tail(CTRL_LOG, 60))
    st["restarts"] += 1
    sr = " ".join(f"{r}:mem_mb={v['mem_mb']} {r}:runtime={v['runtime']}" for r, v in st["overrides"].items())
    env = f"ORIGOVAR_EXTRA='--set-resources {sr}'" if sr else "ORIGOVAR_EXTRA=''"
    st["log_offset"] = CTRL_LOG.stat().st_size if CTRL_LOG.exists() else 0
    rc, out = sh(f"{env} bash run.sh resume")
    note(st, f"restarted ({why})" + (f" with {sr}" if sr else ""))
    save_state(st)


def handle_stop(st):
    """Controller is not running: decide between done, restart (with fixes) or stop."""
    left, dry = work_left()
    if not left:
        rc, out = sh("bash scripts/final_check.sh > slurm_logs/final_check.txt 2>&1", timeout=7200)
        note(st, "run complete; final check and results bundle written")
        save_state(st)
        (LOGS / "SUPERVISOR_DONE.txt").write_text(
            f"Run complete at {now()}.\nCheck slurm_logs/final_check.txt; the aggregate results bundle is in origovar_share/origovar_results_*.tar.gz\n")
        return "done"
    text = CTRL_LOG.read_text(errors="ignore")[st.get("log_offset", 0):] if CTRL_LOG.exists() else ""
    fails = failures(text)
    if not fails:
        if re.search(r"LockException|Directory cannot be locked", text):
            restart(st, "stale lock")
        elif re.search(r"Error|Exception", text[-5000:]) and not TRANSIENT.search(text[-5000:]):
            stop_run(st, "the controller itself stopped with an error", tail(CTRL_LOG, 60))
        else:
            restart(st, "controller ended with work left")
        return "restarted"
    res = rule_resources()
    code_errors, changed = [], []
    for rule, status, msg, lg in fails:
        key = rule
        st["fail_counts"][key] = st["fail_counts"].get(key, 0) + 1
        if status in ("OUT_OF_MEMORY", "TIMEOUT"):
            cur = st["overrides"].get(rule) or dict(res.get(rule, {"mem_mb": 8000, "runtime": 240}))
            if status == "OUT_OF_MEMORY":
                if cur["mem_mb"] >= MEM_CAP:
                    code_errors.append((rule, f"out of memory at the {MEM_CAP // 1000} GB limit", lg))
                    continue
                cur["mem_mb"] = min(MEM_CAP, int(cur["mem_mb"] * 1.5))
            else:
                if cur["runtime"] >= RT_CAP:
                    code_errors.append((rule, f"time limit reached at {RT_CAP // 60} h", lg))
                    continue
                cur["runtime"] = min(RT_CAP, int(cur["runtime"] * 2))
            st["overrides"][rule] = cur
            changed.append(f"{rule} {status} -> mem {cur['mem_mb'] // 1000} GB, time {cur['runtime'] // 60} h")
        elif TRANSIENT.search(msg):
            continue
        else:
            lt = tail(lg, 30) if lg else ""
            if "Traceback" in lt or re.search(r"\b(Error|Exception)\b", lt):
                code_errors.append((rule, "error inside the step", lg))
            elif st["fail_counts"][key] >= 3:
                code_errors.append((rule, f"failed {st['fail_counts'][key]} times", lg))
    if code_errors:
        seen, det = set(), []
        for rule, why, lg in code_errors:
            if (rule, why) in seen:
                continue
            seen.add((rule, why))
            det.append(f"== rule {rule}: {why}\nlog: {lg}\n{tail(lg, 30) if lg else ''}\n")
        stop_run(st, f"{len(seen)} step(s) need a fix: " + ", ".join(sorted({r for r, _, _ in code_errors})),
                 "\n".join(det[:6]))
    for c in changed:
        note(st, c)
    restart(st, "after " + (", ".join(changed) if changed else "scheduler hiccups"))
    return "restarted"


def main():
    if PID.exists():
        try:
            os.kill(int(PID.read_text()), 0)
            print("a supervisor is already running (pid", PID.read_text().strip(), ")")
            return
        except (OSError, ValueError):
            pass
    PID.write_text(str(os.getpid()))
    signal.signal(signal.SIGTERM, lambda *_: (PID.unlink(missing_ok=True), sys.exit(0)))
    st = load_state()
    (LOGS / "SUPERVISOR_STOPPED.txt").unlink(missing_ok=True)
    note(st, "supervisor started"); save_state(st)
    idle = 0
    while True:
        rc, g = sh("bash -c 'source scripts/env.sh && ov_activate && python scripts/gates.py' 2>&1", timeout=1800)
        gates_txt = "\n".join("  " + l for l in g.strip().splitlines())
        (LOGS / "gates.txt").write_text(g)
        if rc == 3:
            stop_run(st, "a stage check failed (outputs would be wrong)",
                     "Stage checks:\n" + gates_txt + "\n\nController log (end):\n" + tail(CTRL_LOG, 15))
        write_status(st, gates_txt)
        if not controller_running():
            # give a just-finished controller time to write its last lines
            idle += 1
            if idle >= 2:
                r = handle_stop(st)
                write_status(st, gates_txt)
                if r == "done":
                    PID.unlink(missing_ok=True)
                    return
                idle = 0
        else:
            idle = 0
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
