"""Small helpers of the notebooks: find earlier outputs, continue a stopped run, run jobs on both GPUs."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
from queue import Queue
from concurrent.futures import ThreadPoolExecutor
T0 = time.time(); IN = Path("/kaggle/input") if os.path.exists("/kaggle/input") else Path("./input")
def hours(): return (time.time() - T0) / 3600

def find(name, hint):
    """Folder of an earlier output that contains the file `name`."""
    ps = sorted(IN.rglob(name), key=lambda p: ("smoke" in p.parts[-2] or "smoke" in p.parts[-3], "j1d_out" not in str(p), str(p))) if IN.exists() else []      # full runs before smoke runs, J1d before J1c
    assert ps, f"'{name}' not found. Add Input > Notebooks > {hint}, then run again."
    p = ps[0]
    if "smoke" in p.parts[-2] or "smoke" in p.parts[-3]: print(f"WARNING: {p} comes from a SMOKE run. Fine for a smoke test, wrong for a full run.")
    return p.parent

def net_settings(d):
    """The two network settings that J1c and J1d decided: slice step and mirror."""
    return dict(mm=d["mm"], flip=d.get("flip", "x"))

def resume(out):
    """Copy the finished parts of an earlier, stopped run of the same notebook."""
    for d in IN.rglob(out.name) if IN.exists() else []:
        if d.is_dir():
            for f in d.rglob("*"):
                q = out / f.relative_to(d)
                if f.is_file() and not q.exists(): q.parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, q); print("reused", q)

def run_jobs(script, jobs, out, stop_h=9.0):
    """One job per GPU at a time, each with its own log file. No new job starts after stop_h hours. -> True if everything finished."""
    import torch
    n = max(torch.cuda.device_count(), 1); free = Queue(); [free.put(g) for g in range(n)]; t0 = time.time()
    def one(args):
        g = free.get(); name = "_".join(str(a) for a in args if not str(a).startswith("--")); log = out / f"{script[:-3]}_{name}.log"
        try:
            if hours() > stop_h: return log, None
            t = time.time()
            with open(log, "w") as f: code = subprocess.run([sys.executable, script, *map(str, args)], stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": str(g)}).returncode
            print(f"[{hours():.2f} h] {name}: {'done' if code == 0 else 'FAILED'} in {(time.time() - t) / 60:.1f} min | {log.read_text(encoding='utf-8').strip().splitlines()[-1:]}", flush=True); return log, code
        finally: free.put(g)
    with ThreadPoolExecutor(n) as ex: res = list(ex.map(one, jobs))
    for log, code in res:
        if code: print(log.read_text(encoding="utf-8")[-3000:])
    assert not any(c for _, c in res), "A job failed: its log is above"
    ok = all(c == 0 for _, c in res)
    if jobs: print(f"{len(jobs)} jobs in {(time.time() - t0) / 60:.1f} min" if ok else "TIME LIMIT: save this version, add its output as Input and run again. It continues where it stopped.")
    return ok
