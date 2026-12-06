"""Exploratory replication of the full design on test half A, on one machine (GPU or CPU).

Usage (inside the package directory produced for the run):
    python scripts/preview/run_preview.py --package . --out results --device cuda --preflight
    python scripts/preview/run_preview.py --package . --out results --device cuda            # calibrate + full queue
    python scripts/preview/run_preview.py --package . --out results --device cpu --dry-run  # small local rehearsal

Work queue (PROTOCOL §17): (1) model selection, every task x variant x learning rate x development seed (101, 102):
train on the training rows and predict the model-selection rows; the learning rate with the lowest mean
multi-category Brier score is kept (ties: smaller rate). (2) Final runs, seed-major for seeds 11..20: train on
training + model-selection rows with the selected rate and predict half A (all six versions).

Numerics: float32 with TF32 disabled, deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8. Same seeds, streams,
loop, schedule, early stopping and temperature scaling as the CPU code (source/adaptcal/train.py).
Outputs in --out: runs/<stage>/<task>/<variant>/lr<lr>_seed<seed>/{predictions.parquet,diagnostics.json}, runs.jsonl,
selection.json, ENV.json, status.json and results.tar.gz (rewritten atomically every 10 minutes and at the end).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import multiprocessing as mp
import os
import platform
import resource
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

TASKS = ("path", "derma", "blood", "retina", "oct", "tissue", "organa")
FLAGS = {"path": "pathmnist", "derma": "dermamnist_corrected", "blood": "bloodmnist", "retina": "retinamnist",
         "oct": "octmnist", "tissue": "tissuemnist", "organa": "organamnist"}
ARMS = ("lora", "lora_no_ts", "head_only", "full_ft", "bitfit")
GRIDS = {"lora": (1e-4, 3e-4, 1e-3), "lora_no_ts": (1e-4, 3e-4, 1e-3), "head_only": (1e-3, 3e-3, 1e-2),
         "full_ft": (1e-5, 3e-5, 1e-4), "bitfit": (1e-4, 3e-4, 1e-3)}
FIXED = {"lora": {"rank": 8, "alpha": 16}, "lora_no_ts": {"rank": 8, "alpha": 16}, "head_only": {},
         "full_ft": {"layer_decay": 0.75}, "bitfit": {}}
DEV_SEEDS, FINAL_SEEDS = (101, 102), tuple(range(11, 21))
THREADS_PER_PROCESS = 2
TARBALL_EVERY = 600

# ------------------------------------------------------------------------------------------------ worker side
_W: dict = {}


def _worker_init(package: str, device: str, steps: int | None, eval_every: int | None) -> None:
    sys.path.insert(0, str(Path(package) / "source"))
    import torch

    torch.set_num_threads(THREADS_PER_PROCESS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    from adaptcal import train

    if steps is not None:  # dry run, preflight and calibration only
        train.MAX_STEPS, train.EVAL_EVERY = steps, eval_every or steps
        train.WARMUP = min(train.WARMUP, max(1, steps // 4))
    _W.update(package=Path(package), device=device, train=train, torch=torch, data={})


def load_task(package: Path, task: str) -> dict:
    """uint8 images, labels and rowmeta for one task's half-A artefact (rows are 1-based)."""
    import numpy as np
    import pyarrow.parquet as pq

    flag = FLAGS[task]
    table = pq.read_table(package / "data" / f"adaptcal_{flag}_64_s1.parquet")
    px = [c for c in table.column_names if c.startswith("px_")]
    channels = 3 if any(c.endswith(("_k1", "_k2")) for c in px) else 1
    if px != sorted(px) or len(px) != 64 * 64 * channels:
        raise ValueError(f"{task}: unexpected pixel columns")
    flat = np.empty((table.num_rows, len(px)), dtype=np.uint8)
    for j, c in enumerate(px):
        flat[:, j] = table.column(c).to_numpy()
    with open(package / "data" / f"adaptcal_{flag}_64_s1_rowmeta.csv", newline="") as fh:
        meta = list(csv.DictReader(fh))
    if len(meta) != table.num_rows or any(int(m["row"]) != i + 1 for i, m in enumerate(meta)):
        raise ValueError(f"{task}: rowmeta does not align with the table")
    split = np.array(table.column("split").to_pylist())
    label = np.asarray(table.column("label").to_numpy(), dtype=np.int64)
    if any(m["image_uid"] != u for m, u in zip(meta, table.column("image_uid").to_pylist(), strict=True)):
        raise ValueError(f"{task}: rowmeta identifiers differ")
    return {"x": flat.reshape(-1, 64, 64, channels), "y": label, "split": split, "channels": channels,
            "k": int(label.max()) + 1, "rows": np.arange(1, table.num_rows + 1)}


def _data(task: str) -> dict:
    if task not in _W["data"]:
        _W["data"][task] = load_task(_W["package"], task)
    return _W["data"][task]


def run_job(job: dict) -> dict:
    """One training run in a worker process; writes predictions and diagnostics atomically."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    torch, train = _W["torch"], _W["train"]
    t0 = time.time()
    d = _data(job["task"])
    if job["stage"] == "selection":
        fit_mask, pred_mask = d["split"] == "train", d["split"] == "val"
    else:
        fit_mask, pred_mask = np.isin(d["split"], ("train", "val")), d["split"] == "test"
    if "limit_rows" in job:
        pred_mask = pred_mask & (np.cumsum(pred_mask) <= job["limit_rows"])
    config = {**FIXED[job["arm"]], "lr": job["lr"]}
    train.setup_determinism(job["seed"], THREADS_PER_PROCESS)
    if _W["device"].startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    weights = str(_W["package"] / "source" / "weights" / "dinov2_vits14.safetensors")
    p, diag = train.train_and_predict(job["arm"], weights, d["k"], config, job["seed"], d["x"][fit_mask],
                                      d["y"][fit_mask], d["x"][pred_mask], d["channels"], device=_W["device"])
    p = np.asarray(p, dtype=np.float64)
    if not (np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1 and np.abs(p.sum(1) - 1).max() <= 1e-9):
        raise FloatingPointError("predictions are not a valid simplex")
    out = Path(job["dir"])
    out.mkdir(parents=True, exist_ok=True)
    cols = [pa.array(d["rows"][pred_mask].astype(np.int64))] + [pa.array(p[:, k]) for k in range(p.shape[1])]
    table = pa.Table.from_arrays(cols, names=["row"] + [f"p_{k}" for k in range(p.shape[1])])
    tmp = out / ".predictions.parquet.tmp"
    pq.write_table(table, tmp)
    peak = (torch.cuda.max_memory_allocated() if _W["device"].startswith("cuda")
            else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    diag = {**{k: v for k, v in job.items() if k != "dir"}, **diag, "peak_memory_bytes": int(peak),
            "seconds": round(time.time() - t0, 2)}
    with open(out / ".diagnostics.json.tmp", "w") as fh:
        json.dump(diag, fh, indent=1, sort_keys=True, default=float)
    os.replace(out / ".diagnostics.json.tmp", out / "diagnostics.json")
    os.replace(tmp, out / "predictions.parquet")  # last: its presence marks the run as complete
    if job["stage"] == "selection":
        y = d["y"][pred_mask]
        diag["val_brier"] = float(np.mean(np.sum((p - np.eye(d["k"])[y]) ** 2, axis=1)))
    return diag


def calibration_job(job: dict) -> dict:
    t0 = time.time()
    run_job(job)
    return {"seconds": time.time() - t0, "images": job["steps"] * 32}


# ------------------------------------------------------------------------------------------------ driver side

def run_dir(out: Path, stage: str, task: str, arm: str, lr: float, seed: int) -> Path:
    return out / "runs" / stage / task / arm / f"lr{lr:g}_seed{seed}"


def is_done(path: Path) -> bool:
    return (path / "predictions.parquet").exists() and (path / "diagnostics.json").exists()


def log_line(out: Path, rec: dict) -> None:
    with open(out / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(rec, sort_keys=True, default=float) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")
    os.replace(tmp, path)


def write_tarball(out: Path) -> None:
    tmp = out.parent / (out.name + ".results.tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name not in ("results.tar.gz",) and not p.name.startswith("."):
                tar.add(p, arcname=str(p.relative_to(out.parent)))
    os.replace(tmp, out / "results.tar.gz")


def environment(package: Path, device: str) -> dict:
    import numpy
    import pyarrow
    import torch

    env = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
           "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "numpy": numpy.__version__,
           "pyarrow": pyarrow.__version__, "device": device, "cpus": os.cpu_count()}
    if device.startswith("cuda") and torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        try:
            env["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            env["driver"] = None
    manifest = package / "PACKAGE_MANIFEST.json"
    env["package_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None
    return env


def verify_package(package: Path) -> dict:
    """Re-hash every file listed in PACKAGE_MANIFEST.json."""
    manifest = json.loads((package / "PACKAGE_MANIFEST.json").read_text())
    bad = []
    for item in manifest["files"]:
        h = hashlib.sha256()
        with open(package / item["path"], "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != item["sha256"]:
            bad.append(item["path"])
    if bad:
        raise SystemExit(f"package files differ from the manifest: {bad}")
    return {"files": len(manifest["files"]), "verified": True}


def project(elapsed: float, inflight_remaining: float, queued_estimates: list[float], workers: int) -> float:
    """Projected time at which the given additional runs would finish with ``workers`` parallel slots."""
    return elapsed + inflight_remaining + sum(queued_estimates) / max(1, workers)


class Driver:
    def __init__(self, args) -> None:
        self.args, self.package, self.out = args, Path(args.package).resolve(), Path(args.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.durations: dict[tuple, list[float]] = {}
        self.lock = threading.Lock()

    def estimate(self, stage: str, task: str, arm: str) -> float:
        for key in ((stage, task, arm), ("selection", task, arm), ("any", task, arm)):
            if self.durations.get(key):
                return max(self.durations[key]) * (1.3 if key[0] != stage else 1.0)
        allv = [v for vs in self.durations.values() for v in vs]
        return max(allv) if allv else 0.0

    def record(self, diag: dict) -> None:
        key = (diag["stage"], diag["task"], diag["arm"])
        self.durations.setdefault(key, []).append(diag["seconds"])
        self.durations.setdefault(("any", diag["task"], diag["arm"]), []).append(diag["seconds"])

    def pool(self, workers: int, steps=None, eval_every=None):
        return cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                      initializer=_worker_init,
                                      initargs=(str(self.package), self.args.device, steps, eval_every))

    def start_tarball_thread(self) -> threading.Event:
        stop = threading.Event()

        def loop():
            while not stop.wait(TARBALL_EVERY):
                with self.lock:
                    write_tarball(self.out)
        threading.Thread(target=loop, daemon=True).start()
        return stop

    # -------------------------------------------------------------- modes
    def preflight(self) -> int:
        import numpy as np

        t0 = time.time()
        report = {"package": verify_package(self.package), "env": environment(self.package, self.args.device)}
        if self.args.device.startswith("cuda") and not report["env"].get("gpu"):
            print("preflight: CUDA device not visible", file=sys.stderr)
            return 1
        task = self.args.tasks[0] if self.args.tasks else "blood"
        jobs = [{"stage": "preflight", "task": task, "arm": a, "lr": GRIDS[a][1], "seed": 101, "limit_rows": 256,
                 "dir": str(self.out / "preflight" / a)} for a in ARMS]
        with self.pool(min(len(jobs), self.args.workers or 2), steps=20, eval_every=10) as ex:
            results = list(ex.map(run_job, jobs))
        import pyarrow.parquet as pq

        for r, j in zip(results, jobs, strict=True):
            table = pq.read_table(Path(j["dir"]) / "predictions.parquet")
            p = np.column_stack([c.to_numpy() for c in table.columns[1:]])
            if not (np.abs(p.sum(1) - 1).max() <= 1e-9 and p.min() >= 0 and p.max() <= 1):
                print(f"preflight: invalid predictions for {r['arm']}", file=sys.stderr)
                return 1
        guard = project(100.0, 50.0, [60.0, 60.0, 60.0], 2)
        assert abs(guard - 240.0) < 1e-9
        write_tarball(self.out)
        report.update(runs=[{k: r[k] for k in ("arm", "steps_run", "seconds", "peak_memory_bytes")} for r in results],
                      time_guard_check=guard, tarball=(self.out / "results.tar.gz").exists(),
                      seconds=round(time.time() - t0, 1), passed=True)
        atomic_json(self.out / "preflight.json", report)
        print(json.dumps({"preflight": "passed", "seconds": report["seconds"]}))
        return 0

    def calibrate(self) -> int:
        candidates = (1, 2) if self.args.dry_run else (2, 4, 6, 8)
        steps = 10 if self.args.dry_run else 60
        task = self.args.tasks[0] if self.args.tasks else "blood"
        results = {}
        for n in candidates:
            jobs = [{"stage": "calibration", "task": task, "arm": "lora", "lr": 3e-4, "seed": 101 + i, "steps": steps,
                     "limit_rows": 64, "dir": str(self.out / "calibration" / f"n{n}_{i}")} for i in range(n)]
            try:
                with self.pool(n, steps=steps, eval_every=steps) as ex:
                    list(ex.map(run_job, jobs[:n]))  # warm-up: loads data and kernels once per process
                    t0 = time.time()
                    list(ex.map(run_job, jobs))
                    wall = time.time() - t0
            except Exception as exc:  # out of memory or similar: stop increasing N
                results[n] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                break
            results[n] = {"images_per_s": round(n * steps * 32 / wall, 1), "wall_seconds": round(wall, 1)}
            print(f"calibration N={n}: {results[n]}", flush=True)
        ok = {n: r["images_per_s"] for n, r in results.items() if "images_per_s" in r}
        best = max(ok, key=lambda n: (ok[n], -n))
        shutil.rmtree(self.out / "calibration", ignore_errors=True)
        atomic_json(self.out / "calibration.json", {"results": results, "workers": best})
        return best

    def queue(self, workers: int) -> int:
        a = self.args
        tasks = a.tasks or list(TASKS)
        arms = list(ARMS)
        dev_seeds = DEV_SEEDS[:1] if a.dry_run else DEV_SEEDS
        final_seeds = FINAL_SEEDS[:1] if a.dry_run else FINAL_SEEDS
        grids = {arm: (GRIDS[arm][1],) if a.dry_run else GRIDS[arm] for arm in arms}
        steps = 30 if a.dry_run else None
        cap = a.train_cap_minutes * 60
        atomic_json(self.out / "ENV.json", {**environment(self.package, a.device), "workers": workers,
                                            "train_cap_seconds": cap, "dry_run": a.dry_run})
        stop_tar = self.start_tarball_thread()
        start = time.time()
        status = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start)), "workers": workers}
        selection_scores: dict[tuple, list[float]] = {}
        for line in (self.out / "runs.jsonl").read_text().splitlines() if (self.out / "runs.jsonl").exists() else []:
            rec = json.loads(line)
            if rec.get("status") == "ok":
                self.record(rec)
                if rec["stage"] == "selection":
                    selection_scores.setdefault((rec["task"], rec["arm"], rec["lr"]), []).append(rec["val_brier"])

        def submit_all(ex, jobs, guard=None):
            pending, results, launched_seeds, stopped = {}, [], set(), False
            it = iter(jobs)
            nxt = next(it, None)
            while nxt is not None or pending:
                while nxt is not None and len(pending) < workers and not stopped:
                    if guard is not None and not guard(nxt, pending, launched_seeds):
                        stopped = True
                        break
                    fut = ex.submit(run_job, nxt)
                    pending[fut] = (nxt, time.time())
                    launched_seeds.add(nxt["seed"])
                    nxt = next(it, None)
                if stopped and not pending:
                    break
                if stopped:
                    nxt = None
                done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                for fut in done:
                    job, _t = pending.pop(fut)
                    try:
                        diag = fut.result()
                        rec = {**{k: v for k, v in diag.items() if k not in ("history", "rows", "dir")},
                               "status": "ok"}
                        self.record(diag)
                    except Exception as exc:  # recorded and reported; the seed becomes incomplete
                        rec = {**{k: v for k, v in job.items() if k != "dir"}, "status": "failed",
                               "error": f"{type(exc).__name__}: {exc}"[:500]}
                    with self.lock:
                        log_line(self.out, rec)
                    results.append(rec)
            return results, stopped

        def job(stage, task, arm, lr, seed):
            return {"stage": stage, "task": task, "arm": arm, "lr": lr, "seed": seed,
                    "dir": str(run_dir(self.out, stage, task, arm, lr, seed))}

        with self.pool(workers, steps=steps, eval_every=10 if a.dry_run else None) as ex:
            sel_jobs = [job("selection", t, arm, lr, s) for t in tasks for arm in arms for lr in grids[arm]
                        for s in dev_seeds]
            todo = [j for j in sel_jobs if not is_done(Path(j["dir"]))]
            res, _ = submit_all(ex, todo)
            for r in res:
                if r["status"] == "ok":
                    selection_scores.setdefault((r["task"], r["arm"], r["lr"]), []).append(r["val_brier"])
            failed_sel = [r for r in res if r["status"] != "ok"]
            selection = {}
            for t in tasks:
                for arm in arms:
                    means = {lr: sum(v) / len(v) for lr in grids[arm]
                             if len(v := selection_scores.get((t, arm, lr), [])) == len(dev_seeds)}
                    if len(means) != len(grids[arm]):
                        continue
                    best = min(sorted(means), key=lambda lr: means[lr])  # sorted ascending: ties -> smaller lr
                    selection[f"{t}/{arm}"] = {"lr": best, "mean_val_brier": means}
            atomic_json(self.out / "selection.json", selection)
            status["selection_runs_failed"] = len(failed_sel)
            sel_seconds = time.time() - start

            final_jobs = [job("final", t, arm, selection[f"{t}/{arm}"]["lr"], s) for s in final_seeds for t in tasks
                          for arm in arms if f"{t}/{arm}" in selection]
            per_seed = {s: [j for j in final_jobs if j["seed"] == s] for s in final_seeds}

            def guard(nxt, pending, launched):
                now = time.time()
                elapsed = now - start
                inflight = max([max(0.0, self.estimate("final", j["task"], j["arm"]) - (now - t0))
                                for j, t0 in pending.values()] or [0.0])
                if nxt["seed"] not in launched:  # a new seed starts only if the whole seed is projected to fit
                    remaining = [self.estimate("final", j["task"], j["arm"]) for j in per_seed[nxt["seed"]]
                                 if not is_done(Path(j["dir"]))]
                else:
                    remaining = [self.estimate("final", nxt["task"], nxt["arm"])]
                return project(elapsed, inflight, remaining, workers) <= cap

            todo = [j for j in final_jobs if not is_done(Path(j["dir"]))]
            res, stopped = submit_all(ex, todo, guard)
        stop_tar.set()
        complete = [s for s in final_seeds if per_seed[s] and all(is_done(Path(j["dir"])) for j in per_seed[s])
                    and len(per_seed[s]) == len(tasks) * len(arms)]
        status.update(selection_seconds=round(sel_seconds, 1), training_seconds=round(time.time() - start, 1),
                      time_guard_stopped=stopped, complete_seeds=complete,
                      incomplete_seeds=[s for s in final_seeds if s not in complete],
                      final_runs_failed=sum(r["status"] != "ok" for r in res),
                      finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        atomic_json(self.out / "status.json", status)
        with self.lock:
            write_tarball(self.out)
        print(json.dumps({k: status[k] for k in ("complete_seeds", "time_guard_stopped", "training_seconds")}))
        return 0

    def wait_for_download(self) -> None:
        deadline = time.time() + self.args.download_wait_minutes * 60
        while time.time() < deadline:
            if (self.out / "DOWNLOADED").exists():
                print("download confirmed", flush=True)
                return
            time.sleep(15)
        print("no download confirmation received", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--package", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="1 task, 30 steps, 1 configuration, 1 final seed")
    ap.add_argument("--workers", type=int, help="concurrent processes (default: calibrate)")
    ap.add_argument("--tasks", nargs="+", choices=TASKS)
    ap.add_argument("--train-cap-minutes", type=float, default=150.0)
    ap.add_argument("--download-wait-minutes", type=float, default=60.0)
    ap.add_argument("--stop-command", nargs="+", help="run after the download confirmation (or timeout)")
    args = ap.parse_args()
    if args.dry_run and not args.tasks:
        args.tasks = ["retina"]
    drv = Driver(args)
    if args.preflight:
        return drv.preflight()
    verify_package(drv.package)
    workers = args.workers or drv.calibrate()
    rc = drv.queue(workers)
    if not args.dry_run:
        drv.wait_for_download()
        if args.stop_command:
            subprocess.run(args.stop_command, check=False)
    return rc


if __name__ == "__main__":
    sys.exit(main())
