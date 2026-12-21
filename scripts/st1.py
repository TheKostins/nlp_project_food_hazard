"""One Windows command for training, cached reports or inference."""
import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

import st1_f1
import st1_svr
from st1_common import ROOT, N, REV, dataset, dump, fingerprint, read, rows, stratify, targets
from st1_blend import report

# Only retrieval stages require the optional dependencies.
try:
    import st1_cpu
except ImportError as exc:
    cpu_import_error = exc
else:
    cpu_import_error = None

try:
    import st1_stack
except ImportError as exc:
    stack_import_error = exc
else:
    stack_import_error = None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train", "extend", "test", "report", "svr", "f1", "f1test",
                                     "stack", "stacktest"])
    p.add_argument("--lexical", choices=["lr", "svr"], default="lr")
    p.add_argument("--run", default="main")
    p.add_argument("--gpu-python", type=Path, required=True)
    p.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16], default=4)
    p.add_argument("--rank", type=int, choices=range(1, 33), default=16)
    p.add_argument("--epochs", type=int, default=2)
    a = p.parse_args()
    if a.epochs < 1 or Path(a.run).name != a.run or a.run in ("", ".", ".."):
        p.error("Invalid epochs or run name")
    train, valid, names = dataset()
    out = ROOT / "runs/st1" / a.run
    path = out / "config.json"
    test = a.stage in ("test", "f1test", "stacktest")
    query = rows("test") if test else valid
    sig = fingerprint([train, valid])
    if path.exists():
        cfg = read(path)
        if cfg["signature"] != sig or cfg["revision"] != REV or cfg["names"] != names:
            p.error("Data or encoder changed. Use another --run.")
        if a.stage == "train" and (cfg["rank"], cfg["epochs"]) != (a.rank, a.epochs):
            p.error("Different epochs or rank. Use another --run.")
    elif a.stage == "train":
        cfg = dict(signature=sig, revision=REV, names=names, length=256, epochs=a.epochs,
                   rank=a.rank, parts=stratify(train, names).tolist(), uids=[r["uid"] for r in train])
        dump(path, cfg)
    else:
        p.error(f"No training configuration at {path}")
    base_epochs = cfg["epochs"]
    dest = out / "svr" if a.lexical == "svr" else out
    if a.stage == "extend" and a.epochs <= base_epochs:
        p.error(f"Use a target above {base_epochs} epochs")
    if a.stage in ("extend", "report", "test") and a.epochs > base_epochs:
        dest = dest / f"extended-{a.epochs}"
        cfg = dict(cfg, epochs=a.epochs)
    parts = np.array(cfg["parts"])
    y = targets(train, names)
    print("ST1", out, "train", len(train), "query", len(query), "folds", np.bincount(parts),
          "class counts", list(map(len, names)), flush=True)
    if a.stage in ("stack", "stacktest"):
        if stack_import_error is not None:
            raise stack_import_error
        st1_stack.run(out, train, query, names, cfg, a)
        return
    if a.stage in ("f1", "f1test"):
        st1_f1.run(out, train, query, names, cfg, a)
        return
    if a.stage == "svr":
        st1_svr.run(out, train, valid, parts, names)
        if any(not (out/f"fold{f}"/f"epoch-{s/2:.1f}"/"logits.npz").exists()
               for f in range(N) for s in range(1, 2*cfg["epochs"]+1)):
            print(f'After GPU completes: python -B scripts/st1.py report --lexical svr '
                  f'--run "{a.run}" --gpu-python "{a.gpu_python}"')
            return
        report(out, train, valid, names, cfg, False, "svr")
        return
    if a.stage == "extend":
        # Read the original artifacts in place. Never initialize or refit a missing fold.
        if a.rank != cfg["rank"]:
            p.error(f"Use the original rank {cfg['rank']}")
        for f in range(N):
            fold = out / f"fold{f}"
            required = [fold/"cpu.npz", fold/f"epoch-{base_epochs:.1f}"/"state.pt"]
            if a.lexical == "svr":
                required.append(fold/"svr.npz")
            for step in range(1, 2*a.epochs+1):
                ck = fold / f"epoch-{step/2:.1f}"
                if step <= 2*base_epochs:
                    required.append(ck/"logits.npz")
                elif (ck/"logits.npz").exists():
                    required.append(ck/"state.pt")
            for artifact in required:
                if not artifact.is_file() or not artifact.stat().st_size:
                    p.error(f"Missing continuation artifact: {artifact}")
        dump(dest/"config.json", cfg)
        print(f"Extending {base_epochs} -> {a.epochs} epochs, batch {a.batch}, reports in {dest}", flush=True)
    if a.stage == "report":
        report(out, train, valid, names, cfg, False, a.lexical, dest)
        return
    if test:
        if not (dest/"blend.json").exists():
            p.error("Finish train first")
        manifest = dict(recipe=read(dest/"blend.json"),
                        query=fingerprint([[r["uid"], r["title"], r["text"]] for r in query]))
        if (dest/"test.json").exists() and read(dest/"test.json") != manifest:
            p.error("Existing test predictions use another recipe or query set")
        dump(dest/"test.json", manifest)
    if a.stage != "extend":
        dump(out/"support.json", [
            dict(fold=f, held=int((parts == f).sum()),
                 train=[np.bincount(y[parts != f, j], minlength=len(v)).tolist() for j, v in enumerate(names)])
            for f in range(N)])
        if cpu_import_error is not None:
            raise cpu_import_error
        vectors = st1_cpu.dense_cache(train, valid, query, test)
    steps = [read(dest/"blend.json")["step"]] if test else range(1, 2*cfg["epochs"]+1)
    filename = "test.npz" if test else "logits.npz"
    pending = any(not (out/f"fold{f}"/f"epoch-{s/2:.1f}"/filename).exists()
                  for f in range(N) for s in steps)
    worker = None
    if pending:
        worker = subprocess.Popen([str(a.gpu_python), "-B", "-u", str(Path(__file__).with_name("st1_gpu.py")),
                                   str(out), a.stage, str(a.batch), str(dest)], cwd=ROOT)
    try:
        try:
            if a.stage != "extend":
                st1_cpu.run(out, train + query, parts, y, names, vectors, test)
                if a.lexical == "svr":
                    st1_svr.run(out, train, query, parts, names, test)
        except Exception:
            if worker and worker.poll() is None:
                traceback.print_exc()
                print("CPU failed. Letting GPU finish before exit. Rerun to reuse checkpoints.", flush=True)
                worker.wait()
            raise
        if worker and worker.wait():
            raise SystemExit("GPU failed. Fix the error above and rerun the same command.")
    except KeyboardInterrupt:
        if worker and worker.poll() is None:
            worker.terminate()
            worker.wait()
        raise
    report(out, train, query, names, cfg, test, a.lexical, dest)


if __name__ == "__main__":
    main()
