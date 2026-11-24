"""One command to reproduce every number, figure, and submission CSV across Tasks 1-3.

Usage (from repo root or inside kode/):
    python kode/run_all.py              # run Tasks 1, 2, and 3 in order
    python kode/run_all.py --task 1     # only Task 1 (regression: delivery time)
    python kode/run_all.py --task 2     # only Task 2 (classification: fraud detection)
    python kode/run_all.py --task 3     # only Task 3 (clustering: customer segmentation)
    python kode/run_all.py --task 3 --quick   # Task 3 quick mode (~3 min, reproduces cluster.csv)

Data folder: set env DATA_DIR to the folder holding the lecturer's .csv.gz files; otherwise
data/raw/, data/, data_uts_ml/, and ~/Downloads/data_uts_ml are checked automatically.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

KODE = Path(__file__).resolve().parent
ROOT = KODE.parent
OUTPUTS = KODE / "outputs"
LAPORAN_FIG = KODE / "laporan" / "figures"


def find_data_dir(patterns: tuple[str, ...]) -> Path:
    """Locate the raw data folder matching all required glob patterns."""
    cands = []
    if os.environ.get("DATA_DIR"):
        cands.append(Path(os.environ["DATA_DIR"]))
    cands += [
        ROOT / "data" / "raw",
        ROOT / "data",
        KODE / "data",
        ROOT / "data_uts_ml",
        Path.home() / "Downloads" / "data_uts_ml",
    ]
    for c in cands:
        if c.is_dir() and all(list(c.glob(p)) for p in patterns):
            return c.resolve()
    need = ", ".join(patterns)
    sys.exit(f"Raw data ({need}) not found. Put the files in data/raw/ or set DATA_DIR.")


def run_task1(quick: bool = False) -> None:
    """Task 1 (regression): execute kode/regresi.ipynb with cwd=data_dir so find_file()
    picks up the raw train/test files automatically without modifying the notebook."""
    del quick
    data_dir = find_data_dir(("regresi_train*", "regresi_test*"))
    nb = KODE / "regresi.ipynb"
    out_dir = OUTPUTS / "regresi"
    out_dir.mkdir(parents=True, exist_ok=True)
    LAPORAN_FIG.mkdir(parents=True, exist_ok=True)

    env = {**os.environ, "DATA_DIR": str(data_dir), "PYTHONIOENCODING": "utf-8"}
    print(f"[Task 1] Executing {nb.relative_to(ROOT)} (data: {data_dir})")
    t0 = time.time()
    # nbconvert starts the kernel in the notebook's own directory (resources['metadata']['path']),
    # so execute a temporary copy inside data_dir so find_file() sees regresi_train/test there.
    tmp_nb = data_dir / "_run_all_regresi_tmp.ipynb"
    shutil.copy2(nb, tmp_nb)
    try:
        subprocess.run(
            [
                sys.executable, "-m", "jupyter", "nbconvert",
                "--to", "notebook", "--execute",
                "--ExecutePreprocessor.timeout=-1",
                "--output-dir", str(out_dir),
                "--output", nb.name,
                str(tmp_nb),
            ],
            cwd=data_dir,
            env=env,
            check=True,
        )
    finally:
        tmp_nb.unlink(missing_ok=True)

    # Move generated prediction CSV and artifacts out of data_dir into their repo locations
    gen_csv = data_dir / "prediksi_regresi.csv"
    if not gen_csv.exists():
        sys.exit(f"[Task 1] Expected output not found: {gen_csv}")
    shutil.move(str(gen_csv), str(ROOT / "prediksi_regresi.csv"))

    gen_out = data_dir / "output"
    if gen_out.is_dir():
        for item in gen_out.iterdir():
            dest = out_dir / item.name
            if item.is_file():
                shutil.copy2(item, dest)
                if item.suffix.lower() == ".png":
                    shutil.copy2(item, LAPORAN_FIG / item.name)
                item.unlink()
        try:
            gen_out.rmdir()
        except OSError:
            pass

    print(f"[Task 1] Done in {(time.time() - t0) / 60:.1f} min -> prediksi_regresi.csv")


def run_task2(quick: bool = False) -> None:
    """Task 2 (classification): execute kode/klasifikasi_fraud.ipynb."""
    del quick
    data_dir = find_data_dir(("klasifikasi_train.csv.gz", "klasifikasi_test.csv.gz"))
    nb = KODE / "klasifikasi_fraud.ipynb"
    out_dir = OUTPUTS / "klasifikasi"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = {
        **os.environ,
        "DATA_DIR": str(data_dir),
        "OUT_DIR": str(ROOT),
        "PYTHONIOENCODING": "utf-8",
    }
    print(f"[Task 2] Executing {nb.relative_to(ROOT)} (data: {data_dir})")
    t0 = time.time()
    subprocess.run(
        [
            sys.executable, "-m", "jupyter", "nbconvert",
            "--to", "notebook", "--execute",
            "--ExecutePreprocessor.timeout=-1",
            "--output-dir", str(out_dir),
            str(nb),
        ],
        cwd=KODE,
        env=env,
        check=True,
    )

    if not (ROOT / "prediksi_klasifikasi.csv").exists():
        sys.exit("[Task 2] Expected output not found: prediksi_klasifikasi.csv")
    print(f"[Task 2] Done in {(time.time() - t0) / 60:.1f} min -> prediksi_klasifikasi.csv")


def run_task3(quick: bool = False) -> None:
    """Task 3 (clustering): delegate to kode/clustering/run_all.py."""
    data_dir = find_data_dir(("clustering.csv.gz",))
    script = KODE / "clustering" / "run_all.py"
    cmd = [sys.executable, str(script)]
    if quick:
        cmd.append("--quick")

    env = {**os.environ, "DATA_DIR": str(data_dir), "PYTHONIOENCODING": "utf-8"}
    print(f"[Task 3] Executing {script.relative_to(ROOT)} (quick={quick}, data: {data_dir})")
    t0 = time.time()
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)

    if not (ROOT / "cluster.csv").exists():
        sys.exit("[Task 3] Expected output not found: cluster.csv")
    print(f"[Task 3] Done in {(time.time() - t0) / 60:.1f} min -> cluster.csv")


TASKS = {
    1: run_task1,
    2: run_task2,
    3: run_task3,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", type=int, choices=sorted(TASKS), default=None, help="run only one task (1, 2, or 3)")
    ap.add_argument("--quick", action="store_true", help="pass --quick to Task 3 (reproduces cluster.csv in ~3 min)")
    args = ap.parse_args()

    selected = [args.task] if args.task else sorted(TASKS)
    t_all = time.time()
    for t in selected:
        TASKS[t](quick=args.quick)
    print(f"All requested tasks ({selected}) completed in {(time.time() - t_all) / 60:.1f} min.")


if __name__ == "__main__":
    main()
