# UTS Machine Learning — Group 13: Regression, Classification, and Clustering

Final submission repository for the Machine Learning midterm exam (Group 13).

## Group Members

| Name | NIM | GitHub | Task |
|---|---|---|---|
| Alifia Humaira Wijayanti | `101032300041` | `alifiaa12` | Task 1: Delivery Time Estimation (Regression) |
| Sandy Hidayatullah | `101032300009` | `sandyxd18` | Task 2: Fraud Detection (Classification) |
| Abdu Fattah Hidayatullah | `101032300039` | `Elheims` | Task 3: Customer Segmentation (Clustering) |

## Repository Layout (`main`)

| Path | Content |
|---|---|
| `laporan.pdf` | Final report (14 pages main body ≤ 18-page limit; 2 pages appendices) |
| `kode/` | All code, `README.md`, `run_all.py`, requirements, LaTeX sources (`kode/laporan/`), outputs, and notes |
| `prediksi_regresi.csv` | Task 1 predictions: `id_paket,p50,p90` (60,000 rows, `p90 >= p50 > 0`) |
| `prediksi_klasifikasi.csv` | Task 2 predictions: `id_transaksi,prob,tandai` (106,674 rows, `0 <= prob <= 1`, `tandai` ∈ `{0, 1}`) |
| `cluster.csv` | Task 3 predictions: `id_pelanggan,cluster` (120,000 rows, integers `0–5` and `-1` for 1,800 bots) |
| `kontribusi.md` | Member roles, pull request links, AI-tool usage, and verification log |

## How to Run Everything (One Command)

### 1. Set up the environment

- **Tasks 1 & 2** (Python 3.11–3.14; Task 2 tested on 3.14.7):

```bash
python -m venv .venv
# Windows (PowerShell/CMD):
.venv\Scripts\python.exe -m pip install -r kode/requirements.txt shap
# Linux / macOS:
# .venv/bin/python -m pip install -r kode/requirements.txt shap
```

- **Task 3** (Python 3.11; tested on 3.11.15):

```bash
python -m venv .venv-clustering
# Windows:
.venv-clustering\Scripts\python.exe -m pip install -r kode/clustering/requirements.txt
# Linux / macOS:
# .venv-clustering/bin/python -m pip install -r kode/clustering/requirements.txt
```

### 2. Place the dataset

Extract `data_uts_ml.zip` into `data/raw/` (git-ignored) or set the `DATA_DIR` environment variable to the folder containing:
- `regresi_train.csv.gz`, `regresi_test.csv.gz`
- `klasifikasi_train.csv.gz`, `klasifikasi_test.csv.gz`
- `clustering.csv.gz`

### 3. Reproduce all numbers, figures, and CSV predictions

Run from the repository root:

```bash
python kode/run_all.py                  # all 3 tasks (Task 1 + Task 2 + Task 3)
```

Or run a single task:

```bash
python kode/run_all.py --task 1         # Task 1: regression notebook + prediksi_regresi.csv (~15–20 min)
python kode/run_all.py --task 2         # Task 2: fraud notebook + prediksi_klasifikasi.csv (~8–24 min)
python kode/run_all.py --task 3         # Task 3: full clustering pipeline + cluster.csv (~65 min)
python kode/run_all.py --task 3 --quick # Task 3 quick mode: reproduces cluster.csv from raw (~3 min)
```

### 4. Fast live reproduction for the oral exam

```bash
python kode/run_all.py --task 3 --quick       # ~3 min: reproduces cluster.csv from raw data
python kode/clustering/11_profiles.py         # <1 min: recomputes Task 3 segment profiles & actions
python kode/clustering/12_cluster_csv.py      # <1 min: writes & verifies cluster.csv
```

See [kode/README.md](kode/README.md) and [kode/clustering/README.md](kode/clustering/README.md) for full details, seeds (`SEED = 42`), library versions, and report compilation instructions.
