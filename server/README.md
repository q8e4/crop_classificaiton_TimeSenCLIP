# Running the Akmola census on the server

Everything needed to take the 1,615,363-pixel census from a laptop-sized HDF5 to
per-field rasters and honest out-of-fold metrics, on a Linux box with a GPU.

```
server/
  setup.sh                 .venv + dependencies + Jupyter kernel
  requirements-server.txt  what setup.sh installs (torch handled separately)
  check_env.py             pre-flight: CUDA, inputs, RAM, disk
  run_pipeline.sh          the run itself, stages numbered as below
  explore_results.ipynb    read the results in Jupyter
```

---

## Read this before you start: what the GPU does and does not do

The pipeline has two very different halves, and they want different hardware.

| stage | what it is | GPU? |
|---|---|---|
| **2.** encoder: 1.6 M pixels → 1.6 M vectors of 512 numbers | 8,169,472-parameter transformer, one forward pass per pixel | **yes, a large win** |
| **3+4.** head: 512 numbers → 4 probabilities, five times | `LogisticRegression`, 2,052 parameters | **no — and it would not help** |

Stage 2 is real neural-network compute and the 3090 will chew through it in
minutes where the laptop needed hours. That is the whole reason to move to the
server.

Stage 3 is scikit-learn. There is no CUDA path in scikit-learn, and more
importantly there is nothing for a GPU to accelerate: lbfgs fitting 2,052
parameters converges in seconds. What stage 3 actually ran out of on the laptop
was **RAM**, not compute — scikit-learn needs the whole training matrix
resident and cannot stream it. So on the server the upgrade is not the GPU, it
is the memory:

| rows the head trains on | RAM needed | where |
|---:|---:|---|
| 40,000 | 0.3 GiB | the laptop, after two OOM kills |
| 500,000 | 4.1 GiB | a 16 GiB server |
| 1,615,363 (every pixel) | 13.2 GiB | a 32 GiB+ server |

`run_pipeline.sh` reads `/proc/meminfo` and picks a `--fit-sample` that fits.
Override with `FIT_SAMPLE=0` for every pixel.

### And a caution about what more pixels buys

It is worth saying plainly, because the answer is counter-intuitive: training
on 1.6 M pixels instead of 250,000 will **not** make the model meaningfully
more accurate.

The project already measured how accuracy scales with pixels per field:

```
F(k) = 74.39 - 16.97/sqrt(k)        macro-F1 against pixels per field
```

- at k = 500 (the old page):  **73.6**
- at k = 7,513 (this census):  **74.2**

A gain of 0.6 points, against a combined run-to-run standard deviation of about
4.0 points. It is not measurable. The curve plateaus near k = 100 and we were
already past it.

The accuracy ceiling is set by **198 labelled fields in about 61 spatial
clusters**, not by pixel count — pixels inside one field are nearly duplicates
of each other, so a thousand of them carry barely more information than fifty.

What the census genuinely buys is the **picture**: complete coverage of every
polygon on a regular lattice, which is what makes per-field raster images
possible at all. That is the deliverable. Expect the metrics to land within
noise of the old page's, and treat that agreement as confirmation rather than
disappointment.

---

## A. Copy the inputs

From the laptop, repository root to repository root. About **525 MB**:

```bash
rsync -avP --relative \
    data/prepared/kz2025_allpx_s3.h5 \
    checkpoints/TimeSenCLIP_1x1.ckpt \
    data/kz_labels.csv \
    data/kz_fields.csv \
    user@server:/path/to/TimeSenCLIP_inference/
```

Plus the code itself (`git push` / `git clone`, or rsync the tree).

**Do not copy `artifacts/emb_allpx_s3.npy`.** It is 3.31 GB and the GPU
regenerates it from the 492 MB HDF5 in minutes. Copying it would be the slowest
possible way to get it there.

`outputs/viz_colour.npz` (63 MB) is optional — it caches the RGB stretch and
saves one pass over the HDF5. Copy it if the link is fast; skip it otherwise,
the server will rebuild it.

Note that `kz_fields.csv`, `kz_labels.csv` and the HDF5 carry the survey data
you decided to keep off GitHub. Moving them to the server is fine; just don't
let them reach the repository's remote.

## B. Set up the environment

```bash
cd /path/to/TimeSenCLIP_inference
bash server/setup.sh
source .venv/bin/activate
python server/check_env.py
```

`setup.sh` creates `.venv`, installs the dependencies, and registers a Jupyter
kernel named **TimeSenCLIP (venv)**. It is idempotent — safe to re-run.

The torch CUDA wheel is roughly **2.5 GB**; the script prints a warning before
it downloads. If the driver is too old for the default wheel:

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu121 bash server/setup.sh
```

`check_env.py` should print `ready.` It fails loudly on a CPU-only torch, a
missing input, or less than 5 GiB of free disk.

## C. Run it

```bash
bash server/run_pipeline.sh
```

Stages, in the order of the plan:

```
stage 2    every pixel -> 512-d vector            GPU      -> artifacts/emb_allpx_s3.npy
stage 3+4  five heads, out-of-fold, metrics       CPU/RAM  -> printed to stdout
stage 5a   per-field PNGs                         CPU      -> outputs/viz_raster/
```

Useful variants:

```bash
FIT_SAMPLE=0 bash server/run_pipeline.sh     # train on every pixel (needs ~16 GiB)
bash server/run_pipeline.sh --stage 2        # only build the embedding cache
bash server/run_pipeline.sh --stage 34       # cache already exists, skip to the folds
nohup bash server/run_pipeline.sh > run.log 2>&1 &    # survive a dropped ssh session
```

It is resumable: stage 2 reuses an existing cache after checking its row count
and that its tail is not all zeros.

Watch for this line — it is the result:

```
OUT-OF-FOLD  field macro-F1 XX.X  accuracy XX.X%   pixel macro-F1 XX.X
```

## D. Look at the results

```bash
jupyter lab      # pick the "TimeSenCLIP (venv)" kernel
```

Open `server/explore_results.ipynb`. It reads `outputs/viz_raster/fields.json`
and the PNGs; it recomputes nothing.

## E. Bring the pictures back

```bash
rsync -avP user@server:/path/to/TimeSenCLIP_inference/outputs/viz_raster/ \
           outputs/viz_raster/
```

That folder is what the web page is built from.

---

## Why stage 2 writes a head you should ignore

`inference/predict.py fit` is the documented way to build the embedding cache,
and it also fits a head on **all** the data as a side effect. That head
(`artifacts/kz_head_allpx.joblib`) is a smoke test proving the chain
`HDF5 → encoder → head → predictions` works end to end at 1.6 M rows. Its
metrics are 1.000 across the board by construction, because it was scored on
the same fields it was trained on.

The page never loads it. The only numbers that count come from stage 3+4, where
five heads each train on four fifths of the spatial clusters and predict the
fifth they have never seen.

## Troubleshooting

**`torch.cuda.is_available()` is False** — the CPU-only wheel got installed.
`pip uninstall torch` and re-run `setup.sh` with an explicit `TORCH_INDEX`.

**Killed, exit 137, during stage 3** — out of memory. Lower it:
`FIT_SAMPLE=200000 bash server/run_pipeline.sh --stage 34`.

**`fields.json` written but PNGs missing** — the run died during stage 5a. The
colour cache survives, so `--stage 34` restarts cheaply.

**Jupyter does not list the kernel** — `jupyter kernelspec list` should show
`timesenclip`. If not, re-run with the venv active:
`python -m ipykernel install --user --name timesenclip`.
