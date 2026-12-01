# Try it yourself — on this Windows machine

You have **no local Python**, so everything runs through Docker. The image
`tsclip-cpu` is already built and has torch, h5py, pandas, sklearn and CLIP in it.

Use **PowerShell**, not Git Bash — Git Bash mangles container paths (`/work`
becomes `C:/Program Files/Git/work`). If you must use Git Bash, prefix every
docker command with `MSYS_NO_PATHCONV=1`.

---

## 0. Start Docker Desktop

Launch it from the Start menu, wait for the whale icon to go steady, then:

```powershell
cd C:\Users\rus_2\Desktop\projects\TimeSenCLIP_inference
docker images tsclip-cpu
```

You should see `tsclip-cpu   latest   ...   2.63GB`. If it's missing, rebuild it:

```powershell
docker build -t tsclip-cpu -f Dockerfile --build-arg BASE=python:3.11-slim `
    --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
```

---

## 1. Define a shortcut

Every command below is `docker run ...`, so make an alias for the session:

```powershell
function tsc { docker run --rm -v "${PWD}:/work" -w /work tsclip-cpu @args }
```

Now `tsc python experiments/setup/smoke_test.py` runs inside the container against this folder.

---

## 2. Check the install

```powershell
tsc python experiments/setup/smoke_test.py
```

Expect `All checks passed.` at the end. This needs no data — if it fails, stop
and fix that first.

---

## 3. Run on data you already have

419 points (Malta + Luxembourg) are already prepared at
`data/prepared/mt_lu_1x1.h5`:

```powershell
tsc python experiments/europe/infer.py --input data/prepared/mt_lu_1x1.h5 --taxonomy lc
```

Expect ~68% top-1. Try the other taxonomies (`lu`, `crop`) and prompt banks:

```powershell
tsc python experiments/europe/infer.py --input data/prepared/mt_lu_1x1.h5 --taxonomy lu --template Generic_SATGeneric
tsc python experiments/europe/sweep.py  --input data/prepared/mt_lu_1x1.h5 --taxonomy lu
```

---

## 4. Add a new country

Pick one. Sizes and how many official test points each contributes:

| country | download | test points | climate |
|---|---:|---:|---|
| Slovenia | 5.1 GB | 289 | Alpine / Continental |
| Estonia | 8.9 GB | 400 | Boreal |
| Slovakia | 9.8 GB | 435 | Continental |
| Belgium | 10.2 GB | 548 | Atlantic |
| Ireland | 11.2 GB | 745 | Atlantic |
| Lithuania | 11.9 GB | 688 | Boreal / Continental |
| Cyprus | 11.9 GB | 345 | Mediterranean |
| Croatia | 13.4 GB | 635 | Mediterranean / Continental |
| Netherlands | 14.8 GB | 751 | Atlantic |
| Latvia | 16.2 GB | 807 | Boreal |
| Portugal | 25.5 GB | 1058 | Mediterranean |

Full list: <https://datapub.fz-juelich.de/sen4map/country-wise/>

**Download → prepare → delete.** The prepared file is ~1 KB per point, so the
raw file is only needed once:

```powershell
$C = "Slovenia"

curl.exe -L --progress-bar -o "data\raw\$C.h5" `
    "https://datapub.fz-juelich.de/sen4map/country-wise/$C.h5"

tsc python experiments/europe/prepare_sen4map.py `
    --input "data/raw/$C.h5" --output "data/prepared/${C}_1x1.h5" --workers 6

Remove-Item "data\raw\$C.h5"          # reclaim the GBs

tsc python experiments/europe/infer.py --input "data/prepared/${C}_1x1.h5" --taxonomy lc
```

`--workers 6` suits your 4-core/8-thread CPU. Expect roughly 10-30 points/sec,
so Slovenia (289 pts) takes a couple of minutes, Portugal (1058) maybe ten.

---

## 5. Combine several countries

`--input` takes multiple files, so prepare each one then merge at inference time,
or pass them all to `prepare_sen4map.py` at once. The cleanest loop:

```powershell
foreach ($C in @("Slovenia","Estonia","Ireland","Croatia")) {
    curl.exe -L --progress-bar -o "data\raw\$C.h5" `
        "https://datapub.fz-juelich.de/sen4map/country-wise/$C.h5"
    tsc python experiments/europe/prepare_sen4map.py `
        --input "data/raw/$C.h5" --output "data/prepared/${C}_1x1.h5" --workers 6
    Remove-Item "data\raw\$C.h5"
}
```

Peak disk is just the largest single file (~13 GB), never the sum.

Then score them together — `experiments/europe/prepare_sen4map.py` also accepts several raw
inputs in one go if you prefer a single output file:

```powershell
tsc python experiments/europe/infer.py --input data/prepared/Slovenia_1x1.h5 --taxonomy lc
```

---

## 6. Where to look

```
outputs/predictions_<tag>.csv   per point: pred_class, score, top5, true_class, correct
outputs/metrics_<tag>.json      top-1/top-5, per-class precision/recall/F1
```

Open the CSV in Excel, or plot `lon`/`lat` coloured by `pred_class`.

---

## Things that will bite you

- **Git Bash path mangling.** Use PowerShell, or `MSYS_NO_PATHCONV=1`.
- **Docker Desktop not running.** `failed to connect to the docker API` — start it.
- **Disk.** Check before a big download: `Get-PSDrive D`. Keep raw files on `D:`
  if `C:` gets tight; pass an absolute path to `--input`.
- **Single-country results are noisy.** Malta scores 31.7%, Luxembourg 76.5%.
  Combine at least 3-4 countries across climates before believing a number.
- **Prompt bank matters.** Land use gains ~16 points with
  `--template Generic_SATGeneric`. Always check with `sweep.py` first.
