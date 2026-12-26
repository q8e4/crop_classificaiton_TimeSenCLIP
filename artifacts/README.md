# artifacts/

Gitignored build products.

| file | what | how to rebuild |
|---|---|---|
| `kz_head.joblib` | the fitted head for the 500-pixel run, 32 KB | `python experiments/kazakhstan/train_heads.py` |
| `kz_head_allpx.joblib` | the same for the pixel census, 32 KB | as above, against the census HDF5 |
| `emb_allpx_s3.npy` | embedding cache for the census, **3.1 GB** — 1,615,363 × 512 float32 | `python inference/predict.py --cache artifacts/emb_allpx_s3.npy` — about 9 min on the server, 40 min on a laptop CPU |

The head itself is 2,052 numbers: `(512 + 1) × 4`. A `StandardScaler` followed by
`LogisticRegression(C=1, class_weight="balanced")` on top of the frozen encoder.
That is the entire trained part of this project.

`emb_allpx_s3.npy` is the only expensive one, and it is still cheap compared to
re-running the Earth Engine export. Delete it freely if you need the disk.
