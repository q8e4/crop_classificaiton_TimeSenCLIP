# verify/

Proofs, not tests. Each one runs upstream's own code beside ours and reports a
number rather than asserting a vibe. Run from the repository root; `repo/` must
be present (`git clone https://github.com/pallavijain-pj/TimeSenCLIP repo`).

| script | what it proves | result when last run |
|---|---|---|
| `prompt_geometry.py` | why zero-shot fails. Pairwise cosine between the CLIP text anchors — **uses no labels at all**, so it is a property of CLIP, not of our data | 4 crop anchors all above cosine 0.76; `"a field of wheat"` vs `"a photograph of a cat on a sofa"` is 0.595 |
| `preprocessing_bit_exact.py` | the model's **input** equals upstream's. Runs upstream's `BaseSen4MapDataset.get_data`, transcribed verbatim, over all 79 Malta points | `max abs diff = 0.000e+00` |
| `encoder_bit_exact.py` | the model's **output** equals upstream's. Loads the checkpoint into the encoder class imported straight from `repo/src/models/encoder.py` and into ours | `0.000e+00` on 1,571 inputs; all 80 weight tensors identical |
| `pipeline_equivalence.py` | everything else: constants, all six prompt banks byte for byte, class lists **in order**, label maps, the CLIP text classifier, the logit formula | 37 checks passed, 0 failed, 2 deliberate deviations |
| `upstream_bugs.py` | the defects that forced a reimplementation. Actually parses `repo/zeroshot.py` and reports the `SyntaxError` | defects 1–7 confirmed |

The four below concern the 2025 pixel census rather than upstream, so they need
no `repo/` — only `data/prepared/kz2025_allpx_s3.h5`.

| script | what it proves | result when last run |
|---|---|---|
| `encoder_stream_invariance.py` | the streamed encoder in `inference/predict.py` equals the old read-everything path. Cited by that file's docstring | identical at `batch=2048`; ≤ 5.5e-07 drift at other batch sizes from float32 GEMM reduction order, **every** per-pixel and per-field argmax unchanged |
| `gee_lattice_probe.py` | the export really is a lattice, and which one. Measures nearest-neighbour spacing per field | 19.00 / 18.92 / 18.67 m on three fields, isotropic — i.e. 3 × 10 × cos(51°), confirming `STRIDE = 3` computed in EPSG:3857 |
| `wide_reader_roundtrip.py` | `make_pixel_dataset_wide.py` loses nothing between CSV and HDF5, and drops exactly the all-null stride rows | — |
| `embedding_geometry.py` | **where the crop signal is not.** Samples pixels per labelled field and compares same-field / same-crop-other-field / other-crop cosines, decomposes variance, and runs leave-one-field-out nearest centroid | A +0.9561, B +0.9006, C +0.8708 (B−C = 0.37 sd, A−B = 0.75 sd); variance 59.7 % field vs 10.3 % crop; nearest centroid 65.2 %, **below** the 81.3 % majority baseline while `logreg_scaled` reaches 89.9 % |

```bash
python experiments/verify/prompt_geometry.py
python experiments/verify/preprocessing_bit_exact.py
python experiments/verify/encoder_bit_exact.py
python experiments/verify/pipeline_equivalence.py --with-clip
python experiments/verify/upstream_bugs.py

python experiments/verify/encoder_stream_invariance.py
python experiments/verify/gee_lattice_probe.py
python experiments/verify/wide_reader_roundtrip.py
python experiments/verify/embedding_geometry.py --per-field 100 --pairs 50000
```

`embedding_geometry.py` is the one to read before proposing any change to the
embeddings. Its numbers say the crop signal exists but is roughly 5× weaker than
field identity and does not live in the directions of greatest variance — which
is why distance-to-centroid loses to a fitted linear head by 25 points.

The two deviations `pipeline_equivalence.py` reports are deliberate and
documented: the input clamp (we follow training, upstream's eval does not) and
`T = 1`, which we construct differently from upstream. Both are in
`docs/RESULTS.md` section 2c.
