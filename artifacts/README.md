# artifacts/

Gitignored build products.

| file | what | how to rebuild |
|---|---|---|
| `text_classifiers.pt` | CLIP text embeddings for every taxonomy x prompt bank, 1.9 MB | `python experiments/setup/build_text_classifier.py` |
| `kz_probe.joblib` | the fitted linear probe, 17 KB | `python experiments/kazakhstan/crop_predictor.py fit ...` |

`text_classifiers.pt` is what lets inference run without CLIP installed at all:
build it once on a machine that has CLIP, copy the file, and the inference host
needs only torch, numpy, einops, h5py, pandas and scikit-learn.
