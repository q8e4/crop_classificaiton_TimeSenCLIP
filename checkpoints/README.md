# checkpoints/

Gitignored: 32 MB of published weights, fetched rather than committed.

```bash
python inference/download_weights.py
# -> checkpoints/TimeSenCLIP_1x1.ckpt   32,708,583 bytes
```

That file is the **TSMixAug 1x1 multispectral** model, the
`T=12 / MS / TimeSenCLIP-P1` row of the paper's Table 3: 8,169,472 parameters,
`spectral_embedding.1.weight` of shape `(512, 10)` and `time_pos_encoding` of
shape `(1, 12, 512)`. `docs/RESULTS.md` section 1 records how that was
established.

The proof that the loaded model is upstream's to the last bit
(`verify/encoder_bit_exact.py`, `0.000e+00` on 1,571 inputs, all 80 weight
tensors identical) is no longer in this repository — it needed a clone of the
upstream repo to diff against. It is in git history on the `census-pipeline`
branch.
