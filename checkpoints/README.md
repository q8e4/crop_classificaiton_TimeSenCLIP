# checkpoints/

Gitignored: 32 MB of published weights, fetched rather than committed.

```bash
python scripts/setup/download_weights.py
# -> checkpoints/TimeSenCLIP_1x1.ckpt   32,708,583 bytes
```

That file is the **TSMixAug 1x1 multispectral** model, the
`T=12 / MS / TimeSenCLIP-P1` row of the paper's Table 3: 8,169,472 parameters,
`spectral_embedding.1.weight` of shape `(512, 10)` and `time_pos_encoding` of
shape `(1, 12, 512)`. `docs/RESULTS.md` section 1 records how that was
established, and `verify/encoder_bit_exact.py` proves the loaded model is
upstream's to the last bit.
