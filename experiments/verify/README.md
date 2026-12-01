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

```bash
python verify/prompt_geometry.py
python verify/preprocessing_bit_exact.py
python verify/encoder_bit_exact.py
python verify/pipeline_equivalence.py --with-clip
python verify/upstream_bugs.py
```

The two deviations `pipeline_equivalence.py` reports are deliberate and
documented: the input clamp (we follow training, upstream's eval does not) and
`T = 1`, which we construct differently from upstream. Both are in
`docs/RESULTS.md` section 2c.
