"""Zero-shot classification head and metrics.

TimeSenCLIP is trained to put a Sentinel-2 pixel time series into the *CLIP
ViT-B/32 image embedding space* (it is aligned against frozen CLIP embeddings of
LUCAS ground-level photos).  Classification is therefore ordinary CLIP zero-shot:
encode class names with the CLIP text encoder and take the cosine similarity.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

# Prompt banks, verbatim from upstream `src/utils/prompt_template.py`.
# Upstream `zeroshot.py` selects `list(template_generic.items())[0]`, i.e.
# "class_names" -- the bare class name with no prompt wrapper.
PROMPT_TEMPLATES: Dict[str, List[str]] = {
    "class_names": ["{}"],
    "Generic": [
        "a photo of  {}.", "a photo of a {}.", "a photo of an {}.",
        "an image of  {}.", "an image of a {}.", "an image of an {}.",
    ],
    "LC_Generic": [
        "a land cover photo of {}.", "a land cover photo of a {}.",
        "a land cover photo of an {}.", "a land cover image of {}.",
        "a land cover image of a {}.", "a land cover image of an {}.",
    ],
    "SAT_Generic": [
        "a centered satellite photo of  {}.", "a centered satellite photo of a {}.",
        "a centered satellite photo of an {}.", "a satellite photo of  {}.",
        "a satellite photo of a {}.", "a satellite photo of an {}.",
    ],
    "Generic_SATGeneric": [
        "a centered satellite photo of  {}.", "a centered satellite photo of a {}.",
        "a centered satellite photo of an {}.", "a satellite photo of  {}.",
        "a satellite photo of a {}.", "a satellite photo of an {}.",
        "a photo of  {}.", "a photo of a {}.", "a photo of an {}.",
        "an image of  {}.", "an image of a {}.", "an image of an {}.",
    ],
    "LU_Generic": [
        "a land use photo of {}.", "a land use photo of a {}.",
        "a land use photo of an {}.", "a land use image of {}.",
        "a land use image of a {}.", "a land use image of an {}.",
    ],
}

DEFAULT_TEMPLATE = "class_names"


@torch.no_grad()
def build_text_classifier(
    clip_model,
    class_names: Sequence[str],
    template: str | Sequence[str] = DEFAULT_TEMPLATE,
    device: str = "cpu",
) -> torch.Tensor:
    """Encode class names into a (num_classes, dim) L2-normalised text matrix.

    Each class name is rendered through every prompt in the bank; the resulting
    embeddings are L2-normalised, averaged, then re-normalised (standard CLIP
    zero-shot ensembling).
    """
    import clip  # OpenAI CLIP; imported lazily so the encoder works without it

    prompts = PROMPT_TEMPLATES[template] if isinstance(template, str) else list(template)

    weights = []
    for name in class_names:
        texts = [p.format(name) for p in prompts]
        tokens = clip.tokenize(texts).to(device)
        emb = clip_model.encode_text(tokens).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        emb = emb.mean(dim=0)
        emb = emb / emb.norm()
        weights.append(emb)

    return torch.stack(weights, dim=0)


def logits_from_embeddings(
    image_embeddings: torch.Tensor,
    text_classifier: torch.Tensor,
) -> torch.Tensor:
    """Upstream similarity score: cosine / 2 + 1, mapping [-1, 1] -> [0, 1.5].

    The affine map is monotonic so it does not change the argmax, but it makes
    every score positive, which is what `normalize_logits` relies on.
    """
    z = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)
    return (z @ text_classifier.T) / 2 + 1


def normalize_logits(logits: torch.Tensor) -> torch.Tensor:
    """Upstream's per-class calibration: divide each column by its mean.

    WARNING -- this is *transductive*: it uses the whole evaluation set at once,
    so it is not available when classifying a single sample, and it leaks the
    test-set class prior.  Upstream `zeroshot.py` reports both raw and
    normalised accuracy; the normalised number is the higher one.
    """
    return logits / (logits.mean(0, keepdim=True) + 1e-6)


# ── Metrics ──────────────────────────────────────────────────────────────────

def topk_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: Sequence[int] = (1, 5),
) -> Dict[int, float]:
    """Top-k accuracy as a fraction in [0, 1]. Ignores targets < 0.

    `k` values above the number of classes are clipped, so this is safe for
    small taxonomies.
    """
    valid = targets >= 0
    if valid.sum() == 0:
        return {k: float("nan") for k in topk}
    logits, targets = logits[valid], targets[valid]

    n_classes = logits.size(1)
    maxk = min(max(topk), n_classes)
    pred = logits.topk(maxk, dim=1, largest=True, sorted=True).indices
    correct = pred.eq(targets.view(-1, 1).expand_as(pred))

    n = targets.size(0)
    return {k: float(correct[:, :min(k, n_classes)].any(dim=1).float().sum()) / n
            for k in topk}


def per_class_report(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_names: Sequence[str],
) -> tuple[Dict[str, dict], float, float]:
    """Per-class precision/recall/F1 plus mean-per-class recall.

    Returns (report, average_class_accuracy, overall_accuracy).  Classes with no
    support are reported but excluded from the average -- upstream divides by the
    full class count instead, which silently deflates the score for taxonomies
    whose test split does not cover every class (bioregion: 8 of 12 present).
    """
    from sklearn.metrics import precision_recall_fscore_support

    valid = targets >= 0
    logits, targets = logits[valid], targets[valid]

    pred = logits.argmax(dim=1).cpu().numpy()
    true = targets.cpu().numpy()

    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=labels, zero_division=0,
    )

    report = {
        class_names[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in labels
    }

    present = [i for i in labels if support[i] > 0]
    avg_cls_acc = float(np.mean([recall[i] for i in present])) if present else float("nan")
    overall = float((pred == true).mean()) if len(true) else float("nan")
    return report, avg_cls_acc, overall


@torch.no_grad()
def encode_batches(
    model,
    loader,
    device: str = "cpu",
    time_frames: int = 12,
    amp: bool = False,
) -> tuple[torch.Tensor, Dict[str, list]]:
    """Run the encoder over a DataLoader, returning (N, dim) embeddings + metadata."""
    embs, meta = [], {}
    autocast = torch.autocast(device_type=device.split(":")[0], dtype=torch.float16,
                              enabled=amp)
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with autocast:
            e = model.inference(x)
        embs.append(e.float().cpu())
        for k, v in batch.items():
            if k == "image":
                continue
            meta.setdefault(k, []).extend(
                v.tolist() if isinstance(v, torch.Tensor) else list(v)
            )
    return torch.cat(embs, dim=0), meta
