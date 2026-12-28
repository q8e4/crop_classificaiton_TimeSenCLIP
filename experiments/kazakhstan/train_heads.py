#!/usr/bin/env python
"""Trainable heads on frozen TimeSenCLIP pixel embeddings — Kazakh crops.

Answers four questions, in order of how much they matter:

  1. LEAKAGE  How much does pixel-level CV inflate the score when pixels from
              the same field (or the same 2 km neighbourhood) land in both
              train and test? Reported first, because it bounds how much of
              any "good" result below is real.
  2. ZOO      Linear / MLP / tree / kNN heads, trained on PIXELS (4,950
              samples) and on FIELD means (198 samples), scored field-level
              under identical spatially-grouped folds.
  3. INPUT    T=12 (5 of 12 months saturate at the clamp) vs T=4 quarterly vs
              T=4 growing-season-only vs T=1. No new parameters.
  4. BINARY   wheat-vs-other, the only framing n=198 can actually support.

Plus a label-permutation control on whatever wins.

Protocol throughout: split at FIELD level (so a field is never in both sides),
grouped by 2 km spatial cluster, StratifiedGroupKFold(5), repeated over seeds,
pooling out-of-fold predictions and scoring once over all fields. Pooling
matters: with 6 barley fields a per-fold macro-F1 is mostly fold-assignment
noise.

    python experiments/kazakhstan/train_heads.py --seeds 10 --out outputs/heads_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np
import pandas as pd
import torch

from timesenclip import load_encoder
from timesenclip.preprocess import _median, normalize

ASTANA_LAT = 51.1694
CANON = ["wheat", "flax", "fallow land", "barley"]


# ── metrics ──────────────────────────────────────────────────────────────────

def macro_f1(yt, yp, n):
    from sklearn.metrics import f1_score
    return f1_score(yt, yp, labels=list(range(n)), average="macro",
                    zero_division=0) * 100


def recalls(yt, yp, n):
    out = []
    for c in range(n):
        m = yt == c
        out.append(100.0 * (yp[m] == c).mean() if m.any() else float("nan"))
    return out


def boot_ci(yt, yp, n, iters=3000, seed=0):
    rng = np.random.default_rng(seed)
    s = [macro_f1(yt[i], yp[i], n)
         for i in (rng.integers(0, len(yt), len(yt)) for _ in range(iters))]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def spatial_groups(lon, lat, km=2.0):
    """Single-linkage connected components at `km`, used as CV groups."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    xy = np.c_[np.radians(lat), np.radians(lon)]
    d = pdist(xy, lambda a, b: 6371.0 * 2 * np.arcsin(np.sqrt(
        np.sin((b[0] - a[0]) / 2) ** 2 +
        np.cos(a[0]) * np.cos(b[0]) * np.sin((b[1] - a[1]) / 2) ** 2)))
    return fcluster(linkage(d, method="single"), t=km, criterion="distance")


# ── the heads ────────────────────────────────────────────────────────────────

class MLPHead:
    """Torch MLP on frozen embeddings, with grouped inner early stopping.

    The epoch count is NOT tuned on the test fold: 20 % of the training fold's
    GROUPS are held out as an inner validation set and the best-macro-F1 state
    is restored. Without that, "how many epochs" becomes a hyperparameter
    fitted on test, which is the most common way this kind of comparison lies.
    """

    def __init__(self, n_cls, hidden=(256,), dropout=0.3, lr=1e-3, wd=1e-4,
                 epochs=200, batch=256, patience=30, balanced=True, seed=0,
                 scale=True):
        self.cfg = dict(hidden=hidden, dropout=dropout, lr=lr, wd=wd,
                        epochs=epochs, batch=batch, patience=patience,
                        balanced=balanced)
        self.n_cls = n_cls
        self.seed = seed
        self.scale = scale

    def _net(self, d_in, n_cls):
        import torch.nn as nn
        layers, d = [], d_in
        for h in self.cfg["hidden"]:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(self.cfg["dropout"])]
            d = h
        layers += [nn.Linear(d, n_cls)]
        return nn.Sequential(*layers)

    def fit(self, X, y, groups=None):
        import torch.nn as nn
        from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
        from sklearn.preprocessing import StandardScaler

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.sc_ = StandardScaler().fit(X) if self.scale else None
        Xs = (self.sc_.transform(X) if self.sc_ else X).astype(np.float32)

        # inner validation split, by group where we have groups
        if groups is not None and len(np.unique(groups)) >= 5:
            sp = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                   random_state=self.seed)
            itr, iva = next(sp.split(Xs, y, groups))
        else:
            sp = StratifiedShuffleSplit(n_splits=1, test_size=0.2,
                                        random_state=self.seed)
            itr, iva = next(sp.split(Xs, y))
        # a validation split that lost a whole class is useless for macro-F1
        if len(np.unique(y[itr])) < self.n_cls:
            itr, iva = np.arange(len(y)), None

        Xtr = torch.from_numpy(Xs[itr])
        ytr = torch.from_numpy(y[itr].astype(np.int64))

        if self.cfg["balanced"]:
            cnt = np.bincount(y[itr], minlength=self.n_cls).astype(np.float64)
            w = len(y[itr]) / (self.n_cls * np.maximum(cnt, 1))
            w[cnt == 0] = 0.0
            wt = torch.tensor(w, dtype=torch.float32)
        else:
            wt = None

        self.net_ = self._net(X.shape[1], self.n_cls)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.cfg["lr"],
                                weight_decay=self.cfg["wd"])
        lossf = nn.CrossEntropyLoss(weight=wt)

        best, best_state, bad = -1.0, None, 0
        bs = min(self.cfg["batch"], len(ytr))
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.cfg["epochs"]):
            self.net_.train()
            perm = torch.randperm(len(ytr), generator=g)
            for i in range(0, len(ytr), bs):
                j = perm[i:i + bs]
                opt.zero_grad()
                lossf(self.net_(Xtr[j]), ytr[j]).backward()
                opt.step()
            if iva is None:
                continue
            self.net_.eval()
            with torch.no_grad():
                pv = self.net_(torch.from_numpy(Xs[iva])).argmax(1).numpy()
            v = macro_f1(y[iva], pv, self.n_cls)
            if v > best:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.cfg["patience"]:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.net_.eval()
        return self

    def scores(self, X):
        Xs = (self.sc_.transform(X) if self.sc_ else X).astype(np.float32)
        with torch.no_grad():
            return torch.softmax(self.net_(torch.from_numpy(Xs)), dim=1).numpy()


class WithinFieldWhitener:
    """ZCA whitening against the WITHIN-FIELD covariance.

    A crop is constant inside a polygon by construction, so any direction along
    which pixels OF THE SAME FIELD disagree is carrying something else: soil
    patches, moisture, slope, sensor noise. Dividing those directions by their
    own standard deviation tells the classifier to stop listening to them.

    Measured motivation on the 2025 census (server/embedding_analysis.ipynb):
    field identity explains 59.7% of the embedding variance, crop identity only
    10.3%, and a cosine-to-class-centroid classifier scores 65.2% against a
    81.3% majority baseline -- the class signal is real but does not live in the
    dominant directions.

    This is the first half of LDA with FIELD, not class, as the grouping. That
    swap is the point: field membership is not a label. Every pixel of all 215
    fields carries it, including the 17 with no usable crop label, so fitting
    this leaks nothing about the target.

    Shrinkage toward a scaled identity keeps the inverse square root stable;
    512x512 from ~10^6 residuals is well conditioned, but a fold that samples
    few pixels is not.

    Caveat worth remembering when reading per-field results: a polygon holding
    TWO crops has real class signal in its within-field variance, and this
    suppresses it. The 30 m inward buffer helps but does not remove the case.
    """

    def __init__(self, shrinkage=0.1):
        self.shrinkage = shrinkage

    def fit(self, X, fields):
        X = np.asarray(X)
        d = X.shape[1]
        uniq = np.unique(fields)
        Sw = np.zeros((d, d), dtype=np.float64)
        # Accumulated field by field: materialising all residuals at once would
        # cost another float64 copy of the training matrix.
        for f in uniq:
            m = fields == f
            if m.sum() < 2:
                continue
            Xg = X[m].astype(np.float64)
            Xg -= Xg.mean(0)
            Sw += Xg.T @ Xg
        dof = max(len(X) - len(uniq), 1)          # one mean lost per field
        Sw /= dof

        mu = np.trace(Sw) / d
        Sw = (1 - self.shrinkage) * Sw + self.shrinkage * mu * np.eye(d)
        w, V = np.linalg.eigh(Sw)
        w = np.maximum(w, 1e-12 * w.max())
        # Accumulated and decomposed in float64 -- 512x512 is cheap and the
        # inverse square root is where precision actually matters -- then kept
        # in float32 for the product below.
        self.W_ = ((V / np.sqrt(w)) @ V.T).astype(np.float32)
        self.n_fields_ = len(uniq)
        return self

    def transform(self, X):
        # float32 deliberately. This product is (n_pixels, 512) @ (512, 512)
        # with n_pixels ~ 79,000 on the 500-px dataset; in float64 the cast
        # copy plus the result is ~650 MB, and loky gives every fold its own
        # process. Four workers over 3.78 GB of container memory got SIGKILLed
        # by the OOM killer, which joblib reports as TerminatedWorkerError.
        # The whitened features feed StandardScaler and lbfgs, neither of
        # which needs the extra digits.
        return np.asarray(X, dtype=np.float32) @ self.W_


class SkHead:
    """Adapter giving every sklearn estimator the same .fit/.scores surface.

    `scores` always returns an (n, n_cls) matrix in canonical class order even
    when the training fold was missing a class. Without that padding, argmax
    over a short matrix silently returns the wrong label — very easy to get
    wrong here, where barley has 6 fields spread over 5 folds.

    `whiten=True` prepends a WithinFieldWhitener, which needs `fields` at fit
    time, and needs at least one field contributing two or more rows -- a
    residual cannot be formed from a single pixel. Both conditions are now
    CHECKED AND RAISE.

    They used to set a `degraded_` flag and carry on with a plain unwhitened
    head. Nothing ever read that flag, and no caller ever passed `fields`, so
    every whitened head was silently a duplicate of logreg_scaled: exactly the
    "row that looks like a measurement and is not" this docstring warned
    about. The second condition was not checked at all, and at field unit --
    one row per field -- it fires: every group is a singleton, Sw comes out
    all zeros, and its inverse square root is a matrix of infinities that
    reaches the classifier as NaN scores.
    """

    def __init__(self, n_cls, make, scale=False, whiten=False, shrinkage=0.1):
        self.n_cls, self.make, self.scale = n_cls, make, scale
        self.whiten, self.shrinkage = whiten, shrinkage

    def fit(self, X, y, groups=None, fields=None):
        from sklearn.preprocessing import StandardScaler

        self.wh_ = None
        if self.whiten:
            if fields is None:
                raise ValueError(
                    "whiten=True needs fields= at fit time; this head is "
                    "pixel-unit only (see PIXEL_ONLY)")
            fields = np.asarray(fields)
            _, counts = np.unique(fields, return_counts=True)
            if not (counts >= 2).any():
                raise ValueError(
                    f"whiten=True needs a field with >=2 rows to form a "
                    f"residual; got {len(counts)} fields, all singletons")
            self.wh_ = WithinFieldWhitener(self.shrinkage).fit(X, fields)
            X = self.wh_.transform(X)

        self.sc_ = StandardScaler().fit(X) if self.scale else None
        self.m_ = self.make()
        self.m_.fit(self.sc_.transform(X) if self.sc_ else X, y)
        return self

    def scores(self, X):
        if self.wh_ is not None:
            X = self.wh_.transform(X)
        Z = self.sc_.transform(X) if self.sc_ else X
        if hasattr(self.m_, "predict_proba"):
            S = self.m_.predict_proba(Z)
        else:
            d = self.m_.decision_function(Z)      # LinearSVC: mean the margins
            S = d if d.ndim == 2 else np.c_[-d, d]
        cls = np.asarray(self.m_.classes_, dtype=int)
        if len(cls) == self.n_cls and (cls == np.arange(self.n_cls)).all():
            return S
        out = np.full((len(Z), self.n_cls), S.min() - 1.0)
        out[:, cls] = S
        return out


def build(name, n_cls, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import LinearSVC

    if name == "logreg":                       # the established reference
        return SkHead(n_cls, lambda: LogisticRegression(
            max_iter=5000, class_weight="balanced", C=1.0))
    if name == "logreg_C0.1":
        return SkHead(n_cls, lambda: LogisticRegression(
            max_iter=5000, class_weight="balanced", C=0.1))
    if name == "logreg_C10":
        return SkHead(n_cls, lambda: LogisticRegression(
            max_iter=5000, class_weight="balanced", C=10.0))
    # linsvc and MLPHead are StandardScaler'd and plain logreg is not, which
    # confounds "hinge/nonlinearity wins" with "scaling helps". These isolate
    # it -- and scaling turns out to be worth ~10 points on its own, so the
    # regularisation path has to be re-swept in the scaled space.
    if name == "logreg_scaled":
        return SkHead(n_cls, lambda: LogisticRegression(
            max_iter=5000, class_weight="balanced", C=1.0), scale=True)
    if name == "logreg_scaled_C0.1":
        return SkHead(n_cls, lambda: LogisticRegression(
            max_iter=5000, class_weight="balanced", C=0.1), scale=True)
    if name == "logreg_scaled_C10":
        return SkHead(n_cls, lambda: LogisticRegression(
            max_iter=5000, class_weight="balanced", C=10.0), scale=True)
    # Standardising equalises per-feature variance; whitening by the WITHIN
    # FIELD covariance instead suppresses whatever varies inside a polygon,
    # where the crop is constant. See WithinFieldWhitener. PIXEL UNIT ONLY --
    # one row per field leaves no within-field residual to estimate.
    if name == "logreg_wfwhiten":
        return SkHead(n_cls, lambda: LogisticRegression(
            max_iter=5000, class_weight="balanced", C=1.0),
            scale=True, whiten=True)
    if name == "logreg_wfwhiten_C10":
        return SkHead(n_cls, lambda: LogisticRegression(
            max_iter=5000, class_weight="balanced", C=10.0),
            scale=True, whiten=True)
    # The closed-form upper bound on linear re-shaping: LDA maximises exactly
    # the ratio a contrastive objective descends towards. If this does not beat
    # logreg_scaled, a linear SupCon projection will not either. Shrinkage is
    # mandatory at 512 features and ~198 effective samples.
    if name == "lda_shrinkage":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return SkHead(n_cls, lambda: LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto"), scale=True)
    # Standardising fixes per-feature variance but leaves the CLIP cone's
    # anisotropy. Whitened PCA removes it outright, and also cuts 512 features
    # down to something ~198 effective samples can support.
    if name in ("logreg_pca32", "logreg_pca64", "logreg_pca128"):
        k = int(name.split("pca")[1])
        from sklearn.decomposition import PCA
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return SkHead(n_cls, lambda: make_pipeline(
            StandardScaler(),
            PCA(n_components=k, whiten=True, random_state=seed),
            LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)))
    if name == "mlp_256_unscaled":          # the mirror control: MLP w/o scaler
        return MLPHead(n_cls, hidden=(256,), dropout=0.3, seed=seed,
                       scale=False)
    if name == "linsvc":
        return SkHead(n_cls, lambda: LinearSVC(class_weight="balanced", C=0.1,
                                        max_iter=20000), scale=True)
    if name == "knn15":
        return SkHead(n_cls, lambda: KNeighborsClassifier(
            n_neighbors=15, metric="cosine", weights="distance"))
    if name == "rf":
        return SkHead(n_cls, lambda: RandomForestClassifier(
            n_estimators=300, class_weight="balanced", min_samples_leaf=2,
            max_features="sqrt", n_jobs=-1, random_state=seed))
    if name == "hgb":
        return SkHead(n_cls, lambda: HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_leaf_nodes=15,
            l2_regularization=1.0, class_weight="balanced",
            early_stopping=False, random_state=seed))
    if name == "mlp_64":
        return MLPHead(n_cls, hidden=(64,), dropout=0.3, seed=seed)
    if name == "mlp_256":
        return MLPHead(n_cls, hidden=(256,), dropout=0.3, seed=seed)
    if name == "mlp_256_64":
        return MLPHead(n_cls, hidden=(256, 64), dropout=0.3, seed=seed)
    if name == "mlp_256_wd":
        return MLPHead(n_cls, hidden=(256,), dropout=0.5, wd=1e-2, seed=seed)
    raise KeyError(name)


HEAVY = {"rf", "hgb"}
# Heads that exist only at pixel unit. The within-field whitener estimates a
# residual from several pixels of one polygon; field unit hands it one row per
# field and there is nothing to estimate. SkHead.fit raises rather than
# quietly returning an unwhitened head, so these must be filtered out of every
# field-unit loop.
PIXEL_ONLY = {"logreg_wfwhiten", "logreg_wfwhiten_C10"}
ZOO = [
    # unscaled linear — the deployed probe's configuration
    "logreg", "logreg_C0.1", "logreg_C10",
    # scaled linear, re-swept (scaling changes the effective penalty)
    "logreg_scaled_C0.1", "logreg_scaled", "logreg_scaled_C10", "linsvc",
    # whitened, dimension-reduced linear
    "logreg_pca32", "logreg_pca64", "logreg_pca128",
    # re-shaped metric: within-field whitening, and LDA as its closed-form
    # limit. The direct test of whether fixing the metric beats fitting a
    # direction in the raw space -- and the cheap upper bound on what a linear
    # contrastive projection could reach.
    "logreg_wfwhiten", "logreg_wfwhiten_C10", "lda_shrinkage",
    # nonlinear
    "knn15", "rf", "hgb",
    "mlp_64", "mlp_256", "mlp_256_64", "mlp_256_wd", "mlp_256_unscaled",
]


# ── aggregation of pixel scores to a field ───────────────────────────────────

def aggregate(S, idx_list, how="mean"):
    """(n_pix, k) pixel scores -> (n_fields, k) field scores."""
    out = np.zeros((len(idx_list), S.shape[1]))
    for i, r in enumerate(idx_list):
        s = S[r]
        if how == "mean":
            out[i] = s.mean(0)
        elif how == "median":
            out[i] = np.median(s, axis=0)
        elif how == "trimmed":
            q = np.sort(s, axis=0)
            lo, hi = max(1, len(s) // 10), len(s) - max(1, len(s) // 10)
            out[i] = q[lo:hi].mean(0)
        elif how == "vote":
            v = np.bincount(s.argmax(1), minlength=S.shape[1])
            out[i] = v / max(v.sum(), 1)
        elif how == "max":
            out[i] = s.max(0)
        else:
            raise KeyError(how)
    return out


# ── one CV run ───────────────────────────────────────────────────────────────

# Each loky worker is a fresh process that imports torch, so peak RSS scales
# with N_JOBS: 8 workers reached 2.8 GB of the container's 3.8 GB and put the
# host under memory pressure. 4 is the safer default; raise it with HEAD_JOBS
# if there is headroom.
N_JOBS = int(os.environ.get("HEAD_JOBS", "4"))


def _fit_fold(name, n_cls, seed, unit, X_pix, X_fld, y, pix_rows, g, tr, te):
    """One CV fold, run in a worker process. Returns (test rows, scores)."""
    torch.set_num_threads(1)
    h = build(name, n_cls, seed)
    if unit == "pixel":
        rtr = np.concatenate([pix_rows[i] for i in tr])
        ytr = np.concatenate([np.full(len(pix_rows[i]), y[i]) for i in tr])
        gtr = np.concatenate([np.full(len(pix_rows[i]), g[i]) for i in tr])
        # Field membership of each training pixel. Not a label: the whitener
        # only needs to know which pixels came from one polygon, so fitting it
        # leaks nothing about the crop.
        ftr = np.concatenate([np.full(len(pix_rows[i]), i) for i in tr])
        h.fit(X_pix[rtr], ytr, groups=gtr, fields=ftr)
        rte = np.concatenate([pix_rows[i] for i in te])
        return rte, h.scores(X_pix[rte])
    h.fit(X_fld[tr], y[tr], groups=g[tr])
    return te, h.scores(X_fld[te])


def _fit_leak_fold(name, n_cls, seed, Xtr, ytr, Xte):
    """One fold of the deliberately-leaky pixel split."""
    torch.set_num_threads(1)
    return build(name, n_cls, seed).fit(Xtr, ytr).scores(Xte).argmax(1)


def run_cv(name, X_pix, X_fld, y, pix_rows, groups, n_cls, seeds,
           unit="pixel", protocol="spatial", folds=5, aggs=("mean",)):
    """Pooled out-of-fold field-level predictions, repeated over seeds.

    unit     'pixel' = fit on individual pixel embeddings (label = its field's)
             'field' = fit on the renormalised mean of a field's pixels
    protocol 'spatial' = StratifiedGroupKFold over 2 km clusters
             'field'   = StratifiedGroupKFold over field id (neighbours may leak)
             'leak'    = StratifiedKFold over PIXELS (same field in both sides)
    """
    from joblib import Parallel, delayed, parallel_config
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    if unit == "field":
        aggs = ("mean",)            # nothing to aggregate; one vector per field
    n_f = len(y)
    res = {a: [] for a in aggs}
    res_pix, last = [], {}

    # One fit per (seed, fold) is independent, and a 4,950x512 lbfgs problem is
    # far too small for 8 BLAS threads to help -- measured: a single fit needs
    # only 69 lbfgs iterations / 6.5 s, yet a 25-fit CV cell took 3,322 s, which
    # points at thread contention rather than slow convergence. One thread per
    # worker, N_JOBS workers: same arithmetic, no oversubscription.
    def par(jobs):
        with parallel_config(backend="loky", n_jobs=N_JOBS,
                             inner_max_num_threads=1):
            return Parallel()(jobs)

    for seed in seeds:
        if protocol == "leak":
            y_pix = np.concatenate([np.full(len(r), y[i])
                                    for i, r in enumerate(pix_rows)])
            row_of = np.concatenate(pix_rows)
            cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
            sp = list(cv.split(row_of, y_pix))
            parts = par(delayed(_fit_leak_fold)(
                name, n_cls, seed, X_pix[row_of[tr]], y_pix[tr],
                X_pix[row_of[te]]) for tr, te in sp)
            oof_pix = np.full(len(row_of), -1)
            for (tr, te), pr in zip(sp, parts):
                oof_pix[te] = pr
            res_pix.append(macro_f1(y_pix, oof_pix, n_cls))
            # field level: re-map pooled pixel predictions back to fields
            S = np.zeros((len(X_pix), n_cls))
            S[row_of, oof_pix] = 1.0
            for a in aggs:
                pf = aggregate(S, pix_rows, a).argmax(1)
                res[a].append(macro_f1(y, pf, n_cls))
                last[a] = pf
            continue

        g = groups if protocol == "spatial" else np.arange(n_f)
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        S_oof = np.zeros((len(X_pix), n_cls)) if unit == "pixel" else None
        F_oof = np.zeros((n_f, n_cls))
        sp = list(cv.split(np.zeros(n_f), y, groups=g))
        parts = par(delayed(_fit_fold)(
            name, n_cls, seed, unit, X_pix, X_fld, y, pix_rows, g, tr, te)
            for tr, te in sp)
        for (tr, te), (rte, sc) in zip(sp, parts):
            if unit == "pixel":
                S_oof[rte] = sc
            else:
                F_oof[te] = sc

        if unit == "pixel":
            y_pix = np.concatenate([np.full(len(r), y[i])
                                    for i, r in enumerate(pix_rows)])
            row_of = np.concatenate(pix_rows)
            res_pix.append(macro_f1(y_pix, S_oof[row_of].argmax(1), n_cls))
            for a in aggs:
                pf = aggregate(S_oof, pix_rows, a).argmax(1)
                res[a].append(macro_f1(y, pf, n_cls))
                last[a] = pf
        else:
            pf = F_oof.argmax(1)
            res["mean"].append(macro_f1(y, pf, n_cls))
            last["mean"] = pf

    # Per-seed scores, not just mean and sd. Heads are compared on the *same*
    # seeds and the same folds, so the comparison is paired -- but a paired
    # test needs the individual draws, and keeping only (mean, sd) throws them
    # away. With sd ~1.4 and differences of ~0.8 between heads, the marginal
    # comparison cannot resolve what the paired one can. Costs two lists.
    out = {"model": name, "unit": unit, "protocol": protocol,
           "n_seeds": len(seeds), "seeds": [int(v) for v in seeds]}
    for a in aggs:
        if res[a]:
            out[f"field_{a}"] = [float(np.mean(res[a])), float(np.std(res[a]))]
            out[f"field_{a}_per_seed"] = [float(v) for v in res[a]]
    if res_pix:
        out["pixel"] = [float(np.mean(res_pix)), float(np.std(res_pix))]
        out["pixel_per_seed"] = [float(v) for v in res_pix]
    if "mean" in last:
        p = last["mean"]
        out["acc"] = float(100.0 * (p == y).mean())
        out["recall"] = [None if np.isnan(v) else round(float(v), 1)
                         for v in recalls(y, p, n_cls)]
        out["pred_counts"] = np.bincount(p, minlength=n_cls).tolist()
        out["_last_pred"] = p
    return out


def fit_eval(name, unit, X_pix, X_fld, y, pix_rows, groups, n_cls,
             tr, te, seed=0, agg="mean"):
    """Train on fields `tr`, return predictions for fields `te`."""
    h = build(name, n_cls, seed)
    if unit == "pixel":
        rtr = np.concatenate([pix_rows[i] for i in tr])
        ytr = np.concatenate([np.full(len(pix_rows[i]), y[i]) for i in tr])
        gtr = np.concatenate([np.full(len(pix_rows[i]), groups[i]) for i in tr])
        ftr = np.concatenate([np.full(len(pix_rows[i]), i) for i in tr])
        h.fit(X_pix[rtr], ytr, groups=gtr, fields=ftr)
        rte = np.concatenate([pix_rows[i] for i in te])
        S = np.zeros((len(X_pix), n_cls))
        S[rte] = h.scores(X_pix[rte])
        return aggregate(S, [pix_rows[i] for i in te], agg).argmax(1)
    h.fit(X_fld[tr], y[tr], groups=groups[tr])
    return h.scores(X_fld[te]).argmax(1)


def nested_select(cands, X_pix, X_fld, y, pix_rows, groups, zone, n_cls,
                  seeds, folds=3):
    """Choose the head on one zone, report it on the other.

    Picking the best of a dozen heads on the same 198 fields you then report is
    worth several points of pure selection bias -- the same trap the prompt
    sweep fell into. Here the head is selected by spatially-grouped CV *inside*
    the selection zone and scored on the other zone, which is >=61.7 km away.
    """
    out = []
    for a, b in (("north", "south"), ("south", "north")):
        sa = np.where(zone == a)[0]
        sb = np.where(zone == b)[0]
        board = []
        for name, unit in cands:
            try:
                r = run_cv(name=name, X_pix=X_pix, X_fld=X_fld[sa], y=y[sa],
                           pix_rows=[pix_rows[i] for i in sa],
                           groups=groups[sa], n_cls=n_cls, seeds=seeds,
                           unit=unit, protocol="spatial", folds=folds)
                board.append((r["field_mean"][0], name, unit))
            except Exception as e:                       # degenerate inner fold
                print(f"    skip {name}/{unit}: {type(e).__name__}")
        board.sort(reverse=True)
        score, name, unit = board[0]
        preds = [fit_eval(name, unit, X_pix, X_fld, y, pix_rows, groups,
                          n_cls, sa, sb, seed=s) for s in seeds]
        f1 = [macro_f1(y[sb], p, n_cls) for p in preds]
        lo, hi = boot_ci(y[sb], preds[0], n_cls)
        maj = np.bincount(y[sa]).argmax()
        out.append({
            "select_on": a, "report_on": b, "winner": f"{name}/{unit}",
            "selection_cv": score, "n_report": int(len(sb)),
            "macro_f1": [float(np.mean(f1)), float(np.std(f1))],
            "ci95_seed0": [lo, hi],
            "majority_macro_f1": macro_f1(y[sb], np.full(len(sb), maj), n_cls),
            "recall": [None if np.isnan(v) else round(float(v), 1)
                       for v in recalls(y[sb], preds[0], n_cls)],
            "leaderboard": [[round(s, 1), f"{n}/{u}"] for s, n, u in board[:5]],
        })
        print(f"  select on {a:<5} -> {name}/{unit} (in-zone CV {score:.1f})")
        print(f"    report on {b:<5} n={len(sb):<4} macro-F1 "
              f"{np.mean(f1):.1f} ±{np.std(f1):.1f}   "
              f"95% CI [{lo:.1f}-{hi:.1f}]   majority "
              f"{out[-1]['majority_macro_f1']:.1f}")
    return out


# ── main ─────────────────────────────────────────────────────────────────────

def encode_variants(raw, checkpoint, device):
    """Build the four input variants and encode each with the frozen encoder."""
    n_b = raw.shape[2]
    flat = raw[:, :, :, 0, 0]                               # (N, 12, 10) raw DN

    variants = {
        "t12":        flat,                                  # as exported
        "t4_quarter": np.stack([_median(flat[:, s:s + 3], axis=1)
                                for s in (0, 3, 6, 9)], axis=1),
        "t4_grow":    flat[:, 4:8],                          # May Jun Jul Aug
        "t1":         _median(flat, axis=1)[:, None],        # annual median
    }

    model = load_encoder(checkpoint, device=device, spectral_bands=n_b)
    out = {}
    for k, v in variants.items():
        T = v.shape[1]
        x = normalize(v.reshape(-1, n_b, 1, 1), clamp=True
                      ).reshape(len(v), T, n_b, 1, 1)
        chunks = []
        with torch.no_grad():
            for i in range(0, len(x), 2048):
                b = torch.from_numpy(np.ascontiguousarray(x[i:i + 2048])).to(device)
                chunks.append(model.inference(b).float().cpu())
        E = torch.cat(chunks)
        out[k] = (E / E.norm(dim=-1, keepdim=True)).numpy()
        print(f"  {k:11s} T={T:2d} -> {out[k].shape}")
    return out


def field_means(E, pix_rows):
    V = np.stack([E[r].mean(0) for r in pix_rows])
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def table(rows, cols, title):
    print(f"\n{title}\n" + "-" * len(title))
    hdr = f"{'model':<14}" + "".join(f"{c:>18}" for c in cols)
    print(hdr)
    for r in rows:
        line = f"{r['model']:<14}"
        for c in cols:
            v = r.get(c)
            line += (f"{v[0]:>12.1f} ±{v[1]:<4.1f}" if isinstance(v, list)
                     else f"{'-':>18}")
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/prepared/kz2025_pixels.h5")
    ap.add_argument("--labels", default="data/kz_labels.csv")
    ap.add_argument("--fields", default="data/kz_fields.csv")
    ap.add_argument("--checkpoint", default="checkpoints/TimeSenCLIP_1x1.ckpt")
    ap.add_argument("--min-support", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="outputs/heads_results.json")
    args = ap.parse_args()
    t0 = time.time()

    # ── embeddings ───────────────────────────────────────────────────────────
    with h5py.File(args.input, "r") as f:
        raw = f["images"][:]
        pix_field = np.array([s.decode() if isinstance(s, bytes) else str(s)
                              for s in f["meta"]["field_id"][:]])
    print(f"pixels {raw.shape} over {len(set(pix_field))} fields")
    print("encoding input variants (frozen encoder, one pass each):")
    EV = encode_variants(raw, args.checkpoint, args.device)

    # ── labels, zones, groups ────────────────────────────────────────────────
    lab = pd.read_csv(args.labels).merge(
        pd.read_csv(args.fields)[["field_id", "lon", "lat"]],
        on="field_id", how="left")
    lab = lab[lab["field_id"].isin(set(pix_field))].reset_index(drop=True)
    assert lab["lat"].notna().all(), "labelled field without geometry"
    vc = lab["crop_en"].value_counts()
    keep = [c for c in CANON if vc.get(c, 0) >= args.min_support]
    lab = lab[lab["crop_en"].isin(keep)].reset_index(drop=True)
    lab["y"] = lab["crop_en"].map({c: i for i, c in enumerate(keep)})
    lab["zone"] = np.where(lab["lat"] >= ASTANA_LAT, "north", "south")
    n_cls = len(keep)
    assert set(lab["y"]) == set(range(n_cls))

    by_field = pd.DataFrame({"f": pix_field, "r": np.arange(len(pix_field))})
    rows_of = {k: v["r"].to_numpy() for k, v in by_field.groupby("f")}
    pix_rows = [rows_of[f] for f in lab["field_id"]]
    y = lab["y"].to_numpy()
    zone = lab["zone"].to_numpy()
    groups = spatial_groups(lab["lon"].to_numpy(), lab["lat"].to_numpy(), 2.0)
    seeds = list(range(args.seeds))

    print(f"\n{len(y)} labelled fields, {sum(len(r) for r in pix_rows)} pixels, "
          f"{n_cls} classes, {len(np.unique(groups))} spatial clusters")
    print(lab.groupby(["crop_en", "zone"]).size().unstack(fill_value=0).to_string())
    maj = np.bincount(y).argmax()
    base = macro_f1(y, np.full(len(y), maj), n_cls)
    print(f"\nbaseline always-'{keep[maj]}': "
          f"{100 * (y == maj).mean():.1f}% acc, {base:.1f}% macro-F1")

    X_pix = EV["t12"]
    X_fld = field_means(X_pix, pix_rows)
    res = {"meta": {"classes": keep, "n_fields": int(len(y)),
                    "n_pixels": int(sum(len(r) for r in pix_rows)),
                    "n_clusters": int(len(np.unique(groups))),
                    "baseline_macro_f1": base, "seeds": args.seeds,
                    "folds": args.folds}}

    def go(**kw):
        r = run_cv(X_pix=X_pix, X_fld=X_fld, y=y, pix_rows=pix_rows,
                   groups=groups, n_cls=n_cls, folds=args.folds, **kw)
        r.pop("_last_pred", None)
        return r

    # ── 1. leakage ───────────────────────────────────────────────────────────
    print("\n=== 1. how much does the wrong split inflate the score? ===")
    leak = []
    for proto in ("leak", "field", "spatial"):
        for m in ("logreg", "logreg_scaled", "mlp_256"):
            r = go(name=m, seeds=seeds[:3], unit="pixel", protocol=proto)
            r["model"] = f"{m} [{proto}]"
            leak.append(r)
            print(f"  {r['model']:<22} pixel {r['pixel'][0]:5.1f}   "
                  f"field {r['field_mean'][0]:5.1f}")
    res["leakage"] = leak

    # ── 2. the zoo ───────────────────────────────────────────────────────────
    print("\n=== 2. model zoo, spatially-grouped, field-level ===")
    zoo = []
    for unit in ("pixel", "field"):
        for m in ZOO:
            if unit == "field" and m in PIXEL_ONLY:
                continue           # no within-field residual at one row/field
            s = seeds[:5] if m in HEAVY else seeds
            r = go(name=m, seeds=s, unit=unit, protocol="spatial",
                   aggs=("mean",) if unit == "field" else ("mean",))
            r["model"] = f"{m}"
            zoo.append(r)
            print(f"  {unit:<6} {m:<14} field {r['field_mean'][0]:5.1f} "
                  f"±{r['field_mean'][1]:.1f}"
                  + (f"   pixel {r['pixel'][0]:5.1f}" if "pixel" in r else "")
                  + f"   [{time.time() - t0:5.0f}s]")
    res["zoo"] = zoo

    # ── 3. aggregation ───────────────────────────────────────────────────────
    print("\n=== 3. pixel -> field aggregation ===")
    aggs = ("mean", "median", "trimmed", "vote", "max")
    agg = []
    for m in ("logreg", "logreg_scaled", "mlp_256"):
        r = go(name=m, seeds=seeds, unit="pixel", protocol="spatial", aggs=aggs)
        r["model"] = m
        agg.append(r)
        print(f"  {m:<12} " + "  ".join(
            f"{a}={r[f'field_{a}'][0]:.1f}" for a in aggs))
    res["aggregation"] = agg

    # ── 4. input variants ────────────────────────────────────────────────────
    print("\n=== 4. input variants (no new parameters) ===")
    inp = []
    for k, E in EV.items():
        Xp, Xf = E, field_means(E, pix_rows)
        for m in ("logreg_scaled", "mlp_256"):
            for unit in ("pixel", "field"):
                r = run_cv(name=m, X_pix=Xp, X_fld=Xf, y=y, pix_rows=pix_rows,
                           groups=groups, n_cls=n_cls, seeds=seeds, unit=unit,
                           protocol="spatial", folds=args.folds)
                r.pop("_last_pred", None)
                r["variant"], r["model"] = k, f"{k}/{m}/{unit}"
                inp.append(r)
                print(f"  {k:<11} {m:<9} {unit:<6} "
                      f"{r['field_mean'][0]:5.1f} ±{r['field_mean'][1]:.1f}")
    res["input_variants"] = inp

    # ── 5. binary wheat vs other ─────────────────────────────────────────────
    print("\n=== 5. wheat vs other ===")
    yb = (y != keep.index("wheat")).astype(int)        # 1 = not wheat
    bb = macro_f1(yb, np.zeros(len(yb), int), 2)
    print(f"  baseline always-wheat: {bb:.1f}% macro-F1 "
          f"({int((yb == 0).sum())} wheat / {int(yb.sum())} other)")
    bins = []
    for m in ("logreg", "logreg_scaled", "linsvc", "mlp_64", "mlp_256", "rf"):
        s = seeds[:5] if m in HEAVY else seeds
        for unit in ("pixel", "field"):
            r = run_cv(name=m, X_pix=X_pix, X_fld=X_fld, y=yb,
                       pix_rows=pix_rows, groups=groups, n_cls=2, seeds=s,
                       unit=unit, protocol="spatial", folds=args.folds)
            p = r.pop("_last_pred", None)
            r["model"] = f"{m}/{unit}"
            if p is not None:
                lo, hi = boot_ci(yb, p, 2)
                r["ci95"] = [lo, hi]
            bins.append(r)
            print(f"  {m:<9} {unit:<6} {r['field_mean'][0]:5.1f} "
                  f"±{r['field_mean'][1]:.1f}   acc {r['acc']:5.1f}   "
                  f"recall wheat/other {r['recall'][0]}/{r['recall'][1]}")
    res["binary"] = {"baseline_macro_f1": bb, "runs": bins}

    # ── 6. permutation control on the best configuration ─────────────────────
    print("\n=== 6. label-permutation control ===")
    best = max([r for r in zoo if "field_mean" in r],
               key=lambda r: r["field_mean"][0])
    print(f"  best zoo config: {best['model']} / {best['unit']} "
          f"= {best['field_mean'][0]:.1f}")
    perm = []
    rng = np.random.default_rng(0)
    for i in range(10):
        yp = y.copy()
        for z in ("north", "south"):                  # shuffle within zone
            m = zone == z
            yp[m] = rng.permutation(yp[m])
        r = run_cv(name=best["model"], X_pix=X_pix, X_fld=X_fld, y=yp,
                   pix_rows=pix_rows, groups=groups, n_cls=n_cls,
                   seeds=[i], unit=best["unit"], protocol="spatial",
                   folds=args.folds)
        perm.append(r["field_mean"][0])
    print(f"  permuted labels: {np.mean(perm):.1f} ± {np.std(perm):.1f}   "
          f"(real {best['field_mean'][0]:.1f})")
    res["permutation"] = {"config": f"{best['model']}/{best['unit']}",
                          "real": best["field_mean"][0],
                          "permuted_mean": float(np.mean(perm)),
                          "permuted_std": float(np.std(perm)),
                          "permuted_runs": [float(v) for v in perm]}

    # ── 7. nested head selection — the honest headline ───────────────────────
    print("\n=== 7. nested selection: pick the head on one zone, score on the "
          "other (>=61.7 km) ===")
    cands = [(m, u) for u in ("pixel", "field") for m in ZOO
             if m not in HEAVY and not (u == "field" and m in PIXEL_ONLY)]
    res["nested"] = nested_select(cands, X_pix, X_fld, y, pix_rows, groups,
                                  zone, n_cls, seeds[:3])

    # Configs fixed in advance, so there is at least one number with no model
    # selection in it at all. logreg/field is what artifacts/kz_probe.joblib
    # actually does today, so it is the number any change has to beat.
    print("\n  pre-committed references, N<->S holdout (no selection):")
    fixed = []
    for m, unit in (("logreg", "field"), ("logreg", "pixel"),
                    ("logreg_scaled", "pixel")):
        for a, b in (("north", "south"), ("south", "north")):
            sa, sb = np.where(zone == a)[0], np.where(zone == b)[0]
            p = fit_eval(m, unit, X_pix, X_fld, y, pix_rows, groups,
                         n_cls, sa, sb)
            f1 = macro_f1(y[sb], p, n_cls)
            lo, hi = boot_ci(y[sb], p, n_cls)
            fixed.append({"model": m, "unit": unit, "train": a, "test": b,
                          "macro_f1": f1, "ci95": [lo, hi], "n": int(len(sb)),
                          "recall": [None if np.isnan(v) else round(float(v), 1)
                                     for v in recalls(y[sb], p, n_cls)]})
            print(f"    {m:<14}{unit:<6} {a} -> {b}  n={len(sb):<4} "
                  f"macro-F1 {f1:5.1f}   95% CI [{lo:.1f}-{hi:.1f}]")
    res["fixed_reference"] = fixed

    # ── summary tables ───────────────────────────────────────────────────────
    table([r for r in zoo if r["unit"] == "pixel"], ["field_mean", "pixel"],
          "pixel-trained, spatially-grouped (field-level macro-F1 | pixel-level)")
    table([r for r in zoo if r["unit"] == "field"], ["field_mean"],
          "field-mean-trained, spatially-grouped (field-level macro-F1)")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(f"\nwrote {args.out}   [{time.time() - t0:.0f}s total]")


if __name__ == "__main__":
    main()
