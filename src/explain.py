from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy import sparse


@dataclass
class FeatureContribution:
    feature: str
    weight: float
    value: float
    contribution: float


def _get_feature_union_parts(model_pipeline):
    """
    Expects Pipeline(features=FeatureUnion(...), clf=LogisticRegression)
    Returns list of (name, vectorizer) in the FeatureUnion.
    """
    features = model_pipeline.named_steps["features"]
    parts = features.transformer_list  # list of (name, transformer)
    return parts


def explain_logreg_tfidf_union(model_pipeline, text_norm: str, top_k: int = 8) -> List[FeatureContribution]:
    """
    Returns top positive contributions towards class=1 for a single input text.
    Works for our LogisticRegression + FeatureUnion(TfidfVectorizer...) pipeline.
    """
    clf = model_pipeline.named_steps["clf"]
    coef = clf.coef_.ravel()  # shape (n_features,)

    # Build design row for this single sample
    X = model_pipeline.named_steps["features"].transform([text_norm])  # sparse (1, n_features)

    if not sparse.isspmatrix(X):
        X = sparse.csr_matrix(X)

    # contributions = x_i * w_i for nonzero x_i
    row = X.tocsr()
    idx = row.indices
    vals = row.data

    weights = coef[idx]
    contrib = vals * weights

    # pick top positive contributions
    if len(contrib) == 0:
        return []

    top_pos_idx = np.argsort(-contrib)[: top_k * 3]  # oversample then filter
    picked = []
    for j in top_pos_idx:
        if contrib[j] <= 0:
            continue
        picked.append((idx[j], float(weights[j]), float(vals[j]), float(contrib[j])))
        if len(picked) >= top_k:
            break

    if not picked:
        return []

    # Map global feature index -> feature string
    # FeatureUnion concatenates feature spaces in order of transformer_list.
    parts = _get_feature_union_parts(model_pipeline)

    # Compute boundaries
    sizes = []
    names = []
    for name, vec in parts:
        names.append(name)
        sizes.append(len(vec.get_feature_names_out()))
    offsets = np.cumsum([0] + sizes)  # length len(parts)+1

    def feature_name(global_i: int) -> str:
        # find which part it belongs to
        part_idx = int(np.searchsorted(offsets, global_i, side="right") - 1)
        part_name = names[part_idx]
        local_i = global_i - int(offsets[part_idx])
        vec = parts[part_idx][1]
        feat = vec.get_feature_names_out()[local_i]
        # annotate which vectorizer produced it
        if "char" in part_name:
            return f"(char) {feat}"
        return f"(word) {feat}"

    out: List[FeatureContribution] = []
    for global_i, w, v, c in picked:
        out.append(
            FeatureContribution(
                feature=feature_name(global_i),
                weight=w,
                value=v,
                contribution=c,
            )
        )
    return out
