#!/usr/bin/env python
"""
TifBERT vs BulkRNABERT embedding comparison on GTEx samples.

Evaluates, with identical donor-aware CV folds for every model:
  - linear probing (fine tissue = SMTSD, coarse tissue = SMTSD prefix)
  - kNN classification / retrieval (cosine)
  - K-means clustering (ARI / NMI / silhouette)
  - pairwise similarity structure (within vs between tissue, AUROC)
  - cross-model agreement (RSA Spearman, linear CKA, kNN overlap)
  - effective rank / participation ratio
  - donor signature (controlling for tissue)
  - paired statistical tests (donor-cluster bootstrap, McNemar)
  - dimension-matched control (TifBERT PCA -> 256 dims)
  (kNN/UMAP use mean-centred cosine; PCA models skip StandardScaler)
"""

import os
import re
import glob
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm
from scipy.stats import spearmanr, binomtest
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
    roc_auc_score,
    classification_report,
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

TIFBERT_DIR = "/home/mohsen/work/yorku/bulkGeneFormer/gtex_embeddings/train/"
BULKRNABERT_DIR = "/home/mohsen/work/yorku/BulkRNABert/embeddings_GTEx/smtsd/"
OUTPUT_DIR = "/home/mohsen/work/yorku/bulkGeneFormer/vs_other/comparison_results3"

N_SPLITS = 5
RANDOM_STATE = 42
K_VALUES = [3, 5, 10, 15, 20]
PRIMARY_K = 10                 # k used for the summary table / paired tests

# Tissues with fewer samples than this are dropped (needed for stratified CV;
# with 300 samples and ~50 SMTSD categories some tissues have 1-2 samples,
# which is what made the original n_splits < 2 check fail).
MIN_SAMPLES_PER_TISSUE = 5

USE_DONOR_GROUPING = True      # donor-aware folds (no donor in train and test)
TUNE_C = False                 # True: choose C by inner 3-fold CV (slower)
USE_WINDOW_VARIANT = True      # extra TifBERT variant: all 31 windows concatenated -> PCA
PCA_MATCH_DIM = 256            # dimension-matched control (BulkRNABERT has 256)
N_BOOT = 2000
UMAP_DO = True

# Pairs for paired significance tests (model_a, model_b)
COMPARE_PAIRS = [
    ("TifBERT_windows_PCA256", "BulkRNABERT"),   # primary
    ("TifBERT", "BulkRNABERT"),                  # ablation
    ("TifBERT_PCA256", "BulkRNABERT"),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(RANDOM_STATE)
rng = np.random.default_rng(RANDOM_STATE)


def out(name):
    return os.path.join(OUTPUT_DIR, name)


# ============================================================
# 1. LOADING
# ============================================================

def to_str(v):
    if isinstance(v, torch.Tensor):
        v = v.item()
    if isinstance(v, bytes):
        v = v.decode()
    return str(v)


def norm_id(s):
    """Normalise sample IDs so tiny formatting differences don't break the join."""
    return str(s).strip().upper().replace(".", "-").replace("_", "-")


def load_dir(directory, desc, extra_keys=()):
    files = sorted(glob.glob(os.path.join(directory, "*.pt")))
    if not files:
        raise FileNotFoundError(f"No .pt files in {directory}")

    recs = []
    for path in tqdm(files, desc=desc):
        d = torch.load(path, map_location="cpu", weights_only=False)
        rec = {
            "sample_id": to_str(d["sample_id"]),
            "emb": d["mean"].detach().cpu().float().numpy(),
        }
        for k in extra_keys:
            rec[k] = to_str(d[k])
        recs.append(rec)

    df = pd.DataFrame(recs)
    df["key"] = df["sample_id"].map(norm_id)
    if df["key"].duplicated().any():
        raise ValueError(f"Duplicate sample IDs in {directory}")
    return df


tif_df = load_dir(TIFBERT_DIR, "Loading TifBERT")
bulk_df = load_dir(BULKRNABERT_DIR, "Loading BulkRNABERT", ("SMTSD", "SMTSD_ID"))

print("TifBERT per-sample shape:", tif_df.iloc[0]["emb"].shape)
print("BulkRNABERT per-sample shape:", bulk_df.iloc[0]["emb"].shape)
assert bulk_df.iloc[0]["emb"].ndim == 1, "BulkRNABERT 'mean' should be 1-D"

matched = pd.merge(
    tif_df.rename(columns={"emb": "emb_tif", "sample_id": "sample_id_tif"}),
    bulk_df.rename(columns={"emb": "emb_bulk", "sample_id": "sample_id_bulk"}),
    on="key",
    how="inner",
    validate="one_to_one",
)

print("\n========== MATCHING SUMMARY ==========")
print("TifBERT samples:", len(tif_df))
print("BulkRNABERT samples:", len(bulk_df))
print("Matched:", len(matched))

if len(matched) == 0:
    print("TifBERT IDs (first 5):", tif_df["sample_id"].head().tolist())
    print("BulkRNABERT IDs (first 5):", bulk_df["sample_id"].head().tolist())
    raise ValueError("No matching samples. Compare the ID formats printed above.")

# ---- Tissue labels (from BulkRNABERT metadata only) ----
matched["sample_id"] = matched["key"]
matched["tissue_fine"] = matched["SMTSD"]
# "Brain - Cortex" -> "Brain", "Skin - Sun Exposed (Lower leg)" -> "Skin"
matched["tissue_coarse"] = matched["SMTSD"].map(
    lambda s: re.split(r"\s+-\s+", s)[0].strip()
)


def extract_donor_id(sample_id):
    m = re.match(r"^(GTEX-[A-Z0-9]+)", str(sample_id).upper())
    return m.group(1) if m else None


matched["donor_id"] = matched["sample_id"].map(extract_donor_id)

# ---- Drop very rare tissues ----
counts = matched["tissue_fine"].value_counts()
rare = counts[counts < MIN_SAMPLES_PER_TISSUE]
if len(rare):
    print(f"\nDropping {len(rare)} tissues with < {MIN_SAMPLES_PER_TISSUE} samples "
          f"({int(rare.sum())} samples):")
    print(rare.to_string())
matched = matched[matched["tissue_fine"].isin(counts[counts >= MIN_SAMPLES_PER_TISSUE].index)]
matched = matched.reset_index(drop=True)

if len(matched) < 20:
    raise ValueError("Too few samples left after filtering; lower MIN_SAMPLES_PER_TISSUE.")

y_fine = matched["tissue_fine"].values.astype(str)
y_coarse = matched["tissue_coarse"].values.astype(str)
sample_ids = matched["sample_id"].values
donor_ids = matched["donor_id"].values
N = len(matched)

print("\n========== FINAL DATA ==========")
print("Samples:", N)
print("Fine tissues:", len(np.unique(y_fine)), "| coarse tissues:", len(np.unique(y_coarse)))
print("Donors:", pd.Series(donor_ids).nunique(), "(None =", int(pd.Series(donor_ids).isna().sum()), ")")
print(matched["tissue_fine"].value_counts().to_string())

matched[["sample_id", "SMTSD", "SMTSD_ID", "tissue_coarse", "donor_id"]].to_csv(
    out("sample_metadata.csv"), index=False
)

# ---- Embedding matrices ----
tif_raw = list(matched["emb_tif"].values)
if tif_raw[0].ndim == 2:
    X_tif = np.stack([e.mean(axis=0) for e in tif_raw])           # [31,768] -> [768]
else:
    X_tif = np.stack(tif_raw)
X_bulk = np.stack(matched["emb_bulk"].values)

MODELS = OrderedDict()
MODELS["TifBERT"] = X_tif
MODELS["BulkRNABERT"] = X_bulk

# Dimension-matched control (unsupervised PCA, no labels used).
n_comp = min(PCA_MATCH_DIM, N - 1, X_tif.shape[1])
MODELS["TifBERT_PCA256"] = PCA(n_components=n_comp, random_state=RANDOM_STATE).fit_transform(
    StandardScaler().fit_transform(X_tif)
)

# Variant keeping per-window information instead of averaging windows away.
if USE_WINDOW_VARIANT and tif_raw[0].ndim == 2:
    try:
        flat = np.stack([e.reshape(-1) for e in tif_raw])
        n_comp_w = min(PCA_MATCH_DIM, N - 1)
        MODELS["TifBERT_windows_PCA256"] = PCA(
            n_components=n_comp_w, random_state=RANDOM_STATE
        ).fit_transform(StandardScaler().fit_transform(flat))
    except ValueError as e:
        print("Skipping window variant:", e)

# PCA outputs have decaying variance by design. Re-standardising each component
# (StandardScaler) would whiten 256 noisy components fit on ~N samples, so these
# models get one global scalar instead and skip StandardScaler downstream.
PRESCALED = {"TifBERT_PCA256", "TifBERT_windows_PCA256"}
for _m in PRESCALED & set(MODELS):
    MODELS[_m] = MODELS[_m] / MODELS[_m].std()

print("\nModels:", {k: v.shape for k, v in MODELS.items()})

LABELS = OrderedDict([("fine", y_fine), ("coarse", y_coarse)])

# ============================================================
# 2. SHARED CV FOLDS
# ============================================================

class_counts = pd.Series(y_fine).value_counts()
n_splits = min(N_SPLITS, int(class_counts.min()))
if n_splits < 2:
    raise ValueError("Need >= 2 samples per tissue for CV.")

donors_ok = (
    USE_DONOR_GROUPING
    and pd.Series(donor_ids).notna().all()
    and len(np.unique(donor_ids)) >= n_splits
)

if donors_ok:
    print("\nUsing StratifiedGroupKFold (donor-aware).")
    splits = list(
        StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
        ).split(np.zeros(N), y_fine, groups=donor_ids)
    )
else:
    print("\nUsing StratifiedKFold (possible donor leakage).")
    splits = list(
        StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
        ).split(np.zeros(N), y_fine)
    )

# ============================================================
# 3. LINEAR PROBE
# ============================================================

def make_clf(model):
    if TUNE_C:
        lr = LogisticRegressionCV(
            Cs=[1e-3, 1e-2, 1e-1, 1, 10], cv=3, max_iter=3000,
            class_weight="balanced", scoring="balanced_accuracy",
            random_state=RANDOM_STATE,
        )
    else:
        lr = LogisticRegression(
            max_iter=3000, C=1.0, class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    scaler = "passthrough" if model in PRESCALED else StandardScaler()
    return Pipeline([("scaler", scaler), ("lr", lr)])


def metric_dict(y_true, pred):
    return {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, pred, average="weighted", zero_division=0),
    }


def linear_probe(X, y, model, label_name):
    preds = np.full(len(y), "", dtype=object)
    fold_rows = []
    for fold, (tr, te) in enumerate(splits):
        clf = make_clf(model)
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[te])
        preds[te] = p
        fold_rows.append({"fold": fold + 1, **metric_dict(y[te], p)})
    preds = preds.astype(str)

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(out(f"{model}_{label_name}_linear_probe_folds.csv"), index=False)

    summary = metric_dict(y, preds)
    summary["fold_bal_acc_std"] = fold_df["balanced_accuracy"].std()

    rep = pd.DataFrame(classification_report(y, preds, zero_division=0, output_dict=True)).T
    rep.to_csv(out(f"{model}_{label_name}_classification_report.csv"))
    pd.DataFrame({"sample_id": sample_ids, "true": y, "pred": preds}).to_csv(
        out(f"{model}_{label_name}_linear_predictions.csv"), index=False
    )
    print(f"[linear/{label_name}] {model}: acc={summary['accuracy']:.4f} "
          f"bal_acc={summary['balanced_accuracy']:.4f} macroF1={summary['macro_f1']:.4f}")
    return summary, preds


# ============================================================
# 4. kNN (vectorised, cosine)
# ============================================================

def knn_eval(X, y, model, label_name):
    classes, y_int = np.unique(y, return_inverse=True)
    kmax = max(K_VALUES)

    top = np.zeros((len(y), kmax), dtype=int)
    train_class_count = np.zeros(len(y), dtype=int)

    for tr, te in splits:
        assert len(tr) >= kmax
        # centre with the TRAIN-fold mean: removes the large shared offset that
        # makes raw cosine near 1 for every pair (unfair to uncentred embeddings)
        mu = X[tr].mean(axis=0, keepdims=True)
        sim = normalize(X[te] - mu) @ normalize(X[tr] - mu).T
        idx = np.argpartition(-sim, kmax - 1, axis=1)[:, :kmax]
        rows = np.arange(len(te))[:, None]
        order = np.argsort(-sim[rows, idx], axis=1)
        idx = idx[rows, order]
        top[te] = tr[idx]
        bc = np.bincount(y_int[tr], minlength=len(classes))
        train_class_count[te] = bc[y_int[te]]

    results, primary_pred = [], None
    for k in K_VALUES:
        nb = y_int[top[:, :k]]
        rel = (nb == y_int[:, None]).astype(float)

        votes = np.array([np.bincount(r, minlength=len(classes)).argmax() for r in nb])
        pred = classes[votes]

        precision = rel.mean(axis=1)
        recall = np.where(train_class_count > 0, rel.sum(axis=1) / np.maximum(train_class_count, 1), 0.0)
        cum_prec = np.cumsum(rel, axis=1) / np.arange(1, k + 1)
        denom = np.minimum(train_class_count, k)
        # AP = 0 when nothing relevant is retrieved (the original skipped these, inflating mAP)
        ap = np.where(denom > 0, (cum_prec * rel).sum(axis=1) / np.maximum(denom, 1), 0.0)

        results.append({
            "model": model, "label": label_name, "k": k,
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "precision_at_k": precision.mean(),
            "recall_at_k": recall.mean(),
            "map_at_k": ap.mean(),
        })
        if k == PRIMARY_K:
            primary_pred = pred

    df = pd.DataFrame(results)
    pd.DataFrame({"sample_id": sample_ids, "true": y, "pred": primary_pred}).to_csv(
        out(f"{model}_{label_name}_knn{PRIMARY_K}_predictions.csv"), index=False
    )
    return df, primary_pred


# ============================================================
# 5. CLUSTERING
# ============================================================
CLUSTER_LABELS = {}
def clustering_eval(X, model):
    Xs = X if model in PRESCALED else StandardScaler().fit_transform(X)
    Xn = normalize(X - X.mean(axis=0, keepdims=True), norm="l2")
    res = {"model": model}
    for lname, y in LABELS.items():
        km = KMeans(n_clusters=len(np.unique(y)), n_init=20, random_state=RANDOM_STATE)
        cl = km.fit_predict(Xs)
        CLUSTER_LABELS[(model, lname)] = cl
        res[f"ARI_{lname}"] = adjusted_rand_score(y, cl)
        res[f"NMI_{lname}"] = normalized_mutual_info_score(y, cl)
        # silhouette of the TRUE tissue labels: how well-separated tissues are
        res[f"silhouette_true_{lname}"] = silhouette_score(Xn, y, metric="cosine")
    return res


# ============================================================
# 6. SIMILARITY STRUCTURE
# ============================================================

IU = np.triu_indices(N, k=1)


def cos_matrix(X, center):
    Z = X - X.mean(axis=0, keepdims=True) if center else X
    Z = normalize(Z, norm="l2")
    return Z @ Z.T


same_fine = (y_fine[:, None] == y_fine[None, :])[IU]
same_coarse = (y_coarse[:, None] == y_coarse[None, :])[IU]


def similarity_eval(X, model):
    row = {"model": model}
    for center, tag in [(False, "raw"), (True, "centered")]:
        S = cos_matrix(X, center)[IU]
        row[f"within_fine_{tag}"] = S[same_fine].mean()
        row[f"between_fine_{tag}"] = S[~same_fine].mean()
        row[f"diff_fine_{tag}"] = row[f"within_fine_{tag}"] - row[f"between_fine_{tag}"]
        # Scale-free: P(sim(same tissue pair) > sim(different tissue pair))
        row[f"pair_AUROC_fine_{tag}"] = roc_auc_score(same_fine, S)
        row[f"pair_AUROC_coarse_{tag}"] = roc_auc_score(same_coarse, S)
    return row


# ============================================================
# 7. CROSS-MODEL AGREEMENT
# ============================================================

def linear_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro"))


def knn_overlap(Xa, Xb, k=PRIMARY_K):
    def nbrs(X):
        S = cos_matrix(X, True)
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, axis=1)[:, :k]

    A, B = nbrs(Xa), nbrs(Xb)
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(A, B)])


def agreement_eval(names):
    rows = []
    S = {m: cos_matrix(MODELS[m], True)[IU] for m in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rho, p = spearmanr(S[a], S[b])
            rows.append({
                "model_a": a, "model_b": b,
                "RSA_spearman": rho,
                "RSA_p_descriptive": p,   # pairs are not independent -> descriptive only
                "linear_CKA": linear_cka(MODELS[a], MODELS[b]),
                f"knn{PRIMARY_K}_overlap": knn_overlap(MODELS[a], MODELS[b]),
            })
    return pd.DataFrame(rows)


# ============================================================
# 8. EFFECTIVE RANK
# ============================================================

def embedding_stats(X, model):
    Xc = X - X.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Xc, compute_uv=False)
    eig = sv ** 2
    p = eig / eig.sum()
    pp = p[p > 0]
    return {
        "model": model,
        "embedding_dim": X.shape[1],
        "effective_rank": float(np.exp(-np.sum(pp * np.log(pp)))),
        "participation_ratio": float(eig.sum() ** 2 / np.sum(eig ** 2)),
        "PC1_variance": p[0],
        "top5_variance": p[:5].sum(),
        "top10_variance": p[:10].sum(),
        "top20_variance": p[:20].sum(),
    }


# ============================================================
# 9. DONOR SIGNATURE (controlling for tissue)
# ============================================================

def donor_eval(X, model):
    if pd.Series(donor_ids).isna().any():
        return None
    S = cos_matrix(X, True)[IU]
    same_d = (donor_ids[:, None] == donor_ids[None, :])[IU]
    # Different COARSE tissue, so same-donor brain subregions don't inflate the signal
    wd = same_d & ~same_coarse     # same donor, different coarse tissue
    bd = ~same_d & ~same_coarse    # different donor, different coarse tissue
    if wd.sum() == 0 or bd.sum() == 0:
        return None
    return {
        "model": model,
        "same_donor_diff_coarse_sim": S[wd].mean(),
        "diff_donor_diff_coarse_sim": S[bd].mean(),
        "donor_signature": S[wd].mean() - S[bd].mean(),
        "n_same_donor_diff_coarse_pairs": int(wd.sum()),
        "n_diff_donor_diff_coarse_pairs": int(bd.sum()),
    }


# ============================================================
# 10. PAIRED STATISTICAL TESTS
# ============================================================

def paired_tests(y, pred_a, pred_b, name_a, name_b, tag):
    ca, cb = pred_a == y, pred_b == y
    b_only = int((ca & ~cb).sum())      # a right, b wrong
    c_only = int((~ca & cb).sum())      # a wrong, b right
    p_mcn = binomtest(b_only, b_only + c_only, 0.5).pvalue if (b_only + c_only) > 0 else 1.0

    # Cluster bootstrap over donors (samples from one donor are not independent)
    if pd.Series(donor_ids).notna().all():
        groups = pd.Series(np.arange(len(y))).groupby(donor_ids).apply(list).to_dict()
        keys = list(groups.keys())
        draw = lambda: np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
    else:
        draw = lambda: rng.integers(0, len(y), len(y))

    d_acc, d_bal = [], []
    for _ in range(N_BOOT):
        idx = draw()
        d_acc.append(accuracy_score(y[idx], pred_a[idx]) - accuracy_score(y[idx], pred_b[idx]))
        d_bal.append(balanced_accuracy_score(y[idx], pred_a[idx]) - balanced_accuracy_score(y[idx], pred_b[idx]))

    def ci(v):
        return np.percentile(v, [2.5, 97.5])

    lo_a, hi_a = ci(d_acc)
    lo_b, hi_b = ci(d_bal)
    return {
        "comparison": f"{name_a} - {name_b}", "task": tag,
        "acc_diff": accuracy_score(y, pred_a) - accuracy_score(y, pred_b),
        "acc_diff_CI95_low": lo_a, "acc_diff_CI95_high": hi_a,
        "bal_acc_diff": balanced_accuracy_score(y, pred_a) - balanced_accuracy_score(y, pred_b),
        "bal_acc_diff_CI95_low": lo_b, "bal_acc_diff_CI95_high": hi_b,
        "a_only_correct": b_only, "b_only_correct": c_only,
        "mcnemar_exact_p": p_mcn,
    }


# ============================================================
# RUN EVERYTHING
# ============================================================

linear_rows, knn_frames = [], []
linear_preds, knn_preds = {}, {}

for model, X in MODELS.items():
    for lname, y in LABELS.items():
        s, p = linear_probe(X, y, model, lname)
        linear_rows.append({"model": model, "label": lname, **s})
        linear_preds[(model, lname)] = p

        kdf, kp = knn_eval(X, y, model, lname)
        knn_frames.append(kdf)
        knn_preds[(model, lname)] = kp

linear_df = pd.DataFrame(linear_rows)
knn_df = pd.concat(knn_frames, ignore_index=True)
linear_df.to_csv(out("linear_probe_results.csv"), index=False)
knn_df.to_csv(out("knn_results.csv"), index=False)
print("\nLinear probe:\n", linear_df.to_string(index=False))
print("\nkNN:\n", knn_df.to_string(index=False))

cluster_df = pd.DataFrame([clustering_eval(X, m) for m, X in MODELS.items()])
cluster_df.to_csv(out("clustering_results.csv"), index=False)
print("\nClustering:\n", cluster_df.to_string(index=False))

sim_df = pd.DataFrame([similarity_eval(X, m) for m, X in MODELS.items()])
sim_df.to_csv(out("similarity_results.csv"), index=False)
print("\nSimilarity:\n", sim_df.to_string(index=False))

for m, X in MODELS.items():
    np.save(out(f"{m}_cosine_similarity.npy"), cos_matrix(X, False))

agree_df = agreement_eval(list(MODELS.keys()))
agree_df.to_csv(out("cross_model_agreement.csv"), index=False)
print("\nCross-model agreement:\n", agree_df.to_string(index=False))

stats_df = pd.DataFrame([embedding_stats(X, m) for m, X in MODELS.items()])
stats_df.to_csv(out("embedding_statistics.csv"), index=False)
print("\nEmbedding statistics:\n", stats_df.to_string(index=False))

donor_rows = [r for r in (donor_eval(X, m) for m, X in MODELS.items()) if r is not None]
if donor_rows:
    donor_df = pd.DataFrame(donor_rows)
    donor_df.to_csv(out("donor_signature.csv"), index=False)
    print("\nDonor signature:\n", donor_df.to_string(index=False))

# ---- Paired tests ----
test_rows = []
for a, b in COMPARE_PAIRS:
    if a not in MODELS or b not in MODELS:
        continue
    for lname, y in LABELS.items():
        test_rows.append(paired_tests(y, linear_preds[(a, lname)], linear_preds[(b, lname)], a, b, f"linear_{lname}"))
        test_rows.append(paired_tests(y, knn_preds[(a, lname)], knn_preds[(b, lname)], a, b, f"knn{PRIMARY_K}_{lname}"))
tests_df = pd.DataFrame(test_rows)
tests_df.to_csv(out("paired_tests.csv"), index=False)
print("\nPaired tests:\n", tests_df.to_string(index=False))

# ============================================================
# 11. BOOTSTRAP CIs FOR THE MAIN TABLE (donor-cluster, shared draws)
# ============================================================

N_BOOT_CI = 1000
TABLE_MODELS = ["TifBERT_windows_PCA256", "BulkRNABERT", "TifBERT", "TifBERT_PCA256"]
TABLE_MODELS = [m for m in TABLE_MODELS if m in MODELS]

# shared bootstrap index sets (resample donors, keep all their samples)
if pd.Series(donor_ids).notna().all():
    _groups = pd.Series(np.arange(N)).groupby(donor_ids).apply(list).to_dict()
    _keys = list(_groups.keys())
    BOOT_IDX = [np.concatenate([_groups[_keys[i]]
                                for i in rng.integers(0, len(_keys), len(_keys))])
                for _ in range(N_BOOT_CI)]
else:
    BOOT_IDX = [rng.integers(0, N, N) for _ in range(N_BOOT_CI)]

# full pairwise matrices (centred cosine) for AUROC bootstrap
_S_full = {m: cos_matrix(MODELS[m], True) for m in TABLE_MODELS}
_same_f = y_fine[:, None] == y_fine[None, :]
_same_c = y_coarse[:, None] == y_coarse[None, :]


def _boot_auroc(S, same, idx):
    sub = S[np.ix_(idx, idx)]
    lab = same[np.ix_(idx, idx)]
    iu = np.triu_indices(len(idx), k=1)
    keep = idx[iu[0]] != idx[iu[1]]          # drop self-pairs created by resampling
    s, l = sub[iu][keep], lab[iu][keep]
    return roc_auc_score(l, s)


def _metric_fn(model, metric, lname):
    y = LABELS[lname]
    if metric == "linear":
        p = linear_preds[(model, lname)]
        return lambda idx: balanced_accuracy_score(y[idx], p[idx])
    if metric == "knn":
        p = knn_preds[(model, lname)]
        return lambda idx: balanced_accuracy_score(y[idx], p[idx])
    if metric == "ari":
        c = CLUSTER_LABELS[(model, lname)]
        def _ari(idx):
            u = np.unique(idx)              # drop duplicates created by resampling
            return adjusted_rand_score(y[u], c[u])
        return _ari
    if metric == "auroc":
        same = _same_f if lname == "fine" else _same_c
        return lambda idx: _boot_auroc(_S_full[model], same, idx)


METRICS = [("linear", "fine"), ("linear", "coarse"), ("knn", "fine"), ("knn", "coarse"),
           ("ari", "fine"), ("ari", "coarse"), ("auroc", "fine"), ("auroc", "coarse")]

boot_vals, point = {}, {}
for m in TABLE_MODELS:
    for metric, lname in METRICS:
        fn = _metric_fn(m, metric, lname)
        point[(m, metric, lname)] = fn(np.arange(N))
        boot_vals[(m, metric, lname)] = np.array([fn(idx) for idx in BOOT_IDX])

ci_rows = []
for (m, metric, lname), v in boot_vals.items():
    lo, hi = np.percentile(v, [2.5, 97.5])
    ci_rows.append({"model": m, "metric": metric, "label": lname,
                    "estimate": point[(m, metric, lname)], "ci_low": lo, "ci_high": hi})
ci_df = pd.DataFrame(ci_rows)
ci_df.to_csv(out("table_metrics_with_ci.csv"), index=False)

# paired differences: primary model minus BulkRNABERT
diff_rows = []
ref, base = "TifBERT_windows_PCA256", "BulkRNABERT"
if ref in TABLE_MODELS and base in TABLE_MODELS:
    for metric, lname in METRICS:
        d = boot_vals[(ref, metric, lname)] - boot_vals[(base, metric, lname)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        # two-sided bootstrap p (fraction of resamples on the other side of 0)
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        diff_rows.append({"metric": metric, "label": lname,
                          "diff": point[(ref, metric, lname)] - point[(base, metric, lname)],
                          "ci_low": lo, "ci_high": hi, "boot_p": max(p, 1 / N_BOOT_CI)})
diff_df = pd.DataFrame(diff_rows)
diff_df.to_csv(out("table_diff_vs_bulkrnabert.csv"), index=False)
print("\nPaired differences (primary - BulkRNABERT):\n", diff_df.to_string(index=False))

# LaTeX rows: "0.690 [0.640, 0.740]" with best per column in bold
_names = {"TifBERT_windows_PCA256": "TifBERT (31 windows, PCA-256)",
          "BulkRNABERT": "BulkRNABERT (256-d)",
          "TifBERT": "TifBERT (mean-pooled, 768-d)",
          "TifBERT_PCA256": "TifBERT (mean-pooled, PCA-256)"}
best = {(mt, ln): max(TABLE_MODELS, key=lambda m: point[(m, mt, ln)]) for mt, ln in METRICS}
lines = []
for m in TABLE_MODELS:
    cells = []
    for mt, ln in METRICS:
        r = ci_df[(ci_df.model == m) & (ci_df.metric == mt) & (ci_df.label == ln)].iloc[0]
        est = f"{r.estimate:.3f}"
        if best[(mt, ln)] == m:
            est = f"\\textbf{{{est}}}"
        cells.append(f"{est} \\ci{{{r.ci_low:.2f}}}{{{r.ci_high:.2f}}}")
    lines.append(f"{_names[m]} & " + " & ".join(cells) + r" \\")
    if m == "BulkRNABERT":
        lines.append(r"\midrule" + "\n" + r"\multicolumn{9}{l}{\emph{Ablation: mean-pooling over windows}} \\")
open(out("table_latex_rows.tex"), "w").write("\n".join(lines))
print("\nLaTeX rows written to", out("table_latex_rows.tex"))

# ---- Per-tissue F1 (linear probe, fine) ----
classes_fine = np.unique(y_fine)
per_tissue = pd.DataFrame({
    "tissue": classes_fine,
    "n_samples": [int((y_fine == c).sum()) for c in classes_fine],
})
for m in MODELS:
    per_tissue[f"F1_{m}"] = f1_score(
        y_fine, linear_preds[(m, "fine")], labels=classes_fine, average=None, zero_division=0
    )
if "TifBERT" in MODELS and "BulkRNABERT" in MODELS:
    per_tissue["F1_diff_Tif_minus_Bulk"] = per_tissue["F1_TifBERT"] - per_tissue["F1_BulkRNABERT"]
per_tissue.sort_values("n_samples", ascending=False).to_csv(out("per_tissue_f1.csv"), index=False)

# ---- Consolidated summary (one row per model) ----
summary = pd.DataFrame({"model": list(MODELS.keys())})
for lname in LABELS:
    lp = linear_df[linear_df["label"] == lname].set_index("model")
    kp = knn_df[(knn_df["label"] == lname) & (knn_df["k"] == PRIMARY_K)].set_index("model")
    summary[f"linear_{lname}_acc"] = summary["model"].map(lp["accuracy"])
    summary[f"linear_{lname}_bal_acc"] = summary["model"].map(lp["balanced_accuracy"])
    summary[f"linear_{lname}_macroF1"] = summary["model"].map(lp["macro_f1"])
    summary[f"knn{PRIMARY_K}_{lname}_bal_acc"] = summary["model"].map(kp["balanced_accuracy"])
    summary[f"knn{PRIMARY_K}_{lname}_mAP"] = summary["model"].map(kp["map_at_k"])
summary = (summary.merge(cluster_df, on="model")
                  .merge(sim_df, on="model")
                  .merge(stats_df, on="model"))
summary.to_csv(out("FINAL_MODEL_COMPARISON.csv"), index=False)

# ============================================================
# PLOTS
# ============================================================

PALETTE = np.vstack([plt.cm.tab20(np.arange(20)),
                     plt.cm.tab20b(np.arange(20)),
                     plt.cm.tab20c(np.arange(20))])


def embed_grid(coords, labels, title, fname, xlabel, ylabel):
    names = list(coords.keys())
    uniq = np.unique(labels)
    cmap = {u: PALETTE[i % len(PALETTE)] for i, u in enumerate(uniq)}
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 5.5), squeeze=False)
    for ax, m in zip(axes[0], names):
        for u in uniq:
            idx = labels == u
            ax.scatter(coords[m][idx, 0], coords[m][idx, 1], s=22, alpha=0.8,
                       color=cmap[u], label=u)
        ax.set_title(f"{m}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    handles, labs = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out(fname), dpi=300, bbox_inches="tight")
    plt.close(fig)


pca_coords = {}
for m, X in MODELS.items():
    pca_coords[m] = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(
        X if m in PRESCALED else StandardScaler().fit_transform(X)
    )
embed_grid(pca_coords, y_coarse, "PCA colored by coarse tissue", "PCA_coarse_tissue.png", "PC1", "PC2")

if UMAP_DO:
    try:
        import umap.umap_ as umap

        umap_coords = {}
        for m, X in MODELS.items():
            umap_coords[m] = umap.UMAP(
                n_neighbors=15, min_dist=0.1, n_components=2,
                metric="cosine", random_state=RANDOM_STATE,
            ).fit_transform(normalize(X - X.mean(axis=0, keepdims=True), norm="l2"))
            np.save(out(f"{m}_UMAP.npy"), umap_coords[m])
        embed_grid(umap_coords, y_coarse, "UMAP colored by coarse tissue",
                   "UMAP_coarse_tissue.png", "UMAP 1", "UMAP 2")
        embed_grid(umap_coords, y_fine, "UMAP colored by fine tissue (SMTSD)",
                   "UMAP_fine_tissue.png", "UMAP 1", "UMAP 2")
    except ImportError:
        print("UMAP not installed (pip install umap-learn); skipping UMAP plots.")

# Similarity matrices sorted by tissue so block structure is visible
order = np.lexsort((y_fine, y_coarse))
names = list(MODELS.keys())
fig, axes = plt.subplots(1, len(names), figsize=(5.5 * len(names), 5), squeeze=False)
for ax, m in zip(axes[0], names):
    S = cos_matrix(MODELS[m], True)[np.ix_(order, order)]
    vmin, vmax = np.percentile(S[IU], [2, 98])
    im = ax.imshow(S, aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax)
    ax.set_title(f"{m}\n(centered cosine, sorted by tissue)")
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(out("similarity_matrices.png"), dpi=300)
plt.close(fig)

# Key-metric bar chart
key_cols = [c for c in [
    "linear_fine_bal_acc", "linear_coarse_bal_acc",
    f"knn{PRIMARY_K}_fine_bal_acc", f"knn{PRIMARY_K}_coarse_bal_acc",
    "ARI_coarse", "NMI_coarse", "pair_AUROC_fine_centered",
] if c in summary.columns]
fig, ax = plt.subplots(figsize=(1.8 * len(key_cols) + 2, 5))
w = 0.8 / len(summary)
for i, (_, r) in enumerate(summary.iterrows()):
    ax.bar(np.arange(len(key_cols)) + i * w, [r[c] for c in key_cols], w, label=r["model"])
ax.set_xticks(np.arange(len(key_cols)) + w * (len(summary) - 1) / 2)
ax.set_xticklabels(key_cols, rotation=30, ha="right")
ax.set_ylim(0, 1.05)
ax.legend()
ax.set_title("Key metrics by model")
fig.tight_layout()
fig.savefig(out("key_metrics_bar.png"), dpi=300)
plt.close(fig)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)
print(summary.T.to_string())
print("\nResults saved to:", OUTPUT_DIR)
print("Evaluation completed successfully!")