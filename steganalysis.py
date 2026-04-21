"""
steganalysis.py
─────────────────────────────────────────────────────────────────────────────
Steganalysis Detection Module

Implements four complementary detection techniques:

  1. Histogram Analysis    – Detects anomalous smoothing in pixel-value
                             histogram caused by LSB embedding (pairs of
                             adjacent bins are equalised).
  2. Chi-Square Attack     – Classic WS (Westfeld–Pfitzmann) test: tests
                             whether PoVs (pairs of values) have statistically
                             similar frequencies, indicating LSB manipulation.
  3. Entropy Analysis      – Local block entropy is compared to global
                             entropy; uniform elevation indicates embedding.
  4. ML Classifier         – A Random Forest trained on 20 hand-crafted
                             first-order and co-occurrence statistical features
                             extracted from the image.  Trained on synthetic
                             cover/stego pairs generated on-the-fly.

Each technique returns a probability in [0, 1] and a verdict string.
A combined score is computed as a weighted ensemble.
─────────────────────────────────────────────────────────────────────────────
"""

import math
import warnings
import numpy as np
import cv2
from scipy.stats import chi2

# sklearn is optional; ML analysis degrades gracefully if unavailable
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    _SKLEARN_OK = True
except ImportError:
    _SKLEARN_OK = False


# ═══════════════════════════════════════════════════════════════════════════════
# Feature extraction helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image.copy()


def _histogram(gray: np.ndarray) -> np.ndarray:
    """256-bin histogram normalised to [0,1] sum."""
    h = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    return h / h.sum()


def _local_entropy(gray: np.ndarray, block: int = 16) -> float:
    """Mean Shannon entropy of non-overlapping *block×block* patches."""
    h, w   = gray.shape
    entrop = []
    for r in range(0, h - block + 1, block):
        for c in range(0, w - block + 1, block):
            patch = gray[r:r+block, c:c+block].ravel()
            p     = np.bincount(patch, minlength=256) / patch.size
            p     = p[p > 0]
            entrop.append(-np.sum(p * np.log2(p)))
    return float(np.mean(entrop)) if entrop else 0.0


def _global_entropy(gray: np.ndarray) -> float:
    p = _histogram(gray)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Histogram Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def histogram_analysis(image: np.ndarray) -> dict:
    """
    Detect histogram 'pair smoothing' caused by LSB substitution.

    In a natural image the histogram is smooth but irregular.  LSB embedding
    causes adjacent even-odd bin pairs (2k, 2k+1) to converge toward equal
    counts.  We measure the ratio of even-to-odd bin differences.

    Returns
    -------
    dict with keys: probability, verdict, details
    """
    gray  = _to_gray(image)
    hist  = np.bincount(gray.ravel(), minlength=256).astype(np.float64)

    # Compute absolute differences between adjacent even-odd pairs
    even_bins = hist[0::2]
    odd_bins  = hist[1::2]
    diffs     = np.abs(even_bins - odd_bins)

    # Expected difference for natural images (empirical baseline: ~2% of mean)
    mean_count  = hist.mean()
    pair_ratio  = diffs.mean() / (mean_count + 1e-9)

    # Lower pair_ratio → more equalised → higher suspicion
    # Calibrated: ratio < 0.15 → high probability of embedding
    raw_prob = max(0.0, min(1.0, 1.0 - pair_ratio / 0.30))

    # Histogram flatness (std deviation of normalised hist)
    hist_std = float(np.std(hist / (hist.sum() + 1e-9)))
    flatness = max(0.0, min(1.0, 1.0 - hist_std / 0.02))

    probability = float(np.clip(0.6 * raw_prob + 0.4 * flatness, 0.0, 1.0))
    verdict     = _verdict(probability)

    return {
        "probability" : round(probability, 4),
        "verdict"     : verdict,
        "pair_ratio"  : round(float(pair_ratio), 4),
        "hist_std"    : round(hist_std, 6),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Chi-Square Attack (Westfeld-Pfitzmann)
# ═══════════════════════════════════════════════════════════════════════════════

def chi_square_attack(image: np.ndarray) -> dict:
    """
    Classic chi-square test for LSB steganography detection.

    LSB embedding equates the frequencies of PoV pairs (i, i XOR 1):
    e.g., bins 0&1, 2&3, 4&5, … should have the same count in a stego image.
    The test statistic follows a chi-square distribution with 127 d.o.f.

    Returns
    -------
    dict with keys: probability, verdict, chi2_statistic, p_value
    """
    gray = _to_gray(image)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)

    # Pair up (2k, 2k+1) bins
    n1 = hist[0::2]   # even
    n2 = hist[1::2]   # odd
    expected = (n1 + n2) / 2.0

    # Chi-square statistic (avoid div-by-zero)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mask = expected > 0
        stat = float(np.sum((n1[mask] - expected[mask]) ** 2 / expected[mask]))

    df      = int(mask.sum()) - 1
    df      = max(df, 1)
    p_value = float(1.0 - chi2.cdf(stat, df=df))

    # Low p_value → reject H0 (no steganography) → suspicious
    # High p_value → cannot reject H0 → likely stego (pairs equalised)
    probability = float(np.clip(p_value, 0.0, 1.0))
    verdict     = _verdict(probability)

    return {
        "probability"    : round(probability, 4),
        "verdict"        : verdict,
        "chi2_statistic" : round(stat, 4),
        "p_value"        : round(p_value, 6),
        "degrees_of_freedom": df,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Entropy Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def entropy_analysis(image: np.ndarray) -> dict:
    """
    Compare local block entropy to global entropy.

    Steganographic embedding raises entropy in smooth regions (where it
    would otherwise be low) while leaving high-entropy regions nearly
    unchanged.  A high variance in local entropy or a global elevation
    is suspicious.

    Returns
    -------
    dict with keys: probability, verdict, global_entropy, local_entropy_mean,
                    local_entropy_std, lsb_plane_entropy
    """
    gray           = _to_gray(image)
    global_ent     = _global_entropy(gray)
    local_ent      = _local_entropy(gray)
    local_std      = float(np.std([
        _local_entropy(gray[r:r+16, c:c+16])
        for r in range(0, gray.shape[0]-15, 16)
        for c in range(0, gray.shape[1]-15, 16)
    ])) if gray.shape[0] >= 32 and gray.shape[1] >= 32 else 0.0

    # LSB plane entropy – should be ~1.0 (maximally random) if embedding present
    lsb_plane      = gray & 1
    lsb_ent        = _global_entropy(lsb_plane)

    # Heuristics:
    # 1) LSB entropy close to 1.0 is suspicious (random bits)
    lsb_score = float(np.clip((lsb_ent - 0.8) / 0.2, 0.0, 1.0))

    # 2) Global entropy close to maximum (8 bits) is mildly suspicious
    global_score = float(np.clip((global_ent - 7.0) / 1.0, 0.0, 1.0))

    # 3) Low std in local entropy → flattening effect from embedding
    flat_score = float(np.clip(1.0 - local_std / 1.5, 0.0, 1.0))

    probability = float(np.clip(0.50 * lsb_score + 0.30 * global_score + 0.20 * flat_score, 0.0, 1.0))
    verdict     = _verdict(probability)

    return {
        "probability"        : round(probability, 4),
        "verdict"            : verdict,
        "global_entropy"     : round(global_ent, 4),
        "local_entropy_mean" : round(local_ent, 4),
        "local_entropy_std"  : round(local_std, 4),
        "lsb_plane_entropy"  : round(lsb_ent, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. ML-Based Classifier (Random Forest on statistical features)
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_statistical_features(image: np.ndarray) -> np.ndarray:
    """
    Extract 22 statistical features used by the ML steganalysis classifier.
    Features are inspired by the SPAM (Subtractive Pixel Adjacency Matrix)
    and first-order statistical approaches.
    """
    gray = _to_gray(image).astype(np.float32)
    feats = []

    # --- First-order pixel statistics ---
    feats += [
        float(np.mean(gray)),
        float(np.std(gray)),
        float(np.min(gray)),
        float(np.max(gray)),
        float(np.percentile(gray, 25)),
        float(np.percentile(gray, 75)),
    ]

    # --- LSB plane statistics ---
    lsb   = (gray.astype(np.uint8) & 1).astype(np.float32)
    feats += [
        float(np.mean(lsb)),
        float(np.std(lsb)),
        float(_global_entropy(gray.astype(np.uint8))),
        float(_local_entropy(gray.astype(np.uint8))),
    ]

    # --- Histogram features (bin groups) ---
    hist = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    hist /= hist.sum()
    feats += [
        float(hist[:64].sum()),    # dark pixel fraction
        float(hist[64:128].sum()),
        float(hist[128:192].sum()),
        float(hist[192:].sum()),   # bright pixel fraction
        float(np.std(hist)),
    ]

    # --- Difference image statistics (horizontal & vertical) ---
    dh = np.diff(gray, axis=1).ravel()
    dv = np.diff(gray, axis=0).ravel()
    feats += [
        float(np.mean(np.abs(dh))),
        float(np.std(dh)),
        float(np.mean(np.abs(dv))),
        float(np.std(dv)),
    ]

    # --- Co-occurrence (simplified) ---
    pairs = np.column_stack([gray.ravel()[:-1], gray.ravel()[1:]])
    same  = np.sum(pairs[:, 0] == pairs[:, 1]) / len(pairs)
    feats += [float(same)]

    # --- Chi-square p-value as a feature ---
    even = hist[0::2]
    odd  = hist[1::2]
    exp  = (even + odd) / 2.0
    mask = exp > 0
    stat = float(np.sum((even[mask] - exp[mask]) ** 2 / exp[mask]))
    df   = max(int(mask.sum()) - 1, 1)
    feats += [float(1.0 - chi2.cdf(stat, df=df))]

    return np.array(feats, dtype=np.float32)


def _make_synthetic_dataset(image: np.ndarray, n_samples: int = 200):
    """
    Generate a small synthetic training set from *image*:
      • Cover samples: random crops with slight augmentation.
      • Stego  samples: same crops with random LSB noise injected.
    """
    gray  = _to_gray(image)
    h, w  = gray.shape
    ch    = min(h, 64)
    cw    = min(w, 64)
    rng   = np.random.default_rng(42)

    X, y = [], []
    for _ in range(n_samples // 2):
        r  = rng.integers(0, max(1, h - ch))
        c  = rng.integers(0, max(1, w - cw))
        crop = gray[r:r+ch, c:c+cw]
        # Augment cover: add tiny Gaussian noise
        noisy = np.clip(crop + rng.normal(0, 0.5, crop.shape), 0, 255).astype(np.uint8)
        X.append(_extract_statistical_features(noisy))
        y.append(0)

        # Stego: randomly flip some LSBs
        stego  = crop.copy()
        n_flip = rng.integers(int(0.05 * stego.size), int(0.40 * stego.size))
        ridx   = rng.integers(0, stego.shape[0], n_flip)
        cidx   = rng.integers(0, stego.shape[1], n_flip)
        for ri, ci in zip(ridx, cidx):
            stego[ri, ci] = stego[ri, ci] ^ 1
        X.append(_extract_statistical_features(stego))
        y.append(1)

    return np.array(X), np.array(y)


def ml_classifier_analysis(image: np.ndarray) -> dict:
    """
    Train a Random Forest on synthetic cover/stego pairs derived from
    *image* itself, then predict whether *image* contains hidden data.

    Returns
    -------
    dict with keys: probability, verdict, model_confidence, feature_importances
    """
    if not _SKLEARN_OK:
        return {
            "probability"       : 0.5,
            "verdict"           : "Inconclusive (scikit-learn not installed)",
            "model_confidence"  : 0.5,
            "feature_importances": [],
        }

    X_train, y_train = _make_synthetic_dataset(image, n_samples=300)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_scaled, y_train)

    # Predict on the full image
    feats  = _extract_statistical_features(image).reshape(1, -1)
    feats_s = scaler.transform(feats)
    prob   = float(clf.predict_proba(feats_s)[0, 1])

    importances = clf.feature_importances_.tolist()
    verdict     = _verdict(prob)

    return {
        "probability"        : round(prob, 4),
        "verdict"            : verdict,
        "model_confidence"   : round(prob, 4),
        "feature_importances": [round(x, 4) for x in importances],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Combined / Ensemble Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def full_steganalysis(image: np.ndarray, include_ml: bool = True) -> dict:
    """
    Run all steganalysis techniques and return a combined report.

    Weights:
      Chi-square  – 35%  (most reliable for LSB)
      Entropy     – 25%
      Histogram   – 20%
      ML          – 20%

    Parameters
    ----------
    image      : np.ndarray – RGB or grayscale image.
    include_ml : bool       – Whether to run the (slow) ML classifier.

    Returns
    -------
    dict with individual results and a combined score.
    """
    hist_res = histogram_analysis(image)
    chi2_res = chi_square_attack(image)
    entr_res = entropy_analysis(image)

    weights = {"histogram": 0.20, "chi_square": 0.35, "entropy": 0.25, "ml": 0.20}

    combined = (
        weights["histogram"] * hist_res["probability"] +
        weights["chi_square"] * chi2_res["probability"] +
        weights["entropy"]    * entr_res["probability"]
    )

    ml_res = {"probability": 0.5, "verdict": "Not run"}
    if include_ml:
        ml_res   = ml_classifier_analysis(image)
        combined += weights["ml"] * ml_res["probability"]
        combined  = float(np.clip(combined, 0.0, 1.0))
    else:
        # Renormalise without ML weight
        combined = float(np.clip(combined / 0.80, 0.0, 1.0))

    return {
        "combined_probability" : round(combined, 4),
        "combined_verdict"     : _verdict(combined),
        "histogram"            : hist_res,
        "chi_square"           : chi2_res,
        "entropy"              : entr_res,
        "ml_classifier"        : ml_res,
    }


# ── Verdict helper ────────────────────────────────────────────────────────────
def _verdict(prob: float) -> str:
    if prob < 0.25:
        return "Clean – No steganography detected"
    elif prob < 0.50:
        return "Low suspicion – Possibly clean"
    elif prob < 0.75:
        return "Moderate suspicion – Likely contains hidden data"
    else:
        return "High suspicion – Strong evidence of steganography"
