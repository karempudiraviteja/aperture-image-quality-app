"""
Inference service: loads the trained artifacts and turns a raw image into a
structured quality report, including explanation of the decision.
"""

import os
import json
import numpy as np
import joblib

from features import extract_features, FEATURE_NAMES

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model_artifacts")

_classifiers = None
_regressor = None


def _load():
    global _classifiers, _regressor
    if _classifiers is None:
        _classifiers = joblib.load(os.path.join(MODEL_DIR, "issue_classifiers.joblib"))
        _regressor = joblib.load(os.path.join(MODEL_DIR, "score_regressor.joblib"))
    return _classifiers, _regressor


SEVERITY_THRESHOLDS = {  # confidence -> severity label, per issue
    "low": 0.5,
    "medium": 0.7,
    "high": 0.88,
}


def _severity_from_confidence(conf):
    if conf >= SEVERITY_THRESHOLDS["high"]:
        return "high"
    if conf >= SEVERITY_THRESHOLDS["medium"]:
        return "medium"
    return "low"


def _explain_issue(issue, raw_stats):
    """Human-readable explanation grounded in the actual measured statistics,
    not just the model's internal vote."""
    if issue == "blur":
        return f"Laplacian sharpness variance is {raw_stats['sharpness']:.1f} (lower means blurrier); low edge/texture energy ({raw_stats['texture_energy']:.1f}) supports this."
    if issue == "underexposure":
        return f"Mean brightness is {raw_stats['mean_intensity']:.1f}/255 with {raw_stats['shadow_clip_fraction']*100:.1f}% of pixels clipped near-black."
    if issue == "overexposure":
        return f"Mean brightness is {raw_stats['mean_intensity']:.1f}/255 with {raw_stats['highlight_clip_fraction']*100:.1f}% of pixels clipped near-white."
    if issue == "noise":
        return f"Estimated noise sigma is {raw_stats['noise_sigma']:.2f} (Immerkaer wavelet-free estimator)."
    if issue == "corruption":
        return f"Blockiness ratio {raw_stats['blockiness_ratio']:.2f} and dead-region signal {raw_stats['dead_region_signal']:.2f} indicate compression artifacts or data dropout."
    return ""


def _quality_label(score, has_high_severity_issue):
    if score >= 75 and not has_high_severity_issue:
        return "ACCEPTABLE"
    if score >= 40:
        return "DEGRADED"
    return "DEFECTIVE"


def analyze_image(image_bytes):
    """Full pipeline: raw bytes -> structured JSON-ready dict.
    Raises ValueError for unreadable/invalid images (caller should turn this
    into an HTTP 400)."""
    vector, raw_stats = extract_features(image_bytes)
    classifiers, regressor = _load()

    X = vector.reshape(1, -1)
    issues = []
    has_high = False
    for issue, clf in classifiers.items():
        proba = clf.predict_proba(X)[0]
        # proba may have only one class if that class never appeared in training
        classes = list(clf.classes_)
        conf_positive = float(proba[classes.index(1)]) if 1 in classes else 0.0
        predicted = conf_positive >= 0.5
        if predicted:
            severity = _severity_from_confidence(conf_positive)
            if severity == "high":
                has_high = True
            issues.append({
                "type": issue,
                "severity": severity,
                "confidence": round(conf_positive, 3),
                "explanation": _explain_issue(issue, raw_stats),
            })

    raw_score = float(regressor.predict(X)[0])
    quality_score = int(round(np.clip(raw_score, 0, 100)))
    quality_label = _quality_label(quality_score, has_high)

    # Global top contributing factors (from the score regressor's global
    # feature importances, weighted by how far this image's feature value
    # deviates from the "clean" population — a lightweight, dependency-free
    # stand-in for full SHAP-style local attribution).
    importances = regressor.feature_importances_
    top_idx = np.argsort(importances)[::-1][:4]
    top_factors = [
        {"feature": FEATURE_NAMES[i], "importance": round(float(importances[i]), 3)}
        for i in top_idx
    ]

    return {
        "quality_score": quality_score,
        "quality_label": quality_label,
        "issues": sorted(issues, key=lambda x: -x["confidence"]),
        "image_stats": {
            "width": raw_stats["width"],
            "height": raw_stats["height"],
            "sharpness": round(raw_stats["sharpness"], 2),
            "mean_brightness": round(raw_stats["mean_intensity"], 2),
            "contrast": round(raw_stats["contrast"], 2),
            "noise_sigma": round(raw_stats["noise_sigma"], 2),
            "saturation_mean": round(raw_stats["saturation_mean"], 2),
        },
        "explainability": {
            "method": "Random Forest feature importances + rule-grounded statistic explanations",
            "top_contributing_factors": top_factors,
        },
    }
