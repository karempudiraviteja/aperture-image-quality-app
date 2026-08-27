# Evaluation Report

## Method

Five binary classifiers (one per issue type: `blur`, `underexposure`, `overexposure`,
`noise`, `corruption`) and one regressor (`quality_score`) are trained as
Random Forests on 12 hand-engineered image-quality features (see
`ml/features.py`). Training data is synthetically generated (`ml/train.py`)
by applying controlled, parameterized degradations to 16 diverse clean base
photographs (scikit-image's bundled sample images), including single-issue
and two-issue compound degradations, at three severities each. This gives
exact ground-truth labels for every sample, which a scraped or hand-labeled
dataset could not offer at this speed. The final dataset used for the
reported run: **328 samples**, 75/25 stratified-random train/test split
(unseen samples at evaluation).

## Metrics (held-out test set)

| Issue | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Blur | 0.878 | 1.000 | 0.474 | 0.643 | 0.960 |
| Underexposure | 0.976 | 0.929 | 0.929 | 0.929 | 0.999 |
| Overexposure | 0.976 | 1.000 | 0.867 | 0.929 | 1.000 |
| Noise | 0.976 | 1.000 | 0.875 | 0.933 | 0.989 |
| Corruption | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

**Quality score regressor**: Mean Absolute Error = **10.75** (on a 0–100 scale).

Full confusion matrices and per-feature importances are in
`ml/model_artifacts/eval_results.json`, regenerated on every training run.

## Explainability

Each Random Forest exposes `feature_importances_`, which are surfaced in the
API response (`explainability.top_contributing_factors`) and in the frontend
as horizontal bars. In addition, each detected issue carries a
rule-grounded, human-readable explanation string computed directly from the
measured statistics (e.g. "Laplacian sharpness variance is 19.1... low
texture energy... supports this") rather than only an opaque confidence
number — so a reader can verify the reasoning against the actual pixel
statistics, not just trust the model's output.

## Failure cases and limitations

- **Blur recall is the weakest metric (0.47)**, despite perfect precision
  and strong ROC-AUC (0.96). In practice this means: when the model *flags*
  blur, it is reliably correct, but it misses roughly half of true blurred
  images at the default 0.5 probability threshold. Investigating feature
  importances shows `blockiness_ratio` (a JPEG-artifact indicator) is
  weighted surprisingly heavily for the blur classifier — likely because
  compound blur+corruption training samples create some entanglement
  between the two signals. A threshold below 0.5 for the blur classifier
  specifically (trading some precision for recall) would likely be a better
  operating point for a real deployment; this is flagged as a known tuning
  opportunity rather than fixed blindly, since doing so without a larger
  validation set risks overfitting the threshold to this synthetic
  distribution.
- **Synthetic-degradation ceiling**: labels and severities come from
  parameters we chose (blur kernel size, brightness multiplier, etc.),
  not from human perceptual judgments. A real user's intuition for
  "slightly blurry" vs. "obviously blurry" may not align exactly with the
  kernel-size boundaries used here. The features themselves (Laplacian
  variance, exposure clipping, wavelet noise estimate) are standard,
  domain-general metrics, so they should generalize to real photographs,
  but the classifier's specific severity thresholds are calibrated to this
  synthetic distribution.
- **Compound / co-occurring issues**: only two-issue combinations were
  included in training (no triple-degradation samples). Images with three
  or more simultaneous quality problems are untested territory.
- **No held-out *base image* split**: the train/test split is over
  individual generated samples, not over entirely unseen source photographs
  — base images appear in both splits (with different, randomly-chosen
  degradation instances). This tests generalization across degradation
  randomness but not across completely novel scene content. With more time,
  a base-image-level split (some source photos entirely reserved for test)
  would give a stricter and more honest generalization estimate.
- **Small base-image pool (16 images)**: limits scene diversity (indoor,
  outdoor, portrait, document scans, astronomical images are represented,
  but e.g. underwater or low-light night photography are not). The
  engineered features are physically motivated and not scene-specific, so
  they should transfer reasonably, but this is untested.

## Reproducing this evaluation

```bash
cd ml
python train.py
cat model_artifacts/eval_results.json
```

Re-running regenerates the synthetic dataset with a fixed random seed (42),
retrains all models, and rewrites the evaluation JSON — so these numbers
are reproducible from source, not hand-copied.
