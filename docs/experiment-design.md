# Experiment Design

## Objective

The experiment evaluates association, redundancy, complementarity, and
label-free decorrelation among interpretable froth-image features for
coal-flotation output-ash determination. It separates descriptive full-dataset
association analysis from grouped, fold-safe predictive evaluation.

## Sample Unit And Features

The sample unit is one ash-labeled froth sequence, not an individual image. Each
sample aggregates 120 non-overlapping froth images. The configured study contains
96 samples from 24 operating instances, with four flotation-cell samples per
instance.

The 156 selected features are:

| Category | Count | Definition |
| --- | ---: | --- |
| Color | 50 | Ten color channels summarized by five statistical descriptors |
| Texture | 60 | Five GLCM properties across three distances and four directions |
| Morphological | 35 | Seven bubble-shape properties summarized by five descriptors |
| Velocity | 5 | Five statistical descriptors of velocity magnitude |
| Stability | 6 | Five burst-bubble area descriptors plus total burst bubbles |

Output ash is parsed from source filenames. Cell identity is a sampling
identifier and is not treated as a primary experimental factor.

## Descriptive Association Analysis

The workflow computes full Pearson, Spearman, and normalized mutual information
(NMI) matrices for the selected features and continuous output ash. Pearson and
Spearman strength summaries use absolute association values while preserving
signed feature-ash values in source tables. NMI is nonnegative.

Intra-category summaries characterize association between features in the same
feature category. Inter-category summaries characterize cross-category feature
pairs. These descriptive pairwise values are not independent because pairs can
share features and are estimated from the same samples.

## Grouped Predictive Evaluation

Predictive experiments use grouped five-fold outer cross-validation and grouped
three-fold inner cross-validation. All four cells from one operating instance
remain in the same partition at every level.

The implementation must fit preprocessing, label-free decorrelation, feature
selection, PCA, model selection, and hyperparameter tuning only on the relevant
training partition. Test labels must not influence any of these operations.

The configured classifier families are multinomial logistic regression (MLR),
support vector machine (SVM), random forest (RF), gradient-boosted decision trees
(GBDT), and multilayer perceptron (MLP). Hyperparameter spaces and selection rules
are defined in configuration and recorded in run artifacts.

## Decorrelation

Decorrelation is label-free and performed inside each relevant training fold.
Features become connected in a redundancy graph when their configured Pearson,
Spearman, or NMI association exceeds the relevant threshold. The method retains
a deterministic representative from each connected component and records the
selection, removals, edges, thresholds, components, and representative scores.

The primary configured rule uses Pearson and Spearman thresholds of 0.80 and an
NMI threshold derived from the 80th percentile of training-fold pairwise NMI.
Threshold-sensitivity experiments derive the NMI percentile from the matching
threshold level. The configuration is authoritative for an individual run.

Same-size random feature subsets provide a feature-count-matched control for
decorrelated conditions. Repetition identifiers, seeds, and selected features
are recorded.

## Evaluation

Macro-F1 is the primary model-selection and reporting metric for imbalanced ash
classes. Supporting metrics are accuracy, macro precision, macro recall,
adjacent-class accuracy, confusion matrices, and class-wise outputs where
configured.

Fold-level predictions and metrics are retained before aggregation. Random seeds,
split assignments, selected features, hyperparameters, warnings, and failures
must remain traceable.

## Interpretation Boundary

The experiment supports conclusions about the observed dataset and configured
validation protocol. It does not independently establish generalization to
different plants, ores, imaging systems, or operating regimes. Weak, negative,
ambiguous, and non-significant outcomes must remain visible in the artifacts and
interpretation.
