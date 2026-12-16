# SolarShield | EL Model 5 test evaluation

Lana Hassan · EL model testing

[Test predictions](EL_Results/test_predictions.csv) · [Evaluation JSON](EL_Final/final_evaluation.json) · [Reproduction guide](README.md)

## EL Model 5 on unseen solar modules

The model classified 300 of 401 cells correctly (74.81%). Macro-F1 reached 0.6906, falling 0.0594 short of the proposed 0.7500 target.

### Test protocol

We evaluated the fixed four-model ensemble (two Swin-T and two DINOv3-small models) on electroluminescence images from seven held-out modules. The split kept all cells from each module together. Image paths and module IDs did not overlap across partitions.

| ELPV partition | Modules | Cells |
|---|---|---|
| Training | 30 | 1,815 |
| Validation | 7 | 408 |
| Frozen test | 7 | 401 |

### Reference labels and decisions

The ELPV reference probabilities 0, ⅓ or ⅔, and 1 correspond to No Defect, Suspected Defect and Confirmed Defect, respectively. Model 5 multiplies the suspected score by 1.3 before selecting the class. We used the returned decisions and kept the model settings fixed.

All 401 inputs received predictions. The analysis retains every flagged case. The results below come from the saved test predictions and exclude the preliminary validation check.

### Classification results

| Class or average | Precision | Recall | F1 | Cells |
|---|---|---|---|---|
| No Defect | 0.9148 | 0.6910 | 0.7873 | 233 |
| Suspected Defect | 0.2745 | 0.6087 | 0.3784 | 46 |
| Confirmed Defect | 0.9024 | 0.9098 | 0.9061 | 122 |
| Macro average | 0.6972 | 0.7365 | 0.6906 | 401 |
| Weighted average | 0.8376 | 0.7481 | 0.7765 | 401 |

### Why the target matters

Macro-F1 gives each class equal weight. The low F1 for suspected defects therefore has a larger impact on this score than on weighted F1. The earlier 0.7804 result belongs to a validation experiment with the top-two ensemble. The frozen test measured the selected four-model configuration.

## Where the model made mistakes

Of the 101 errors, 70 were healthy cells classified as suspected. These false alarms accounted for more than two thirds of all mistakes.

![Figure 1. Rows show reference labels. Columns show the decisions returned by Model 5.](EL_Final/confusion_matrix.png)

### Suspected defects

Among 102 predictions of a suspected defect, 28 matched the reference, 70 were healthy and four had confirmed defects. The model identified 28 of the 46 actual suspected cases. It classified eight as healthy and ten as confirmed defects.

### Confirmed defects

The model identified 111 of 122 confirmed defects. It labelled four as suspected and seven as healthy. Three of the seven labelled healthy received no review flag.

### What the review flag captured

| Review status | Correct | Incorrect | Total |
|---|---|---|---|
| Flagged | 95 | 91 | 186 |
| Unflagged | 205 | 10 | 215 |
| All predictions | 300 | 101 | 401 |

The rule referred 46.38% of cells and flagged 90.10% of errors (91 of 101). Ten errors remained among 215 unflagged predictions. No human review outcomes were available, so these figures describe referrals only.

## Module variation and confidence

Accuracy ranged from 26.67% to 98.33% across the seven test modules. M25_mono alone accounted for 44 of 101 errors.

![Figure 2. Cell-level accuracy by module. The overall accuracy weights each cell equally.](EL_Final/module_accuracy.png)

| Cell type | Modules | Cells | Accuracy | Macro-F1 |
|---|---|---|---|---|
| Monocrystalline | 3 | 180 | 72.78% | 0.6690 |
| Polycrystalline | 4 | 221 | 76.47% | 0.7099 |

### Interpreting the difference

M25_mono contributed 35 of the 70 healthy cells predicted as suspected. The other two monocrystalline modules achieved the highest accuracies. With only seven modules, the observed difference between cell types cannot establish a material effect.

### Confidence calibration

We calculated expected calibration error (ECE) using ten equal-width bins and the saved four-decimal probabilities. Each bin contributes its share of cells multiplied by the absolute difference between its mean confidence and accuracy.

Top-label ECE was 0.0516 using the largest probability. The decision rule selected a different class on 16 cells. Using the probability of the returned class and its correctness yielded a decision ECE of 0.0694.

### Recommendation

Investigate healthy cells that trigger suspected-defect alerts and confirmed defects that escape review. Use development data for any adjustments. Evaluate a revised system on independent modules before making a new performance claim.

## Error examples

One example per observed error direction, sampled with seed 42. The example counts do not represent error frequencies.

![Six labelled ELPV examples](EL_Final/misclassified_examples.png)

Images: [ELPV dataset, ZAE Bayern](https://github.com/zae-bayern/elpv-dataset/tree/93e82ae507c36b3f2c8227eade8b792fcbefcca6), arranged with additional labels under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Reproducibility

Run `python el_testing_final.py` from the extracted folder to score the saved CSV. Each row represents one cell. The script checks the frozen metadata fingerprint, response status, probability sums, confidence and decision consistency. The JSON includes the SHA-256 digest of the input CSV. See [module counts](EL_Final/module_performance.csv) and [all 101 errors](EL_Final/misclassified_images.csv).

[Model 5 documentation](https://github.com/MHD-fawzy-sukkar/SolarShield/blob/92d9748bfa365f8490bfbf76faff677cb6a0a663/el/models/model5/README.md) · [Development protocol](https://github.com/MHD-fawzy-sukkar/SolarShield/blob/92d9748bfa365f8490bfbf76faff677cb6a0a663/el/models/docs/EL_MODELS_DOCUMENTATION.md)
