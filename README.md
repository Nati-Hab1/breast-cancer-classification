# Breast cancer classification with regularization

Machine Learning course project. A logistic regression that classifies breast tumours as benign or malignant overfits, and is then repaired with **L1 regularization**.

## Result

| Test set (114 patients) | Before | After L1 |
|---|---|---|
| Log loss | 1.526 | **0.078** |
| Gap between test and training loss | 1.526 | **0.019** |
| Accuracy | 93.9 % | **97.4 %** |
| Recall (cancers found) | 88.1 % | **95.2 %** |
| Features used | 30 | **14** |

In cross-validation, L1 had the lower loss in all 15 splits. L2 and Elastic Net repaired the model equally well; L1 was chosen because it needs fewer features.

![Strength of the penalty](reports/figures/04_strength.png)

## Where to find what

| Assignment part | Location |
|---|---|
| 1. Peer teaching | [notebooks/01_peer_teaching_l1.ipynb](notebooks/01_peer_teaching_l1.ipynb) |
| 2. Model that overfits | [final_project.ipynb](final_project.ipynb), sections 2 to 4 |
| 3. Regularization, before and after | [final_project.ipynb](final_project.ipynb), sections 5 to 9 |
| 4. Documentation | this file and the final notebook |
| Extra: L1, L2 and Elastic Net compared | [experiments/](experiments) |

```
src/                  data, model, metrics, plot style
experiments/          cross-validation of all penalties and strengths
final_project.ipynb   the main notebook
notebooks/            peer teaching
reports/              figures and the final results table
```

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook final_project.ipynb
```

The final notebook reads the saved cross-validation results. To repeat them (no GPU needed):

```bash
python experiments/run_experiments.py
```

The dataset comes with scikit-learn. References are listed at the end of each notebook. This is a course project, not a medical tool.
