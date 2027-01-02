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

Use Python 3.14 (tested with 3.14.4 on Linux) from the project directory. The
pinned scikit-learn version supports the `alpha` parameter and `newton-cd` solver
used in both notebooks. The dataset is bundled with scikit-learn. A CPU is sufficient.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

With the environment active, open the main notebook with
`jupyter notebook final_project.ipynb`. It reads the supplied cross-validation
tables from `experiments/`. To rebuild all results from scratch and check them,
run these commands in order.

```bash
python experiments/run_experiments.py
python run_notebooks.py
python -m pytest -q
```

The first command writes 375 fold results (25 settings × 15 splits), a summary
and a comparison plot. The second executes both notebooks through IPython,
regenerating 16 figures and [the test scores](reports/final_results.csv)
without a Jupyter server. It leaves the saved notebook cells unchanged.
The tests check the metrics, fold coverage, summary and final model scores.

## Project demonstration

Use [the explanation video](Model%20Explanation.mp4) alongside a live run.
The [course requirements](Machine%20Learning%20Course%20Project.pdf) ask for
both an explanation and a working demonstration.

1. Open the teaching notebook at sections 3–4. Show why L1 can set a weight to zero and how excessive shrinkage raises bias.
2. Run the main notebook from the top. Explain the 30 measurements, malignant label, stratified 455/114 split and training-only standardization. PCA is for visualization only.
3. In sections 4–6, compare unpenalized training loss (0.0002) with validation loss (0.888). Show how the lowest mean L1 validation loss selects λ = 0.003 before test scoring.
4. In sections 7–9, show the confusion matrices and weight plot. Errors fell from 7 to 3 and 14 weights remained nonzero. Discuss the small test set and how lowering the threshold trades fewer misses for more false alarms.

## Sources

The notebooks include the full teaching and implementation references. The code uses
the [UCI diagnostic dataset](https://doi.org/10.24432/C5DW2B),
[scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html),
[NumPy](https://doi.org/10.1038/s41586-020-2649-2), [SciPy](https://scipy.org/),
[pandas](https://pandas.pydata.org/), [Matplotlib](https://matplotlib.org/),
[Joblib](https://joblib.readthedocs.io/), [Jupyter](https://jupyter.org/),
[IPython](https://ipython.org/) and [pytest](https://docs.pytest.org/).

This project is for coursework only. Its results do not establish clinical performance.

## Team Members

| No. | Name                  | University ID |
| --- | --------------------- | ------------- |
| 1   | Anania Girma          | UGR/1373/16   |
| 2   | Natnael Habteselassie | UGR/5666/16   |
| 3   | Mihret Tena           | UGR/4204/16   |
| 4   | Mulu Girmay           | UGR/3636/16   |
| 5   | Temuey Werashe        | UGR/8281/16   |
| 6   | Yeabsra Seyoum        | UGR/2175/16   |