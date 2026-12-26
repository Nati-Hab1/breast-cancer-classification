# Experiments: which penalty, and how strong?

Logistic regression without a penalty, with L1, with L2 and with Elastic Net (half L1, half L2).
Every setting sees the same 3 x 5-fold cross-validation splits of the development data. The
test patients are not used here.

```bash
python experiments/run_experiments.py
```

| Penalty | Best λ | Val log loss | Train log loss | Gap | Accuracy | Recall | Features used |
|---|---|---|---|---|---|---|---|
| none | - | 0.888 | 0.0002 | 0.888 | 95.8 % | 94.5 % | 30 |
| L1 | 0.003 | 0.087 | 0.056 | 0.031 | 97.1 % | 94.7 % | **13** |
| L2 | 0.001 | 0.084 | 0.049 | 0.035 | 97.4 % | 95.3 % | 30 |
| Elastic Net | 0.003 | 0.084 | 0.061 | 0.023 | 97.2 % | 94.5 % | 26 |

![Result](result.png)

- All three penalties repair the overfitting, with nearly the same loss.
- L1 needs about half of the features, so the project uses L1.
- L2 shrinks the weights but keeps all 30 features at every strength.

[summary.csv](summary.csv) holds the mean of every setting and [folds.csv](folds.csv) every single split.
