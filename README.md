# Credit Card Fraud Detection: Classifiers vs Anomaly Detectors

A compact, reproducible comparison of supervised classification and unsupervised anomaly detection on the Kaggle credit card fraud dataset, where fraud is only 0.172 percent of all transactions. One command runs the whole pipeline: it audits the raw file, cleans it, draws figures, trains five systems, and writes a single comparison table. Everything finishes in under a minute on an ordinary laptop and the run is deterministic, so the committed numbers can be reproduced.

## Example

Excerpt from an actual run of `python main.py --demo`, quoted verbatim:

```text
Transaction 248296 (actual label: fraud)
  Amount 0.00, hour of day 18
  Fraud probability 1.0000, verdict: flagged as fraud
  Signals: V14 raised the score strongly.

Transaction 151103 (actual label: fraud)
  Amount 33.76, hour of day 2
  Fraud probability 0.0000, verdict: treated as normal
  Signals: nothing about this transaction stands out from a typical normal one.
  Note: this fraud slips past the default cutoff of 0.5.

Transaction 28976 (actual label: normal)
  Amount 2.69, hour of day 9
  Fraud probability 1.0000, verdict: flagged as fraud
  Signals: V14 raised the score strongly, V12 raised it slightly, V10 raised it slightly.
  Note: this would be a false alarm at the default cutoff of 0.5.
```

The demo deliberately includes the model's best catches and its mistakes, picked deterministically from the held out test split.

## Dataset

The data comes from the [Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), collected during a research collaboration between Worldline and the Machine Learning Group of Universite Libre de Bruxelles. It contains 284,807 card transactions made over two days in September 2013 by European cardholders, of which 492 (0.172 percent) are fraud. The features V1 to V28 are principal components from a PCA of the original confidential features; only Time, Amount, and the Class label are left untransformed.

Dataset license: Database: Open Database License (ODbL), Contents: Database Contents License (DbCL) v1.0.

The file is about 144 MB, which is over GitHub's 100 MB file size limit, so it is not committed to this repository (it is listed in `.gitignore`). To run the pipeline:

1. Download `creditcard.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Place it at `data/creditcard.csv` in the project root.

The figures and the evaluation table in `outputs/` are committed, so the results below are visible without running anything.

## Project structure

```text
fraud_detection_project/
  data/                  creditcard.csv goes here (not committed)
  outputs/
    evaluation_results.csv   the comparison table, source of truth for all numbers
    figures/                 the four committed figures
  src/
    __init__.py
    config.py            paths, the random seed, and model settings
    data_loading.py      CSV loading, validation, and the data audit
    preprocessing.py     duplicate removal, features, split, and scaling
    eda.py               exploratory figures
    models.py            model training, scoring, and the demo explanations
    evaluation.py        metrics table and the precision recall figure
    utils.py             error type, timing, and console helpers
  main.py                command line entry point
  requirements.txt
  README.md
  report_summary.md      a longer write up of decisions and findings
  LICENSE
  .gitignore
```

## Setup

Python 3.10 or newer is required. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate    # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The only dependencies are pandas, numpy, scikit-learn, matplotlib, and seaborn. scikit-learn is pinned to one version because the gradient boosting model can shift by a hair between releases; the other libraries are free to float. With that pin, the committed numbers reproduce on every machine tested, both Linux on x86 and macOS on Apple Silicon.

## How to run

From the project root, with the virtual environment active:

```bash
python main.py               # full pipeline: audit, clean, figures, train, evaluate
python main.py --skip-eda    # skip the three exploratory figures
python main.py --skip-eval   # train the models but write no evaluation outputs
python main.py --demo        # train the best model and explain six test transactions
```

A full run takes well under a minute on a recent laptop. Every error path (missing dataset, corrupted file, wrong columns) ends with a plain explanation of what to fix, not a traceback.

## How it works

The pipeline first audits the raw file and reports what it actually contains, including 1,081 exact duplicate rows that the dataset card does not mention. Cleaning removes those duplicates so identical rows cannot land on both sides of the split. Two features are rebuilt: raw Time (a seconds counter over the two recorded days) becomes Hour, the hour of day where the audit shows the fraud rate genuinely varies, and the heavy tailed Amount becomes its log plus one.

The data is then split 80/20 with stratification on the class and seed 2002, and a standard scaler is fit on the training split only, so nothing about the test rows leaks into preprocessing. Three supervised systems train on the labelled training split: a majority class baseline, logistic regression with balanced class weights, and hist gradient boosting with balanced class weights. Two anomaly detectors, Isolation Forest and a One-Class SVM, fit on normal training transactions only and never see a fraud label; the One-Class SVM uses a documented 20,000 row random sample because an RBF kernel is too slow on the full set.

The headline metric is AUPRC, the area under the precision recall curve, computed from continuous scores. With 0.172 percent fraud, accuracy is meaningless: predicting "normal" for everything already scores 99.8 percent. Precision, recall, and F1 for the fraud class are reported at each model's stated operating point, together with the confusion matrix counts. All results land in one committed table.

## Results

All numbers below are copied from `outputs/evaluation_results.csv`, which the pipeline writes deterministically (seed 2002, stable sorts with explicit tie breakers, fixed model order). The test split holds 56,746 transactions, 95 of them fraud.

| Model | Type | AUPRC | Precision (fraud) | Recall (fraud) | F1 (fraud) |
| --- | --- | --- | --- | --- | --- |
| Majority class baseline | supervised baseline | 0.0017 | 0.0000 | 0.0000 | 0.0000 |
| Logistic regression | supervised | 0.7298 | 0.0541 | 0.8947 | 0.1020 |
| Hist gradient boosting | supervised | 0.8607 | 0.9176 | 0.8211 | 0.8667 |
| Isolation Forest | unsupervised | 0.1191 | 0.1939 | 0.2000 | 0.1969 |
| One-Class SVM | unsupervised | 0.2277 | 0.0452 | 0.8737 | 0.0860 |

Confusion matrix counts on the test split (fraud is the positive class):

| Model | True positives | False positives | False negatives | True negatives |
| --- | --- | --- | --- | --- |
| Majority class baseline | 0 | 0 | 95 | 56651 |
| Logistic regression | 85 | 1486 | 10 | 55165 |
| Hist gradient boosting | 78 | 7 | 17 | 56644 |
| Isolation Forest | 19 | 79 | 76 | 56572 |
| One-Class SVM | 83 | 1753 | 12 | 54898 |

Precision, recall, and F1 are threshold dependent: the supervised models are cut at a probability of 0.5, the Isolation Forest at a contamination equal to the training fraud rate, and the One-Class SVM at its built in nu based cutoff. AUPRC is threshold free and is the fairest single number here.

![Precision recall curves for all five systems on the test split](outputs/figures/precision_recall_curves.png)

The labelled classifiers dominate: hist gradient boosting reaches an AUPRC of 0.8607 and catches 78 of the 95 test frauds with only 7 false alarms. Among the detectors that never saw a fraud label, the One-Class SVM ranks transactions better than the Isolation Forest (AUPRC 0.2277 vs 0.1191), although at its native cutoff it pays for its high recall with 1753 false alarms. Both anomaly detectors sit far above the 0.0017 prevalence floor that a skill free model earns, so they do find real structure, just much less of it than the supervised models.

## Limitations

The evaluation uses a single stratified split rather than cross validation, so the metrics carry sampling noise from the 95 test frauds; the thresholds are illustrative defaults, not tuned to real fraud costs, and in production they would be set from the precision recall curve to match an alert budget. The data covers only two days from 2013 in Europe, the PCA features cannot be interpreted in business terms, and the hour feature treats hour 23 and hour 0 as far apart. The One-Class SVM result depends on its 20,000 row training sample, and the demo's feature notes vary one feature at a time, which ignores interactions. The report goes into all of these in more depth.

## Citations

If you use the dataset, please cite the [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and the works the card asks for. The data was collected and analysed during a research collaboration between Worldline and the Machine Learning Group of Universite Libre de Bruxelles on big data mining and fraud detection.

1. Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, Gianluca Bontempi. Calibrating Probability with Undersampling for Unbalanced Classification. Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.
2. Dal Pozzolo, Andrea; Caelen, Olivier; Le Borgne, Yann-Ael; Waterschoot, Serge; Bontempi, Gianluca. Learned lessons in credit card fraud detection from a practitioner perspective. Expert Systems with Applications, 41(10), 4915-4928, 2014, Pergamon.
3. Dal Pozzolo, Andrea; Boracchi, Giacomo; Caelen, Olivier; Alippi, Cesare; Bontempi, Gianluca. Credit card fraud detection: a realistic modeling and a novel learning strategy. IEEE Transactions on Neural Networks and Learning Systems, 29(8), 3784-3797, 2018, IEEE.
4. Dal Pozzolo, Andrea. Adaptive Machine Learning for Credit Card Fraud Detection. PhD thesis, Universite Libre de Bruxelles (supervised by G. Bontempi), 2015.
5. Carcillo, Fabrizio; Dal Pozzolo, Andrea; Le Borgne, Yann-Ael; Caelen, Olivier; Mazzer, Yannis; Bontempi, Gianluca. Scarff: a scalable framework for streaming credit card fraud detection with Spark. Information Fusion, 41, 182-194, 2018, Elsevier.
6. Carcillo, Fabrizio; Le Borgne, Yann-Ael; Caelen, Olivier; Bontempi, Gianluca. Streaming active learning strategies for real-life credit card fraud detection: assessment and visualization. International Journal of Data Science and Analytics, 5(4), 285-300, 2018, Springer International Publishing.
7. Bertrand Lebichot, Yann-Ael Le Borgne, Liyun He, Frederic Oble, Gianluca Bontempi. Deep-Learning Domain Adaptation Techniques for Credit Cards Fraud Detection. INNSBDDL 2019: Recent Advances in Big Data and Deep Learning, pp 78-88, 2019.
8. Fabrizio Carcillo, Yann-Ael Le Borgne, Olivier Caelen, Frederic Oble, Gianluca Bontempi. Combining Unsupervised and Supervised Learning in Credit Card Fraud Detection. Information Sciences, 2019.
9. Yann-Ael Le Borgne, Gianluca Bontempi. Reproducible Machine Learning for Credit Card Fraud Detection: Practical Handbook.
10. Bertrand Lebichot, Gianmarco Paldino, Wissam Siblini, Liyun He, Frederic Oble, Gianluca Bontempi. Incremental learning strategies for credit cards fraud detection. International Journal of Data Science and Analytics.

## License

The code is released under the short permissive license in the `LICENSE` file: free to use, copy, modify, and share, provided as is. The dataset is not covered by that license and remains under its own ODbL and DbCL v1.0 terms, as described on the Kaggle page.

## Author

Rizky Fildza

Built with the help of Claude (Anthropic) as a pair programmer and writing aid, with all design decisions, code review, and the final write up checked and owned by me.
