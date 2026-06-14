# Credit Card Fraud Detection: Supervised Models vs Anomaly Detection

Rizky Fildza

## Introduction

This project asks a simple question on purpose: when fraud labels exist, how much do they actually buy you over anomaly detection methods that never see them? I compare three supervised systems against two unsupervised detectors on the Kaggle credit card fraud dataset, where only 0.172 percent of transactions are fraudulent, and I judge everything with metrics that survive that imbalance.

The scope was inspired by a Medium walkthrough by ChenDataBytes that pairs a classifier with Isolation Forest and One-Class SVM on the same dataset. I kept the comparison idea and rebuilt the execution, because the original has three flaws I wanted to avoid: it scales features on the full dataset before the train test split, which leaks test information into preprocessing; it leans on accuracy, which is meaningless when 99.8 percent of rows share one label; and it never puts all the systems into a single comparison table. This report documents what I built instead and what the numbers say.

## Dataset overview and audit findings

The dataset card describes 284,807 transactions made over two days in September 2013 by European cardholders, with 492 frauds. The features V1 to V28 are principal components from a PCA of confidential original features; Time (seconds since the first transaction), Amount, and the Class label are the only untransformed columns.

Rather than trust the card, the pipeline audits the file first and bases every cleaning decision on what it actually contains. The audit of my copy found: 284,807 rows and 31 columns, all numeric (30 float columns and an integer Class), with zero missing values; 284,315 normal rows and 492 frauds, matching the card exactly; Time running from 0 to 172,792 seconds, a span of 48.0 hours, consistent with the two days the card claims, with rows ordered by Time; and Amount ranging from 0.00 to 25,691.16 with a median of 22.00 and a mean of 88.35, a heavy right tail by any standard. There are 1,825 transactions with an amount of exactly zero, which look like card verification checks rather than errors, and no negative amounts. The median fraud amount (9.25) is far below the median normal amount (22.00). The fraud rate also swings strongly with the hour of day, peaking at 1.71 percent in hour 2 and 1.04 percent in hour 4 of each day, against lows under 0.08 percent.

One finding differs from the card, which never mentions it: the file contains 1,081 exact duplicate rows, and 19 of them are copies of fraud rows. Everything else I checked matches the card.

## Data cleaning decisions

I made two cleaning decisions, both driven by the audit. First, I removed the 1,081 exact duplicates, keeping the first occurrence of each row. Rows identical across all 31 columns, including the PCA components to fifteen decimal places, are recording artifacts rather than independent transactions, and the practical danger is concrete: under a random split, copies of the same row can land in both train and test, letting models score points by recognizing rows they memorized. After deduplication the data holds 283,726 transactions with 473 frauds (0.167 percent). Second, I kept the zero amount transactions, since they are plausible authorization checks, they carry normal looking PCA values, and nothing in the audit marks them as corrupt.

There were no missing values to handle, so no imputation was needed.

## Methodology

Why no deep learning. The article I took scope from trains a Keras network, which drags in a heavy framework for a problem that does not need one. This is tabular data with 30 numeric features and a quarter million rows, exactly the regime where gradient boosted trees are the strongest known default, and scikit-learn covers every model in the comparison. The full dependency list is pandas, numpy, scikit-learn, matplotlib, and seaborn, a fresh virtual environment installs in moments, and the whole pipeline runs in under a minute on a laptop with full determinism, none of which is easy with a GPU framework.

How leakage is avoided. The split happens before any statistic is learned from the data: an 80/20 stratified split with seed 2002. The standard scaler is fit on the training split only and then applied to both splits, the anomaly detectors are fit on normal training transactions only, and the Isolation Forest threshold comes from the training fraud rate, never from test labels. The exploratory figures describe the cleaned dataset, but no model parameter and no preprocessing statistic touches a test row.

How imbalance is handled. Stratification keeps the fraud share identical in both splits, which matters when the minority class has only 473 rows. Both real classifiers train with balanced class weights, so each fraud row carries roughly six hundred times the weight of a normal row, and the evaluation reports the fraud class specifically rather than averages a majority class can dominate. A majority class baseline is included to make the floor visible instead of implied.

Why AUPRC. With 0.172 percent prevalence, accuracy is a broken instrument: the baseline that flags nothing scores 99.8 percent. ROC AUC also flatters models here, because the false positive rate divides by 56,651 negatives and barely moves when a model raises thousands of false alarms. The area under the precision recall curve keeps both axes about the fraud class, it equals the prevalence (0.0017) for a skill free model, and the dataset card itself recommends it. AUPRC is computed from continuous scores, so it does not depend on any cutoff choice, which makes it the headline metric; precision, recall, and F1 are reported alongside it at stated operating points.

Reproducibility. The seed 2002 is set once in the configuration and passed to the split and to every estimator that accepts one. Wherever the code sorts by a computed quantity, it uses a stable sort with an explicit tie breaker (the feature name or the row position), because default tie behavior is exactly the kind of thing that quietly differs between machines. The committed evaluation table is written with fixed four decimal formatting, and repeated runs in the same environment produce a byte identical file. One model needed extra care: histogram gradient boosting can shift slightly between scikit-learn releases, enough to move one borderline transaction across the 0.5 cutoff and nudge its AUPRC, so scikit-learn is pinned to a single version in requirements.txt. With that pin the committed numbers reproduce exactly on every machine I tested, on Linux with an x86 processor and on macOS with an Apple Silicon processor, which gives me confidence the table is not an artifact of one setup. The committed CSV remains the single source of truth for every number quoted here.

## Model design

The lineup has five systems. The majority class baseline predicts normal for everything and exists to anchor the table. Logistic regression with balanced class weights is the honest linear reference; it trains in under a second and shows how far a linear boundary gets on PCA features. Hist gradient boosting, also with balanced class weights, is my chosen stronger classifier: it captures nonlinear interactions among the components, trains on 226,980 rows in seconds, needs no feature scaling, and accepts the seed, which keeps the run deterministic. I considered a random forest, which performs similarly but trains slower at full depth, and an MLP, which would reintroduce scaling sensitivity and tuning burden without a clear gain on tabular data.

The unsupervised side has Isolation Forest with 300 trees, fit on the 226,602 normal training transactions only, with its contamination set to the training fraud rate so its cutoff flags about the right share of traffic; and a One-Class SVM with an RBF kernel, gamma set to scale and nu at 0.01, fit on a seeded random sample of 20,000 normal training rows. The sample exists because kernel methods scale badly: fitting on all normal rows would take far longer than the rest of the pipeline combined, and the documented sample keeps the run fast while leaving the model competitive. Both detectors are scored through their decision functions with the sign flipped, so higher always means more suspicious.

Features are the 28 PCA components plus two rebuilt columns. Raw Time is a seconds counter across the two recorded days, an index rather than behavior, and under a random split a model could only abuse it, so I replaced it with the hour of day, where the audit shows the fraud rate genuinely concentrates at night. Amount became the log of amount plus one to tame its tail for the linear and kernel models; tree models are indifferent to that transform, so it costs nothing.

## Evaluation approach

All systems are scored on the same untouched test split of 56,746 transactions containing 95 frauds. The single comparison table lands in outputs/evaluation_results.csv with AUPRC, fraud class precision, recall, F1, and the four confusion matrix counts per system; every number in this report is copied from that file. Hard labels use each model's stated operating point: probability 0.5 for the supervised models, the contamination derived cutoff for the Isolation Forest, and the nu derived cutoff for the One-Class SVM. The precision recall figure plots all five systems together, with the baseline as the horizontal prevalence line.

## Key findings

| Model | Type | AUPRC | Precision (fraud) | Recall (fraud) | F1 (fraud) |
| --- | --- | --- | --- | --- | --- |
| Majority class baseline | supervised baseline | 0.0017 | 0.0000 | 0.0000 | 0.0000 |
| Logistic regression | supervised | 0.7298 | 0.0541 | 0.8947 | 0.1020 |
| Hist gradient boosting | supervised | 0.8607 | 0.9176 | 0.8211 | 0.8667 |
| Isolation Forest | unsupervised | 0.1191 | 0.1939 | 0.2000 | 0.1969 |
| One-Class SVM | unsupervised | 0.2277 | 0.0452 | 0.8737 | 0.0860 |

| Model | True positives | False positives | False negatives | True negatives |
| --- | --- | --- | --- | --- |
| Majority class baseline | 0 | 0 | 95 | 56651 |
| Logistic regression | 85 | 1486 | 10 | 55165 |
| Hist gradient boosting | 78 | 7 | 17 | 56644 |
| Isolation Forest | 19 | 79 | 76 | 56572 |
| One-Class SVM | 83 | 1753 | 12 | 54898 |

Labels are worth a great deal here. Hist gradient boosting reaches an AUPRC of 0.8607 and, at the plain 0.5 cutoff, catches 78 of 95 test frauds while raising only 7 false alarms, a precision of 0.9176. Logistic regression ranks transactions respectably (AUPRC 0.7298), but at the same cutoff its balanced weights flood the queue: 1486 false alarms for 85 catches, a precision of 0.0541. That contrast is itself a finding: class weighting recovers recall for a linear model, but the resulting probabilities sit nowhere near calibrated, so the default threshold is a poor operating point even when the ranking is decent.

The unsupervised story is more modest and more interesting than a single number suggests. The One-Class SVM is the better ranker of the two detectors (AUPRC 0.2277 against 0.1191), and at its native cutoff it finds 83 of 95 frauds, but it pays with 1753 false alarms. The Isolation Forest at a prevalence matched cutoff flags very little and catches very little: 19 frauds with 79 false alarms. Both sit roughly 70 and 134 times above the 0.0017 floor a skill free model earns, so fraud here really is partly an outlier problem; it is just that two days of labels turn a weak outlier signal into a strong classifier.

The audit also paid for itself. The 19 duplicated fraud rows would otherwise have had a real chance of appearing in both splits, and with only 95 test frauds, even a handful of memorized rows would have nudged every headline number upward.

## Limitations

The evaluation rests on one stratified split, so with 95 test frauds the metrics carry real sampling noise; cross validation or bootstrap intervals would firm them up at the cost of runtime. The operating thresholds are illustrative defaults rather than choices tuned to fraud costs, and a production system would pick its point on the precision recall curve against an explicit alert budget. The data covers two days in 2013 from European cardholders, so nothing here speaks to concept drift, seasonality, or other markets, and the PCA features cannot be translated into business terms. The Hour feature treats hour 23 and hour 0 as distant. The One-Class SVM depends on its 20,000 row training sample and its nu setting, and a different sample size would shift its numbers. Finally, the demo explanations vary one feature at a time against typical normal values, an honest but interaction blind reading of the model.

## Conclusion

On this dataset, supervised learning with even modest care beats anomaly detection by a wide margin, and a plain gradient boosting model with balanced class weights is a very strong default: AUPRC 0.8607 with 7 false alarms at its default cutoff. The anomaly detectors are not pointless, since both rank frauds far above chance without ever seeing a label, which is the situation new fraud patterns put you in. The combination I would actually deploy follows from that: a supervised model for known patterns, an unsupervised score as a complementary signal for the unknown ones, and thresholds set from the precision recall curve rather than inherited defaults. Just as important to me, the whole comparison is leakage free, deterministic under seed 2002, and reproducible from one command.

## Acknowledgements

The dataset was collected and released by the Machine Learning Group of Universite Libre de Bruxelles together with Worldline, and I am grateful it exists in public form. The scope of the comparison was inspired by the ChenDataBytes Medium article cited below, whose gaps shaped what I fixed. I built this project with the help of Claude (Anthropic) as a pair programmer and writing aid, with all design decisions, code review, and the final write up checked and owned by me.

## Citations

1. Credit Card Fraud Detection dataset, Machine Learning Group, Universite Libre de Bruxelles, hosted on Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, Gianluca Bontempi. Calibrating Probability with Undersampling for Unbalanced Classification. Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.
3. Dal Pozzolo, Andrea; Caelen, Olivier; Le Borgne, Yann-Ael; Waterschoot, Serge; Bontempi, Gianluca. Learned lessons in credit card fraud detection from a practitioner perspective. Expert Systems with Applications, 41(10), 4915-4928, 2014, Pergamon.
4. Dal Pozzolo, Andrea; Boracchi, Giacomo; Caelen, Olivier; Alippi, Cesare; Bontempi, Gianluca. Credit card fraud detection: a realistic modeling and a novel learning strategy. IEEE Transactions on Neural Networks and Learning Systems, 29(8), 3784-3797, 2018, IEEE.
5. Dal Pozzolo, Andrea. Adaptive Machine Learning for Credit Card Fraud Detection. PhD thesis, Universite Libre de Bruxelles (supervised by G. Bontempi), 2015.
6. Carcillo, Fabrizio; Dal Pozzolo, Andrea; Le Borgne, Yann-Ael; Caelen, Olivier; Mazzer, Yannis; Bontempi, Gianluca. Scarff: a scalable framework for streaming credit card fraud detection with Spark. Information Fusion, 41, 182-194, 2018, Elsevier.
7. Carcillo, Fabrizio; Le Borgne, Yann-Ael; Caelen, Olivier; Bontempi, Gianluca. Streaming active learning strategies for real-life credit card fraud detection: assessment and visualization. International Journal of Data Science and Analytics, 5(4), 285-300, 2018, Springer International Publishing.
8. Bertrand Lebichot, Yann-Ael Le Borgne, Liyun He, Frederic Oble, Gianluca Bontempi. Deep-Learning Domain Adaptation Techniques for Credit Cards Fraud Detection. INNSBDDL 2019: Recent Advances in Big Data and Deep Learning, pp 78-88, 2019.
9. Fabrizio Carcillo, Yann-Ael Le Borgne, Olivier Caelen, Frederic Oble, Gianluca Bontempi. Combining Unsupervised and Supervised Learning in Credit Card Fraud Detection. Information Sciences, 2019.
10. Yann-Ael Le Borgne, Gianluca Bontempi. Reproducible Machine Learning for Credit Card Fraud Detection: Practical Handbook.
11. Bertrand Lebichot, Gianmarco Paldino, Wissam Siblini, Liyun He, Frederic Oble, Gianluca Bontempi. Incremental learning strategies for credit cards fraud detection. International Journal of Data Science and Analytics.
12. ChenDataBytes. Fraud Detection and Anomaly Detection. Medium, February 22, 2024: https://medium.com/@chenycy/fraud-detection-and-anomaly-detection-e65dd11a3146
