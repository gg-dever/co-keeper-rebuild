# Self-audit

What was checked at each step of the rebuild, what was wrong and what changed. This was a self-check
by the same author and AI assistant that wrote the code, not an independent review.

## 1. Synthetic data

**Checked:** size, account balance, account start and end dates, and that the file regenerates
byte for byte. Vendor names, account names, account codes and memo phrases were compared with the
private ledger.

**Found and fixed, before any model was scored:**
- The first version had 10,450 rows, above the 5,000 to 8,000 target. Now 7,354.
- Vendor names were built from too few syllables and looked alike. The pool was enlarged.
- Transactions drawn outside the calendar year piled up on its first and last day. They now wrap.
- One account name and two short memo phrases matched generic wording in the private ledger by
  coincidence. All three were reworded.

## 2. Features and models

**Checked:** every learned component is fitted on training rows only. The tests in
`tests/test_leakage.py` cover:
- training dates always precede test dates, and vendor splits share no vendor
- models run with labels, IDs and dates removed, so they cannot be reading them
- vocabularies and vendor tables contain no test-only values
- a row's prediction is the same alone or in a batch
- a training row's own label does not affect its vendor features, and the test shows that the naive
  in-sample version fails the same check
- the calibration rows are never used to train the model that scores them
- shuffled labels remove the signal

**Known and accepted:** the choice of 2025 as the final test protects model selection, but 2025
scores were printed alongside the others. No model setting was changed after that.

## 3. Evaluation

**Checked:** the protocol was committed before any scores existed (see the commit order). One
published number is recomputed in a test without using the evaluation code.

**Found:**
- **The exact-payee baseline was too weak.** It gave rows with no payee the overall most common
  account, when it could have used the most common account among blank-payee rows. This came to
  light when its private-data scores did not match the earlier audit. It was fixed and everything
  was rerun. No published number changed, because on the synthetic data both accounts are the same.
  This was the only modelling change made after scores were seen.
- XGBoost, the original project's best model, was not selected. The README says so.
- Green rows missed their 0.90 target in 2023, and calibration made the error worse in 2022 and
  2024. Both are reported and neither was tuned away.
- The simulation favours word-based models, because memo phrases come from short lists. This is
  listed as a limitation.

## 4. Service and demo

**Checked:** input validation, batch limits, a missing model, and the exact list of routes. The API
was started and called with `curl`. The demo was run with Streamlit's test tool, including the form.

**Found and fixed:** an infinite amount returned a server error, because the default error response
repeats the input and infinity is not valid JSON. Errors now leave the input out, which also keeps
transaction data out of error messages.

**Found and disclosed:** the selected model ignores the amount, although the API requires it.

## 5. Final pass

Run from an export of the committed files with a new virtual environment and the pinned dependencies.

| Check | Result |
|---|---|
| `make setup`, `make lint`, `make train` | Passed |
| `make test` | 69 passed |
| `make eval` against the committed results | Identical files: results, README and data (same machine) |
| README results block | Generated from `results/results.json`; a test fails if they differ |
| README sentences about results | Compared by hand with `results/results.json` |
| Secrets, every file in every commit | None. The only matches are placeholders in `.env.example`. Credential values from the old local `.env` files do not appear |
| Private names, every file in every commit | 1,441 vendor, contact and account names from the old local data files were searched for. Ten matched, all generic words or phrases, or the names of payment and accounting platforms |
| Local paths, email addresses, TODOs | None |
| Git remotes | None |

**Not verified:**
- **The Docker image has not been built.** Docker was not running on the machine used.
- **The CI workflow has not run.** Its steps were run by hand on macOS. On Linux, tree-model scores
  may differ slightly, so CI allows 1 point of difference in accuracy.
- The name search covers the client files available locally. It cannot rule out names in files that
  were not available.

## Private-data check, not reproducible from this repo

The same models were run locally on the real ledger behind the original project. Only totals are
recorded here, and nothing from that ledger is in this repo. The data is 5,862 rows and 33 accounts,
filtered as in the earlier audit. Year-based splits train on all earlier years. Random splits are
15% test, averaged over 5 seeds.

| Model | 2022 | 2023 | 2024 | 2025 | Random |
|---|---|---|---|---|---|
| Vendor lookup, exact payee (audit) | 27.4% | 53.5% | 63.1% | 78.9% | 76.2% |
| Vendor lookup, normalized + fuzzy (rebuild) | 31.6% | 62.3% | 71.3% | 83.9% | 82.2% |
| Logistic regression (audit) | 42.8% | 74.8% | 71.5% | 82.0% | 86.5% |
| XGBoost + vendor features (audit) | 43.3% | 74.1% | 72.9% | 85.9% | 90.7% |
| Naive Bayes (rebuild) | 42.3% | 72.6% | 80.3% | 87.0% | 88.2% |
| Logistic regression (rebuild) | 42.3% | 74.8% | 77.8% | 87.5% | 91.6% |
| XGBoost, no vendor history (rebuild) | 41.3% | 77.1% | 75.6% | 86.0% | 87.7% |
| XGBoost + vendor history (rebuild) | 42.3% | 74.2% | 79.9% | 87.8% | 90.9% |

- Under this repo's selection rule, XGBoost with vendor history would be chosen on this data. It
  beats the audited pipeline by about 7 points in 2024 and 2 in 2025, and matches it in 2023. It is
  1 point worse in 2022. With roughly 900 to 1,300 test rows, differences of a point or two are noise.
- **A better lookup table explains much of the 2025 score.** Normalizing and matching vendor names
  gets 83.9% with no machine learning, so XGBoost adds about 4 points, not the 7 that the audit's
  weaker lookup suggested.
- **2022 still fails.** Many accounts were new that year (16.9% of rows). Green rows were right only
  50.8% of the time, even after calibration.
- For XGBoost, green rows were 97.0%, 97.8% and 98.2% accurate in 2023, 2024 and 2025, covering
  43.5%, 57.6% and 75.8% of rows.
- These are one company's books. The rebuild was not tuned on them.

---

# Accuracy study

A follow-up study of whether anything beats the selected Naive Bayes. Same author and AI assistant,
so again a self-check.

## A1. Plan, committed before any experiment was run

**Already known when this was written.** The seven existing models' 2025 scores, the new-vendor and
known-vendor split, and the code of `synth.py`. No new option had been scored on any year.

**What is used to choose.** The mean of the accuracies on test years 2022, 2023 and 2024, each
trained only on earlier years. Every setting in every grid below is chosen this way; ties go to the
first setting listed. 2025 is scored once per finalist, after the choice is made, and cannot change it.
Random and held-out-vendor splits are reported and not used.

**Selection rule**

1. The *leader* is the candidate with the highest 2022-2024 mean.
2. A candidate is *eligible* only if its mean beats Naive Bayes by at least 1.0 point **and** the 95%
   interval of the paired difference on 2022-2024 (whole vendors resampled) is above zero. If none
   is eligible, Naive Bayes stays.
3. Simpler wins when it costs little. Among eligible candidates within 0.5 points of the leader,
   take the lowest complexity level, then the highest mean. Levels: (1) one Naive Bayes or lookup
   plus Naive Bayes, (2) the same with logistic regression, (3) averages of those, (4) anything with
   XGBoost, (5) anything that needs the sentence-embedding model, because of its 90 MB download.

If the 2025 result disagrees with the choice, that is reported and the choice stands.

**Experiments**

| Family | Options | Grid |
|---|---|---|
| Recency (NB, LR) | Sample weight halves every *h* years; retire accounts with no training row in the last 365 days | *h* none, 4, 2, 1, 0.5; retire no, yes |
| Recency (XGBoost) | Same | (none, yes), (2, no), (1, no) |
| Extra features (NB, LR) | Binned amount and sign; day of month; recurrence; all three. Added as word-like tokens | four sets; weight 0.25, 0.5, 1 |
| Extra features (XGBoost) | Day; recurrence; both (it already has the amount) | three sets |
| Semantic text | all-MiniLM-L6-v2: LR on embeddings; LR on TF-IDF plus embeddings; nearest neighbours | *C* 1, 10, 100; weight 0.5, 1, 2; *k* 5, 15 |
| Combined | Per model, every family's best setting that beat that model's own baseline, together | one each for NB, LR, XGBoost |
| Ensemble | Plain average over every subset of two or more of: the three combined models and the best embedding-only model. Also weights fitted on the most recent 20% of training rows | 11 subsets; one stack |
| Lookup hybrid (NB, LR, best average) | Use the vendor's history if it has at least *m* rows and its top account has at least share *t*, else the model | *m* 1, 2, 4; *t* 0.7, 0.9, 1.0; name similarity 0.6, 0.85; history half-life none, 1 |

**Definitions fixed in advance**

- *Recurrence* for any row, training or test, uses only training rows with a strictly earlier date.
  Unlabelled earlier test rows are not used, so a prediction never depends on the rest of a batch.
- *Account drift* is handled only by what the training rows show: older rows count less, and accounts
  that fell out of use are retired. No account is mapped to another by hand. An account that first
  appears in the test year cannot be predicted by any candidate.
- *Auto-post at 95%*: pool the 2022, 2023 and 2024 test rows, find the lowest calibrated confidence
  at which accuracy above it is at least 95%, and apply that fixed threshold to 2025.
- *Monthly refits* (retraining each month on all rows before that month) use labels from the test year,
  so they answer a different question. They are shown separately and never used to choose.

**Gains that would be simulator artifacts, predicted before running** (from reading `synth.py`)

- *Amounts.* Each account draws amounts from one log-normal whose median never changes over five
  years, and every vendor in the account shares it. Real amounts are less tidy. Any gain from amount
  bins, above all on new vendors, is probably inflated.
- *Recurrence.* Accounts marked monthly post exactly 12 rows per vendor per year on a fixed day, and
  no other account does. Recurrence therefore identifies them almost perfectly. It can only help
  known vendors.
- *Day of month.* It is random per vendor and carries no account information. A gain is noise.
- *Recency.* Each January 5% of regular vendors move to a sibling account for good, and the software
  account is replaced in 2023. Recency weights and retiring accounts match this exactly.
- *Embeddings.* The simulator is unkind here: every account uses a short closed list of words, all seen
  in training, so there is little unseen vocabulary for a language model to understand.
- *Many comparisons.* Around 170 settings are scored on the same three years, so the winner's
  2022-2024 score is flattered. 2025 is the fair estimate.

## A2. Results

<!-- STUDY:START (generated by `make study`) -->
184 settings were scored on 2022-2024. The highest mean was 77.7%, from `LookupHybrid(base=Ensemble(members=[NaiveBayes(extra=[amount], extra_weight=0.5, half_life=2, retire_days=365), LogisticText(extra=[amount], extra_weight=0.5, half_life=2, retire_days=365)]), history_half_life=1, min_rows=4, min_share=0.7, min_similarity=0.85)` (complexity level 3). **The rule selects Lookup hybrid on Average**, `LookupHybrid(base=Ensemble(members=[NaiveBayes(extra=[amount], extra_weight=0.5, half_life=2, retire_days=365), LogisticText(extra=[amount], extra_weight=0.5, half_life=2, retire_days=365)]), history_half_life=1, min_rows=4, min_share=0.7, min_similarity=0.85)` (level 3): 77.7% against 71.3% for Naive Bayes on 2022-2024, a gain of +6.3 (+5.0 to +8.0) points. On 2025, which played no part in the rule's choice, it scores 79.5% against 71.6%: +7.9 (+5.5 to +10.8) points.

**The final model is Naive Bayes, combined**, `NaiveBayes(extra=[amount], extra_weight=0.5, half_life=2, retire_days=365)` (level 1). The rule did not select it. It was adopted after 2025 and private-data results were known, so its scores are not pre-registered results. It scores 76.8% on 2022-2024 and 80.3% on 2025, +8.7 (+5.7 to +12.3) points over Naive Bayes.

Each finalist is its family's best setting on the development years. The bold row is the final model.

| Finalist | 2022 | 2023 | 2024 | 2025 | Mean 2022-2024 | Held-out vendors | 2025 gain over Naive Bayes, points (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Naive Bayes | 76.1% | 67.8% | 70.0% | 71.6% | 71.3% | 48.7% | +0.0 (+0.0 to +0.0) |
| Logistic regression | 75.7% | 66.3% | 69.5% | 71.4% | 70.5% | 42.8% | -0.2 (-2.1 to +1.7) |
| XGBoost | 72.9% | 67.6% | 67.2% | 70.9% | 69.3% | 38.2% | -0.7 (-5.0 to +3.3) |
| Naive Bayes + recency | 76.3% | 67.9% | 73.8% | 75.8% | 72.7% | 48.6% | +4.2 (+1.4 to +7.8) |
| Naive Bayes + extra features | 79.2% | 72.5% | 74.5% | 77.3% | 75.4% | 57.2% | +5.7 (+3.6 to +8.4) |
| Logistic regression + recency | 75.7% | 66.6% | 72.3% | 73.7% | 71.5% | 43.4% | +2.1 (-0.4 to +4.8) |
| Logistic regression + extra features | 79.8% | 70.7% | 74.8% | 75.4% | 75.1% | 52.3% | +3.8 (+1.1 to +6.5) |
| XGBoost + recency | 72.9% | 67.6% | 69.1% | 72.1% | 69.9% | 38.2% | +0.5 (-4.1 to +4.7) |
| XGBoost + extra features | 72.7% | 67.0% | 68.8% | 72.1% | 69.5% | 38.3% | +0.5 (-4.2 to +4.8) |
| LR on embeddings | 69.0% | 61.5% | 63.5% | 68.3% | 64.7% | 39.1% | -3.3 (-8.0 to +2.2) |
| LR on TF-IDF + embeddings | 75.4% | 66.3% | 69.5% | 71.7% | 70.4% | 43.2% | +0.1 (-1.8 to +2.0) |
| Embedding neighbours | 70.3% | 61.7% | 63.2% | 67.9% | 65.1% | 39.0% | -3.7 (-7.3 to +0.6) |
| **Naive Bayes, combined (final)** | **78.9%** | **72.8%** | **78.6%** | **80.3%** | **76.8%** | **56.8%** | **+8.7 (+5.7 to +12.3)** |
| Logistic regression, combined | 79.7% | 71.1% | 76.9% | 76.7% | 75.9% | 52.6% | +5.1 (+1.9 to +8.4) |
| XGBoost, combined | 72.7% | 67.0% | 69.3% | 72.2% | 69.7% | 37.7% | +0.7 (-4.1 to +4.8) |
| Average | 80.0% | 73.5% | 79.2% | 79.6% | 77.6% | 58.3% | +8.1 (+5.6 to +11.0) |
| Stack | 79.3% | 73.1% | 76.7% | 79.3% | 76.4% | 57.7% | +7.7 (+5.3 to +10.7) |
| Lookup hybrid on Naive Bayes | 76.0% | 68.9% | 70.5% | 73.5% | 71.8% | 48.7% | +1.9 (+0.3 to +3.8) |
| Lookup hybrid on Logistic regression | 76.0% | 66.8% | 69.7% | 73.0% | 70.8% | 42.5% | +1.4 (-1.2 to +4.0) |
| Lookup hybrid on Average (rule's choice) | 79.7% | 73.6% | 79.7% | 79.5% | 77.7% | 58.3% | +7.9 (+5.5 to +10.8) |

Accuracy on vendors seen and not seen in training, and macro-F1:

| Finalist | Known, 2022-2024 | New, 2022-2024 | Known, 2025 | New, 2025 | Macro-F1 2022 | Macro-F1 2023 | Macro-F1 2024 | Macro-F1 2025 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Naive Bayes | 83.3% | 52.5% | 85.4% | 53.5% | 73.3% | 65.7% | 67.8% | 66.9% |
| Logistic regression | 83.7% | 49.7% | 84.8% | 53.9% | 73.0% | 62.3% | 69.5% | 66.2% |
| XGBoost | 84.2% | 46.0% | 86.5% | 50.5% | 64.3% | 57.9% | 62.9% | 60.9% |
| Naive Bayes + recency | 85.4% | 53.1% | 89.5% | 57.7% | 73.5% | 66.5% | 72.0% | 71.4% |
| Naive Bayes + extra features | 84.5% | 61.2% | 86.0% | 65.9% | 72.6% | 68.3% | 71.0% | 68.3% |
| Logistic regression + recency | 85.2% | 50.3% | 88.5% | 54.3% | 73.0% | 62.8% | 72.7% | 69.6% |
| Logistic regression + extra features | 84.9% | 59.8% | 86.7% | 60.5% | 74.6% | 62.5% | 72.3% | 67.7% |
| XGBoost + recency | 84.8% | 46.7% | 88.2% | 51.0% | 64.3% | 57.9% | 66.4% | 62.5% |
| XGBoost + extra features | 84.8% | 45.8% | 87.4% | 52.2% | 63.9% | 56.8% | 63.5% | 61.5% |
| LR on embeddings | 79.3% | 41.9% | 81.1% | 51.5% | 62.6% | 57.2% | 63.5% | 60.4% |
| LR on TF-IDF + embeddings | 83.7% | 49.6% | 84.6% | 54.8% | 72.9% | 62.2% | 69.9% | 66.3% |
| Embedding neighbours | 80.5% | 41.0% | 81.9% | 49.5% | 63.9% | 56.5% | 61.2% | 62.0% |
| **Naive Bayes, combined (final)** | **86.3%** | **62.2%** | **91.0%** | **66.3%** | **72.4%** | **69.0%** | **75.7%** | **73.2%** |
| Logistic regression, combined | 86.1% | 60.2% | 89.2% | 60.4% | 74.6% | 63.1% | 74.8% | 70.5% |
| XGBoost, combined | 84.5% | 46.7% | 88.1% | 51.5% | 63.9% | 56.8% | 66.4% | 62.6% |
| Average | 86.8% | 63.4% | 90.7% | 65.2% | 75.2% | 70.1% | 76.6% | 72.4% |
| Stack | 86.8% | 60.2% | 90.6% | 64.6% | 72.0% | 67.3% | 74.6% | 72.3% |
| Lookup hybrid on Naive Bayes | 84.2% | 52.5% | 88.7% | 53.5% | 73.5% | 68.5% | 68.3% | 68.3% |
| Lookup hybrid on Logistic regression | 84.3% | 49.7% | 87.6% | 53.8% | 73.7% | 63.6% | 69.9% | 67.3% |
| Lookup hybrid on Average (rule's choice) | 87.0% | 63.4% | 90.4% | 65.2% | 74.9% | 70.3% | 77.2% | 72.2% |

**Auto-post.** Cells are share of rows / accuracy of those rows. Green is calibrated confidence of at least 0.90. The 95% threshold is the lowest confidence at which the pooled development rows were at least 95% accurate, applied unchanged to 2025.

| Finalist | Green 2022-2024 | Green 2025 | 95% threshold | At threshold, 2022-2024 | At threshold, 2025 |
| --- | --- | --- | --- | --- | --- |
| Naive Bayes | 48.0% / 91.8% | 45.3% / 96.9% | 0.992 | 16.4% / 95.1% | 13.3% / 97.5% |
| Logistic regression | 49.9% / 91.0% | 45.9% / 95.8% | 0.984 | 19.9% / 95.2% | 13.4% / 96.3% |
| XGBoost | 48.7% / 91.6% | 45.5% / 95.4% | 0.990 | 6.6% / 95.1% | 6.4% / 94.9% |
| Naive Bayes + recency | 50.9% / 91.8% | 49.8% / 96.4% | 0.993 | 16.7% / 95.0% | 14.9% / 97.1% |
| Naive Bayes + extra features | 49.7% / 92.1% | 48.0% / 97.1% | 0.989 | 20.1% / 95.1% | 16.0% / 97.9% |
| Logistic regression + recency | 51.9% / 90.9% | 50.6% / 95.7% | 0.985 | 19.9% / 95.1% | 15.4% / 96.4% |
| Logistic regression + extra features | 51.8% / 92.5% | 48.8% / 96.0% | 0.992 | 14.9% / 95.2% | 6.6% / 94.2% |
| XGBoost + recency | 49.1% / 91.8% | 50.1% / 95.2% | 0.990 | 6.7% / 95.1% | 9.2% / 96.4% |
| XGBoost + extra features | 53.4% / 91.0% | 47.1% / 95.5% | 0.998 | 0.1% / 100.0% | 0.1% / 100.0% |
| LR on embeddings | 42.6% / 91.4% | 42.3% / 96.4% | 0.997 | 5.1% / 95.5% | 4.3% / 94.9% |
| LR on TF-IDF + embeddings | 50.1% / 91.3% | 46.2% / 95.8% | 0.984 | 20.8% / 95.2% | 13.6% / 96.4% |
| Embedding neighbours | 33.9% / 91.5% | 26.5% / 97.3% | 1.000 | 4.0% / 98.3% | 0.0% / n/a |
| **Naive Bayes, combined (final)** | **52.7% / 92.4%** | **52.5% / 96.3%** | **0.990** | **19.9% / 95.0%** | **18.1% / 97.3%** |
| Logistic regression, combined | 52.7% / 92.3% | 52.6% / 96.0% | 0.992 | 15.5% / 95.1% | 10.0% / 95.6% |
| XGBoost, combined | 52.8% / 91.0% | 49.4% / 94.9% | 0.998 | 0.1% / 100.0% | 0.0% / n/a |
| Average | 53.6% / 92.3% | 53.5% / 96.0% | 0.992 | 15.3% / 95.0% | 8.7% / 95.6% |
| Stack | 53.9% / 92.1% | 52.1% / 96.4% | 0.995 | 13.1% / 95.0% | 2.5% / 97.8% |
| Lookup hybrid on Naive Bayes | 50.3% / 90.2% | 47.8% / 95.9% | 0.976 | 24.8% / 95.1% | 15.8% / 96.2% |
| Lookup hybrid on Logistic regression | 53.7% / 89.6% | 49.0% / 94.1% | 0.986 | 17.0% / 95.6% | 10.4% / 94.2% |
| Lookup hybrid on Average (rule's choice) | 58.8% / 91.3% | 55.9% / 95.1% | 0.988 | 20.9% / 95.8% | 11.7% / 96.2% |

The same 2025 figures with intervals:

| Model | Accept rows that are | Share of 2025 accepted (95% CI) | Accuracy of those (95% CI) | Change in share from Naive Bayes, points (95% CI) |
| --- | --- | --- | --- | --- |
| Naive Bayes | green | 45.3% (38.7 to 51.6) | 96.9% (95.3 to 98.2) | +0.0 (+0.0 to +0.0) |
| Naive Bayes | above the 95% threshold | 13.3% (9.0 to 18.1) | 97.5% (95.0 to 99.5) | +0.0 (+0.0 to +0.0) |
| Lookup hybrid on Average (rule's choice) | green | 55.9% (49.2 to 62.5) | 95.1% (92.9 to 96.8) | +10.6 (+7.4 to +14.2) |
| Lookup hybrid on Average (rule's choice) | above the 95% threshold | 11.7% (8.2 to 15.9) | 96.2% (93.4 to 98.9) | -1.6 (-6.0 to +2.8) |
| **Naive Bayes, combined (final)** | **green** | **52.5% (46.1 to 58.8)** | **96.3% (94.8 to 97.6)** | **+7.2 (+4.6 to +10.3)** |
| **Naive Bayes, combined (final)** | **above the 95% threshold** | **18.1% (13.4 to 23.0)** | **97.3% (95.1 to 99.0)** | **+4.8 (+3.2 to +6.7)** |

Intervals resample whole vendors, as for accuracy, and treat each threshold as fixed. They leave out the uncertainty in the threshold itself, which is large: see section A5 of [`AUDIT.md`](AUDIT.md).

**Monthly refits.** A different question, never used to choose: what if the model were retrained each month on every earlier row, including corrected rows from the test year?

| Model | Retrained | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- |
| Naive Bayes | Once a year | 76.1% | 67.8% | 70.0% | 71.6% |
| Naive Bayes | Every month | 80.6% | 77.0% | 78.8% | 80.6% |
| Lookup hybrid on Average | Once a year | 79.7% | 73.6% | 79.7% | 79.5% |
| Lookup hybrid on Average | Every month | 84.3% | 81.8% | 86.5% | 86.5% |
| Naive Bayes, combined | Once a year | 78.9% | 72.8% | 78.6% | 80.3% |
| Naive Bayes, combined | Every month | 83.8% | 80.9% | 84.9% | 85.6% |

**Simulator check.** Run after the rule's choice and not used for it: how much of the gain rests on the generator giving every vendor in an account similar prices?

| Case | Mean 2022-2024 | 2025 | New vendors, 2025 |
| --- | --- | --- | --- |
| Naive Bayes | 71.3% | 71.6% | 53.5% |
| Rule's choice | 77.7% | 79.5% | 65.2% |
| Rule's choice, prices spread out by vendor | 75.7% | 78.1% | 62.4% |
| Rule's choice, amount not used | 73.5% | 74.9% | 56.2% |
| Final model | 76.8% | 80.3% | 66.3% |
| Final model, prices spread out by vendor | 75.0% | 78.5% | 64.3% |
| Final model, amount not used | 72.7% | 75.8% | 57.7% |
<!-- STUDY:END -->

## A3. What to make of it

**Which options helped (development years).** Amount bins gave the most, +4 points on either word
model. Recency weights with retired accounts gave +1.4 for Naive Bayes. Averaging Naive Bayes and
logistic regression gave a further 0.8. Every setting is in `results/experiments.md`.

**Which did not.**
- *Lookup hybrid on the average:* +0.1 on 2022-2024 and -0.1 on 2025, which is noise. It was selected
  only because the rule breaks ties by the highest mean. **The rule had a gap:** it gave the lookup
  layer no complexity penalty. It was not changed after the fact.
- *Sentence embeddings:* 6 points worse alone, and no better when added to TF-IDF.
- *Day of month and recurrence:* no setting beat amount bins alone.
- *XGBoost variants:* never ahead of plain Naive Bayes on 2022-2024.
- *Stacking:* worse than a plain average.

**The simpler runner-up did as well.** Naive Bayes with amount bins and recency (level 1) was 0.9
points behind the leader on 2022-2024, outside the 0.5-point allowance, so it was not chosen. On 2025
it scored 80.3% against the blend's 79.5%. That difference is not meaningful, and the choice stands.
Anyone who values a simpler model would lose nothing measurable by using it. *(Later: this model was
adopted after a cross-review. See A5.)*

**Auto-posting: mixed.** Green coverage on 2025 rose from 45.3% to 55.9%, and green accuracy fell from
96.9% to 95.1%. At the fixed 95% threshold, coverage on 2025 *fell* from 13.3% to 11.7%, although it
rose on 2022-2024 (16.4% to 20.9%). The threshold is very strict (about 0.99) because in 2023 the
models were confidently wrong about the software account that had just been split: of the blend's 100
errors at 0.97 confidence or more that year, 76 were those accounts. Better accuracy did not make
strict auto-posting more useful here.

**Simulator artifacts.** The predictions in A1 mostly held.
- *Amounts:* removing the amount costs the blend 4.6 of its 7.9 points on 2025. Spreading prices out
  by vendor costs 1.4. So most of the amount's value survives messier prices *between* vendors, but
  this check leaves each account's prices stable over time, which real ones are not.
- *Recency:* it matches the generator's yearly vendor moves and account split exactly, so its size
  here says little about real books.
- *Embeddings:* the simulator's closed word lists give them little to do. This result does not show
  that they are useless on real memos.

**Many comparisons.** 184 settings share three development years, so the 77.7% mean is flattered. The
2025 gain, +7.9 points (95% CI +5.5 to +10.8), is the fair estimate. Some 2025 scores of the *old*
models were known beforehand, as stated in A1.

**Changes to earlier sections.** Section 4 says the selected model ignores the amount. That is no
longer true. One leakage test now lets models see training dates while fitting, because recency needs
them. The dates of rows being predicted stay hidden from every model in the main evaluation.

**Reproducibility.** The seven original models' published numbers are unchanged. Two full study runs
gave identical scores on one machine. CI re-scores the settings that need no download, with a 1-point
tolerance, and skips the embedding tests. That workflow has still never run on a real CI server.

## A4. Private-data check of the finalists, not reproducible from this repo

The finalists, with the settings chosen on synthetic data, were run once on the same private ledger as
the check above. Nothing was tuned on it and it did not affect the choice. "New" means the normalized
name was not in training (15.9% of 2025 rows). Test years have 1,245, 1,245, 1,264 and 942 rows.

| Finalist | 2022 | 2023 | 2024 | 2025 | Mean 2022-2024 | New vendors, 2025 | 2025 gain over Naive Bayes, points (95% CI) | Green 2025, share / accuracy |
|---|---|---|---|---|---|---|---|---|
| Naive Bayes | 42.3% | 72.6% | 80.3% | 87.0% | 65.1% | 56.7% | +0.0 (+0.0 to +0.0) | 73.1% / 99.1% |
| Logistic regression | 42.3% | 74.8% | 77.8% | 87.5% | 65.0% | 63.3% | +0.4 (-1.7 to +3.2) | 67.5% / 99.1% |
| XGBoost | 45.4% | 75.4% | 78.8% | 87.2% | 66.5% | 49.3% | +0.1 (-3.8 to +4.5) | 76.4% / 98.5% |
| Naive Bayes + recency | 42.4% | 73.8% | 81.4% | 88.3% | 65.9% | 64.0% | +1.3 (-0.1 to +3.8) | 73.0% / 99.6% |
| Naive Bayes + extra features | 44.0% | 78.1% | 83.7% | 89.8% | 68.6% | 60.7% | +2.8 (+0.5 to +5.9) | 76.2% / 99.2% |
| Logistic regression + recency | 42.2% | 75.4% | 84.0% | 88.0% | 67.2% | 64.7% | +1.0 (-1.2 to +3.8) | 75.7% / 98.9% |
| Logistic regression + extra features | 43.3% | 77.8% | 81.6% | 87.8% | 67.6% | 58.0% | +0.7 (-1.1 to +2.4) | 76.6% / 99.3% |
| XGBoost + recency | 45.4% | 74.5% | 80.5% | 88.5% | 66.8% | 47.3% | +1.5 (-3.2 to +7.2) | 74.2% / 99.7% |
| XGBoost + extra features | 40.3% | 75.3% | 78.4% | 84.7% | 64.7% | 48.7% | -2.3 (-7.4 to +2.9) | 75.3% / 98.9% |
| LR on embeddings | 44.7% | 75.4% | 82.3% | 86.9% | 67.5% | 57.3% | -0.1 (-3.4 to +3.4) | 74.4% / 98.7% |
| LR on TF-IDF + embeddings | 42.2% | 76.1% | 78.1% | 87.3% | 65.5% | 60.7% | +0.2 (-2.2 to +3.2) | 69.6% / 99.5% |
| Embedding neighbours | 42.6% | 58.9% | 64.7% | 84.8% | 55.4% | 54.0% | -2.2 (-6.7 to +2.0) | 0.0% / n/a |
| Naive Bayes, combined | 44.0% | 79.8% | 84.5% | 91.3% | 69.4% | 68.0% | +4.2 (+1.5 to +8.3) | 76.5% / 99.3% |
| Logistic regression, combined | 43.4% | 79.5% | 85.7% | 88.7% | 69.5% | 64.7% | +1.7 (-0.8 to +4.6) | 78.7% / 99.3% |
| XGBoost, combined | 40.3% | 75.3% | 80.9% | 88.2% | 65.5% | 48.7% | +1.2 (-3.6 to +7.0) | 74.6% / 99.7% |
| Average | 44.0% | 81.4% | 85.6% | 91.6% | 70.4% | 69.3% | +4.6 (+1.6 to +8.7) | 79.3% / 99.1% |
| Stack | 40.5% | 79.4% | 86.2% | 91.1% | 68.7% | 64.7% | +4.0 (+0.6 to +8.6) | 80.5% / 99.2% |
| Lookup hybrid on Naive Bayes | 43.7% | 72.5% | 80.1% | 88.7% | 65.4% | 56.7% | +1.7 (+0.0 to +5.5) | 63.4% / 99.0% |
| Lookup hybrid on Logistic regression | 43.1% | 75.3% | 83.4% | 90.1% | 67.3% | 63.3% | +3.1 (+0.0 to +7.7) | 68.5% / 98.9% |
| Lookup hybrid on Average | 44.7% | 81.4% | 84.9% | 91.9% | 70.4% | 69.3% | +4.9 (+1.6 to +9.5) | 71.2% / 99.3% |

- **The gain carries over, but smaller.** The selected blend gets 91.9% on 2025 against 87.0% for Naive
  Bayes, and 70.4% against 65.1% on 2022-2024.
- **Amounts help on real books too** (+2.8 points on 2025 alone), so that gain is not only an artifact.
- **Here too the lookup layer adds nothing:** the plain average gets 91.6%. The layer also costs green
  coverage (71.2% against 79.3%), and the blend's coverage is slightly below Naive Bayes's 73.1%.
- **2022 still fails** (44.7%). Retraining monthly on corrected rows, a different question, gives 79.1%
  that year and 93.7% in 2025 (Naive Bayes: 73.1% and 91.6%). After an account restructure, fresh
  labels matter far more than the choice of model.
- **No usable 95% threshold exists here for the blend.** Coverage at the threshold
  is zero on 2025, probably because 2022's confident mistakes are in the pooled years (not checked
  separately). For Naive Bayes coverage is 61.5%, at 99.7% accuracy.
- Naive Bayes and logistic regression match the earlier table exactly. XGBoost differs by up to
  about 3 points, probably because its sampling depends on row order. The cause was not confirmed.

## A5. Post-hoc model choice after cross-review

**The final model is not the one the pre-registered rule selected.** This section records why.

- The rule in A1 selected the blend, "Lookup hybrid on Average". That result stands and is still
  reported everywhere next to the final model. The rule, the grids and A1 were not edited.
- The final model, used by `make train`, the API and the demo, is "Naive Bayes, combined": one Naive
  Bayes with amount tokens at weight 0.5, a recency half-life of 2 years, and accounts with no row in
  the last 365 days retired. It has no lookup layer and no logistic regression.
- **This decision was made after seeing 2025 scores and private-data results.** Its 80.3% on 2025 must
  not be presented as a pre-registered result, and 2025 is no longer an untouched test for it. The
  pre-registered result is the blend's 79.5%.

**How it came about.** The study was run three times by separate AI-assisted runs: this repo and two
replicas started from the same earlier commit. Each run's author then reviewed the other two and its
own, re-running the code. All three recommended this model. They are not outside experts, each had
written one of the runs, and all three had seen the 2025 scores. The review reports are archived
outside this repo.

**Reasons**

1. *Accuracy is tied.* On synthetic 2025 it scores 80.3% against the blend's 79.5%, and on private 2025
   91.3% against 91.9%. The reviews put the paired synthetic difference at +0.8 points (95% CI -0.8 to
   +3.2). On 2022-2024 the blend is 0.9 points better, with an interval that just reaches zero.
2. *The blend cannot auto-post on the private ledger.* No 2025 row reaches its 95% threshold. The final
   model keeps 55.4%.
3. *It is simpler.* One model instead of two plus a lookup. The API did not change, and neither model
   needs a date at prediction time.
4. *The rule had a known gap.* It gave the lookup layer no complexity penalty (A3). That gap was
   recorded before the switch, but it does not make the switch pre-registered.

**Private 2025, same filter as A4** (942 rows, aggregates only, whole merchants resampled):

| Model | Accuracy (95% CI) | Green, share (95% CI) | Green, accuracy (95% CI) | At the 95% threshold, share (95% CI) | At the 95% threshold, accuracy (95% CI) |
|---|---|---|---|---|---|
| Naive Bayes | 87.0% (80.2 to 92.1) | 73.1% (62.7 to 80.8) | 99.1% (97.8 to 99.9) | 61.5% (48.5 to 70.9) | 99.7% (99.1 to 100.0) |
| Blend (rule's choice) | 91.9% (87.6 to 94.8) | 71.2% (59.0 to 81.7) | 99.3% (98.0 to 100.0) | 0.0% | n/a |
| Naive Bayes, combined (final) | 91.3% (86.7 to 94.3) | 76.5% (67.2 to 83.9) | 99.3% (98.4 to 99.9) | 55.4% (41.8 to 66.3) | 99.8% (99.3 to 100.0) |

Against plain Naive Bayes, the final model gains 4.2 points of accuracy (+1.5 to +8.3). Its coverage at
the threshold is not better: 6.1 points lower, with an interval of -16.0 to +2.1.

**Where the three runs disagreed, and why**

| Disagreement | Cause |
|---|---|
| Plain Naive Bayes covered 13.3% of 2025 at the 95% threshold in two runs and 4.3% in the third | The third run set its threshold on raw probabilities, which bunch up near 1. The others used calibrated confidence, which is what the API returns. The predictions were the same. This repo uses calibrated confidence throughout. |
| Auto-post coverage rose in one run and fell in two | Mostly instability. In 2023 an account is split, and every model is confidently wrong about it, which pushes the threshold to about 0.97 to 0.999. Small changes there move 2025 coverage two- or threefold. Resampling the vendors behind the threshold moved plain Naive Bayes's coverage anywhere from 6% to 29%. |
| Recurrence helped in one run and hurt in another | In the first, a prediction could see earlier unlabelled rows of the same test year. The API keeps no history, so it cannot do that. Scored one row at a time, that run's 80.7% becomes 79.3%. A1 ruled this out in advance here. The effect in the grids was under half a point either way. |
| Plain Naive Bayes scored 87.0% or 85.7% on private 2025 | Different row filters. The two replicas wrote their own, and one account that this repo's filter leaves out explains nearly all of the gap. |
| The lookup layer was in all three selected models | None of the rules charged it for complexity. It adds about nothing to accuracy. It also replaces the model's probability with a vendor's past share, which mixes two confidence scales and cost green coverage on the private ledger. |

**What else changed**

- *Zero amounts crashed batch scoring* for any model using the amount or recurrence features. Fixed,
  with a regression test. The API already rejected zero, and no published number was affected.
- *Auto-post figures now have intervals.* They resample whole vendors, like the accuracy intervals, and
  hold the threshold fixed, so they understate the uncertainty described in the table above. The 95%
  threshold should not be used to rank models.
- *A new test shuffles the 2025 labels* and checks that the rule's choice, the final model's settings,
  every development score and the auto-post thresholds stay the same. It shows that no computed choice
  reads 2025. It cannot show that the people and assistants making this last decision had not seen
  2025, because they had.

**Next clean test.** 2026, once the year is complete, with the model and thresholds fixed beforehand.

**Checks after this change** (section 5 describes the earlier pass)

| Check | Result |
|---|---|
| `ruff`, full test suite | Passed, 119 tests, embedding tests included |
| `make eval`, run again after committing | Identical files: results, README, AUDIT and data (same machine) |
| Scores published before this change | Unchanged: every model and split, all 184 settings, every finalist and the rule's choice |
| API and demo | Started, and both served the final model |
| Hygiene, working tree and every commit | No local paths, private ledger names, credentials or personal email addresses in files or messages. Commit author fields were not part of this check |
| Private names | 1,648 names from the private ledger and old project files searched. 21 matched, all generic words or phrases |

Still not verified: the Docker image has not been built, and the CI workflow has not run on a server.

## A6. Explainer site

`site/` presents these results and runs the final model in the browser. It adds no modelling and changes
no result.

- *Same model.* The browser version is a separate implementation, so it could drift. A test compares it
  with this package on all 2025 rows and on hand-written awkward inputs: same normalized text, same top
  three accounts, confidence within 1e-6. It also has to reproduce the published accuracy and tier counts.
- *Same numbers.* Scores are derived from `results/*.json`, and the private-data totals from the tables in
  this file, each time the site is built. The README's 60-second read is typed by hand, and a test
  compares it with `results/results.json`. The images in `docs/` and the link preview are drawn from the
  same data, but only when `npm run images` is run.
- *Synthetic only.* The exported model, examples and test rows come from `data/synthetic_ledger.csv`.
- *Not verified:* the Pages deployment has not run.

## A7. Docker check (26 Dec 2026)

The image was built from commit `458ca1c` with Docker 28.5.1 and run locally. `/health` reported the
`naive_bayes_combined` model trained on synthetic data through 2024 (5,531 rows, 36 accounts), a
`/predict` request returned an account, calibrated confidence, tier and alternatives, and
`/debug/sessions` returned 404. The CI workflow has still not run on a server; it will on the first push.

## A8. First CI run on GitHub (26 Dec 2026)

Lint and all tests passed on GitHub's Linux runner. The reproduction check failed on three XGBoost
numbers only: 2022 year-fold 72.9% (Linux) vs 71.6% (committed, Apple Silicon), and vendor fold 4
48.4% vs 47.3% (no vendor feature) and 35.2% vs 33.7%. XGBoost is a comparison model, not the final
one, and every other number, including the final model and the rule's pick, matched within 0.01. The study re-score step showed the same pattern for the XGBoost
settings of the study (named BoostedTrees there; gaps of up to 1.2 points). The
check now allows 0.02 for XGBoost only and keeps 0.01 for everything else. The committed results are
the Apple Silicon ones; XGBoost figures should be read as accurate to about ±1.5 points across machines.


## A9. Private-data check on a second business (28 Dec 2026), not reproducible from this repo

The same models were run once on the ledger of a second, unrelated small business, exported from Xero.
Only totals are recorded here, and nothing from that ledger is in this repo. The model code and settings
are the repo's own, and nothing was tuned on this data.

- *Rows.* Categorization lines only (Revenue and Expense accounts), with a gross amount above zero, a
  payee or memo, and an account with at least 5 rows. That leaves 2,924 rows and 34 accounts.
- *Split.* Train on 2024 (1,323 rows), test on 2025 (1,601 rows). There is only one training year, unlike
  the first ledger.
- *What was new in 2025.* 2.8% of rows use an account not seen in 2024, and 18.0% come from vendors not
  seen in 2024 ("new" below).

**Second business, 2025** (1,601 rows, aggregates only, whole merchants resampled):

| Model | Accuracy (95% CI) | New vendors | Known vendors |
|---|---|---|---|
| Majority class | 24.7% (9.9 to 40.8) | 5.2% | 29.0% |
| Vendor lookup, exact payee | 76.6% (65.5 to 84.8) | 5.2% | 92.3% |
| Vendor lookup, normalized + fuzzy | 78.2% (66.4 to 85.8) | 13.2% | 92.5% |
| Naive Bayes | 86.3% (78.7 to 91.3) | 50.3% | 94.1% |
| Logistic regression | 85.9% (78.1 to 91.2) | 47.6% | 94.3% |
| Naive Bayes, combined (final) | 87.7% (80.6 to 92.5) | 54.9% | 94.9% |

The final model gains 9.5 points over the normalized + fuzzy lookup (+5.3 to +15.9) and 1.4 points over
plain Naive Bayes (+0.3 to +3.1).

**Both private ledgers, 2025.** The first ledger's figures come from the earlier private tables and A4 and
A5. Intervals are given where one was recorded. Green means calibrated confidence of at least 0.90.

| 2025 | First ledger | Second business |
|---|---|---|
| Training years | All earlier years | 2024 only |
| Test rows | 942 | 1,601 |
| Rows from new vendors | 15.9% | 18.0% |
| Final model, accuracy | 91.3% (86.7 to 94.3) | 87.7% (80.6 to 92.5) |
| Normalized + fuzzy lookup, accuracy | 83.9% | 78.2% (66.4 to 85.8) |
| Gain over that lookup, points | +7.4 | +9.5 (+5.3 to +15.9) |
| Final model, new vendors | 68.0% | 54.9% |
| Final model, green share | 76.5% (67.2 to 83.9) | 73.3% |
| Final model, green accuracy | 99.3% (98.4 to 99.9) | 97.9% |

- **The gain over the lookup holds.** It is larger here, +9.5 points against +7.4, but the first ledger's
  figure lies inside this one's interval, so the two are not clearly different.
- **Accuracy is a little lower,** 87.7% against 91.3%, with one training year instead of several. The
  businesses differ in other ways too, so this does not show that the shorter history is the cause.
- **New vendors are the main source of value.** The final model gets 54.9% of them right and the lookup
  13.2%. On known vendors the gap is only 94.9% against 92.5%. Even so, nearly half of new-vendor rows are
  still wrong.
- **Green rows were less reliable than on the first ledger:** 97.9% right against 99.3%. That is still above
  the 0.90 target.
- **This is a confirmation, not a selection input.** It was run after the final model was chosen, and it
  changed nothing.
- **It is a modest sample.** This is one business and one test year, and the intervals are wide. Few accounts
  were new in 2025, so it does not test the kind of restructure that broke 2022 on the first ledger.
