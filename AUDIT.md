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
