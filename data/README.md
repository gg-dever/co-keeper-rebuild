# Synthetic ledger

`synthetic_ledger.csv` is written by `python -m cokeeper.synth` (or `make data`). It is fully
invented: a fictional paddling outfitter, made-up vendors, accounts and amounts. It was not derived
from or fitted to a real ledger. A test checks that the committed file is byte-for-byte what the
generator produces.

| Column | Meaning |
|---|---|
| `txn_id` | Row ID |
| `date` | Transaction date, 2021 to 2025 |
| `vendor_id` | True vendor identity. Used only to build the held-out-vendor split, never as a feature |
| `vendor_name` | Payee field: sometimes blank, misspelled or carrying a suffix |
| `memo` | Bank string or bookkeeper's note, often uninformative |
| `amount` | Signed: money in is positive, money out is negative |
| `account` | The label |

## What makes it hard, on purpose

All of these are settings in `Config` or `ACCOUNTS` in `src/cokeeper/synth.py`.

- **The chart of accounts changes.** Software is split into two accounts in 2023, a class-fees
  account opens in 2024 and a safety-inspection account opens in 2025.
- **Vendors change.** Each January about 20% of regular vendors are replaced and about 5% move to a
  different account. Many rows come from one-off vendors.
- **Names are messy.** Half of vendor names say nothing about what they sell. Bank strings are
  truncated and carry processor prefixes, store numbers and city names.
- **Some stores span accounts.** Six general stores sell into seven accounts.
- **Labels are imperfect.** About 2.5% of rows are coded to a similar but wrong account, in training
  and test alike.
- **Accounts are imbalanced,** from several hundred rows to a handful.
