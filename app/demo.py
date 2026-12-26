"""Minimal demo: the trained model on synthetic transactions it has not seen."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from cokeeper.predict import predict_rows
from cokeeper.schema import DATE, LABEL
from cokeeper.synth import load_ledger
from cokeeper.train import ARTIFACT

ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource
def load():
    bundle = joblib.load(ROOT / ARTIFACT)
    ledger = load_ledger(ROOT / "data/synthetic_ledger.csv")
    unseen = ledger[ledger[DATE].dt.year > bundle["info"]["trained_through"]]
    return bundle, unseen.reset_index(drop=True)


st.set_page_config(page_title="Co-Keeper (rebuild)", layout="wide")
st.title("Co-Keeper: which account does this belong to?")
st.caption("Synthetic data from a fictional business. Not connected to accounting software.")

if not (ROOT / ARTIFACT).is_file():
    st.error("No trained model found. Run `make train` first.")
    st.stop()

bundle, unseen = load()
info = bundle["info"]
st.write(
    f"Model: `{info['model']}`, trained on {info['training_rows']:,} rows through "
    f"{info['trained_through']}. The rows below are from later, so the model has not seen them."
)

st.subheader("Try one")
with st.form("one"):
    left, middle, right = st.columns(3)
    vendor = left.text_input("Payee", "Tarnova Fuel", max_chars=200)
    memo = middle.text_input("Bank memo", "POS PURCHASE TARNOVA FUEL #112", max_chars=500)
    amount = right.number_input("Amount (negative = money out)", value=-58.20)
    submitted = st.form_submit_button("Predict")
if submitted:
    if not (vendor.strip() or memo.strip()) or amount == 0:
        st.warning("Enter a payee or a memo, and a non-zero amount.")
    else:
        row = pd.DataFrame([{"vendor_name": vendor, "memo": memo, "amount": amount}])
        result = predict_rows(bundle["model"], row)[0]
        st.write(
            f"**{result['account']}**, {result['confidence']:.0%} confidence ({result['tier']})"
        )
        st.write("Next best: " + ", ".join(result["alternatives"]))

st.subheader("A random batch of later transactions")
size = st.slider("Rows", 25, 300, 100, step=25)
seed = st.number_input("Sample seed", value=0, min_value=0, step=1)
batch = unseen.sample(size, random_state=int(seed)).sort_values(DATE).reset_index(drop=True)
shown = batch[[DATE, "vendor_name", "memo", "amount"]].join(
    pd.DataFrame(predict_rows(bundle["model"], batch))[["account", "confidence", "tier"]]
)
shown["actual"] = batch[LABEL]
shown["correct"] = shown["account"] == shown["actual"]
for column, tier in zip(st.columns(3), ("green", "yellow", "red"), strict=True):
    rows = shown[shown["tier"] == tier]
    value = f"{rows['correct'].mean():.0%} correct" if len(rows) else "no rows"
    column.metric(f"{tier.title()} ({len(rows)} rows)", value)
st.dataframe(shown.rename(columns={"account": "predicted"}), hide_index=True)
st.caption("Small samples are noisy. The measured results are in results/results.md.")
