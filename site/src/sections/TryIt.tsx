import { useId, useState, type FormEvent } from "react";
import { Section, TierBadge } from "../components/ui";
import { file, money, pct, share, site, web } from "../data";
import type { Model } from "../model/model";
import type { Transaction } from "../model/types";
import { useModel } from "../useModel";

const START = web.walkthrough.row;
type Example = typeof START;

/** The same limits as the repository's API. */
function problem(vendor: string, memo: string, amount: string): string | null {
  if (!vendor.trim() && !memo.trim()) return "Enter a payee or a memo.";
  const n = Number(amount);
  if (amount.trim() === "" || !Number.isFinite(n)) return "Enter the amount as a number, such as -58.20.";
  if (n === 0) return "The amount cannot be zero.";
  if (Math.abs(n) > 1e9) return "That amount is too large.";
  return null;
}

function Result({ model, row, actual }: { model: Model; row: Transaction; actual: string | null }) {
  const p = model.predict(row);
  const strict = site.study.strictThreshold;
  const knownWords = model.features(row).some((f) => f.kind === "text");
  const rules: [string, number][] = [
    [`Green policy, ${share(site.thresholds.green)} or more`, site.thresholds.green],
    [`Strict policy, ${share(Number(strict.toFixed(3)))} or more`, strict],
  ];
  return (
    <div className="card result" aria-live="polite">
      <p className="note">Predicted account</p>
      <p className="answer">{p.account}</p>
      <p className="confidence">
        <strong>{pct(p.confidence)}</strong> confident <TierBadge tier={p.tier} />
      </p>
      {!knownWords && (
        <p className="warning">
          The model knows none of these words. This is a guess from the amount and from how common each
          account is.
        </p>
      )}
      <h4>Posted automatically?</h4>
      <ul className="policy">
        {rules.map(([name, threshold]) => (
          <li key={name}>
            <span>{name}</span>
            <strong>{p.confidence >= threshold ? "Yes" : "No, a person checks it"}</strong>
          </li>
        ))}
      </ul>
      <h4>Next best</h4>
      <ol className="alternatives" start={2}>
        {p.ranked.slice(1, 4).map((r) => (
          <li key={r.account}>
            <span>{r.account}</span>
            <span className="quiet">{r.share < 0.001 ? "under 0.1" : (100 * r.share).toFixed(1)} score</span>
          </li>
        ))}
      </ol>
      <p className="note">
        Scores are the model’s own, out of 100, before calibration. They rank the options and are not
        chances of being right.
      </p>
      {actual && (
        <p className="verdict">
          The synthetic ledger says <strong>{actual}</strong>:{" "}
          {actual === p.account
            ? "correct."
            : model.file.accounts.includes(actual)
              ? "the model is wrong here."
              : "wrong, and it had to be. That account opened after training ended."}
        </p>
      )}
    </div>
  );
}

export function TryIt() {
  const { model, failed } = useModel();
  const [vendor, setVendor] = useState(START.vendor_name);
  const [memo, setMemo] = useState(START.memo);
  const [amount, setAmount] = useState(String(START.amount));
  const [picked, setPicked] = useState<Example | null>(START);
  const ids = useId();
  const error = problem(vendor, memo, amount);
  const examples = [START, ...web.examples.filter((e) => e.id !== START.id)];

  const choose = (id: string) => {
    const e = examples.find((x) => x.id === id);
    if (!e) return setPicked(null);
    setPicked(e);
    setVendor(e.vendor_name);
    setMemo(e.memo);
    setAmount(String(e.amount));
  };
  /** Typing makes it the visitor's own row, which has no known answer. */
  const edit = (set: (v: string) => void) => (e: { target: { value: string } }) => {
    set(e.target.value);
    setPicked(null);
  };

  return (
    <Section
      id="try"
      title="Try it"
      lead="This is the final model, running in your browser. Nothing you type leaves this page."
    >
      <div className="grid-2 try">
        <form className="card" onSubmit={(e: FormEvent) => e.preventDefault()}>
          <label htmlFor={`${ids}-example`}>Start from a {site.lastYear.year} example</label>
          <select id={`${ids}-example`} value={picked?.id ?? ""} onChange={(e) => choose(e.target.value)}>
            <option value="">Your own transaction</option>
            {examples.map((e) => (
              <option key={e.id} value={e.id}>
                {`${e.vendor_name || e.memo}, ${money(e.amount)}`}
              </option>
            ))}
          </select>
          <label htmlFor={`${ids}-vendor`}>Payee (can be blank)</label>
          <input id={`${ids}-vendor`} value={vendor} maxLength={200} onChange={edit(setVendor)} autoComplete="off" />
          <label htmlFor={`${ids}-memo`}>Bank memo or note</label>
          <input id={`${ids}-memo`} value={memo} maxLength={500} onChange={edit(setMemo)} autoComplete="off" />
          <label htmlFor={`${ids}-amount`}>Amount in dollars (negative is money out)</label>
          <input
            id={`${ids}-amount`}
            value={amount}
            onChange={edit(setAmount)}
            inputMode="text"
            autoComplete="off"
            aria-invalid={error !== null && error.includes("mount")}
          />
          <p className="note">
            The examples were drawn evenly from green, yellow and red rows, so more of them are hard than in a
            typical batch. Things to try: “diesel”, “crew lunch”, or a vendor name you make up.
          </p>
        </form>
        {failed ? (
          <div className="card result" role="alert">
            The model file did not load. Reload the page to try again.
          </div>
        ) : !model ? (
          <div className="card result">Loading the model…</div>
        ) : error ? (
          <div className="card result" role="status">
            {error}
          </div>
        ) : (
          <Result
            model={model}
            row={{ vendor_name: vendor, memo, amount: Number(amount) }}
            actual={picked?.actual ?? null}
          />
        )}
      </div>
      <p className="note">
        The browser version is a TypeScript port of the Python model. A{" "}
        <a href={file("site/tests/parity.test.ts")}>test</a> checks that both give the same answer on every{" "}
        {site.lastYear.year} row and on a set of awkward inputs.
      </p>
    </Section>
  );
}
