import type { ReactNode } from "react";
import { Section, TierBadge } from "../components/ui";
import { count, file, money, pct, share, web } from "../data";
import type { Model } from "../model/model";
import { useModel } from "../useModel";

const { walkthrough: example, settings } = web;
const { row, match } = example;

function Step(props: { n: number; title: string; why: ReactNode; children: ReactNode; aside?: string }) {
  return (
    <li className="step card">
      <div>
        <h3>
          <span className="step-n" aria-hidden="true">
            {props.n}
          </span>
          {props.title}
        </h3>
        {props.aside && <p className="aside">{props.aside}</p>}
        <p>{props.why}</p>
      </div>
      <div className="step-demo">{props.children}</div>
    </li>
  );
}

function Before({ from, to }: { from: string; to: string }) {
  return (
    <>
      <code className="block struck">{from}</code>
      <span className="arrow" role="img" aria-label="becomes">
        ↓
      </span>
      <code className="block">{to}</code>
    </>
  );
}

function Features({ model }: { model: Model }) {
  const features = model.features(row);
  const words = features.filter((f) => f.kind === "text");
  const amounts = features.filter((f) => f.kind === "amount");
  const chips = (list: typeof features) => (
    <ul className="chips">
      {list.map((f) => (
        <li key={f.term}>
          <code>{f.term}</code>
        </li>
      ))}
    </ul>
  );
  return (
    <>
      <p className="note">Words and neighboring pairs it knows</p>
      {chips(words)}
      <p className="note">From {money(row.amount)}: direction and rough size</p>
      {chips(amounts)}
    </>
  );
}

function Evidence({ model }: { model: Model }) {
  const { ranked } = model.predict(row);
  const [first, second] = [ranked[0]!.account, ranked[1]!.account];
  const evidence = model.evidence(row, first, second).slice(0, 6);
  const most = Math.max(...evidence.map((e) => Math.abs(e.push)));
  return (
    <>
      <p className="note">
        Evidence for <strong>{first}</strong> over the runner-up, {second}
      </p>
      <ul className="evidence">
        {evidence.map((e) => (
          <li key={e.term}>
            <code>{e.term}</code>
            <svg height="14" aria-hidden="true">
              <rect
                className={`fill ${e.push >= 0 ? "accent" : "muted"}`}
                y="2"
                height="10"
                rx="4"
                width={`${(100 * Math.abs(e.push)) / most}%`}
              />
            </svg>
            <span>{e.push >= 0 ? "for" : "against"}</span>
          </li>
        ))}
      </ul>
    </>
  );
}

function Confidence({ model }: { model: Model }) {
  const p = model.predict(row);
  return (
    <>
      <dl className="readout two">
        <div>
          <dt>Model’s own score</dt>
          <dd>{pct(p.ranked[0]!.share)}</dd>
        </div>
        <div>
          <dt>Calibrated confidence</dt>
          <dd>{pct(p.confidence)}</dd>
        </div>
      </dl>
      <p>
        <TierBadge tier={p.tier} />
      </p>
      <p className="note">
        Prediction: <strong>{p.account}</strong>.{" "}
        {p.account === row.actual ? "The ledger agrees." : `The ledger says ${row.actual}.`}
      </p>
    </>
  );
}

export function Pipeline() {
  const { model, failed } = useModel();
  const live = (render: (m: Model) => ReactNode) =>
    model ? (
      render(model)
    ) : (
      <p className="note">{failed ? "The model file did not load. Reload to try again." : "Loading the model…"}</p>
    );
  const retired = settings.retired_accounts[0]!;
  return (
    <Section
      id="pipeline"
      title="How it works, on one transaction"
      lead={`One made-up row from ${row.date.slice(0, 4)}, followed from the bank feed to a decision. The model had not seen it.`}
    >
      <dl className="transaction card">
        <div>
          <dt>Payee</dt>
          <dd>{row.vendor_name || <em>blank</em>}</dd>
        </div>
        <div>
          <dt>Bank memo</dt>
          <dd>
            <code>{row.memo}</code>
          </dd>
        </div>
        <div>
          <dt>Amount</dt>
          <dd>{money(row.amount)}</dd>
        </div>
      </dl>
      <ol className="steps">
        <Step
          n={1}
          title="Clean up the name"
          why="Fixed rules strip what the bank added: processor prefixes, store numbers, dates, company suffixes and a trailing state. The city survives, because no rule knows it is a city."
        >
          {live((m) => (
            <Before from={row.memo} to={m.normalize(row.memo).result} />
          ))}
        </Step>
        <Step
          n={2}
          title="Match the vendor"
          aside="Used by the lookup baseline, not by the final model"
          why={
            <>
              The strongest simple approach looks for the closest known vendor by comparing short runs of
              letters, then reuses its usual account. The final model skips this step. Adding a lookup on top
              gained almost nothing, and the shared words already link the row to its vendor.
            </>
          }
        >
          <Before from={match.key} to={match.matched} />
          <p className="note">
            Similarity {match.similarity.toFixed(2)}, above the {match.minimum.toFixed(2)} needed. The lookup
            would answer {match.lookup_answer}.
          </p>
        </Step>
        <Step
          n={3}
          title="Turn the row into features"
          why={`The model reads single words and pairs of neighbors, and rare words count for more. The amount becomes two tokens: money in or out, and a rough size. It knows ${count(settings.terms)} words and pairs in total.`}
        >
          {live((m) => (
            <Features model={m} />
          ))}
        </Step>
        <Step
          n={4}
          title="Trust recent years more"
          why={`Happens during training. A row counts half as much for every ${settings.half_life_years} years of age. Accounts with no entry in the last ${settings.retire_days} days of training are dropped, so “${retired}” can no longer be predicted.`}
        >
          <p className="note">This vendor’s history, and the weight of each year</p>
          <ul className="recency">
            {example.recency.map((r) => {
              const entries = example.history.filter((h) => h.year === r.year);
              return (
                <li key={r.year}>
                  <span>{r.year}</span>
                  <svg height="14" aria-hidden="true">
                    <rect className="fill accent" y="2" height="10" rx="4" width={pct(r.weight)} />
                  </svg>
                  <span>{pct(r.weight, 0)}</span>
                  <small>
                    {entries.map((h) => (
                      <span key={h.account} className={h.account === retired ? "retired" : ""}>
                        {h.account} × {h.rows}
                        {h.account === retired && " (retired)"}
                      </span>
                    ))}
                  </small>
                </li>
              );
            })}
          </ul>
        </Step>
        <Step
          n={5}
          title="Weigh the evidence"
          why="Naive Bayes asks, for each account: how often did these words appear there? It adds up the evidence, together with how common the account is. It is an old, fast method, and you can see why it answered as it did."
        >
          {live((m) => (
            <Evidence model={m} />
          ))}
        </Step>
        <Step
          n={6}
          title="Say how sure it is"
          why={`A model’s own score is not the chance that it is right. The latest ${share(settings.calibration_share)} of the training rows were held back to see how often each score came true, and a curve corrects for it. The result decides the color.`}
        >
          {live((m) => (
            <Confidence model={m} />
          ))}
        </Step>
      </ol>
      <p className="note">
        Steps 1, 3, 5 and 6 are computed in your browser. Code:{" "}
        <a href={file("src/cokeeper/normalize.py")}>normalize.py</a>,{" "}
        <a href={file("src/cokeeper/models.py")}>models.py</a>,{" "}
        <a href={file("src/cokeeper/calibrate.py")}>calibrate.py</a>.
      </p>
    </Section>
  );
}
