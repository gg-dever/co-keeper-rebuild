import { REPO, finalModel, lastTiers, model, pct, range, ruleModel, site } from "../data";

export function Hero() {
  const { lastYear } = site;
  const tiles = [
    {
      id: "accuracy",
      value: pct(lastYear.final.accuracy),
      label: `right on ${lastYear.year}, a year it never trained on`,
      detail: `95% interval ${range(lastYear.final.accuracy_ci95)}`,
    },
    {
      id: "random",
      value: pct(finalModel.random),
      label: "for the same model on a random split",
      detail: "The usual test, and the flattering one",
    },
    {
      id: "lookup",
      value: pct(model("vendor_lookup_matched").byYear.at(-1)!),
      label: `for a good vendor lookup table on ${lastYear.year}`,
      detail: "No machine learning: the bar to beat",
    },
    {
      id: "green",
      value: pct(lastTiers.tiers.green.share),
      label: "of rows come back marked green",
      detail: `${pct(lastTiers.tiers.green.accuracy)} of those were right in ${lastYear.year}`,
    },
  ];
  return (
    <header id="top" className="hero">
      <p className="badge">Rebuild (Dec 2026) of a Le Wagon team capstone</p>
      <h1>Which ledger account does this transaction belong to?</h1>
      <p className="lead">
        Co-Keeper reads a business transaction, predicts its ledger account, and says how sure it is, so
        a bookkeeper knows which rows to check.
      </p>
      <p className="actions">
        <a className="pill primary" href="#try">
          Try it
        </a>
        <a className="pill" href={REPO}>
          GitHub repository
        </a>
      </p>
      <dl className="tiles">
        {tiles.map((t) => (
          <div key={t.id} className="card">
            <dd className="big" data-metric={t.id}>
              {t.value}
            </dd>
            <dt>{t.label}</dt>
            <dd className="note">{t.detail}</dd>
          </div>
        ))}
      </dl>
      <p className="note">
        Synthetic data from one fictional company. The served model was chosen <em>after</em> its{" "}
        {lastYear.year} score was known. The model picked by the rule written in advance scores{" "}
        <span data-metric="rule">{pct(ruleModel.byYear.at(-1)!)}</span>.{" "}
        <a href="#study">Why they differ</a>.
      </p>
    </header>
  );
}
