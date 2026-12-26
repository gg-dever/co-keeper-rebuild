import { Card, DataTable, Section } from "../components/ui";
import { count, file, last, pct, range, site, type Measured } from "../data";

const show = (m: Measured | null) => (m === null ? "none" : m.ci ? `${pct(m.value)} (${range(m.ci)})` : pct(m.value));

export function RealData() {
  const p = site.private;
  const final = p.last.find((m) => m.final)!;
  const plain = p.last[0]!;
  const blend = p.last[1]!;
  const byYear = p.byYear.find((m) => m.final)!;
  return (
    <Section id="real-data" title="A check against real books">
      <p className="callout">
        <strong>Private and not reproducible.</strong> These totals come from a real company’s ledger that is
        not in the repository. You cannot verify them, so weigh them accordingly.
      </p>
      <p>
        The synthetic results raise an obvious question: does any of this survive contact with real books? The
        finalists were run once on the ledger behind the original project, {count(p.rows)} rows in {p.accounts}{" "}
        accounts, with settings chosen on synthetic data only. Those are a client’s records. Payees, memos and
        amounts can identify people even with the company name removed, so only totals are shown.
      </p>
      <Card className="wide">
        <DataTable
          caption="Accuracy by test year, private ledger"
          head={["Model", ...p.years]}
          rows={p.byYear.map((m) => [m.final ? `${m.name} (final)` : m.name, ...m.values.map((v) => pct(v))])}
        />
      </Card>
      <Card className="wide">
        <DataTable
          caption={`${last(p.years)} in detail, ${count(p.lastRows)} rows, with 95% intervals`}
          head={["Model", "Accuracy", "Green: share", "Green: right", "Strict: share", "Strict: right"]}
          rows={p.last.map((m, i) => [
            p.byYear[i + 1]!.name + (m.final ? " (final)" : ""),
            show(m.accuracy),
            show(m.greenShare),
            show(m.greenAccuracy),
            show(m.strictShare),
            show(m.strictAccuracy),
          ])}
        />
      </Card>
      <ul>
        <li>
          <strong>The gain carried over, but smaller.</strong> {pct(final.accuracy.value)} against{" "}
          {pct(plain.accuracy.value)} for plain Naive Bayes in {last(p.years)}.
        </li>
        <li>
          <strong>One year failed badly.</strong> In {p.years[0]} every model stayed below half, and{" "}
          {pct(byYear.values[0]!)} was the final model’s score. Many accounts were new that year (
          {pct(p.newAccounts2022)} of rows).
        </li>
        <li>
          <strong>Strict posting.</strong> The blend accepted {pct(blend.strictShare.value, 0)} of rows under
          the strict rule and the final model {pct(final.strictShare.value)}. Plain Naive Bayes accepted more
          still, {pct(plain.strictShare.value)}, so this is not a win on every measure.
        </li>
        <li>
          <strong>It is one company.</strong> It says nothing about the next one.
        </li>
      </ul>
      <p className="note">
        Source: <a href={file("AUDIT.md")}>AUDIT.md, sections A4 and A5</a>.
      </p>
    </Section>
  );
}
