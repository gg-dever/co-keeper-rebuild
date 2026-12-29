import { Card, DataTable, Section } from "../components/ui";
import { count, file, last, pct, points, range, site, type Measured, type PrivateLedger } from "../data";

const show = (m: Measured | null) => (m === null ? "none" : m.ci ? `${pct(m.value)} (${range(m.ci)})` : pct(m.value));
const showGain = ({ value, ci }: Measured) =>
  ci ? `${points(value)} (${points(ci[0])} to ${points(ci[1])})` : points(value);

const COMPARED: [string, (ledger: PrivateLedger) => string][] = [
  ["Training years", (l) => l.training],
  ["Test rows", (l) => count(l.rows)],
  ["Rows from new vendors", (l) => pct(l.newVendorShare)],
  ["Final model", (l) => show(l.final)],
  ["Vendor lookup, matched names", (l) => show(l.lookup)],
  ["Gain over the lookup, points", (l) => showGain(l.gain)],
  ["Final model on new vendors", (l) => pct(l.newVendors)],
  ["Green: share", (l) => show(l.greenShare)],
  ["Green: right", (l) => show(l.greenAccuracy)],
];

export function RealData() {
  const p = site.private;
  const final = p.last.find((m) => m.final)!;
  const plain = p.last[0]!;
  const blend = p.last[1]!;
  const { first, second, secondFinal, secondLookup } = p.both;
  const byYear = p.byYear.find((m) => m.final)!;
  return (
    <Section id="real-data" title="Two checks against real books">
      <p className="callout">
        <strong>Private and not reproducible.</strong> These totals come from the real ledgers of two
        unrelated small businesses. Neither ledger is in the repository. You cannot verify the totals, so weigh
        them accordingly.
      </p>
      <p>
        The synthetic results raise an obvious question: does any of this survive contact with real books? The
        first check used the ledger behind the original project, and its results were known when the final
        model was chosen. The second used an unrelated business and was run after that choice. Settings were
        tuned on synthetic data only. Payees, memos and amounts can identify people even with the company name
        removed, so only totals are shown.
      </p>
      <Card className="wide compare">
        <DataTable
          caption={`Both private ledgers, tested on ${last(p.years)}, with 95% intervals where recorded`}
          head={[last(p.years), "First ledger", "Second business"]}
          rows={COMPARED.map(([label, value]) => [label, value(first), value(second)])}
        />
      </Card>
      <ul>
        <li>
          <strong>The gain over a lookup held.</strong> It was {points(second.gain.value)} points on the second
          business and {points(first.gain.value)} on the first. The intervals are wide, so the two are not clearly
          different.
        </li>
        <li>
          <strong>New vendors are where the model earns its place.</strong> On the second business it got{" "}
          {pct(secondFinal.newVendors)} of them right, against {pct(secondLookup.newVendors)} for the lookup. On
          known vendors it was close: {pct(secondFinal.knownVendors)} against {pct(secondLookup.knownVendors)}.
        </li>
        <li>
          <strong>The second business scored a little lower,</strong> and its green rows were right less often.
          It had one year of training data. The businesses also differ in other ways, so the cause is not known.
        </li>
        <li>
          <strong>Two companies are still few.</strong> This does not say how the next one would do.
        </li>
      </ul>
      <h3>The first ledger in detail</h3>
      <p>
        All the finalists were run once on this ledger, {count(p.rows)} rows in {p.accounts} accounts.
      </p>
      <Card className="wide">
        <DataTable
          caption="Accuracy by test year, first ledger"
          head={["Model", ...p.years]}
          rows={p.byYear.map((m) => [m.final ? `${m.name} (final)` : m.name, ...m.values.map((v) => pct(v))])}
        />
      </Card>
      <Card className="wide">
        <DataTable
          caption={`First ledger, ${last(p.years)} in detail, ${count(p.lastRows)} rows, with 95% intervals`}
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
          <strong>The gain over plain Naive Bayes carried over, but smaller.</strong> {pct(final.accuracy.value)} against{" "}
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
      </ul>
      <p className="note">
        Source: <a href={file("AUDIT.md")}>AUDIT.md, sections A4, A5 and A9</a>.
      </p>
    </Section>
  );
}
