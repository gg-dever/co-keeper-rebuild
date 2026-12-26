import { IntervalChart, ThresholdExplorer, TierBar } from "../components/charts";
import { Card, Section, TableToggle } from "../components/ui";
import { lastTiers, pct, share, site, web } from "../data";

const SHORT: Record<string, string> = {
  "Naive Bayes": "Naive Bayes, plain",
  "Lookup hybrid on Average": "Lookup + NB/LR blend",
  "Naive Bayes, combined": "Naive Bayes, combined (final)",
};

export function AutoPost() {
  const { study, lastYear, thresholds, tiers } = site;
  const t = lastTiers.tiers;
  const worst = tiers.reduce((a, b) => (a.tiers.green.accuracy < b.tiers.green.accuracy ? a : b));
  const final = study.autoPost.find((m) => m.name === "Naive Bayes, combined")!;
  const rows = (policy: "green" | "strict", what: "share" | "accuracy") =>
    study.autoPost.map((m) => ({
      label: SHORT[m.name]!,
      value: m[policy][what],
      ci: m[policy][what === "share" ? "share_ci95" : "accuracy_ci95"],
      strong: m === final,
    }));
  return (
    <Section
      id="auto-post"
      title="How much can it do without a person?"
      lead="Every row accepted automatically saves time. Every wrong one hides a mistake in the books. The threshold decides the trade."
    >
      <div className="grid-2">
        <Card>
          <TierBar
            title={`The three colors on ${lastYear.year}`}
            parts={[
              { tone: "green", name: "Green", ...t.green },
              { tone: "yellow", name: "Yellow", ...t.yellow },
              { tone: "red", name: "Red", ...t.red },
            ]}
          />
          <p>
            Green means a confidence of at least {share(thresholds.green)}, yellow at least{" "}
            {share(thresholds.yellow)}. Green is not a guarantee. In {worst.year}, when the software account
            was split, only {pct(worst.tiers.green.accuracy)} of green rows were right.
          </p>
          <TableToggle
            caption="Final model: share of rows, and accuracy, by color"
            head={["Test year", "Green", "Yellow", "Red"]}
            rows={tiers.map((y) => [
              y.year,
              ...(["green", "yellow", "red"] as const).map(
                (c) => `${pct(y.tiers[c].share)}, ${pct(y.tiers[c].accuracy)} right`,
              ),
            ])}
          />
        </Card>
        <Card>
          <ThresholdExplorer
            title={`Move the threshold: final model on ${lastYear.year}`}
            points={web.curve}
            start={thresholds.green}
            total={lastYear.rows}
          />
          <p className="note">
            For exploring only. Choosing a threshold from this chart would be using the test year to tune.
          </p>
        </Card>
      </div>

      <h3>Two fixed policies, with their uncertainty</h3>
      <p>
        “Green” accepts anything above {share(thresholds.green)}. The stricter policy uses the lowest
        confidence that gave {share(0.95)} accuracy in the earlier years, which for the final model is{" "}
        {study.strictThreshold.toFixed(2)}. Lines show 95% intervals.
      </p>
      <div className="grid-2">
        <Card>
          <IntervalChart title={`Green policy: share of ${lastYear.year} accepted`} rows={rows("green", "share")} />
          <IntervalChart
            title="Green policy: accuracy of accepted rows"
            rows={rows("green", "accuracy")}
            min={0.9}
            max={1}
            ticks={[0.9, 0.95, 1]}
            note="This axis does not start at zero."
          />
        </Card>
        <Card>
          <IntervalChart title={`Strict policy: share of ${lastYear.year} accepted`} rows={rows("strict", "share")} />
          <IntervalChart
            title="Strict policy: accuracy of accepted rows"
            rows={rows("strict", "accuracy")}
            min={0.9}
            max={1}
            ticks={[0.9, 0.95, 1]}
            note="This axis does not start at zero."
          />
        </Card>
      </div>
      <p>
        Being strict costs a lot of coverage: {pct(final.strict.share)} of rows instead of{" "}
        {pct(final.green.share)}, to gain{" "}
        {(100 * (final.strict.accuracy - final.green.accuracy)).toFixed(1)} points of accuracy. The strict threshold is also fragile. It is set
        by a few confident mistakes in one bad year, so the intervals, which treat it as fixed, are too narrow.
        It should not be used to rank models.
      </p>
    </Section>
  );
}
