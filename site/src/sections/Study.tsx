import { Card, Section, TableToggle } from "../components/ui";
import { file, last, pct, points, range, site } from "../data";

export function Study() {
  const { study, lastYear, years } = site;
  const g = study.familyGain;
  const sim = study.simulator;
  const gainOf = (name: string) => study.finalists.find((f) => f.name === name)!;
  const average = gainOf("Average");
  const hybrid = study.finalists.find((f) => f.rule)!;
  const final = study.finalists.find((f) => f.final)!;
  const day = `${years[0]} to ${years[years.length - 2]}`;

  const helped: [string, number, string][] = [
    ["Rough size and direction of the amount", g["Naive Bayes + extra features"]!, "The largest single gain. It helps most with new vendors."],
    ["Recent years count more, dead accounts retired", g["Naive Bayes + recency"]!, "It stops the model filing things under accounts that no longer exist."],
    ["Averaging with logistic regression", average.devMean - final.devMean, "A small gain on top of the other two, for a second model to run and explain."],
  ];
  const not: [string, string][] = [
    ["Sentence embeddings", `A 90 MB language model scored ${(-100 * g["LR on embeddings"]!).toFixed(1)} points below plain Naive Bayes on its own, and did not help when added to word counts.`],
    ["Day of the month, recurring payments", "No setting beat the amount on its own."],
    ["A vendor lookup on top", `${points(hybrid.devMean - average.devMean)} points over the plain average. That is noise.`],
    ["XGBoost", "The original project’s best model never passed plain Naive Bayes in the development years."],
  ];

  return (
    <Section
      id="study"
      title="What was tried, and what did not work"
      lead={`${study.settings} settings were scored on ${day}. The rule for choosing between them was written down first.`}
    >
      <p>
        Trying many ideas and quoting the best score is an easy way to fool yourself. So the plan, the options
        and the selection rule were committed before anything ran, and {lastYear.year} was kept out of the
        choice.
      </p>
      <div className="grid-2">
        <Card title="What helped" note={`Points gained on ${day}`}>
          <ul className="findings">
            {helped.map(([name, gain, text]) => (
              <li key={name}>
                <strong className="with-gain">
                  {name} <span>{points(gain)}</span>
                </strong>
                <span>{text}</span>
              </li>
            ))}
          </ul>
        </Card>
        <Card title="What did not">
          <ul className="findings">
            {not.map(([name, text]) => (
              <li key={name}>
                <strong>{name}</strong>
                <span>{text}</span>
              </li>
            ))}
          </ul>
        </Card>
      </div>
      <TableToggle
        caption={`Best setting of each family, and its gain over plain Naive Bayes on ${lastYear.year}`}
        head={["Approach", `Mean ${day}`, lastYear.year, "Gain, points (95% interval)"]}
        rows={study.finalists.map((f) => [
          f.name + (f.final ? " (final)" : f.rule ? " (rule’s choice)" : ""),
          pct(f.devMean),
          pct(f.lastYear),
          `${points(f.lastGain)} (${range(f.lastGainCi)})`,
        ])}
      />

      <h3>Part of the gain is the simulator’s doing</h3>
      <p>
        Without the amount, the final model scores {pct(sim["Final model, amount not used"]!)} on{" "}
        {lastYear.year} instead of {pct(sim["Final model"]!)}. With prices spread out by vendor, it scores{" "}
        {pct(sim["Final model, prices spread out by vendor"]!)}. The simulated company has tidier prices than
        real ones do, a problem predicted in writing before the study ran.
      </p>

      <h3>Three runs, then a cross-review</h3>
      <p>
        The study was run three times: once here, and twice more by separate AI agents starting from the same
        earlier commit. Each run’s agent then reviewed all three and re-ran the code. They were not outside
        experts, and all had seen the {lastYear.year} scores, but the disagreements were useful. One run let a
        prediction peek at other rows from the test year. Another set its threshold on uncorrected scores.
      </p>

      <h3>The model in use is not the one the rule picked</h3>
      <div className="grid-2">
        <Card title={`Rule’s choice: ${pct(last(site.models.find((m) => m.rule)!.byYear))}`}>
          <p>
            A blend: Naive Bayes averaged with logistic regression, with a vendor lookup on top. It was chosen
            in advance by the written rule, so this is the pre-registered result for {lastYear.year}.
          </p>
        </Card>
        <Card title={`In use: ${pct(lastYear.final.accuracy)}`}>
          <p>
            One Naive Bayes with the amount and recency changes. It was adopted <em>after</em> the scores were
            known. The two are effectively tied, so the higher number is not the reason.
          </p>
        </Card>
      </div>
      <p>
        All three reviews recommended the switch, for two reasons. The simpler model is easier to run and
        explain. And on a private real ledger, the blend’s confidence was never high enough to post anything
        automatically under a strict rule, while the simpler model’s was. Making this choice late means{" "}
        {lastYear.year} is no longer an untouched test for the model in use. The full record, including the
        case against, is in <a href={file("AUDIT.md")}>AUDIT.md, section A5</a>.
      </p>
    </Section>
  );
}
