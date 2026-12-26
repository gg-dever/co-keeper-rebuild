import { useState } from "react";
import { BarChart, PairChart } from "../components/charts";
import { Card, Section, TableToggle } from "../components/ui";
import { file, finalModel, last, model, pct, range, site } from "../data";

export function Evaluation() {
  const { years, models, lastYear } = site;
  const [picked, setPicked] = useState(years.length - 1);
  const year = years[picked]!;
  const learned = models.filter((m) => !m.baseline);
  const lookups = models.filter((m) => m.baseline);
  const shown = [...lookups.filter((m) => m.key !== "majority"), ...learned];
  const drops = shown.map((m) => m.random - last(m.byYear));
  const [least, most] = [Math.min(...drops), Math.max(...drops)];

  return (
    <Section
      id="evaluation"
      title="Is it any good? It depends how you ask"
      lead="The same model, on the same data, gets two different scores. Which one you quote matters more than which model you pick."
    >
      <div className="grid-2">
        <Card title="Random split: the usual test">
          <SplitPicture kind="random" />
          <p>
            Shuffle all the rows, hide some, train on the rest. The hidden rows come from the same months
            and the same vendors as the training rows. The model has effectively seen the future.
          </p>
        </Card>
        <Card title="Year split: the honest test">
          <SplitPicture kind="year" />
          <p>
            Train on every year up to a point and test on the next one. This is how bookkeeping software is
            used: it learns from closed books and meets a year nobody has seen.
          </p>
        </Card>
      </div>

      <Card className="wide">
        <div className="pills" role="group" aria-label="Test year">
          {years.map((y, i) => (
            <button key={y} type="button" className="pill" aria-pressed={i === picked} onClick={() => setPicked(i)}>
              {y}
            </button>
          ))}
        </div>
        <PairChart
          title={`Accuracy on a random split and on ${year}`}
          fromLabel="Random split"
          toLabel={`Trained on earlier years, tested on ${year}`}
          pairs={shown.map((m) => ({
            label: m.final ? `${m.name} (final)` : m.name,
            from: m.random,
            to: m.byYear[picked]!,
            strong: m.final,
          }))}
          note={`Random-split scores are averages over five shuffles. They train on data from every year, so early test years also have much less to learn from.`}
        />
        <TableToggle
          caption="Accuracy by model and test"
          head={["Model", ...years.map((y) => `Test ${y}`), "Random split", "Held-out vendors"]}
          rows={models.map((m) => [
            m.name + (m.final ? " (final)" : m.rule ? " (rule’s choice)" : ""),
            ...m.byYear.map((v) => pct(v)),
            pct(m.random),
            pct(m.heldOutVendors),
          ])}
        />
      </Card>
      <p>
        On {lastYear.year}, every approach in the chart loses between {(100 * least).toFixed(1)}{" "}
        and {(100 * most).toFixed(1)} points. Nothing about the models changed. The random split was answering
        an easier question.
      </p>

      <h3>A score needs something to beat</h3>
      <p>
        Accuracy alone says little. The first three bars need no machine learning. If a model cannot clear
        them, it is not worth running.
      </p>
      <Card className="wide">
        <BarChart
          title={`Accuracy on ${lastYear.year}, ${lastYear.rows.toLocaleString("en-US")} rows`}
          bars={models.map((m) => ({
            label: m.final ? `${m.name} (final)` : m.name,
            value: last(m.byYear),
            tone: m.final ? "accent" : "muted",
            strong: m.final,
          }))}
        />
      </Card>
      <p>
        The final model beats the matched lookup by {(100 * lastYear.final.gain_over_matched_lookup).toFixed(1)} points
        (95% interval {range(lastYear.final.gain_ci95)}). Matching names properly is itself worth a lot: it
        lifts the lookup from {pct(last(model("vendor_lookup").byYear))} to{" "}
        {pct(last(model("vendor_lookup_matched").byYear))}. The intervals resample whole vendors, because rows
        from one vendor are not independent.
      </p>

      <h3>Where the learning pays: vendors it has never met</h3>
      <div className="grid-2">
        <Card>
          <PairChart
            title={`Vendor lookup and final model on ${lastYear.year}`}
            fromLabel="Matched vendor lookup"
            toLabel="Final model"
            pairs={[
              { label: "Known vendors", from: lastYear.lookupKnown, to: lastYear.final.accuracy_known_vendors },
              { label: "New vendors", from: lastYear.lookupNew, to: lastYear.final.accuracy_new_vendors },
            ]}
            note={`${pct(lastYear.knownVendorShare)} of the rows came from vendors seen in training.`}
          />
        </Card>
        <Card>
          <PairChart
            title="A harder test: no vendor in both training and test"
            fromLabel="Matched vendor lookup"
            toLabel="Final model"
            pairs={[
              {
                label: "Held-out vendors",
                from: model("vendor_lookup_matched").heldOutVendors,
                to: finalModel.heldOutVendors,
              },
            ]}
            note="Average of five splits. Without a history, only the words and the amount are left to go on."
          />
        </Card>
      </div>
      <p>
        On vendors it knows, a lookup is already decent. On new ones it falls apart, while the model still gets most
        rows right. Both tests lean on this simulation’s helpful vendor names, so expect less
        from real books.
      </p>
      <p className="note">
        The protocol was written into the code <a href={file("AUDIT.md")}>before any score was seen</a>. Accounts
        that did not exist in training stay in the test and count as errors: {pct(lastYear.newAccountShare)} of
        the {lastYear.year} rows.
      </p>
    </Section>
  );
}

/** Five years of rows as a strip; the filled cells are the ones held back for testing. */
function SplitPicture({ kind }: { kind: "random" | "year" }) {
  const columns = 30;
  const test = (c: number, r: number) => (kind === "year" ? c >= 24 : (c * 7 + r * 11) % 5 === 0);
  return (
    <figure className="split">
      <svg
        viewBox="0 0 300 42"
        role="img"
        aria-label={
          kind === "year"
            ? "All test rows come after all training rows"
            : "Test rows are scattered among the training rows, in every year"
        }
      >
        {Array.from({ length: columns * 4 }, (_, i) => {
          const [c, r] = [i % columns, Math.floor(i / columns)];
          return (
            <rect key={i} x={c * 10 + 1} y={r * 10 + 1} width="8" height="8" rx="2" className={test(c, r) ? "cell test" : "cell"} />
          );
        })}
      </svg>
      <figcaption>
        <span>{FIRST_YEAR}</span>
        <span>
          <span className="swatch cell-test" aria-hidden="true" /> test rows
        </span>
        <span>{last(site.years)}</span>
      </figcaption>
    </figure>
  );
}

const FIRST_YEAR = String(Number(site.years[0]) - 1);
