import { Card, Section } from "../components/ui";
import { finalModel, last, lastTiers, model, pct, site } from "../data";

export function Summary() {
  const { green } = lastTiers.tiers;
  return (
    <Section id="summary" title="The 60-second summary">
      <div className="grid-3">
        <Card title="What it does">
          <p>
            Every payment a business makes or receives has to be filed under an account, such as “Van Fuel”
            or “Crew Meals”. Co-Keeper suggests the account and marks each suggestion green, yellow or red.
          </p>
        </Card>
        <Card title="How good it is">
          <p>
            Trained on earlier years and tested on {site.lastYear.year}, it was right{" "}
            {pct(site.lastYear.final.accuracy)} of the time. Looking up what each vendor was filed under
            before gets {pct(last(model("vendor_lookup_matched").byYear))}. Green suggestions covered{" "}
            {pct(green.share)} of rows and were right {pct(green.accuracy)} of the time.
          </p>
        </Card>
        <Card title="What to take from it">
          <p>
            Testing on shuffled data would have said {pct(finalModel.random)}. The honest number is lower,
            because next year brings new vendors and new accounts. Finding and explaining that gap is the
            main point of this project.
          </p>
        </Card>
      </div>
    </Section>
  );
}
