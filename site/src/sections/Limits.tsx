import { Card, Section } from "../components/ui";
import { file, pct, site } from "../data";

export function Limits() {
  const { monthly } = site.study;
  const next = Number(site.lastYear.year) + 1;
  return (
    <Section id="limits" title="Limitations and next steps">
      <div className="grid-2">
        <Card title="Limitations">
          <ul>
            <li>The data is simulated, and kind to models that read words and amounts.</li>
            <li>The public data is one fictional company. The two real-ledger checks are private and cover only two businesses.</li>
            <li>It cannot predict an account it was never trained on.</li>
            <li>Confidence assumes next year resembles this one. When it does not, green rows get less reliable.</li>
            <li>
              There is no live accounting integration, no login, and no learning from corrections. The API
              runs locally in Docker and has no authentication.
            </li>
          </ul>
        </Card>
        <Card title="Next steps">
          <ul>
            <li>
              <strong>Test on {next}.</strong> {site.lastYear.year} has been looked at too often. The next clean
              test is {next}, once the year is complete, with the model and thresholds fixed beforehand.
            </li>
            <li>
              <strong>Retrain more often.</strong> Refitting every month on corrected rows would lift{" "}
              {site.lastYear.year} from {pct(monthly.yearly)} to {pct(monthly.monthly)}. It needs someone to
              correct labels during the year, so the two numbers are not comparable claims.
            </li>
            <li>
              <strong>Recurring payments.</strong> Worth another try only if the service stores past
              transactions. Today it keeps none.
            </li>
          </ul>
        </Card>
      </div>
      <p className="note">
        The longer list is in the <a href={file("README.md")}>README</a>.
      </p>
    </Section>
  );
}
