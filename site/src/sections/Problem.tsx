import { Card, Section } from "../components/ui";
import { pct, site } from "../data";

export function Problem() {
  const { lastYear } = site;
  return (
    <Section
      id="problem"
      title="The problem"
      lead="Bookkeepers sort a company’s transactions into a list of accounts. Tax returns and reports are built on that sorting, so mistakes travel."
    >
      <p>
        A transaction arrives with little to go on: sometimes a payee name, a cryptic bank memo and an
        amount. A person recognizes the vendor and remembers where it went last time. Software can imitate
        that with a lookup table. Three things break the table.
      </p>
      <div className="grid-3">
        <Card title="New vendors">
          <p>
            In {lastYear.year}, {pct(1 - lastYear.knownVendorShare)} of the rows came from vendors with no
            history. There is nothing to look up.
          </p>
        </Card>
        <Card title="Accounts change">
          <p>
            Accounts get split, opened and closed. A vendor filed under “Software” for two years may belong
            somewhere else the year after. Old answers become wrong answers.
          </p>
        </Card>
        <Card title="Messy names">
          <p>
            The same shop appears as its name, its name in capitals with a store number, or cut off after a
            few letters. A computer sees three vendors.
          </p>
        </Card>
      </div>
    </Section>
  );
}
