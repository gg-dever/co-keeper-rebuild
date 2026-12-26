import { Card, Section } from "../components/ui";
import { count, file, share, site, web } from "../data";

export function Data() {
  const s = web.simulator;
  const changes = s.account_changes;
  const closed = changes.find((c) => c.end)!;
  const name = (label: string) => label.replace(/^\d+ /, "");
  const opened = (year: number) => changes.filter((c) => c.start === year).map((c) => name(c.account));
  return (
    <Section
      id="data"
      title="The data is invented, on purpose"
      lead="The original project used real client books, which cannot be published. This one uses a made-up company, so anyone can check every result."
    >
      <p>
        <a href={file("src/cokeeper/synth.py")}>
          <code>synth.py</code>
        </a>{" "}
        simulates a paddling outfitter from {s.first_year} to {s.last_year}: {count(site.data.rows)}{" "}
        transactions, {site.data.accounts} accounts and {count(site.data.vendors)} vendors. It starts from a
        fixed random seed, so it writes the same file every time.
      </p>
      <div className="grid-2">
        <Card title="How it is built">
          <ul>
            <li>
              Each January, about {share(s.vendor_churn)} of regular vendors are replaced and about{" "}
              {share(s.vendor_recode)} move to a different account.
            </li>
            <li>
              “{name(closed.account)}” closes after {closed.end} and is split into{" "}
              {opened(closed.end! + 1).join(" and ")}. Another account opens in each of the next two years:{" "}
              {opened(closed.end! + 2)[0]}, then {opened(closed.end! + 3)[0]}.
            </li>
            <li>
              The payee is blank on about {share(s.payee_blank)} of rows and misspelled or decorated on
              another {share(s.payee_messy)}.
            </li>
            <li>
              About {share(s.label_noise)} of rows are filed under a similar but wrong account, as people
              do. No model can be expected to score full marks.
            </li>
          </ul>
        </Card>
        <Card title="Where it is too kind">
          <ul>
            <li>
              <strong>Words.</strong> Bookkeeper notes come from a short list of phrases per account, and
              about {share(s.descriptive_name_share)} of vendor names hint at what they sell. Real notes
              vary more.
            </li>
            <li>
              <strong>Amounts.</strong> Each account’s typical price never changes, and all its vendors share
              it. Real prices drift.
            </li>
            <li>
              <strong>Change.</strong> Vendors move on 1 January. The model’s yearly cut-off fits that
              rhythm unusually well.
            </li>
            <li>
              <strong>Language models are treated unkindly.</strong> With such short word lists, there is
              little unseen wording for them to understand.
            </li>
          </ul>
        </Card>
      </div>
      <p>
        So these scores describe the method on this simulation. They do not predict its accuracy on a real
        company’s books.
      </p>
    </Section>
  );
}
