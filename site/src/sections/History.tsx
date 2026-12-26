import { Section } from "../components/ui";
import { REPO, file } from "../data";

const STEPS: [string, string, string][] = [
  [
    "March 2026",
    "Team capstone",
    "Three people built the first Co-Keeper at Le Wagon: gg-dever (vendor matching, features, and the CatBoost, XGBoost and Naive Bayes models), Gian Carlo Javier (the original Streamlit app and Terraform) and Siddhartha Zulkarnaen (experiments blending Naive Bayes and logistic regression).",
  ],
  [
    "After the capstone",
    "Solo follow-on",
    "gg-dever continued alone, on top of the team’s code, adding QuickBooks and Xero sign-in. Writing results back to those platforms never worked.",
  ],
  [
    "Before the rebuild",
    "Audit",
    "A review of the original found some headline scores for a different, easier target, no baselines, no future-year test, and client data in the repository history. That is why the old repositories are not public.",
  ],
  [
    "December 2026",
    "Rebuild",
    "New code and a new history, on synthetic data, with the evaluation plan written before any score.",
  ],
  [
    "December 2026",
    "Study and cross-review",
    "A pre-registered search for improvements, two replica runs, and a review of all three that changed the final model.",
  ],
];

export function History() {
  return (
    <Section id="history" title="Project history and credits">
      <ol className="timeline">
        {STEPS.map(([when, title, text]) => (
          <li key={title}>
            <span className="note">{when}</span>
            <h3>{title}</h3>
            <p>{text}</p>
          </li>
        ))}
      </ol>
      <p>
        <strong>AI assistance.</strong> The rebuild’s code was written from scratch with AI assistance (Claude
        Code), and so was this site. The audit is a self-check by the same author and assistant, not an outside
        review. No teammate’s code is included. The rebuild reuses ideas from the author’s own earlier
        name-cleaning and vendor-matching work.
      </p>
      <p className="note">
        More in the <a href={REPO}>README</a> and <a href={file("AUDIT.md")}>AUDIT.md</a>, including what went
        wrong along the way.
      </p>
    </Section>
  );
}
