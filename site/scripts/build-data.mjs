/**
 * Derives every measured number the site shows from the repository's own result files:
 * `results/results.json`, `results/experiments.json` and, for the private-data check, the tables in
 * `AUDIT.md`. Runs before dev, build and test. The output is not committed, so it cannot go stale.
 * Anything missing or renamed in the sources is an error, not a blank.
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const repo = (path) => new URL(`../../${path}`, import.meta.url);
const readJson = (path) => JSON.parse(readFileSync(repo(path), "utf8"));

const NAMES = {
  majority: "Most common account",
  vendor_lookup: "Vendor lookup, exact payee",
  vendor_lookup_matched: "Vendor lookup, matched names",
  naive_bayes: "Naive Bayes, plain",
  logistic_regression: "Logistic regression",
  xgboost_no_vendor: "XGBoost, no vendor history",
  xgboost: "XGBoost + vendor history",
  blend: "Lookup + NB/LR blend",
  naive_bayes_combined: "Naive Bayes, combined",
};
const BASELINES = ["majority", "vendor_lookup", "vendor_lookup_matched"];

function need(value, what) {
  if (value === undefined || value === null || Number.isNaN(value)) {
    throw new Error(`build-data: could not find ${what}`);
  }
  return value;
}

const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;

function fromResults(r) {
  const accuracy = (folds, key) => folds.map((f) => need(f.models[key], key).accuracy);
  const final = r.final_model;
  const rule = r.rule_selected_model;
  const last = r.final_year;
  return {
    data: r.data,
    thresholds: r.thresholds,
    years: r.splits.year.map((f) => f.split),
    models: Object.entries(NAMES).map(([key, name]) => ({
      key,
      name,
      baseline: BASELINES.includes(key),
      final: key === final,
      rule: key === rule,
      byYear: accuracy(r.splits.year, key),
      random: mean(accuracy(r.splits.random, key)),
      heldOutVendors: mean(accuracy(r.splits.vendor, key)),
    })),
    lastYear: {
      year: last.year,
      rows: r.splits.year.at(-1).n_test,
      trainRows: r.splits.year.at(-1).n_train,
      newAccountShare: r.splits.year.at(-1).new_account_share,
      knownVendorShare: last.known_vendor_share,
      lookupKnown: last.matched_lookup_known_vendors,
      lookupNew: last.matched_lookup_new_vendors,
      final: need(last.models[final], final),
      rule: need(last.models[rule], rule),
    },
    tiers: r.splits.year.map((f) => ({ year: f.split, ...f.confidence[final] })),
  };
}

function fromStudy(e) {
  const best = new Map();
  for (const g of e.grids) best.set(g.family, Math.max(best.get(g.family) ?? -1, g.gain));
  const auto = (name) => {
    const f = need(e.finalists.find((x) => x.name === name), name);
    return { name, green: f.auto_post.green_final, strict: f.auto_post.at_threshold_final };
  };
  const final = need(e.finalists.find((f) => f.name === e.final.name), "final model in study");
  return {
    settings: e.grids.length,
    years: e.years,
    rule: e.selected.name,
    finalName: e.final.name,
    finalists: e.finalists.map((f) => ({
      name: f.name,
      devMean: f.dev_mean,
      devGain: f.dev_gain,
      lastYear: f.accuracy.at(-1),
      lastGain: f.final_gain,
      lastGainCi: f.final_gain_ci95,
      final: f.name === e.final.name,
      rule: f.name === e.selected.name,
    })),
    familyGain: Object.fromEntries(best),
    strictThreshold: final.auto_post.threshold,
    autoPost: [auto("Naive Bayes"), auto(e.selected.name), auto(e.final.name)],
    monthly: {
      yearly: final.accuracy.at(-1),
      monthly: need(e.monthly_refits[e.final.name], "monthly refits").at(-1),
    },
    simulator: Object.fromEntries(e.simulator_check.map((c) => [c.name, c.final])),
  };
}

/** Rows of the first markdown table after `heading` whose header starts with `| Model` etc. */
function table(markdown, heading, firstColumn) {
  const at = markdown.indexOf(heading);
  if (at < 0) throw new Error(`build-data: no "${heading}" in AUDIT.md`);
  const lines = markdown.slice(at).split("\n");
  const start = lines.findIndex((l) => l.startsWith(`| ${firstColumn} |`));
  need(start < 0 ? undefined : start, `table under ${heading}`);
  const cells = (l) => l.split("|").slice(1, -1).map((c) => c.trim());
  const header = cells(lines[start]);
  const rows = [];
  for (let i = start + 2; lines[i]?.startsWith("|"); i++) {
    rows.push(Object.fromEntries(cells(lines[i]).map((c, j) => [header[j], c])));
  }
  return rows;
}

/** "91.3% (86.7 to 94.3)" -> { value, ci } as fractions; "n/a" -> null */
function interval(text) {
  if (text === "n/a") return null;
  const m = need(text.match(/^([\d.]+)%(?: \(([\d.]+) to ([\d.]+)\))?$/), `interval in "${text}"`);
  return { value: m[1] / 100, ci: m[2] ? [m[2] / 100, m[3] / 100] : null };
}

/** "+9.5 (+5.3 to +15.9)" -> { value, ci } as fractions */
function gain(text) {
  const m = need(text.match(/^([+-][\d.]+)(?: \(([+-][\d.]+) to ([+-][\d.]+)\))?$/), `gain in "${text}"`);
  return { value: m[1] / 100, ci: m[2] ? [m[2] / 100, m[3] / 100] : null };
}

/** Section A9: the second business, and the table that sets it beside the first ledger. */
function fromSecondCheck(markdown) {
  const models = table(markdown, "**Second business, 2025**", "Model");
  const both = table(markdown, "**Both private ledgers, 2025.**", "2025");
  const model = (name) => {
    const row = need(models.find((r) => r.Model === name), `${name} in A9`);
    return { newVendors: interval(row["New vendors"]).value, knownVendors: interval(row["Known vendors"]).value };
  };
  const ledger = (column) => {
    const cell = (label) => need(both.find((r) => r["2025"] === label)?.[column], `${label}, ${column}`);
    return {
      training: cell("Training years"),
      rows: Number(cell("Test rows").replaceAll(",", "")),
      newVendorShare: interval(cell("Rows from new vendors")).value,
      final: interval(cell("Final model, accuracy")),
      lookup: interval(cell("Normalized + fuzzy lookup, accuracy")),
      gain: gain(cell("Gain over that lookup, points")),
      newVendors: interval(cell("Final model, new vendors")).value,
      greenShare: interval(cell("Final model, green share")),
      greenAccuracy: interval(cell("Final model, green accuracy")),
    };
  };
  return {
    first: ledger("First ledger"),
    second: ledger("Second business"),
    secondFinal: model("Naive Bayes, combined (final)"),
    secondLookup: model("Vendor lookup, normalized + fuzzy"),
  };
}

function fromAudit(markdown) {
  const flat = markdown.replace(/\s+/g, " ");
  const find = (pattern, what) => need(flat.match(pattern), what).slice(1);
  const number = (s) => Number(s.replaceAll(",", ""));
  const [rows, accounts] = find(/The data is ([\d,]+) rows and (\d+) accounts/, "private size");
  const [newAccounts] = find(
    /\*\*2022 still fails\.\*\* Many accounts were new that year \(([\d.]+)% of rows\)/,
    "private 2022 note",
  );
  const [lastRows] = find(/\*\*Private 2025, same filter as A4\*\* \((\d+) rows/, "private 2025");
  const byYear = table(markdown, "## A4. Private-data check", "Finalist");
  const last = table(markdown, "**Private 2025, same filter as A4**", "Model");
  const lookup = table(markdown, "## Private-data check, not reproducible", "Model");
  const years = ["2022", "2023", "2024", "2025"];
  const pick = (list, column, name) => {
    const row = need(list.find((r) => r[column] === name), `${name} in AUDIT.md`);
    return years.map((y) => interval(row[y]).value);
  };
  if (last.map((row) => row.Model.split(/[ ,(]/)[0]).join() !== "Naive,Blend,Naive") {
    throw new Error("build-data: the private 2025 table changed order");
  }
  const named = (row) => row.Model.replace(/ \(.*\)$/, "");
  return {
    rows: number(rows),
    accounts: number(accounts),
    lastRows: number(lastRows),
    newAccounts2022: newAccounts / 100,
    both: fromSecondCheck(markdown),
    years,
    byYear: [
      { name: "Vendor lookup, matched names", values: pick(lookup, "Model", "Vendor lookup, normalized + fuzzy (rebuild)") },
      { name: "Naive Bayes, plain", values: pick(byYear, "Finalist", "Naive Bayes") },
      { name: "Lookup + NB/LR blend", values: pick(byYear, "Finalist", "Lookup hybrid on Average") },
      { name: "Naive Bayes, combined", values: pick(byYear, "Finalist", "Naive Bayes, combined"), final: true },
    ],
    last: last.map((row) => ({
      name: named(row),
      final: row.Model.includes("(final)"),
      accuracy: interval(row["Accuracy (95% CI)"]),
      greenShare: interval(row["Green, share (95% CI)"]),
      greenAccuracy: interval(row["Green, accuracy (95% CI)"]),
      strictShare: interval(row["At the 95% threshold, share (95% CI)"]),
      strictAccuracy: interval(row["At the 95% threshold, accuracy (95% CI)"]),
    })),
  };
}

export function buildSiteData() {
  return {
    ...fromResults(readJson("results/results.json")),
    study: fromStudy(readJson("results/experiments.json")),
    private: fromAudit(readFileSync(repo("AUDIT.md"), "utf8")),
  };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const out = new URL("../src/generated/", import.meta.url);
  mkdirSync(out, { recursive: true });
  writeFileSync(new URL("site-data.json", out), JSON.stringify(buildSiteData(), null, 1) + "\n");
  console.log("wrote src/generated/site-data.json");
}
