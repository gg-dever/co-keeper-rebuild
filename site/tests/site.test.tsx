import { readFileSync, readdirSync } from "node:fs";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { App } from "../src/App";

const text = (path: string) => readFileSync(new URL(path, import.meta.url), "utf8");
const results = JSON.parse(text("../../results/results.json"));
const study = JSON.parse(text("../../results/experiments.json"));
const html = renderToStaticMarkup(<App />);
const metric = (id: string) => html.match(new RegExp(`data-metric="${id}"[^>]*>([^<]*)<`))?.[1];
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

describe("displayed numbers", () => {
  const final = results.final_model;
  const last = results.splits.year.at(-1);

  it("headline numbers equal results.json", () => {
    const random = results.splits.random.map(
      (f: { models: Record<string, { accuracy: number }> }) => f.models[final]!.accuracy,
    );
    const mean = random.reduce((a: number, b: number) => a + b, 0) / random.length;
    expect(metric("accuracy")).toBe(pct(results.final_year.models[final].accuracy));
    expect(metric("random")).toBe(pct(mean));
    expect(metric("lookup")).toBe(pct(last.models.vendor_lookup_matched.accuracy));
    expect(metric("green")).toBe(pct(last.confidence[final].tiers.green.share));
    expect(metric("rule")).toBe(pct(last.models[results.rule_selected_model].accuracy));
  });

  it("the README's generated table and the page agree", () => {
    const row = text("../../README.md").match(/\| \*\*Naive Bayes, combined \(final\)\*\* \|.*/)![0];
    expect(row).toContain(metric("accuracy"));
    expect(row).toContain(metric("random"));
  });

  it("the study is shown in full", () => {
    expect(html).toContain(`${study.grids.length} settings`);
    for (const f of study.finalists) expect(html).toContain(pct(f.accuracy.at(-1)));
  });

  it("the private figures match AUDIT.md", () => {
    const audit = text("../../AUDIT.md").split("**Private 2025, same filter as A4**")[1]!;
    const row = audit.match(/\| Naive Bayes, combined \(final\) \|.*/)![0];
    const cells = row.split("|").slice(2, 7).map((c) => c.trim());
    for (const cell of cells) expect(html).toContain(cell);
  });

  it("no percentage is typed into a component", () => {
    const root = new URL("../src/", import.meta.url);
    const files = readdirSync(root, { recursive: true, encoding: "utf8" }).filter((f) => f.endsWith(".tsx"));
    expect(files.length).toBeGreaterThan(10);
    for (const f of files.filter((f) => !f.startsWith("components"))) {
      expect(text(`../src/${f}`).replace(/95% intervals?/g, "").match(/\d(\.\d+)?%/g), f).toBeNull();
    }
  });
});

describe("page structure", () => {
  it("every section link has a target, and the choice of model is disclosed", () => {
    for (const [, id] of html.matchAll(/href="#([\w-]+)"/g)) expect(html).toContain(`id="${id}"`);
    expect(html).toContain("chosen <em>after</em>");
    expect(html).toContain("Private and not reproducible.");
  });

  it("has one h1 and no skipped heading levels", () => {
    const levels = [...html.matchAll(/<h([1-6])/g)].map((m) => Number(m[1]));
    expect(levels.filter((l) => l === 1)).toHaveLength(1);
    levels.forEach((l, i) => i && expect(l - levels[i - 1]!).toBeLessThanOrEqual(1));
  });
});
