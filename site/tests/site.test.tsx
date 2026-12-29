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

  describe("the two private ledgers", () => {
    const audit = text("../../AUDIT.md");
    const cells = (line: string) => line.split("|").slice(1, -1).map((c) => c.trim());
    const tableAfter = (marker: string) => {
      const [, block] = audit.split(marker)[1]!.split("\n\n");
      return block!.trim().split("\n").filter((l) => !l.startsWith("|---")).map(cells);
    };
    const both = tableAfter("**Both private ledgers, 2025.**");
    const second = tableAfter("**Second business, 2025**");
    const row = (rows: string[][], name: string) => rows.find((r) => r[0] === name)!;
    const section = html.split('id="real-data"')[1]!.split("</section>")[0]!;

    it("the comparison on the page is the AUDIT.md table, cell for cell", () => {
      const shown = [...section.split("</table>")[0]!.matchAll(/<tr>(.*?)<\/tr>/g)].map((tr) =>
        [...tr[1]!.matchAll(/<t[hd][^>]*>(.*?)<\/t[hd]>/g)].map((c) => c[1]!).slice(1),
      );
      expect(shown).toHaveLength(10);
      expect(shown).toEqual(both.map((r) => r.slice(1)));
    });

    it("the comparison repeats the tables it was drawn from", () => {
      const compared = (name: string) => row(both, name).slice(1);
      const final = row(second, "Naive Bayes, combined (final)");
      const lookup = row(second, "Vendor lookup, normalized + fuzzy");
      const detail = cells(audit.split("**Private 2025, same filter as A4**")[1]!.match(/\| Naive Bayes, combined \(final\) \|.*/)![0]);
      const finalist = cells(audit.split("## A4. ")[1]!.match(/\| Naive Bayes, combined \|.*/)![0]);
      const firstLookup = cells(audit.match(/\| Vendor lookup, normalized \+ fuzzy \(rebuild\) \|.*/)![0]);
      expect(compared("Final model, accuracy")).toEqual([detail[1], final[1]]);
      expect(compared("Normalized + fuzzy lookup, accuracy")).toEqual([firstLookup[4], lookup[1]]);
      expect(compared("Final model, new vendors")).toEqual([finalist[6], final[2]]);
      expect(compared("Final model, green share")[0]).toBe(detail[2]);
      expect(compared("Final model, green accuracy")[0]).toBe(detail[3]);
      const [accuracy, baseline] = [compared("Final model, accuracy"), compared("Normalized + fuzzy lookup, accuracy")];
      compared("Gain over that lookup, points").forEach((g, i) => {
        expect(parseFloat(g)).toBeCloseTo(parseFloat(accuracy[i]!) - parseFloat(baseline[i]!), 5);
      });
    });

    it("the new and known vendor figures in the text match", () => {
      const bullet = section.match(/New vendors are where.*?<\/li>/)![0];
      const final = row(second, "Naive Bayes, combined (final)");
      const lookup = row(second, "Vendor lookup, normalized + fuzzy");
      expect(bullet.match(/[\d.]+%/g)).toEqual([final[2], lookup[2], final[3], lookup[3]]);
    });

    it("the README quotes the same figures", () => {
      const readme = text("../../README.md").replace(/\s+/g, " ");
      const values = (name: string) => row(both, name).slice(1).map((c) => c.split(" ")[0]!.replace("+", ""));
      const [a, b] = values("Gain over that lookup, points");
      expect(readme).toContain(`by ${a} points on the first and ${b} on the second`);
      const [f1, f2] = values("Final model, accuracy");
      const [l1, l2] = values("Normalized + fuzzy lookup, accuracy");
      expect(readme).toContain(`${f1} on the first, against ${l1} for the matched lookup, and ${f2} on the second, against ${l2}`);
    });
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
