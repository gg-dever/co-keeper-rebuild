import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Model } from "../src/model/model";
import type { ModelFile, Transaction } from "../src/model/types";

interface Row extends Transaction {
  text: string;
  top3: string[];
  confidence: number;
  actual?: string;
}

const read = (path: string) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
const model = new Model(read("../public/model.json") as ModelFile);
const fixture = read("./fixtures/parity.json") as { ledger: Row[]; edge: Row[] };
const results = read("../../results/results.json");

describe("the browser model matches the Python model", () => {
  it("is tested on enough rows", () => {
    expect(fixture.ledger.length).toBeGreaterThanOrEqual(300);
    expect(fixture.edge.length).toBeGreaterThan(10);
  });

  for (const kind of ["ledger", "edge"] as const) {
    it(`${kind}: same normalized text, same top 3, confidence within 1e-6`, () => {
      let worst = 0;
      for (const row of fixture[kind]) {
        const where = JSON.stringify(row);
        const p = model.predict(row);
        expect(model.rowText(row), where).toBe(row.text);
        expect(p.account, where).toBe(row.top3[0]);
        expect(p.ranked.slice(0, 3).map((r) => r.account), where).toEqual(row.top3);
        worst = Math.max(worst, Math.abs(p.confidence - row.confidence));
      }
      console.log(`${kind}: ${fixture[kind].length} rows, largest confidence gap ${worst}`);
      expect(worst).toBeLessThan(1e-6);
    });
  }

  it("reproduces the published accuracy and tiers of the last year", () => {
    const published = results.splits.year.at(-1).confidence[results.final_model];
    const scored = fixture.ledger.map((r) => ({ p: model.predict(r), actual: r.actual }));
    const right = scored.filter((s) => s.p.account === s.actual).length;
    expect(right / scored.length).toBeCloseTo(published.accuracy, 12);
    for (const tier of ["green", "yellow", "red"] as const) {
      expect(scored.filter((s) => s.p.tier === tier).length).toBe(published.tiers[tier].n);
    }
  });
});
