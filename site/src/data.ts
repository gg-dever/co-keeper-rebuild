/**
 * Every number on the page comes from here. `site-data.json` is derived from `results/` and
 * `AUDIT.md` by `scripts/build-data.mjs`; `web_export.json` is written by `cokeeper.export_web`.
 */
import siteData from "./generated/site-data.json";
import webExport from "./data/web_export.json";

export type Interval = [number, number];

interface ModelRow {
  key: string;
  name: string;
  baseline: boolean;
  final: boolean;
  rule: boolean;
  byYear: number[];
  random: number;
  heldOutVendors: number;
}
interface LastYearScore {
  accuracy: number;
  accuracy_ci95: Interval;
  gain_over_matched_lookup: number;
  gain_ci95: Interval;
  accuracy_known_vendors: number;
  accuracy_new_vendors: number;
}
export interface TierScore {
  n: number;
  share: number;
  accuracy: number;
}
interface AutoPost {
  share: number;
  accuracy: number;
  share_ci95: Interval;
  accuracy_ci95: Interval;
}
export interface Measured {
  value: number;
  ci: Interval | null;
}
export interface PrivateLedger {
  training: string;
  rows: number;
  newVendorShare: number;
  final: Measured;
  lookup: Measured;
  gain: Measured;
  newVendors: number;
  greenShare: Measured;
  greenAccuracy: Measured;
}
interface VendorSplit {
  newVendors: number;
  knownVendors: number;
}
interface SiteData {
  data: { rows: number; accounts: number; vendors: number };
  thresholds: { green: number; yellow: number };
  years: string[];
  models: ModelRow[];
  lastYear: {
    year: string;
    rows: number;
    trainRows: number;
    newAccountShare: number;
    knownVendorShare: number;
    lookupKnown: number;
    lookupNew: number;
    final: LastYearScore;
    rule: LastYearScore;
  };
  tiers: {
    year: string;
    ece_raw: number;
    ece_calibrated: number;
    tiers: Record<"green" | "yellow" | "red", TierScore>;
  }[];
  study: {
    settings: number;
    finalists: {
      name: string;
      devMean: number;
      devGain: number;
      lastYear: number;
      lastGain: number;
      lastGainCi: Interval;
      final: boolean;
      rule: boolean;
    }[];
    familyGain: Record<string, number>;
    strictThreshold: number;
    autoPost: { name: string; green: AutoPost; strict: AutoPost }[];
    monthly: { yearly: number; monthly: number };
    simulator: Record<string, number>;
  };
  private: {
    rows: number;
    accounts: number;
    lastRows: number;
    newAccounts2022: number;
    both: {
      first: PrivateLedger;
      second: PrivateLedger;
      secondFinal: VendorSplit;
      secondLookup: VendorSplit;
    };
    years: string[];
    byYear: { name: string; values: number[]; final?: boolean }[];
    last: {
      name: string;
      final: boolean;
      accuracy: Measured;
      greenShare: Measured;
      greenAccuracy: Measured;
      strictShare: Measured;
      strictAccuracy: Measured | null;
    }[];
  };
}

export const site = siteData as unknown as SiteData;
export const web = webExport;

export const model = (key: string): ModelRow => {
  const found = site.models.find((m) => m.key === key);
  if (!found) throw new Error(`no model ${key}`);
  return found;
};
export const finalModel = site.models.find((m) => m.final)!;
export const ruleModel = site.models.find((m) => m.rule)!;
export const lastTiers = site.tiers.at(-1)!;
export const last = <T,>(values: T[]): T => values[values.length - 1]!;

export const pct = (x: number, digits = 1) => `${(100 * x).toFixed(digits)}%`;
/** For settings such as 0.2 or 0.025, which need no forced decimal. */
export const share = (x: number) => `${Number((100 * x).toFixed(1))}%`;
export const points = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(1)}`;
export const range = ([a, b]: Interval) => `${(100 * a).toFixed(1)} to ${(100 * b).toFixed(1)}`;
export const count = (x: number) => x.toLocaleString("en-US");
export const money = (x: number) =>
  `${x < 0 ? "−" : "+"}$${Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

export const REPO = "https://github.com/gg-dever/co-keeper-rebuild";
export const file = (path: string) => `${REPO}/blob/main/${path}`;
