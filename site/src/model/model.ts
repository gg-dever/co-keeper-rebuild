import { makeNormalizer, type Normalizer } from "./normalize";
import type { ModelFile, Prediction, Tier, Transaction } from "./types";

/** One feature of one row: its value, and how it scores each account. */
export interface Feature {
  term: string;
  kind: "text" | "amount";
  value: number;
  logProb: (account: number) => number;
}

/** Python's round(): exact halves go to the even neighbour. */
function roundHalfEven(x: number): number {
  const floor = Math.floor(x);
  const rest = x - floor;
  if (rest !== 0.5) return Math.round(x);
  return floor % 2 === 0 ? floor : floor + 1;
}

export function amountTokens(amount: number): string[] {
  if (amount === 0) return ["size_zero"];
  const way = amount > 0 ? "in" : "out";
  return [`sign_${way}`, `size_${way}_${roundHalfEven(3 * Math.log10(Math.abs(amount)))}`];
}

/** scikit-learn's default tokens (two or more characters), then pairs of neighbours. */
export function wordsAndPairs(text: string): string[] {
  const words = text.match(/\b\w\w+\b/g) ?? [];
  return [...words, ...words.slice(1).map((w, i) => `${words[i]} ${w}`)];
}

function count(tokens: string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const t of tokens) counts.set(t, (counts.get(t) ?? 0) + 1);
  return counts;
}

/** Port of the final model: TF-IDF words and amount tokens, Naive Bayes, Platt calibration. */
export class Model {
  readonly normalize: Normalizer;
  private readonly textIndex: Map<string, number>;
  private readonly extraIndex: Map<string, number>;

  constructor(readonly file: ModelFile) {
    this.normalize = makeNormalizer(file.normalize);
    this.textIndex = new Map(file.text.terms.map((t, i) => [t, i]));
    this.extraIndex = new Map(file.extra.terms.map((t, i) => [t, i]));
  }

  rowText(row: Transaction): string {
    return `${this.normalize(row.vendor_name).result} ${this.normalize(row.memo).result}`.trim();
  }

  private lookup(pairs: number[]): (account: number) => number {
    const seen = new Map<number, number>();
    for (let i = 0; i < pairs.length; i += 2) seen.set(pairs[i]!, pairs[i + 1]!);
    return (account) => seen.get(account) ?? this.file.unseen[account]!;
  }

  /** Everything the classifier sees for this row. Terms it never met in training are left out. */
  features(row: Transaction): Feature[] {
    const { text, extra } = this.file;
    const words: Feature[] = [];
    for (const [term, n] of count(wordsAndPairs(this.rowText(row)))) {
      const i = this.textIndex.get(term);
      if (i === undefined) continue;
      const idf = Math.log((1 + text.documents) / (1 + text.document_counts[i]!)) + 1;
      const value = (1 + Math.log(n)) * idf;
      words.push({ term, kind: "text", value, logProb: this.lookup(text.log_prob[i]!) });
    }
    const length = Math.sqrt(words.reduce((sum, f) => sum + f.value ** 2, 0));
    for (const f of words) f.value /= length;

    for (const [term, n] of count(amountTokens(row.amount))) {
      const i = this.extraIndex.get(term);
      if (i === undefined) continue;
      const logProb = this.lookup(extra.log_prob[i]!);
      words.push({ term, kind: "amount", value: n * extra.weight, logProb });
    }
    return words;
  }

  calibrate(share: number): number {
    const { constant, slope, intercept } = this.file.calibration;
    if (constant !== null) return constant;
    const p = Math.min(Math.max(share, 1e-6), 1 - 1e-6);
    return 1 / (1 + Math.exp(-(slope! * Math.log(p / (1 - p)) + intercept!)));
  }

  tier(confidence: number): Tier {
    const { green, yellow } = this.file.tiers;
    return confidence >= green ? "green" : confidence >= yellow ? "yellow" : "red";
  }

  predict(row: Transaction): Prediction {
    const features = this.features(row);
    const scores = this.file.prior.map((prior, a) =>
      features.reduce((sum, f) => sum + f.value * f.logProb(a), prior),
    );
    const best = Math.max(...scores);
    const odds = scores.map((s) => Math.exp(s - best));
    const total = odds.reduce((a, b) => a + b, 0);
    const ranked = odds
      .map((o, i) => ({ account: this.file.accounts[i]!, share: o / total }))
      .sort((a, b) => b.share - a.share);
    const confidence = this.calibrate(ranked[0]!.share);
    return { account: ranked[0]!.account, confidence, tier: this.tier(confidence), ranked };
  }

  /** How far each feature pushes the row towards one account rather than another, in log-odds. */
  evidence(row: Transaction, account: string, against: string) {
    const a = this.file.accounts.indexOf(account);
    const b = this.file.accounts.indexOf(against);
    return this.features(row)
      .map((f) => ({ term: f.term, kind: f.kind, push: f.value * (f.logProb(a) - f.logProb(b)) }))
      .sort((x, y) => Math.abs(y.push) - Math.abs(x.push));
  }
}
