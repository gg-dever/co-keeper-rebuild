/** Shape of `public/model.json`, written by `python -m cokeeper.export_web`. */
export interface ModelFile {
  info: {
    model: string;
    version: string;
    trained_through: number;
    training_rows: number;
    accounts: number;
    training_data: string;
  };
  normalize: { prefix: string; noise: string[]; states: string[] };
  accounts: string[];
  prior: number[];
  /** Log-probability, per account, of any term never seen with that account. */
  unseen: number[];
  text: { documents: number; terms: string[]; document_counts: number[]; log_prob: number[][] };
  extra: { weight: number; terms: string[]; log_prob: number[][] };
  calibration: { constant: number | null; slope: number | null; intercept: number | null };
  tiers: { green: number; yellow: number };
}

export interface Transaction {
  vendor_name: string;
  memo: string;
  amount: number;
}

export type Tier = "green" | "yellow" | "red";

export interface Ranked {
  account: string;
  /** The model's own probability, before calibration. Used for ranking only. */
  share: number;
}

export interface Prediction {
  account: string;
  confidence: number;
  tier: Tier;
  ranked: Ranked[];
}
