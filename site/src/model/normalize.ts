import type { ModelFile } from "./types";

/**
 * Port of `cokeeper/normalize.py`. The patterns come from the export, so there is one copy of the
 * rules. What differs between Python and JavaScript is handled here: Python also counts the control
 * characters 0x1C to 0x1F as whitespace.
 */
const SPACE = "[\\s\\x1c-\\x1f]";
const EDGES = new RegExp(`^${SPACE}+|${SPACE}+$`, "g");

export interface NormalizeSteps {
  upper: string;
  withoutPrefix: string;
  withoutNoise: string;
  result: string;
}

export type Normalizer = (text: string) => NormalizeSteps;

export function makeNormalizer(rules: ModelFile["normalize"]): Normalizer {
  const toJs = (source: string) => source.replaceAll("\\s", SPACE);
  const prefix = new RegExp(toJs(rules.prefix));
  const noise = rules.noise.map((p) => new RegExp(toJs(p), "g"));
  const states = new Set(rules.states);

  return (text) => {
    const upper = text
      .normalize("NFKD")
      .replace(/[^\x00-\x7f]/g, "")
      .toUpperCase()
      .replace(EDGES, "");
    let s = upper;
    for (let previous: string | null = null; s !== previous; ) {
      previous = s;
      s = s.replace(prefix, "");
    }
    const withoutPrefix = s;
    for (const pattern of noise) s = s.replace(pattern, " ");
    const tokens = s
      .replace(/[^A-Z0-9 ]/g, " ")
      .split(" ")
      .filter(Boolean);
    const withoutNoise = tokens.join(" ");
    if (tokens.length > 2 && states.has(tokens[tokens.length - 1]!)) tokens.pop();
    return { upper, withoutPrefix, withoutNoise, result: tokens.join(" ").toLowerCase() };
  };
}
