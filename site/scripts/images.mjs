/**
 * Renders the images that live in git, from the same derived data as the page:
 * `public/og.png`, `docs/random-vs-year.png` and `docs/site.png`. Run with `npm run images`.
 */
import { mkdirSync } from "node:fs";
import { buildSiteData } from "./build-data.mjs";
import { openBrowser, serve } from "./browser.mjs";

const site = buildSiteData();
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const year = site.lastYear.year;
const final = site.models.find((m) => m.final);
const lookup = site.models.find((m) => m.key === "vendor_lookup_matched");
const COLORS = { bg: "#0f1115", card: "#171a21", grid: "#2a2f3a", text: "#e4e7ec", soft: "#a7aebb", accent: "#4593ea", muted: "#b9bfca" };
const FONT = `font-family="system-ui, -apple-system, 'Segoe UI', sans-serif"`;
const c = COLORS;

const text = (x, y, s, { size = 16, fill = c.text, weight = 400, anchor = "start" } = {}) =>
  `<text x="${x}" y="${y}" font-size="${size}" fill="${fill}" font-weight="${weight}" text-anchor="${anchor}">${s}</text>`;

function chart() {
  const models = site.models.filter((m) => m.key !== "majority");
  const [W, left, right, top, step] = [960, 300, 770, 132, 38];
  const H = top + models.length * step + 76;
  const x = (v) => left + v * (right - left);
  const bottom = top + models.length * step;
  const rows = models.map((m, i) => {
    const y = top + i * step + step / 2;
    const [from, to] = [m.random, m.byYear.at(-1)];
    const weight = m.final ? 650 : 400;
    return `${text(32, y + 6, m.name + (m.final ? " (final)" : ""), { weight })}
      <line x1="${x(from)}" x2="${x(to)}" y1="${y}" y2="${y}" stroke="${c.muted}" stroke-width="2" opacity=".5"/>
      <circle cx="${x(from)}" cy="${y}" r="6" fill="${c.bg}" stroke="${c.muted}" stroke-width="2"/>
      <circle cx="${x(to)}" cy="${y}" r="7" fill="${c.accent}" stroke="${c.bg}" stroke-width="2"/>
      ${text(W - 32, y + 6, `<tspan fill="${c.soft}">${pct(from)}</tspan> → ${pct(to)}`, { weight, anchor: "end" })}`;
  });
  return {
    W,
    H,
    svg: `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" ${FONT}>
      <rect width="100%" height="100%" fill="${c.bg}"/>
      ${text(32, 46, `Accuracy on a random split and on ${year}`, { size: 22, weight: 650 })}
      <circle cx="39" cy="80" r="6" fill="none" stroke="${c.muted}" stroke-width="2"/>${text(54, 86, "Random split", { fill: c.soft })}
      <circle cx="187" cy="80" r="7" fill="${c.accent}"/>${text(202, 86, `Trained on earlier years, tested on ${year}`, { fill: c.soft })}
      ${[0, 0.25, 0.5, 0.75, 1].map((t) => `<line x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${bottom}" stroke="${c.grid}"/>${text(x(t), bottom + 22, `${t * 100}%`, { size: 13, fill: c.soft, anchor: "middle" })}`).join("")}
      ${rows.join("")}
      ${text(32, H - 18, "Synthetic data. Random split: mean of five shuffles. The final model was chosen after its score was known.", { size: 13, fill: c.soft })}
    </svg>`,
  };
}

function og() {
  const x = (v) => 80 + v * 1040;
  const bar = (y, label, value, fill) => `${text(80, y, label, { size: 25, fill: c.soft })}
    ${text(1120, y, pct(value), { size: 30, weight: 650, anchor: "end" })}
    <rect x="80" y="${y + 14}" width="1040" height="16" rx="4" fill="${c.grid}"/>
    <rect x="80" y="${y + 14}" width="${x(value) - 80}" height="16" rx="4" fill="${fill}"/>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" ${FONT}>
    <rect width="1200" height="630" fill="${c.bg}"/>
    ${text(80, 112, "Co-Keeper, explained", { size: 28, fill: c.soft })}
    ${text(80, 184, "Which ledger account does", { size: 60, weight: 700 })}
    ${text(80, 254, "this transaction belong to?", { size: 60, weight: 700 })}
    ${bar(344, "Tested on a random split", final.random, c.muted)}
    ${bar(426, `Tested on ${year}, a year it never saw`, final.byYear.at(-1), c.accent)}
    ${bar(508, `Vendor lookup table, ${year}`, lookup.byYear.at(-1), c.muted)}
    ${text(80, 590, "Rebuild of a Le Wagon team capstone. Synthetic data.", { size: 22, fill: c.soft })}
  </svg>`;
}

mkdirSync("../docs", { recursive: true });
const server = await serve();
const browser = await openBrowser();
const render = async (svg, width, height, scale, path) => {
  const html = `<!doctype html><meta charset="utf-8"><style>body{margin:0}svg{display:block}</style>${svg}`;
  await browser.goto(`data:text/html;charset=utf-8,${encodeURIComponent(html)}`, { width, height, scale });
  await browser.shoot(path);
};
try {
  const { W, H, svg } = chart();
  await render(svg, W, H, 2, "../docs/random-vs-year.png");
  await render(og(), 1200, 630, 1, "public/og.png");
  await browser.goto(server.url, { width: 1440, height: 900 });
  await browser.shoot("../docs/site.png");
} finally {
  await browser.close();
  await server.close();
}
console.log("wrote docs/random-vs-year.png, docs/site.png, public/og.png");
