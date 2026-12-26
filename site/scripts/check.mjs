/**
 * Opens the built site in Chrome at desktop and phone widths, dark and light. Saves screenshots to
 * `.shots/` and fails on script errors, sideways scrolling or low text contrast.
 */
import { mkdirSync } from "node:fs";
import { openBrowser, serve } from "./browser.mjs";

const SIZES = [
  [1440, 900],
  [390, 844],
  [360, 740],
];

/** Runs in the page: every text element against the nearest solid background. */
const CONTRAST = `(() => {
  const parse = (c) => c.match(/[\\d.]+/g).map(Number);
  const lum = ([r, g, b]) => [r, g, b].map((v) => (v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
    .reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0);
  const low = new Set();
  for (const el of document.querySelectorAll("body *")) {
    if (![...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
    if (!el.getClientRects().length || el.closest(".sr-only, .skip, noscript, option")) continue;
    let box = el, bg;
    do { bg = parse(getComputedStyle(box).backgroundColor); box = box.parentElement; } while (box && (bg[3] ?? 1) < 0.8);
    const style = getComputedStyle(el);
    const [a, b] = [lum(parse(el instanceof SVGElement ? style.fill : style.color)), lum(bg)];
    const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    if (ratio < 4.5) low.add(el.tagName + "." + (el.getAttribute("class") ?? "") + " " + ratio.toFixed(2));
  }
  return [...low];
})()`;

mkdirSync(".shots", { recursive: true });
const server = await serve();
const browser = await openBrowser();
let failed = false;
try {
  for (const scheme of ["dark", "light"]) {
    for (const [width, height] of SIZES) {
      await browser.goto(server.url, { width, height, scheme });
      const page = await browser.evaluate("({ w: document.documentElement.scrollWidth, h: document.documentElement.scrollHeight })");
      const contrast = await browser.evaluate(CONTRAST);
      const name = `${width}-${scheme}`;
      const slice = width > 600 ? 2400 : 2600;
      for (let y = 0, i = 1; y < page.h; y += slice, i++) {
        await browser.shoot(`.shots/${name}-${i}.png`, { x: 0, y, width, height: Math.min(slice, page.h - y) });
      }
      const ok = page.w <= width && contrast.length === 0;
      failed ||= !ok;
      console.log(name, ok ? "ok" : "PROBLEM", { height: page.h, scrollWidth: page.w, contrast });
    }
  }
  // use the page the way a visitor would
  await browser.goto(server.url, { width: 1440, height: 900 });
  const steps = await browser.evaluate(`(async () => {
    const tick = () => new Promise((r) => setTimeout(r, 60));
    const set = (el, value) => {
      Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), "value").set.call(el, value);
      el.dispatchEvent(new Event(el.tagName === "SELECT" ? "change" : "input", { bubbles: true }));
      return tick();
    };
    const form = document.querySelector("#try form");
    const [payee, memo, amount] = form.querySelectorAll("input");
    const result = () => document.querySelector("#try .result").innerText.replaceAll("\\n", " ").slice(0, 110);
    const out = {};
    await set(form.querySelector("select"), form.querySelector("option:last-child").value);
    out.example = result();
    await set(payee, ""); await set(memo, "van 2 fuel diesel"); await set(amount, "-60");
    out.typed = result();
    await set(memo, "zzzz qqqq");
    out.unknown = result();
    await set(amount, "0");
    out.zero = result();
    document.querySelector("#evaluation .pills button").click(); await tick();
    out.year = document.querySelector("#evaluation .card.wide figcaption").innerText;
    await set(document.querySelector("#auto-post input[type=range]"), "0");
    out.slider = document.querySelector("#auto-post .readout").innerText.replaceAll("\\n", " ");
    return out;
  })()`);
  console.log(steps);
  failed ||= !/Van Fuel/.test(steps.typed) || !/cannot be zero/.test(steps.zero) || !/2022/.test(steps.year);
  console.log("script errors:", browser.problems);
  failed ||= browser.problems.length > 0;
} finally {
  await browser.close();
  await server.close();
}
process.exit(failed ? 1 : 0);
