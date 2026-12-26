/** Drives a local Chrome over the DevTools protocol, with no dependency beyond Node 22. */
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { preview } from "vite";

const CHROME = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

export async function openBrowser() {
  const profile = mkdtempSync(join(tmpdir(), "cokeeper-chrome-"));
  const chrome = spawn(
    CHROME,
    ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--hide-scrollbars", "about:blank"],
    { stdio: ["ignore", "ignore", "pipe"] },
  );
  const endpoint = await new Promise((resolve, reject) => {
    let log = "";
    chrome.on("error", reject);
    chrome.stderr.on("data", (chunk) => {
      log += chunk;
      const m = log.match(/ws:\/\/([^/]+)\//);
      if (m) resolve(m[1]);
    });
  });
  const [target] = (await (await fetch(`http://${endpoint}/json`)).json()).filter((t) => t.type === "page");
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => (socket.onopen = r));
  let id = 0;
  const waiting = new Map();
  const problems = [];
  socket.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.method === "Runtime.exceptionThrown") problems.push(m.params.exceptionDetails.exception?.description);
    if (m.method === "Log.entryAdded" && m.params.entry.level === "error") problems.push(m.params.entry.text);
    waiting.get(m.id)?.(m);
    waiting.delete(m.id);
  };
  const send = (method, params = {}) =>
    new Promise((resolve, reject) => {
      waiting.set(++id, (m) => (m.error ? reject(new Error(`${method}: ${m.error.message}`)) : resolve(m.result)));
      socket.send(JSON.stringify({ id, method, params }));
    });
  await send("Page.enable");
  await send("Runtime.enable");
  await send("Log.enable");

  const evaluate = async (expression) =>
    (await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result.value;

  return {
    problems,
    send,
    evaluate,
    async goto(url, { width, height, scheme = "dark", scale = 1 }) {
      await send("Emulation.setDeviceMetricsOverride", {
        width,
        height,
        deviceScaleFactor: scale,
        mobile: width < 600,
      });
      await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: scheme }] });
      await send("Page.navigate", { url });
      for (let i = 0; i < 100; i++) {
        await wait(50);
        if (await evaluate(`document.readyState === "complete" && !document.body.textContent.includes("Loading the model")`)) break;
      }
      await wait(150);
    },
    async shoot(path, clip) {
      const { data } = await send("Page.captureScreenshot", {
        format: "png",
        captureBeyondViewport: Boolean(clip),
        ...(clip && { clip: { scale: 1, ...clip } }),
      });
      writeFileSync(path, Buffer.from(data, "base64"));
    },
    async close() {
      const gone = new Promise((r) => chrome.on("exit", r));
      await send("Browser.close").catch(() => {});
      await gone;
      rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
    },
  };
}

/** Serves the built site. Run `npm run build` first. */
export async function serve() {
  const server = await preview({ preview: { port: 4179, strictPort: false }, logLevel: "error" });
  return { url: server.resolvedUrls.local[0], close: () => server.close() };
}
