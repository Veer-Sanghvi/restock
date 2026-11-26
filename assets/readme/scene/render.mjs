// Renders scene.html to ../banner.png with headless Chromium.
// From the repo root:  npx playwright@1.62.1 install chromium && node assets/readme/scene/render.mjs
// Needs the `playwright` package resolvable (npm i -D playwright, or NODE_PATH to an install).
import { chromium } from "playwright";
import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import path from "node:path";

const dir = path.dirname(new URL(import.meta.url).pathname);
const out = path.join(dir, "..", "banner.png");
const types = { ".html": "text/html", ".json": "application/json", ".woff2": "font/woff2" };
const server = createServer(async (req, res) => {
  const f = path.join(dir, decodeURIComponent(req.url.split("?")[0]));
  try { res.setHeader("Content-Type", types[path.extname(f)] || "application/octet-stream"); res.end(await readFile(f)); }
  catch { res.statusCode = 404; res.end(); }
}).listen(0);
const port = server.address().port;

const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 1280, height: 400 }, deviceScaleFactor: 1.3 });
page.on("pageerror", (e) => { console.error("page error:", e.message); process.exitCode = 1; });
await page.goto(`http://127.0.0.1:${port}/scene.html`);
await page.waitForSelector("#host[data-ready]", { timeout: 60_000 });
await page.waitForTimeout(300);
await page.locator("#host").screenshot({ path: out, type: "png" });
await browser.close();
server.close();
console.log(`wrote ${out} (${((await stat(out)).size / 1024).toFixed(0)} KB)`);
