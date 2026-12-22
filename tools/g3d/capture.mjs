#!/usr/bin/env node
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';
import { chromium } from 'playwright-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..', '..');

const QUADRANT_M = 160.0;
const CHROMIUM_EXEC =
  process.env.PLAYWRIGHT_CHROMIUM_PATH ||
  path.join(
    process.env.HOME || '',
    '.cache/ms-playwright/chromium-1134/chrome-linux/chrome'
  );

function parseArgs(argv) {
  const args = {
    tiles: [],
    manifest: null,
    skipExisting: false,
    keyFile: null,
    outDir: null,
    size: 1024,
    dpr: 2,
    timeoutSec: 90,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--key-file') args.keyFile = argv[++i];
    else if (a === '--out-dir') args.outDir = argv[++i];
    else if (a === '--manifest') args.manifest = argv[++i];
    else if (a === '--skip-existing') args.skipExisting = true;
    else if (a === '--size') args.size = Number(argv[++i]);
    else if (a === '--dpr') args.dpr = Number(argv[++i]);
    else if (a === '--timeout') args.timeoutSec = Number(argv[++i]);
    else if (a === '--tile') {
      // format: id:qx:qy
      const [id, qx, qy] = argv[++i].split(':');
      args.tiles.push({ id, qx: Number(qx), qy: Number(qy) });
    }
  }
  if (args.manifest) {
    const list = JSON.parse(fs.readFileSync(args.manifest, 'utf8'));
    for (const item of list) {
      args.tiles.push({ id: item.id, qx: Number(item.qx), qy: Number(item.qy) });
    }
  }
  return args;
}

function tile2x2ScreenRect(qx, qy) {
  const minU = (qx - 0.5) * QUADRANT_M;
  const maxU = (qx + 1.5) * QUADRANT_M;
  const minV = -(qy + 1.5) * QUADRANT_M;
  const maxV = -(qy - 0.5) * QUADRANT_M;
  return { minU, maxU, minV, maxV };
}

async function bundleViewer() {
  const result = await esbuild.build({
    entryPoints: [path.join(__dirname, 'viewer.js')],
    bundle: true,
    format: 'esm',
    write: false,
    platform: 'browser',
    target: 'es2022',
  });
  return result.outputFiles[0].text;
}

function startStaticServer(viewerCode) {
  const dracoDir = path.join(__dirname, 'node_modules/three/examples/jsm/libs/draco/gltf');
  const html = `<!doctype html><html><head><meta charset="utf-8"></head><body><script type="module" src="/viewer.js"></script></body></html>`;

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/' || urlPath === '/index.html') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(html);
      return;
    }
    if (urlPath === '/viewer.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' });
      res.end(viewerCode);
      return;
    }
    if (urlPath.startsWith('/draco/')) {
      const fname = path.basename(urlPath);
      const fpath = path.join(dracoDir, fname);
      if (fs.existsSync(fpath)) {
        const ct = fname.endsWith('.wasm')
          ? 'application/wasm'
          : 'application/javascript; charset=utf-8';
        res.writeHead(200, { 'Content-Type': ct });
        fs.createReadStream(fpath).pipe(res);
        return;
      }
    }
    res.writeHead(404);
    res.end('Not found');
  });

  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

async function main() {
  const args = parseArgs(process.argv);
  if (!args.tiles.length) {
    console.error('Usage: node capture.mjs --out-dir DIR [--key-file PATH] --tile id:qx:qy ...');
    process.exit(1);
  }

  let apiKey = process.env.GOOGLE_MAPS_API_KEY || '';
  if (!apiKey && args.keyFile) {
    apiKey = fs.readFileSync(args.keyFile, 'utf8').trim();
  }
  if (!apiKey) {
    console.error('Error: GOOGLE_MAPS_API_KEY env var or --key-file required.');
    process.exit(1);
  }

  const outDir = path.resolve(REPO_ROOT, args.outDir || 'data/golden/candidates/_v7_g3d');
  fs.mkdirSync(outDir, { recursive: true });

  const todoTiles = args.skipExisting
    ? args.tiles.filter(
        (t) =>
          !fs.existsSync(path.join(outDir, `${t.id}_render.png`)) &&
          !fs.existsSync(path.join(outDir, `${t.id}_render_hi.png`))
      )
    : args.tiles;

  if (!todoTiles.length) {
    console.log(`All ${args.tiles.length} tile(s) already captured in ${path.relative(REPO_ROOT, outDir)}.`);
    return;
  }

  const viewerCode = await bundleViewer();
  const { server, port } = await startStaticServer(viewerCode);

  const launchArgs = [
    '--no-sandbox',
    '--disable-setuid-sandbox',
    '--ignore-gpu-blocklist',
    '--enable-webgl',
    '--use-gl=angle',
    '--use-angle=vulkan',
    '--enable-features=Vulkan',
  ];

  const browser = await chromium.launch({
    executablePath: fs.existsSync(CHROMIUM_EXEC) ? CHROMIUM_EXEC : undefined,
    headless: true,
    args: launchArgs,
  });

  try {
    const context = await browser.newContext({
      viewport: { width: args.size, height: args.size },
      deviceScaleFactor: args.dpr,
    });
    const page = await context.newPage();

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        // Scrub any key string if it ever appears in an error URL
        const safe = msg.text().replaceAll(apiKey, '[REDACTED]');
        console.error('[browser error]', safe);
      }
    });
    page.on('pageerror', (err) => {
      const safe = String(err).replaceAll(apiKey, '[REDACTED]');
      console.error('[pageerror]', safe);
    });

    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'networkidle' });
    await page.evaluate(
      ({ key, size, dpr }) => window.initViewer(key, size, dpr),
      { key: apiKey, size: args.size, dpr: args.dpr }
    );

    for (let i = 0; i < todoTiles.length; i++) {
      const t = todoTiles[i];
      const rect = tile2x2ScreenRect(t.qx, t.qy);
      console.log(
        `[${i + 1}/${todoTiles.length}] Capturing ${t.id} q=(${t.qx},${t.qy}) rect=[${rect.minU}..${rect.maxU}, ${rect.minV}..${rect.maxV}] ...`
      );
      await page.evaluate(
        ({ minU, maxU, minV, maxV }) => window.setScreenRect(minU, maxU, minV, maxV),
        rect
      );

      const t0 = Date.now();
      let settled = 0;
      let lastStatus = null;
      while ((Date.now() - t0) / 1000 < args.timeoutSec) {
        lastStatus = await page.evaluate(() => window.stepAndStatus());
        if (lastStatus.errors && lastStatus.errors.length > 0 && !lastStatus.hasRoot) {
          const safeErr = lastStatus.errors.map((e) => String(e).replaceAll(apiKey, '[REDACTED]'));
          throw new Error(`Google 3D Tiles load failed: ${safeErr.join('; ')}`);
        }
        if (
          lastStatus.hasRoot &&
          lastStatus.visibleTiles > 0 &&
          lastStatus.queued === 0 &&
          lastStatus.downloading === 0 &&
          lastStatus.parsing === 0 &&
          lastStatus.loadProgress >= 0.999
        ) {
          settled += 1;
          if (settled >= 6) break;
        } else {
          settled = 0;
        }
        await page.waitForTimeout(100);
      }

      const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
      console.log(
        `  -> settled in ${elapsed}s | visible=${lastStatus?.visibleTiles} loaded=${lastStatus?.loaded} prog=${lastStatus?.loadProgress?.toFixed(3)} q=${lastStatus?.queued} dl=${lastStatus?.downloading} parse=${lastStatus?.parsing}`
      );
      if (!lastStatus?.hasRoot || !lastStatus?.visibleTiles) {
        throw new Error(`No Google 3D tiles loaded for ${t.id} within ${args.timeoutSec}s`);
      }

      const b64 = await page.evaluate(() => window.renderAndExportPngBase64());
      const rawPath = path.join(outDir, `${t.id}_render_hi.png`);
      fs.writeFileSync(rawPath, Buffer.from(b64, 'base64'));
      console.log(`  -> saved raw capture ${path.relative(REPO_ROOT, rawPath)}`);
    }
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err.message || err);
  process.exit(1);
});
