#!/usr/bin/env node
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import readline from 'node:readline';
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
    quadsDir: null,
    size: 1024,
    dpr: 2,
    timeoutSec: 90,
    retries: 3,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--key-file') args.keyFile = argv[++i];
    else if (a === '--out-dir') args.outDir = argv[++i];
    else if (a === '--quads-dir') args.quadsDir = argv[++i];
    else if (a === '--manifest') args.manifest = argv[++i];
    else if (a === '--skip-existing') args.skipExisting = true;
    else if (a === '--size') args.size = Number(argv[++i]);
    else if (a === '--dpr') args.dpr = Number(argv[++i]);
    else if (a === '--timeout') args.timeoutSec = Number(argv[++i]);
    else if (a === '--retries') args.retries = Number(argv[++i]);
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

function quadPathsForBlock(quadsDir, qx, qy) {
  return [
    path.join(quadsDir, `q_${qx}_${qy}.png`),
    path.join(quadsDir, `q_${qx + 1}_${qy}.png`),
    path.join(quadsDir, `q_${qx}_${qy + 1}.png`),
    path.join(quadsDir, `q_${qx + 1}_${qy + 1}.png`),
  ];
}

function startPilSlicer(quadsDir) {
  const pyCode = [
    'import json, os, sys',
    'from pathlib import Path',
    'from PIL import Image',
    'quads_dir = Path(sys.argv[1])',
    'quads_dir.mkdir(parents=True, exist_ok=True)',
    'for line in sys.stdin:',
    '    line = line.strip()',
    '    if not line: continue',
    '    req = json.loads(line)',
    '    src = Path(req["tmp_path"])',
    '    qx, qy = int(req["qx"]), int(req["qy"])',
    '    im = Image.open(src).convert("RGB")',
    '    if im.size != (1024, 1024):',
    '        im = im.resize((1024, 1024), Image.LANCZOS)',
    '    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):',
    '        crop = im.crop((dx * 512, dy * 512, (dx + 1) * 512, (dy + 1) * 512))',
    '        out_p = quads_dir / f"q_{qx + dx}_{qy + dy}.png"',
    '        tmp_out = quads_dir / f".tmp_q_{qx + dx}_{qy + dy}.png"',
    '        crop.save(tmp_out, format="PNG")',
    '        os.replace(tmp_out, out_p)',
    '    try: src.unlink()',
    '    except OSError: pass',
    '    print("OK", flush=True)',
  ].join('\n');

  const child = spawn(
    'uv',
    ['run', '--with', 'pillow', 'python', '-u', '-c', pyCode, quadsDir],
    { cwd: REPO_ROOT, stdio: ['pipe', 'pipe', 'inherit'] }
  );
  const rl = readline.createInterface({ input: child.stdout });
  const waiters = [];
  rl.on('line', (line) => {
    const w = waiters.shift();
    if (w) w.resolve(line);
  });
  child.on('exit', (code) => {
    while (waiters.length) {
      waiters.shift().reject(new Error(`PIL slicer exited early with code ${code}`));
    }
  });

  return {
    slice(tmpPath, qx, qy) {
      return new Promise((resolve, reject) => {
        waiters.push({ resolve, reject });
        child.stdin.write(JSON.stringify({ tmp_path: tmpPath, qx, qy }) + '\n');
      });
    },
    close() {
      child.stdin.end();
      rl.close();
    },
  };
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
    console.error(
      'Usage: node capture.mjs --out-dir DIR [--quads-dir DIR] [--manifest FILE] [--skip-existing] --tile id:qx:qy ...'
    );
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
  const quadsDir = args.quadsDir ? path.resolve(REPO_ROOT, args.quadsDir) : null;
  if (quadsDir) {
    fs.mkdirSync(quadsDir, { recursive: true });
  } else {
    fs.mkdirSync(outDir, { recursive: true });
  }

  const todoTiles = args.skipExisting
    ? args.tiles.filter((t) => {
        if (quadsDir) {
          return !quadPathsForBlock(quadsDir, t.qx, t.qy).every((p) => fs.existsSync(p));
        }
        return (
          !fs.existsSync(path.join(outDir, `${t.id}_render.png`)) &&
          !fs.existsSync(path.join(outDir, `${t.id}_render_hi.png`))
        );
      })
    : args.tiles;

  if (!todoTiles.length) {
    console.log(
      `All ${args.tiles.length} tile(s) already captured in ${path.relative(REPO_ROOT, quadsDir || outDir)}.`
    );
    return;
  }

  console.log(
    `Capturing ${todoTiles.length}/${args.tiles.length} 2x2 block(s) -> ${path.relative(REPO_ROOT, quadsDir || outDir)}`
  );

  const slicer = quadsDir ? startPilSlicer(quadsDir) : null;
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

  const runT0 = Date.now();
  try {
    const context = await browser.newContext({
      viewport: { width: args.size, height: args.size },
      deviceScaleFactor: args.dpr,
    });
    const page = await context.newPage();

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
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
      let ok = false;
      let lastErr = null;

      for (let attempt = 1; attempt <= args.retries; attempt++) {
        try {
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
              const safeErr = lastStatus.errors.map((e) =>
                String(e).replaceAll(apiKey, '[REDACTED]')
              );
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
              if (settled >= 5) break;
            } else {
              settled = 0;
            }
            await page.waitForTimeout(80);
          }

          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          if (!lastStatus?.hasRoot || !lastStatus?.visibleTiles) {
            throw new Error(`No Google 3D tiles loaded for ${t.id} within ${args.timeoutSec}s`);
          }

          const b64 = await page.evaluate(() => window.renderAndExportPngBase64());
          if (quadsDir && slicer) {
            const tmpPath = path.join(quadsDir, `._tmp_${t.qx}_${t.qy}.png`);
            fs.writeFileSync(tmpPath, Buffer.from(b64, 'base64'));
            await slicer.slice(tmpPath, t.qx, t.qy);
          } else {
            const rawPath = path.join(outDir, `${t.id}_render_hi.png`);
            fs.writeFileSync(rawPath, Buffer.from(b64, 'base64'));
          }

          const done = i + 1;
          const totalElapsedSec = (Date.now() - runT0) / 1000;
          const avgSec = totalElapsedSec / done;
          const etaMin = (((todoTiles.length - done) * avgSec) / 60).toFixed(1);
          if (done <= 5 || done % 10 === 0 || done === todoTiles.length) {
            console.log(
              `[${done}/${todoTiles.length} | ${((100 * done) / todoTiles.length).toFixed(1)}%] ` +
                `${t.id} q=(${t.qx},${t.qy}) ${elapsed}s (avg ${avgSec.toFixed(2)}s/blk, ETA ${etaMin}m) | ` +
                `vis=${lastStatus.visibleTiles} loaded=${lastStatus.loaded}`
            );
          }
          ok = true;
          break;
        } catch (err) {
          lastErr = err;
          console.error(
            `  [retry ${attempt}/${args.retries}] ${t.id} q=(${t.qx},${t.qy}): ${err?.message || err}`
          );
          await page.waitForTimeout(1000 * attempt);
        }
      }

      if (!ok) {
        throw lastErr || new Error(`Failed capturing ${t.id}`);
      }
    }
  } finally {
    if (slicer) slicer.close();
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err.message || err);
  process.exit(1);
});
