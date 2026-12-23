import fs from 'node:fs';
import path from 'node:path';
import type { Plugin } from 'vite';
import { defineConfig } from 'vite';

const BAD_TILES_PATH = path.resolve(
  __dirname,
  '../../data/stitch/munich_full_l4/bad_tiles.json'
);

function qaMarksPlugin(): Plugin {
  return {
    name: 'munich-pixel-qa-marks',
    configureServer(server) {
      server.middlewares.use('/api/marked-tiles', (req, res, next) => {
        if (req.method === 'GET') {
          res.setHeader('Content-Type', 'application/json');
          if (fs.existsSync(BAD_TILES_PATH)) {
            res.end(fs.readFileSync(BAD_TILES_PATH, 'utf-8'));
          } else {
            res.end(JSON.stringify({ job_name: 'munich_full_l4', tiles: [] }));
          }
          return;
        }
        if (req.method === 'POST') {
          let body = '';
          req.on('data', (chunk: Buffer) => {
            body += chunk.toString('utf-8');
          });
          req.on('end', () => {
            try {
              const parsed = JSON.parse(body);
              if (!Array.isArray(parsed.tiles)) {
                res.statusCode = 400;
                res.end(JSON.stringify({ error: 'Expected { tiles: [[qx, qy], ...] }' }));
                return;
              }
              const payload = {
                job_name: parsed.job_name ?? 'munich_full_l4',
                updated_at: new Date().toISOString(),
                count: parsed.tiles.length,
                tiles: parsed.tiles,
              };
              fs.mkdirSync(path.dirname(BAD_TILES_PATH), { recursive: true });
              fs.writeFileSync(
                BAD_TILES_PATH,
                JSON.stringify(payload, null, 2) + '\n',
                'utf-8'
              );
              res.setHeader('Content-Type', 'application/json');
              res.end(
                JSON.stringify({
                  ok: true,
                  path: BAD_TILES_PATH,
                  count: payload.count,
                })
              );
            } catch (err) {
              res.statusCode = 400;
              res.end(JSON.stringify({ error: String(err) }));
            }
          });
          return;
        }
        next();
      });
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [qaMarksPlugin()],
  server: {
    port: 5173,
    strictPort: false,
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
    copyPublicDir: process.env.VITE_SKIP_PUBLIC_DIR !== '1',
  },
});
