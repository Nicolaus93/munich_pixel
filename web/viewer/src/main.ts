import OpenSeadragon from 'openseadragon';

interface GridBounds {
  min_qx: number;
  max_qx: number;
  min_qy: number;
  max_qy: number;
  quadrant_px: number;
  quadrant_meters: number;
}

interface ViewerLandmark {
  id: string;
  name: string;
  anchor: boolean;
  easting: number;
  northing: number;
  qx: number;
  qy: number;
  pixel_x: number;
  pixel_y: number;
  osd_x: number;
  osd_y: number;
  in_bounds: boolean;
}

interface MapMeta {
  title: string;
  width: number;
  height: number;
  tile_size: number;
  overlap: number;
  format: string;
  dzi: string;
  compare_dzi: string | null;
  origin_easting: number;
  origin_northing: number;
  azimuth_deg: number;
  elevation_deg: number;
  bounds: GridBounds;
  landmarks: ViewerLandmark[];
}

interface QaTileScore {
  f: number;   // render_vs_pixel fidelity L1
  c: number;   // clone score
  s: number;   // max edge seam ratio
  sm: number;  // mean edge seam ratio
  sev: 'high' | 'medium' | 'ok';
  r: string[]; // reasons: clone | drift | seam
}

interface QaReport {
  total_quads: number;
  high_count: number;
  medium_count: number;
  high: [number, number][];
  medium: [number, number][];
  tiles: Record<string, QaTileScore>;
}

const DZI_BASE = (import.meta.env.VITE_DZI_BASE as string | undefined) || './dzi';
const QA_ENABLED = import.meta.env.DEV || import.meta.env.VITE_ENABLE_QA === '1';

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required element #${id}`);
  return el as T;
}

function showToast(msg: string): void {
  const toast = byId<HTMLDivElement>('toast');
  toast.textContent = msg;
  toast.classList.remove('hidden');
  window.clearTimeout((toast as unknown as { _t?: number })._t);
  (toast as unknown as { _t?: number })._t = window.setTimeout(() => {
    toast.classList.add('hidden');
  }, 2400);
}

function parseHash(): { x?: number; y?: number; z?: number; landmark?: string; qa?: boolean } {
  const raw = window.location.hash.replace(/^#/, '');
  if (!raw) return {};
  const params = new URLSearchParams(raw);
  const landmark = params.get('landmark') ?? undefined;
  const x = params.has('x') ? Number(params.get('x')) : undefined;
  const y = params.has('y') ? Number(params.get('y')) : undefined;
  const z = params.has('z') ? Number(params.get('z')) : undefined;
  const qa = params.get('qa') === '1';
  return {
    landmark,
    qa,
    x: Number.isFinite(x) ? x : undefined,
    y: Number.isFinite(y) ? y : undefined,
    z: Number.isFinite(z) ? z : undefined,
  };
}

function pixelToUtm(meta: MapMeta, px: number, py: number): { e: number; n: number } {
  const { bounds } = meta;
  const m = bounds.quadrant_meters;
  const pxPerM = bounds.quadrant_px / m;
  const minU = (bounds.min_qx - 0.5) * m;
  const maxV = -(bounds.min_qy - 0.5) * m;
  const u = minU + px / pxPerM;
  const v = maxV - py / pxPerM;

  const elevRad = (meta.elevation_deg * Math.PI) / 180;
  const azRad = (meta.azimuth_deg * Math.PI) / 180;
  const d = v / Math.sin(elevRad);
  const rx = u * Math.cos(azRad) + d * Math.sin(azRad);
  const ry = -u * Math.sin(azRad) + d * Math.cos(azRad);
  return {
    e: meta.origin_easting + rx,
    n: meta.origin_northing + ry,
  };
}

async function init(): Promise<void> {
  const titleEl = byId<HTMLHeadingElement>('map-title');
  const subtitleEl = byId<HTMLParagraphElement>('map-subtitle');

  const resp = await fetch(`${DZI_BASE}/map_meta.json`, { cache: 'no-cache' });
  if (!resp.ok) {
    subtitleEl.textContent = `Could not load ${DZI_BASE}/map_meta.json (HTTP ${resp.status})`;
    return;
  }
  const meta: MapMeta = await resp.json();

  const cols = meta.bounds.max_qx - meta.bounds.min_qx + 1;
  const rows = meta.bounds.max_qy - meta.bounds.min_qy + 1;
  const spanEastM = Math.round(cols * meta.bounds.quadrant_meters);
  const spanNorthM = Math.round(
    (rows * meta.bounds.quadrant_meters) / Math.sin((meta.elevation_deg * Math.PI) / 180)
  );

  titleEl.textContent = meta.title;
  document.title = meta.title;
  subtitleEl.textContent =
    `${meta.width.toLocaleString()} × ${meta.height.toLocaleString()} px · ` +
    `${cols}×${rows} quads · ~${(spanEastM / 1000).toFixed(2)} × ${(spanNorthM / 1000).toFixed(2)} km`;

  // Default to crisp nearest-neighbor pixel rendering
  let crispPixels = true;
  document.body.classList.add('crisp-pixels');

  const viewer = OpenSeadragon({
    id: 'osd-viewer',
    tileSources: `${DZI_BASE}/${meta.dzi}`,
    showNavigationControl: false,
    imageSmoothingEnabled: false,
    minZoomImageRatio: 0.65,
    maxZoomPixelRatio: 6,
    visibilityRatio: 0.45,
    constrainDuringPan: false,
    animationTime: 0.7,
    springStiffness: 9.0,
    zoomPerScroll: 1.25,
    gestureSettingsMouse: {
      clickToZoom: false,
      dblClickToZoom: true,
    },
  });

  // Optional 3D comparison layer (same dimensions, starts at opacity 0)
  let compareItem: OpenSeadragon.TiledImage | null = null;
  let compareOpacity = 0;

  const compareWrap = byId<HTMLDivElement>('compare-control');
  const btnCompare = byId<HTMLButtonElement>('btn-compare');
  const compareSlider = byId<HTMLInputElement>('compare-slider');
  const comparePct = byId<HTMLSpanElement>('compare-pct');

  const setCompareOpacity = (val: number) => {
    compareOpacity = Math.max(0, Math.min(1, val));
    if (compareItem) {
      compareItem.setOpacity(compareOpacity);
    }
    const pct = Math.round(compareOpacity * 100);
    compareSlider.value = String(pct);
    comparePct.textContent = `${pct}%`;
    btnCompare.classList.toggle('active', pct > 0);
  };

  if (meta.compare_dzi) {
    compareWrap.classList.remove('hidden');
    viewer.addTiledImage({
      tileSource: `${DZI_BASE}/${meta.compare_dzi}`,
      opacity: 0,
      index: 1,
      success: (ev) => {
        const item = (ev as unknown as { item?: OpenSeadragon.TiledImage }).item;
        if (item) {
          compareItem = item;
          compareItem.setOpacity(compareOpacity);
        }
      },
    });
  }

  btnCompare.addEventListener('click', () => {
    setCompareOpacity(compareOpacity > 0.05 ? 0 : 1);
  });
  compareSlider.addEventListener('input', () => {
    setCompareOpacity(Number(compareSlider.value) / 100);
  });

  // Render Landmarks list + toggleable map pins
  const inBounds = meta.landmarks.filter((l) => l.in_bounds);
  const outBounds = meta.landmarks.filter((l) => !l.in_bounds);
  const landmarksList = byId<HTMLDivElement>('landmarks-list');
  const landmarkCount = byId<HTMLSpanElement>('landmark-count');
  landmarkCount.textContent = `${inBounds.length} mapped`;

  const pinElements: HTMLElement[] = [];
  const listButtons = new Map<string, HTMLButtonElement>();
  let pinsVisible = true;
  let gridVisible = false;

  // --- QA / Tile-Marking state ---
  let qaMode = false;
  let qaShowHeat = true;
  let qaReport: QaReport | null = null;
  let qaTourIdx = -1;
  const markedSet = new Set<string>(); // "qx,qy"
  let hoveredQuad: [number, number] | null = null;

  // Marquee drag box state (Shift+Drag to mark, Alt+Drag to unmark)
  let boxDrag: {
    startX: number;
    startY: number;
    curX: number;
    curY: number;
    mode: 'mark' | 'unmark';
  } | null = null;

  const qaPanel = byId<HTMLElement>('qa-panel');
  const btnQa = byId<HTMLButtonElement>('btn-qa');
  const qaMarkedBadge = byId<HTMLSpanElement>('qa-marked-badge');
  const qaSummary = byId<HTMLDivElement>('qa-summary');
  const qaCost = byId<HTMLDivElement>('qa-cost');
  const qaTourPos = byId<HTMLSpanElement>('qa-tour-pos');
  const qaShowHeatInput = byId<HTMLInputElement>('qa-show-heat');
  const hudQaSep = byId<HTMLSpanElement>('hud-qa-sep');
  const hudQa = byId<HTMLSpanElement>('hud-qa');

  const canvas = byId<HTMLCanvasElement>('grid-qa-canvas');
  const ctx = canvas.getContext('2d')!;

  const quadKey = (qx: number, qy: number) => `${qx},${qy}`;
  const parseKey = (k: string): [number, number] => {
    const [a, b] = k.split(',');
    return [Number(a), Number(b)];
  };

  function inBoundsQuad(qx: number, qy: number): boolean {
    return (
      qx >= meta.bounds.min_qx &&
      qx <= meta.bounds.max_qx &&
      qy >= meta.bounds.min_qy &&
      qy <= meta.bounds.max_qy
    );
  }

  function screenToQuad(clientX: number, clientY: number): [number, number] | null {
    const rect = viewer.element.getBoundingClientRect();
    const pt = new OpenSeadragon.Point(clientX - rect.left, clientY - rect.top);
    const vp = viewer.viewport.pointFromPixel(pt);
    const px = vp.x * meta.width;
    const py = vp.y * meta.width;
    if (px < 0 || py < 0 || px >= meta.width || py >= meta.height) return null;
    const qx = meta.bounds.min_qx + Math.floor(px / meta.bounds.quadrant_px);
    const qy = meta.bounds.min_qy + Math.floor(py / meta.bounds.quadrant_px);
    return inBoundsQuad(qx, qy) ? [qx, qy] : null;
  }

  function getSortedMarked(): [number, number][] {
    return Array.from(markedSet)
      .map(parseKey)
      .sort((a, b) => (a[1] !== b[1] ? a[1] - b[1] : a[0] - b[0]));
  }

  function updateQaUi(): void {
    const n = markedSet.size;
    qaMarkedBadge.textContent = `${n} marked`;
    // 15-step fused H100 ~14.6s/step * $4.86/3600 = ~$0.0197/step
    const estUsd = n * 0.02;
    qaCost.textContent = `Est. 15-step repair: ~$${estUsd.toFixed(2)} (${n} tiles)`;
    const tourList = getTourList();
    if (tourList.length === 0) {
      qaTourPos.textContent = '0 / 0';
    } else if (qaTourIdx >= 0 && qaTourIdx < tourList.length) {
      qaTourPos.textContent = `${qaTourIdx + 1} / ${tourList.length}`;
    } else {
      qaTourPos.textContent = `— / ${tourList.length}`;
    }
    drawOverlay();
  }

  function getTourList(): [number, number][] {
    if (qaReport && qaReport.high.length > 0) return qaReport.high;
    return getSortedMarked();
  }

  function jumpToQuad(qx: number, qy: number): void {
    const { min_qx, min_qy, quadrant_px } = meta.bounds;
    const ox = ((qx - min_qx + 0.5) * quadrant_px) / meta.width;
    const oy = ((qy - min_qy + 0.5) * quadrant_px) / meta.width;
    const pt = new OpenSeadragon.Point(ox, oy);
    const targetZoom = Math.max(viewer.viewport.getZoom(), 6.0);
    viewer.viewport.panTo(pt, false);
    viewer.viewport.zoomTo(targetZoom, pt, false);
  }

  function stepTour(delta: number): void {
    const list = getTourList();
    if (!list.length) {
      showToast('No flagged tiles to jump to');
      return;
    }
    qaTourIdx = (qaTourIdx + delta + list.length) % list.length;
    const [qx, qy] = list[qaTourIdx];
    jumpToQuad(qx, qy);
    const info = qaReport?.tiles[quadKey(qx, qy)];
    const detail = info
      ? `drift=${info.f} · clone=${info.c} · seam=${info.s} (${info.r.join(', ') || info.sev})`
      : '';
    showToast(`Tile (${qx}, ${qy}) ${detail}`);
    updateQaUi();
  }

  async function saveMarkedToDisk(silent = false): Promise<void> {
    const tiles = getSortedMarked();
    try {
      const r = await fetch('/api/marked-tiles', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job_name: 'munich_full_l4', tiles }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      if (!silent) {
        showToast(`Saved ${tiles.length} marked tiles -> bad_tiles.json`);
      }
    } catch (err) {
      if (!silent) {
        showToast(`Disk save unavailable (${String(err)}) — use DL button`);
      }
    }
  }

  function downloadMarkedJson(): void {
    const tiles = getSortedMarked();
    const payload = {
      job_name: 'munich_full_l4',
      updated_at: new Date().toISOString(),
      count: tiles.length,
      tiles,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2) + '\n'], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'bad_tiles.json';
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Downloaded bad_tiles.json (${tiles.length} tiles)`);
  }

  if (!QA_ENABLED) {
    btnQa.classList.add('hidden');
  } else {
    // Load QA scan + any previously saved marked tiles in background
    Promise.all([
      fetch(`${DZI_BASE}/qa_scores.json`, { cache: 'no-cache' })
        .then((r) => (r.ok ? (r.json() as Promise<QaReport>) : null))
        .catch(() => null),
      fetch('/api/marked-tiles', { cache: 'no-cache' })
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null),
    ]).then(([report, saved]) => {
      qaReport = report;
      if (report) {
        qaSummary.innerHTML =
          `Auto-scan: <b style="color:#fb923c">${report.high_count} high</b> · ` +
          `<b style="color:#facc15">${report.medium_count} med</b> / ${report.total_quads} quads`;
      } else {
        qaSummary.textContent = 'No qa_scores.json found (run ml/qa_scan.py)';
      }
      if (saved && Array.isArray(saved.tiles)) {
        for (const pair of saved.tiles) {
          if (Array.isArray(pair) && pair.length === 2) {
            markedSet.add(quadKey(Number(pair[0]), Number(pair[1])));
          }
        }
      }
      updateQaUi();
    });
  }

  // 60 FPS Canvas Overlay renderer (handles both Grid and QA layers smoothly)
  function resizeCanvas(): void {
    const dpr = window.devicePixelRatio || 1;
    const w = window.innerWidth;
    const h = window.innerHeight;
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }

  function drawOverlay(): void {
    resizeCanvas();
    const w = window.innerWidth;
    const h = window.innerHeight;
    ctx.clearRect(0, 0, w, h);

    if (!gridVisible && !qaMode && !boxDrag) return;
    if (!viewer.world.getItemAt(0)) return;

    const rect = viewer.element.getBoundingClientRect();
    const { min_qx, max_qx, min_qy, max_qy, quadrant_px } = meta.bounds;

    // Visible viewport bounds in image pixels
    const vpBounds = viewer.viewport.getBounds(true);
    const visMinPxX = vpBounds.x * meta.width;
    const visMaxPxX = (vpBounds.x + vpBounds.width) * meta.width;
    const visMinPxY = vpBounds.y * meta.width;
    const visMaxPxY = (vpBounds.y + vpBounds.height) * meta.width;

    const qx0 = Math.max(min_qx, min_qx + Math.floor(visMinPxX / quadrant_px) - 1);
    const qx1 = Math.min(max_qx, min_qx + Math.ceil(visMaxPxX / quadrant_px) + 1);
    const qy0 = Math.max(min_qy, min_qy + Math.floor(visMinPxY / quadrant_px) - 1);
    const qy1 = Math.min(max_qy, min_qy + Math.ceil(visMaxPxY / quadrant_px) + 1);

    const toScreen = (qx: number, qy: number) => {
      const vpPt = new OpenSeadragon.Point(
        ((qx - min_qx) * quadrant_px) / meta.width,
        ((qy - min_qy) * quadrant_px) / meta.width
      );
      const px = viewer.viewport.pixelFromPoint(vpPt, true);
      return { x: px.x + rect.left, y: px.y + rect.top };
    };

    const p00 = toScreen(min_qx, min_qy);
    const p11 = toScreen(min_qx + 1, min_qy + 1);
    const cellW = p11.x - p00.x;
    const cellH = p11.y - p00.y;

    // 1. QA heatmap + marked tiles fill
    if (qaMode) {
      for (let qy = qy0; qy <= qy1; qy++) {
        for (let qx = qx0; qx <= qx1; qx++) {
          const k = quadKey(qx, qy);
          const isMarked = markedSet.has(k);
          const info = qaReport?.tiles[k];
          const topLeft = toScreen(qx, qy);

          if (isMarked) {
            ctx.fillStyle = 'rgba(239, 68, 68, 0.34)';
            ctx.fillRect(topLeft.x, topLeft.y, cellW, cellH);
            ctx.strokeStyle = 'rgba(248, 113, 113, 0.95)';
            ctx.lineWidth = Math.max(1.5, Math.min(3, cellW * 0.025));
            ctx.strokeRect(topLeft.x + 1, topLeft.y + 1, cellW - 2, cellH - 2);
            if (cellW >= 24) {
              // Subtle diagonal X marker in corner
              const m = Math.min(14, cellW * 0.16);
              ctx.beginPath();
              ctx.moveTo(topLeft.x + cellW - m - 5, topLeft.y + 5);
              ctx.lineTo(topLeft.x + cellW - 5, topLeft.y + m + 5);
              ctx.moveTo(topLeft.x + cellW - 5, topLeft.y + 5);
              ctx.lineTo(topLeft.x + cellW - m - 5, topLeft.y + m + 5);
              ctx.stroke();
            }
          } else if (qaShowHeat && info && info.sev !== 'ok') {
            if (info.sev === 'high') {
              ctx.fillStyle = 'rgba(251, 146, 60, 0.24)';
              ctx.strokeStyle = 'rgba(251, 146, 60, 0.85)';
              ctx.lineWidth = 1.5;
            } else {
              ctx.fillStyle = 'rgba(250, 204, 21, 0.14)';
              ctx.strokeStyle = 'rgba(250, 204, 21, 0.55)';
              ctx.lineWidth = 1;
            }
            ctx.fillRect(topLeft.x, topLeft.y, cellW, cellH);
            ctx.strokeRect(topLeft.x + 0.5, topLeft.y + 0.5, cellW - 1, cellH - 1);
          }

          // Hover highlight
          if (hoveredQuad && hoveredQuad[0] === qx && hoveredQuad[1] === qy) {
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 2;
            ctx.strokeRect(topLeft.x + 1, topLeft.y + 1, cellW - 2, cellH - 2);
          }

          // Compact QA badge when zoomed in enough
          if (cellW >= 78 && info && (isMarked || info.sev !== 'ok')) {
            const tag = `${isMarked ? 'BAD ' : ''}${info.r.length ? info.r.join('+') : info.sev} f=${info.f}`;
            ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
            const tw = ctx.measureText(tag).width + 8;
            ctx.fillStyle = isMarked ? 'rgba(153, 27, 27, 0.88)' : 'rgba(16, 19, 25, 0.82)';
            ctx.fillRect(topLeft.x + 4, topLeft.y + cellH - 20, tw, 16);
            ctx.fillStyle = isMarked ? '#fee2e2' : info.sev === 'high' ? '#fdba74' : '#fde047';
            ctx.fillText(tag, topLeft.x + 8, topLeft.y + cellH - 8);
          }
        }
      }
    }

    // 2. Quadrant 512px grid lines + labels
    if (gridVisible || qaMode) {
      ctx.strokeStyle = qaMode
        ? 'rgba(56, 189, 248, 0.24)'
        : 'rgba(56, 189, 248, 0.42)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      const topY = toScreen(qx0, qy0).y;
      const botY = toScreen(qx0, qy1 + 1).y;
      for (let qx = qx0; qx <= qx1 + 1; qx++) {
        const x = Math.round(toScreen(qx, qy0).x) + 0.5;
        ctx.moveTo(x, topY);
        ctx.lineTo(x, botY);
      }
      const leftX = toScreen(qx0, qy0).x;
      const rightX = toScreen(qx1 + 1, qy0).x;
      for (let qy = qy0; qy <= qy1 + 1; qy++) {
        const y = Math.round(toScreen(qx0, qy).y) + 0.5;
        ctx.moveTo(leftX, y);
        ctx.lineTo(rightX, y);
      }
      ctx.stroke();

      if (cellW >= 54) {
        ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
        for (let qy = qy0; qy <= qy1; qy++) {
          for (let qx = qx0; qx <= qx1; qx++) {
            const p = toScreen(qx, qy);
            const lbl = `(${qx},${qy})`;
            const tw = ctx.measureText(lbl).width + 8;
            ctx.fillStyle = 'rgba(16, 19, 25, 0.72)';
            ctx.fillRect(p.x + 4, p.y + 4, tw, 15);
            ctx.fillStyle = '#bae6fd';
            ctx.fillText(lbl, p.x + 8, p.y + 15);
          }
        }
      }
    }

    // 3. Active Shift+Drag / Alt+Drag selection box
    if (boxDrag) {
      const bx = Math.min(boxDrag.startX, boxDrag.curX);
      const by = Math.min(boxDrag.startY, boxDrag.curY);
      const bw = Math.abs(boxDrag.curX - boxDrag.startX);
      const bh = Math.abs(boxDrag.curY - boxDrag.startY);
      ctx.fillStyle =
        boxDrag.mode === 'mark'
          ? 'rgba(239, 68, 68, 0.22)'
          : 'rgba(56, 189, 248, 0.18)';
      ctx.strokeStyle = boxDrag.mode === 'mark' ? '#f87171' : '#38bdf8';
      ctx.lineWidth = 2;
      ctx.fillRect(bx, by, bw, bh);
      ctx.strokeRect(bx, by, bw, bh);
    }
  }

  const isMobileViewport = () => window.matchMedia('(max-width: 780px)').matches;

  function setDrawerCollapsed(collapsed: boolean): void {
    drawer.classList.toggle('collapsed', collapsed);
    btnDrawer.classList.toggle('active', !collapsed);
  }

  function jumpToLandmark(lm: ViewerLandmark): void {
    const pt = new OpenSeadragon.Point(lm.osd_x, lm.osd_y);
    const targetZoom = Math.max(viewer.viewport.getZoom(), 4.0);
    const aspect = viewer.viewport.getAspectRatio();
    const boxW = 1 / targetZoom;
    const boxH = boxW / aspect;
    // Atomically pan + zoom so the landmark lands dead-center on screen
    viewer.viewport.fitBounds(
      new OpenSeadragon.Rect(pt.x - boxW / 2, pt.y - boxH / 2, boxW, boxH),
      false
    );
    for (const [id, btn] of listButtons) {
      btn.classList.toggle('selected', id === lm.id);
    }
    window.history.replaceState(null, '', `#landmark=${encodeURIComponent(lm.id)}`);
    if (isMobileViewport()) {
      setDrawerCollapsed(true);
    }
  }

  const addSection = (label: string, items: ViewerLandmark[], enabled: boolean) => {
    if (!items.length) return;
    const hdr = document.createElement('div');
    hdr.className = 'section-label';
    hdr.textContent = label;
    landmarksList.appendChild(hdr);

    for (const lm of items) {
      const btn = document.createElement('button');
      btn.className = 'landmark-item';
      btn.disabled = !enabled;
      btn.innerHTML =
        `<span class="landmark-name">${lm.name}</span>` +
        `<span class="landmark-coord mono">(${lm.qx}, ${lm.qy})</span>`;
      if (enabled) {
        btn.addEventListener('click', () => jumpToLandmark(lm));
        listButtons.set(lm.id, btn);
      }
      landmarksList.appendChild(btn);
    }
  };

  addSection('Mapped in current build', inBounds, true);
  addSection('Upcoming Munich expansion', outBounds, false);

  function mountOverlays(): void {
    for (const lm of inBounds) {
      const el = document.createElement('div');
      el.className = 'osd-pin';
      el.innerHTML =
        `<div class="osd-pin-inner">` +
        `<div class="osd-pin-label">${lm.name}</div>` +
        `<div class="osd-pin-stem"></div>` +
        `<div class="osd-pin-dot"></div>` +
        `</div>`;
      const inner = el.firstElementChild as HTMLElement;
      inner.addEventListener('click', (e) => {
        e.stopPropagation();
        jumpToLandmark(lm);
      });
      viewer.addOverlay({
        element: el,
        location: new OpenSeadragon.Point(lm.osd_x, lm.osd_y),
        placement: OpenSeadragon.Placement.TOP_LEFT,
        checkResize: false,
      });
      pinElements.push(el);
    }
  }

  // Toolbar toggles
  const btnPins = byId<HTMLButtonElement>('btn-pins');
  const btnGrid = byId<HTMLButtonElement>('btn-grid');
  const btnSmooth = byId<HTMLButtonElement>('btn-smooth');
  const btnDrawer = byId<HTMLButtonElement>('btn-drawer');
  const btnDrawerClose = byId<HTMLButtonElement>('btn-drawer-close');
  const btnShare = byId<HTMLButtonElement>('btn-share');
  const drawer = byId<HTMLElement>('landmarks-drawer');

  // Start collapsed on mobile viewports so the map is immediately unobstructed
  if (isMobileViewport()) {
    setDrawerCollapsed(true);
  }

  const togglePins = () => {
    pinsVisible = !pinsVisible;
    btnPins.classList.toggle('active', pinsVisible);
    for (const el of pinElements) el.classList.toggle('hidden', !pinsVisible);
  };

  const toggleGrid = () => {
    gridVisible = !gridVisible;
    btnGrid.classList.toggle('active', gridVisible);
    drawOverlay();
  };

  const toggleQaMode = () => {
    if (!QA_ENABLED) return;
    qaMode = !qaMode;
    btnQa.classList.toggle('qa-active', qaMode);
    qaPanel.classList.toggle('hidden', !qaMode);
    document.body.classList.toggle('qa-cursor', qaMode);
    hudQaSep.classList.toggle('hidden', !qaMode);
    hudQa.classList.toggle('hidden', !qaMode);
    drawOverlay();
  };

  const toggleCrisp = () => {
    crispPixels = !crispPixels;
    btnSmooth.classList.toggle('active', crispPixels);
    document.body.classList.toggle('crisp-pixels', crispPixels);
    (viewer.drawer as unknown as { setImageSmoothingEnabled?: (v: boolean) => void })
      .setImageSmoothingEnabled?.(!crispPixels);
    viewer.forceRedraw();
  };

  const toggleDrawer = () => {
    setDrawerCollapsed(!drawer.classList.contains('collapsed'));
  };

  btnQa.addEventListener('click', toggleQaMode);
  btnPins.addEventListener('click', togglePins);
  btnGrid.addEventListener('click', toggleGrid);
  btnSmooth.addEventListener('click', toggleCrisp);
  btnDrawer.addEventListener('click', toggleDrawer);
  btnDrawerClose.addEventListener('click', () => setDrawerCollapsed(true));

  // QA Panel button handlers
  byId<HTMLButtonElement>('qa-add-high').addEventListener('click', () => {
    if (!qaReport) return;
    for (const [qx, qy] of qaReport.high) markedSet.add(quadKey(qx, qy));
    updateQaUi();
    saveMarkedToDisk(true);
    showToast(`Added ${qaReport.high.length} high-severity tiles`);
  });

  byId<HTMLButtonElement>('qa-add-med').addEventListener('click', () => {
    if (!qaReport) return;
    for (const [qx, qy] of qaReport.medium) markedSet.add(quadKey(qx, qy));
    updateQaUi();
    saveMarkedToDisk(true);
    showToast(`Added ${qaReport.medium.length} medium-severity tiles`);
  });

  byId<HTMLButtonElement>('qa-clear').addEventListener('click', () => {
    markedSet.clear();
    updateQaUi();
    saveMarkedToDisk(true);
    showToast('Cleared all marked tiles');
  });

  byId<HTMLButtonElement>('qa-prev').addEventListener('click', () => stepTour(-1));
  byId<HTMLButtonElement>('qa-next').addEventListener('click', () => stepTour(1));
  byId<HTMLButtonElement>('qa-save').addEventListener('click', () => saveMarkedToDisk(false));
  byId<HTMLButtonElement>('qa-download').addEventListener('click', downloadMarkedJson);
  qaShowHeatInput.addEventListener('change', () => {
    qaShowHeat = qaShowHeatInput.checked;
    drawOverlay();
  });

  // Shift+Drag (box mark) & Alt+Drag (box unmark) intercept on viewer element
  viewer.element.addEventListener(
    'pointerdown',
    (e: PointerEvent) => {
      if (!qaMode || e.button !== 0) return;
      if (!e.shiftKey && !e.altKey) return;
      e.preventDefault();
      e.stopPropagation();
      boxDrag = {
        startX: e.clientX,
        startY: e.clientY,
        curX: e.clientX,
        curY: e.clientY,
        mode: e.altKey ? 'unmark' : 'mark',
      };
      drawOverlay();
    },
    true
  );

  window.addEventListener('pointermove', (e: PointerEvent) => {
    if (!boxDrag) return;
    boxDrag.curX = e.clientX;
    boxDrag.curY = e.clientY;
    drawOverlay();
  });

  window.addEventListener('pointerup', () => {
    if (!boxDrag) return;
    const b = boxDrag;
    boxDrag = null;
    const qA = screenToQuad(Math.min(b.startX, b.curX), Math.min(b.startY, b.curY));
    const qB = screenToQuad(Math.max(b.startX, b.curX), Math.max(b.startY, b.curY));
    if (qA && qB) {
      const minX = Math.max(meta.bounds.min_qx, Math.min(qA[0], qB[0]));
      const maxX = Math.min(meta.bounds.max_qx, Math.max(qA[0], qB[0]));
      const minY = Math.max(meta.bounds.min_qy, Math.min(qA[1], qB[1]));
      const maxY = Math.min(meta.bounds.max_qy, Math.max(qA[1], qB[1]));
      let changed = 0;
      for (let qy = minY; qy <= maxY; qy++) {
        for (let qx = minX; qx <= maxX; qx++) {
          const k = quadKey(qx, qy);
          if (b.mode === 'mark') {
            if (!markedSet.has(k)) changed++;
            markedSet.add(k);
          } else {
            if (markedSet.delete(k)) changed++;
          }
        }
      }
      updateQaUi();
      saveMarkedToDisk(true);
      showToast(`${b.mode === 'mark' ? 'Marked' : 'Unmarked'} ${changed} tile(s)`);
    } else {
      drawOverlay();
    }
  });

  // Clean single-click toggle in QA mode (OpenSeadragon canvas-click only fires if not dragged!)
  viewer.addHandler('canvas-click', (ev) => {
    if (!qaMode) return;
    const quick = (ev as unknown as { quick?: boolean; originalEvent?: MouseEvent }).quick;
    const orig = (ev as unknown as { originalEvent?: MouseEvent }).originalEvent;
    if (!quick || !orig || orig.shiftKey || orig.altKey) return;
    const q = screenToQuad(orig.clientX, orig.clientY);
    if (!q) return;
    const k = quadKey(q[0], q[1]);
    if (markedSet.has(k)) {
      markedSet.delete(k);
    } else {
      markedSet.add(k);
    }
    updateQaUi();
    saveMarkedToDisk(true);
  });

  btnShare.addEventListener('click', async () => {
    updateUrlHash();
    try {
      await navigator.clipboard.writeText(window.location.href);
      showToast('Copied permalink to clipboard');
    } catch {
      showToast(window.location.href);
    }
  });

  // Zoom buttons
  byId<HTMLButtonElement>('btn-zoom-in').addEventListener('click', () => {
    viewer.viewport.zoomBy(1.5);
  });
  byId<HTMLButtonElement>('btn-zoom-out').addEventListener('click', () => {
    viewer.viewport.zoomBy(1 / 1.5);
  });
  byId<HTMLButtonElement>('btn-zoom-reset').addEventListener('click', () => {
    viewer.viewport.goHome();
  });
  byId<HTMLButtonElement>('btn-zoom-1x').addEventListener('click', () => {
    const imgZoom = viewer.viewport.imageToViewportZoom(1.0);
    viewer.viewport.zoomTo(imgZoom);
  });

  // Live coordinate & zoom HUD
  const hudQuad = byId<HTMLSpanElement>('hud-quad');
  const hudPx = byId<HTMLSpanElement>('hud-px');
  const hudUtm = byId<HTMLSpanElement>('hud-utm');
  const zoomReadout = byId<HTMLSpanElement>('zoom-readout');

  function updateZoomReadout(): void {
    const baseItem = viewer.world.getItemAt(0);
    if (!baseItem) return;
    const zoom = viewer.viewport.viewportToImageZoom(viewer.viewport.getZoom(true));
    zoomReadout.textContent = `${Math.round(zoom * 100)}%`;
  }

  function updateUrlHash(): void {
    const center = viewer.viewport.getCenter();
    const zoom = viewer.viewport.getZoom();
    const qaFlag = qaMode ? '&qa=1' : '';
    const hash = `#x=${center.x.toFixed(4)}&y=${center.y.toFixed(4)}&z=${zoom.toFixed(3)}${qaFlag}`;
    window.history.replaceState(null, '', hash);
  }

  viewer.addHandler('open', () => {
    mountOverlays();
    updateZoomReadout();

    const h = parseHash();
    if (h.qa && !qaMode) {
      toggleQaMode();
    }
    if (h.landmark) {
      const lm = inBounds.find((l) => l.id === h.landmark);
      if (lm) {
        jumpToLandmark(lm);
        return;
      }
    }
    if (h.x !== undefined && h.y !== undefined && h.z !== undefined) {
      viewer.viewport.panTo(new OpenSeadragon.Point(h.x, h.y), true);
      viewer.viewport.zoomTo(h.z, undefined, true);
    }
    drawOverlay();
  });

  viewer.addHandler('update-viewport', drawOverlay);
  viewer.addHandler('zoom', updateZoomReadout);
  viewer.addHandler('animation-finish', updateUrlHash);
  window.addEventListener('resize', drawOverlay);

  new OpenSeadragon.MouseTracker({
    element: viewer.element,
    moveHandler: (ev) => {
      const pos = (ev as unknown as { position?: OpenSeadragon.Point }).position;
      if (!pos) return;
      const vpPt = viewer.viewport.pointFromPixel(pos);
      const px = vpPt.x * meta.width;
      const py = vpPt.y * meta.width;
      if (px < 0 || py < 0 || px > meta.width || py > meta.height) {
        hoveredQuad = null;
        return;
      }

      const qx = meta.bounds.min_qx + Math.floor(px / meta.bounds.quadrant_px);
      const qy = meta.bounds.min_qy + Math.floor(py / meta.bounds.quadrant_px);
      const utm = pixelToUtm(meta, px, py);
      hudQuad.textContent = `q=(${qx}, ${qy})`;
      hudPx.textContent = `px=(${Math.floor(px)}, ${Math.floor(py)})`;
      hudUtm.textContent = `UTM ${Math.round(utm.e)}E, ${Math.round(utm.n)}N`;

      if (qaMode) {
        const changed = !hoveredQuad || hoveredQuad[0] !== qx || hoveredQuad[1] !== qy;
        hoveredQuad = [qx, qy];
        const info = qaReport?.tiles[quadKey(qx, qy)];
        if (info) {
          hudQa.textContent = `drift=${info.f} · clone=${info.c} · seam=${info.s}${info.r.length ? ` [${info.r.join(',')}]` : ''}`;
        } else {
          hudQa.textContent = '';
        }
        if (changed) drawOverlay();
      }
    },
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) {
      return;
    }
    if (e.key === '+' || e.key === '=') viewer.viewport.zoomBy(1.4);
    else if (e.key === '-' || e.key === '_') viewer.viewport.zoomBy(1 / 1.4);
    else if (e.key === '0') viewer.viewport.goHome();
    else if (e.key === '1') {
      viewer.viewport.zoomTo(viewer.viewport.imageToViewportZoom(1.0));
    } else if (e.key.toLowerCase() === 'p') togglePins();
    else if (e.key.toLowerCase() === 'g') toggleGrid();
    else if (e.key.toLowerCase() === 'q') toggleQaMode();
    else if (e.key.toLowerCase() === 'n') toggleCrisp();
    else if (e.key.toLowerCase() === 'l') toggleDrawer();
    else if (e.key === ']' && qaMode) stepTour(1);
    else if (e.key === '[' && qaMode) stepTour(-1);
    else if (e.key.toLowerCase() === 'c' && meta.compare_dzi) {
      setCompareOpacity(compareOpacity > 0.05 ? 0 : 1);
    }
  });
}

init().catch((err) => {
  console.error(err);
  const sub = document.getElementById('map-subtitle');
  if (sub) sub.textContent = `Viewer error: ${String(err)}`;
});
