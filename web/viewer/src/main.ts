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

const DZI_BASE = './dzi';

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
  }, 2200);
}

function parseHash(): { x?: number; y?: number; z?: number; landmark?: string } {
  const raw = window.location.hash.replace(/^#/, '');
  if (!raw) return {};
  const params = new URLSearchParams(raw);
  const landmark = params.get('landmark') ?? undefined;
  const x = params.has('x') ? Number(params.get('x')) : undefined;
  const y = params.has('y') ? Number(params.get('y')) : undefined;
  const z = params.has('z') ? Number(params.get('z')) : undefined;
  return {
    landmark,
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
  const gridElements: HTMLElement[] = [];

  function jumpToLandmark(lm: ViewerLandmark): void {
    const pt = new OpenSeadragon.Point(lm.osd_x, lm.osd_y);
    const targetZoom = Math.max(viewer.viewport.getZoom(), 2.2);
    viewer.viewport.panTo(pt, false);
    viewer.viewport.zoomTo(targetZoom, pt, false);
    for (const [id, btn] of listButtons) {
      btn.classList.toggle('selected', id === lm.id);
    }
    window.history.replaceState(null, '', `#landmark=${encodeURIComponent(lm.id)}`);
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
    // 1. Landmark pins
    for (const lm of inBounds) {
      const el = document.createElement('div');
      el.className = 'osd-pin';
      el.innerHTML =
        `<div class="osd-pin-label">${lm.name}</div>` +
        `<div class="osd-pin-stem"></div>` +
        `<div class="osd-pin-dot"></div>`;
      el.addEventListener('click', (e) => {
        e.stopPropagation();
        jumpToLandmark(lm);
      });
      viewer.addOverlay({
        element: el,
        location: new OpenSeadragon.Point(lm.osd_x, lm.osd_y),
        placement: OpenSeadragon.Placement.BOTTOM,
      });
      pinElements.push(el);
    }

    // 2. Quadrant 512px grid cells (hidden until toggled)
    const { min_qx, max_qx, min_qy, max_qy, quadrant_px } = meta.bounds;
    const cellW = quadrant_px / meta.width;
    const cellH = quadrant_px / meta.width;
    for (let qy = min_qy; qy <= max_qy; qy++) {
      for (let qx = min_qx; qx <= max_qx; qx++) {
        const el = document.createElement('div');
        el.className = 'osd-grid-cell hidden';
        el.innerHTML = `<span class="osd-grid-label">(${qx}, ${qy})</span>`;
        const ox = ((qx - min_qx) * quadrant_px) / meta.width;
        const oy = ((qy - min_qy) * quadrant_px) / meta.width;
        viewer.addOverlay({
          element: el,
          location: new OpenSeadragon.Rect(ox, oy, cellW, cellH),
        });
        gridElements.push(el);
      }
    }
  }

  // Toolbar toggles
  const btnPins = byId<HTMLButtonElement>('btn-pins');
  const btnGrid = byId<HTMLButtonElement>('btn-grid');
  const btnSmooth = byId<HTMLButtonElement>('btn-smooth');
  const btnDrawer = byId<HTMLButtonElement>('btn-drawer');
  const btnShare = byId<HTMLButtonElement>('btn-share');
  const drawer = byId<HTMLElement>('landmarks-drawer');

  const togglePins = () => {
    pinsVisible = !pinsVisible;
    btnPins.classList.toggle('active', pinsVisible);
    for (const el of pinElements) el.classList.toggle('hidden', !pinsVisible);
  };

  const toggleGrid = () => {
    gridVisible = !gridVisible;
    btnGrid.classList.toggle('active', gridVisible);
    for (const el of gridElements) el.classList.toggle('hidden', !gridVisible);
  };

  const toggleCrisp = () => {
    crispPixels = !crispPixels;
    btnSmooth.classList.toggle('active', crispPixels);
    document.body.classList.toggle('crisp-pixels', crispPixels);
    // OpenSeadragon respects drawer.context.imageSmoothingEnabled per redraw
    (viewer.drawer as unknown as { setImageSmoothingEnabled?: (v: boolean) => void })
      .setImageSmoothingEnabled?.(!crispPixels);
    viewer.forceRedraw();
  };

  const toggleDrawer = () => {
    const collapsed = drawer.classList.toggle('collapsed');
    btnDrawer.classList.toggle('active', !collapsed);
  };

  btnPins.addEventListener('click', togglePins);
  btnGrid.addEventListener('click', toggleGrid);
  btnSmooth.addEventListener('click', toggleCrisp);
  btnDrawer.addEventListener('click', toggleDrawer);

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
    const hash = `#x=${center.x.toFixed(4)}&y=${center.y.toFixed(4)}&z=${zoom.toFixed(3)}`;
    window.history.replaceState(null, '', hash);
  }

  viewer.addHandler('open', () => {
    mountOverlays();
    updateZoomReadout();

    // Restore permalink or jump straight to a requested landmark
    const h = parseHash();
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
  });

  viewer.addHandler('zoom', updateZoomReadout);
  viewer.addHandler('animation-finish', updateUrlHash);

  new OpenSeadragon.MouseTracker({
    element: viewer.element,
    moveHandler: (ev) => {
      const pos = (ev as unknown as { position?: OpenSeadragon.Point }).position;
      if (!pos) return;
      const vpPt = viewer.viewport.pointFromPixel(pos);
      const px = vpPt.x * meta.width;
      const py = vpPt.y * meta.width;
      if (px < 0 || py < 0 || px > meta.width || py > meta.height) return;

      const qx = meta.bounds.min_qx + Math.floor(px / meta.bounds.quadrant_px);
      const qy = meta.bounds.min_qy + Math.floor(py / meta.bounds.quadrant_px);
      const utm = pixelToUtm(meta, px, py);
      hudQuad.textContent = `q=(${qx}, ${qy})`;
      hudPx.textContent = `px=(${Math.floor(px)}, ${Math.floor(py)})`;
      hudUtm.textContent = `UTM ${Math.round(utm.e)}E, ${Math.round(utm.n)}N`;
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
    else if (e.key.toLowerCase() === 'n') toggleCrisp();
    else if (e.key.toLowerCase() === 'l') toggleDrawer();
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
