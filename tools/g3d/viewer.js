import * as THREE from 'three';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { TilesRenderer } from '3d-tiles-renderer';
import {
  GoogleCloudAuthPlugin,
  ReorientationPlugin,
  GLTFExtensionsPlugin,
} from '3d-tiles-renderer/plugins';

// Exact Munich Pixel origin (Marienplatz EPSG:25832 -> WGS84)
const ORIGIN_LAT_RAD = (48.13715430 * Math.PI) / 180;
const ORIGIN_LON_RAD = (11.57548996 * Math.PI) / 180;
// DHHN2016 515.0m + ~46.5m Munich WGS84 geoid undulation = 561.5m ellipsoidal height
const ORIGIN_HEIGHT_M = 561.5;
// UTM 32N grid convergence at Marienplatz (+1.9187 deg): aligns local frame with our Rust UTM grid
const UTM_CONVERGENCE_RAD = (1.918657 * Math.PI) / 180;

const ELEV_RAD = (30.0 * Math.PI) / 180;
const CAM_DIST = 18000;

let renderer = null;
let scene = null;
let camera = null;
let tiles = null;
let apiErrors = [];

window.__g3dErrors = apiErrors;

window.initViewer = function initViewer(apiKey, canvasSize = 1024, dpr = 2) {
  renderer = new THREE.WebGLRenderer({
    antialias: true,
    preserveDrawingBuffer: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(dpr);
  renderer.setSize(canvasSize, canvasSize);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  document.body.style.margin = '0';
  document.body.style.overflow = 'hidden';
  document.body.style.background = '#c8c4b8';
  document.body.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0xc8c4b8);
  scene.add(new THREE.AmbientLight(0xffffff, 1.0));

  // Single fixed North-up 30-deg orthographic camera in ReorientationPlugin's local frame
  // (+X = West, +Y = Up, +Z = North => right = East = (-1, 0, 0), up = (0, cos 30, sin 30))
  camera = new THREE.OrthographicCamera(-160, 160, 160, -160, 100, 45000);
  camera.position.set(0, CAM_DIST * Math.sin(ELEV_RAD), -CAM_DIST * Math.cos(ELEV_RAD));
  camera.up.set(0, Math.cos(ELEV_RAD), Math.sin(ELEV_RAD));
  camera.lookAt(0, 0, 0);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);

  const dracoLoader = new DRACOLoader();
  dracoLoader.setDecoderPath('/draco/');

  tiles = new TilesRenderer();
  tiles.errorTarget = 1;
  tiles.maxDepth = 40;
  tiles.loadSiblings = true;
  tiles.lruCache.minSize = 400;
  tiles.lruCache.maxSize = 600;
  tiles.registerPlugin(
    new GoogleCloudAuthPlugin({
      apiToken: apiKey,
      autoRefreshToken: true,
    })
  );
  tiles.registerPlugin(
    new GLTFExtensionsPlugin({
      dracoLoader,
    })
  );
  tiles.registerPlugin(
    new ReorientationPlugin({
      lat: ORIGIN_LAT_RAD,
      lon: ORIGIN_LON_RAD,
      height: ORIGIN_HEIGHT_M,
      azimuth: UTM_CONVERGENCE_RAD,
    })
  );

  tiles.addEventListener('load-error', (ev) => {
    apiErrors.push(String(ev?.error?.message || ev?.error || 'tile load error'));
  });

  tiles.setCamera(camera);
  tiles.setResolutionFromRenderer(camera, renderer);
  scene.add(tiles.group);

  window.__g3dReady = true;
};

window.setScreenRect = function setScreenRect(minU, maxU, minV, maxV) {
  camera.left = minU;
  camera.right = maxU;
  camera.top = maxV;
  camera.bottom = minV;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
  tiles.setCamera(camera);
  tiles.setResolutionFromRenderer(camera, renderer);
};

window.stepAndStatus = function stepAndStatus() {
  camera.updateMatrixWorld(true);
  tiles.update();
  renderer.render(scene, camera);
  const st = tiles.stats || {};
  const queued = st.queued ?? 0;
  const downloading = st.downloading ?? 0;
  const parsing = st.parsing ?? 0;
  const loaded = st.loaded ?? 0;
  const prog = typeof tiles.loadProgress === 'number' ? tiles.loadProgress : 0;
  const hasRoot = Boolean(tiles.root);
  const visible = tiles.visibleTiles ? tiles.visibleTiles.size : 0;
  return {
    hasRoot,
    loadProgress: prog,
    queued,
    downloading,
    parsing,
    loaded,
    visibleTiles: visible,
    errors: apiErrors.slice(0, 5),
  };
};

window.renderAndExportPngBase64 = function renderAndExportPngBase64() {
  camera.updateMatrixWorld(true);
  tiles.update();
  renderer.render(scene, camera);
  const dataUrl = renderer.domElement.toDataURL('image/png');
  return dataUrl.slice('data:image/png;base64,'.length);
};
