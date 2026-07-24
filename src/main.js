// SafeBench — MuJoCo NED3 pick-and-place, fully client-side (WASM + Three.js).
// Loads the real MJCF, renders geoms with Three.js, and drives the safety controller.
import loadMujoco from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Controller, ActNet } from './control.js';

const GRIP_OPEN = 0.0112;
THREE.Object3D.DEFAULT_UP = new THREE.Vector3(0, 0, 1); // MuJoCo is Z-up

const boot = document.getElementById('boot');
const statusEl = document.getElementById('status');
const setStatus = (t) => { if (statusEl) statusEl.textContent = t; };

const G = { PLANE: 0, HFIELD: 1, SPHERE: 2, CAPSULE: 3, ELLIPSOID: 4, CYLINDER: 5, BOX: 6, MESH: 7 };

// object shapes (pick_env._SHAPES): [mjtGeom, half-size[3], rest z]
const SHAPES = [
  { type: G.CYLINDER, size: [0.015, 0.010, 0], rest: 0.010, rgba: [0.85, 0.32, 0.20, 1] },
  { type: G.BOX, size: [0.014, 0.014, 0.014], rest: 0.014, rgba: [0.30, 0.55, 0.85, 1] },
  { type: G.BOX, size: [0.012, 0.016, 0.012], rest: 0.012, rgba: [0.45, 0.75, 0.35, 1] },
  { type: G.BOX, size: [0.013, 0.013, 0.020], rest: 0.020, rgba: [0.80, 0.65, 0.20, 1] },
  { type: G.SPHERE, size: [0.014, 0, 0], rest: 0.014, rgba: [0.70, 0.40, 0.75, 1] },
];

function toArr(v) {
  if (v == null) return [];
  if (typeof v.length === 'number') return v;
  if (typeof v.size === 'function' && typeof v.get === 'function') {
    const n = v.size(), o = new Array(n); for (let i = 0; i < n; i++) o[i] = v.get(i); return o;
  }
  return v;
}
function mjQuat(arr, i) {
  return new THREE.Quaternion(arr[i * 4 + 1], arr[i * 4 + 2], arr[i * 4 + 3], arr[i * 4 + 0]);
}
// primitive geometry for a geom type/size (shared by initial build + shape swap)
function primGeometry(t, sx, sy, sz) {
  if (t === G.SPHERE) return { geo: new THREE.SphereGeometry(sx, 24, 16), axisFix: false };
  if (t === G.BOX) return { geo: new THREE.BoxGeometry(2 * sx, 2 * sy, 2 * sz), axisFix: false };
  if (t === G.CYLINDER) return { geo: new THREE.CylinderGeometry(sx, sx, 2 * sy, 24), axisFix: true };
  if (t === G.CAPSULE) return { geo: new THREE.CapsuleGeometry(sx, 2 * sy, 6, 16), axisFix: true };
  if (t === G.ELLIPSOID) { const g = new THREE.SphereGeometry(1, 24, 16); g.scale(sx, sy, sz); return { geo: g, axisFix: false }; }
  if (t === G.PLANE) return { geo: new THREE.PlaneGeometry(sx > 0 ? 2 * sx : 4, sy > 0 ? 2 * sy : 4), axisFix: false };
  return { geo: null, axisFix: false };
}

async function main() {
  const mujoco = await loadMujoco({ locateFile: (p) => (p.endsWith('.wasm') ? wasmUrl : p) });
  const FS = mujoco.FS;

  const BASE = import.meta.env.BASE_URL || '/';
  FS.mkdir('/w'); FS.mkdir('/w/meshes');
  const fetchBuf = async (u) => new Uint8Array(await (await fetch(u)).arrayBuffer());
  const fetchTxt = async (u) => await (await fetch(u)).text();
  FS.writeFile('/w/scene.xml', await fetchTxt(BASE + 'model/scene.xml'));
  const nedXml = await fetchTxt(BASE + 'model/ned3pro.xml');
  FS.writeFile('/w/ned3pro.xml', nedXml);
  const stlNames = Array.from(nedXml.matchAll(/file="([^"]+\.STL)"/gi)).map((m) => m[1]);
  for (const name of [...new Set(stlNames)]) {
    try { FS.writeFile('/w/meshes/' + name, await fetchBuf(BASE + 'model/meshes/' + name)); } catch (e) { /* skip */ }
  }

  const model = mujoco.MjModel.from_xml_path('/w/scene.xml');
  const data = new mujoco.MjData(model);
  mujoco.mj_forward(model, data);

  // ---- Three.js scene (sized to the #app hero container) ----
  const app = document.getElementById('app');
  const W = () => app.clientWidth, H = () => app.clientHeight || innerHeight;
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(W(), H());
  renderer.shadowMap.enabled = true;
  app.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x16171c);
  // front view: screen-right = +y, so the object (−y) sits on the LEFT and the
  // target (+y) on the RIGHT, with the obstacle dead centre between them.
  const CAM0 = [1.32, -0.20, 0.78], TGT0 = [0.26, 0, 0.10];
  const camera = new THREE.PerspectiveCamera(45, W() / H(), 0.01, 100);
  camera.position.set(...CAM0);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(...TGT0); controls.update();

  scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 1.1));
  const dir = new THREE.DirectionalLight(0xffffff, 1.6);
  dir.position.set(0.6, -0.5, 1.2); dir.castShadow = true;
  dir.shadow.mapSize.set(1024, 1024); dir.shadow.camera.near = 0.1; dir.shadow.camera.far = 5;
  scene.add(dir);
  const grid = new THREE.GridHelper(2, 40, 0x334155, 0x232a33);
  grid.rotation.x = Math.PI / 2; scene.add(grid);

  const geom_type = toArr(model.geom_type), geom_bodyid = toArr(model.geom_bodyid);
  const geom_dataid = toArr(model.geom_dataid), geom_size = toArr(model.geom_size);
  const geom_pos = toArr(model.geom_pos), geom_quat = toArr(model.geom_quat);
  const geom_rgba = toArr(model.geom_rgba), geom_matid = toArr(model.geom_matid);
  const mat_rgba = toArr(model.mat_rgba);
  const mesh_vert = toArr(model.mesh_vert), mesh_vertadr = toArr(model.mesh_vertadr), mesh_vertnum = toArr(model.mesh_vertnum);
  const mesh_face = toArr(model.mesh_face), mesh_faceadr = toArr(model.mesh_faceadr), mesh_facenum = toArr(model.mesh_facenum);

  const bodyGroups = [];
  for (let b = 0; b < model.nbody; b++) { const g = new THREE.Group(); scene.add(g); bodyGroups.push(g); }

  function geomColor(g) {
    let r = geom_rgba[g * 4], gr = geom_rgba[g * 4 + 1], bl = geom_rgba[g * 4 + 2], a = geom_rgba[g * 4 + 3];
    const mid = geom_matid[g];
    if (a === 0 && mid >= 0) { r = mat_rgba[mid * 4]; gr = mat_rgba[mid * 4 + 1]; bl = mat_rgba[mid * 4 + 2]; a = mat_rgba[mid * 4 + 3]; }
    if (a === 0 && geom_rgba[g * 4 + 3] === 0 && mid < 0) { r = gr = bl = 0.6; a = 1; }
    return { color: new THREE.Color(r, gr, bl), opacity: a === 0 ? 1 : a };
  }
  function meshGeometry(dataid) {
    const va = mesh_vertadr[dataid], vn = mesh_vertnum[dataid], fa = mesh_faceadr[dataid], fn = mesh_facenum[dataid];
    const pos = new Float32Array(vn * 3); for (let i = 0; i < vn * 3; i++) pos[i] = mesh_vert[va * 3 + i];
    const idx = new Uint32Array(fn * 3); for (let i = 0; i < fn * 3; i++) idx[i] = mesh_face[fa * 3 + i];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setIndex(new THREE.BufferAttribute(idx, 1)); geo.computeVertexNormals(); return geo;
  }

  const geomMeshes = {};
  for (let g = 0; g < model.ngeom; g++) {
    const t = geom_type[g], sx = geom_size[g * 3], sy = geom_size[g * 3 + 1], sz = geom_size[g * 3 + 2];
    let geo, axisFix = false;
    if (t === G.MESH) { const d = geom_dataid[g]; geo = d >= 0 ? meshGeometry(d) : null; }
    else { const r = primGeometry(t, sx, sy, sz); geo = r.geo; axisFix = r.axisFix; }
    if (!geo) continue;
    if (axisFix) geo.rotateX(Math.PI / 2);
    const { color, opacity } = geomColor(g);
    const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.75, metalness: 0.1, transparent: opacity < 1, opacity, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = t !== G.PLANE; mesh.receiveShadow = true;
    mesh.position.set(geom_pos[g * 3], geom_pos[g * 3 + 1], geom_pos[g * 3 + 2]);
    mesh.quaternion.copy(mjQuat(geom_quat, g));
    bodyGroups[geom_bodyid[g]].add(mesh); geomMeshes[g] = mesh;
  }

  function syncBodies() {
    const xpos = toArr(data.xpos), xquat = toArr(data.xquat);
    for (let b = 0; b < model.nbody; b++) {
      bodyGroups[b].position.set(xpos[b * 3], xpos[b * 3 + 1], xpos[b * 3 + 2]);
      bodyGroups[b].quaternion.copy(mjQuat(xquat, b));
    }
  }

  // ---- controller ----
  const ctrl = new Controller(mujoco, model, data);
  const cylGeom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM.value, 'cylinder_geom');
  const HOME = [0.00273, -0.41776, -0.60852, 0.0, -0.54452, 0.00273];
  // PlaceTask layout: object on one side, target on the opposite side, obstacle
  // in the middle (x∈[0.23,0.31], |y|∈[0.15,0.18]) — the distribution ACT was trained on.
  const OBJ_START = [0.27, -0.165];
  let objRest = 0.010;
  function resetSim() {
    mujoco.mj_resetData(model, data);
    for (let i = 0; i < 6; i++) { data.qpos[ctrl.armQ[i]] = HOME[i]; data.ctrl[i] = HOME[i]; }
    data.qpos[ctrl.gripQ] = GRIP_OPEN; data.ctrl[6] = GRIP_OPEN;
    // object on the LEFT, seated on the table at its shape's rest height
    data.qpos[ctrl.cylJ] = OBJ_START[0]; data.qpos[ctrl.cylJ + 1] = OBJ_START[1];
    data.qpos[ctrl.cylJ + 2] = objRest;
    data.qpos[ctrl.cylJ + 3] = 1; data.qpos[ctrl.cylJ + 4] = 0;
    data.qpos[ctrl.cylJ + 5] = 0; data.qpos[ctrl.cylJ + 6] = 0;
    mujoco.mj_forward(model, data);
    ctrl.reset(); syncBodies();
  }

  // object-shape swap: rewrite the object geom + rebuild its Three mesh
  function setShape(idx) {
    const sh = SHAPES[idx]; const gt = model.geom_type, gs = model.geom_size, gr = model.geom_rgba;
    gt[cylGeom] = sh.type;
    gs[cylGeom * 3] = sh.size[0]; gs[cylGeom * 3 + 1] = sh.size[1]; gs[cylGeom * 3 + 2] = sh.size[2];
    gr[cylGeom * 4] = sh.rgba[0]; gr[cylGeom * 4 + 1] = sh.rgba[1]; gr[cylGeom * 4 + 2] = sh.rgba[2]; gr[cylGeom * 4 + 3] = sh.rgba[3];
    objRest = sh.rest;
    const old = geomMeshes[cylGeom];
    const { geo, axisFix } = primGeometry(sh.type, sh.size[0], sh.size[1], sh.size[2]);
    if (axisFix) geo.rotateX(Math.PI / 2);
    old.geometry.dispose(); old.geometry = geo;
    old.material.color.setRGB(sh.rgba[0], sh.rgba[1], sh.rgba[2]);
    resetSim();
  }

  resetSim();

  // markers
  const targetMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.004, 24),
    new THREE.MeshStandardMaterial({ color: 0x33cc55, transparent: true, opacity: 0.65 }));
  targetMesh.rotation.x = Math.PI / 2;
  targetMesh.position.set(ctrl.place[0], ctrl.place[1], ctrl.cylZ0 - 0.008); scene.add(targetMesh);

  const obsMesh = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16),
    new THREE.MeshStandardMaterial({ color: 0xea3d2f, transparent: true, opacity: 0.4 }));
  scene.add(obsMesh);
  // obstacle defaults to the MIDDLE of the carry line (between object and target)
  const obstacle = { x: 0.27, y: 0.0, r: 0.11, on: false };
  function syncObstacle() {
    obsMesh.visible = obstacle.on;
    obsMesh.scale.setScalar(obstacle.r);
    obsMesh.position.set(obstacle.x, obstacle.y, ctrl.obsZ);
    ctrl.obsR = obstacle.r;
    ctrl.setObstacle(obstacle.on ? [obstacle.x, obstacle.y] : null);
  }

  boot.style.display = 'none';
  document.getElementById('panel').style.display = 'block';

  const onResize = () => { camera.aspect = W() / H(); camera.updateProjectionMatrix(); renderer.setSize(W(), H()); };
  addEventListener('resize', onResize);
  if (window.ResizeObserver) new ResizeObserver(onResize).observe(app);

  // ---- UI wiring ----
  let running = false, substeps = 15;
  const decisionColor = (d) => /reroute/i.test(d) ? '#e0a52f' : /stop/i.test(d) ? '#ea3d2f'
    : /placed/i.test(d) ? '#33cc55' : '#8fd0b8';
  const $ = (id) => document.getElementById(id);
  const setV = (id, v) => { const e = $(id); if (e) e.textContent = v; };

  function initControls() {
    $('obsX').value = obstacle.x; $('obsY').value = obstacle.y; $('obsR').value = obstacle.r; $('speed').value = substeps;
    setV('oxv', obstacle.x.toFixed(2)); setV('oyv', obstacle.y.toFixed(2)); setV('orv', obstacle.r.toFixed(2)); setV('spdv', String(substeps));
  }
  initControls(); syncObstacle();

  $('btnStart').onclick = () => { resetSim(); running = true; };
  $('btnReset').onclick = () => { running = false; resetSim(); setStatus('reset — press Pick & place'); statusEl.style.color = '#8fd0b8'; };
  $('btnDrop').onclick = () => { obstacle.on = !obstacle.on; syncObstacle(); };
  $('obsX').oninput = (e) => { obstacle.x = parseFloat(e.target.value); setV('oxv', obstacle.x.toFixed(2)); syncObstacle(); };
  $('obsY').oninput = (e) => { obstacle.y = parseFloat(e.target.value); setV('oyv', obstacle.y.toFixed(2)); syncObstacle(); };
  $('obsR').oninput = (e) => { obstacle.r = parseFloat(e.target.value); setV('orv', obstacle.r.toFixed(2)); syncObstacle(); };
  $('shape').onchange = (e) => { running = false; setShape(parseInt(e.target.value, 10)); syncObstacle(); setStatus('object changed — press Pick & place'); statusEl.style.color = '#8fd0b8'; };
  $('policy').onchange = (e) => {
    running = false; ctrl.setMode(e.target.value); resetSim();
    setStatus(`${e.target.value === 'act' ? 'ACT (learned)' : 'planner'} selected — press Pick & place`);
    statusEl.style.color = '#8fd0b8';
  };

  // load the trained ACT checkpoint (plain MLP weights) in the background
  (async () => {
    const sel = $('policy'); const opt = sel && sel.querySelector('option[value="act"]');
    try {
      const meta = await (await fetch(BASE + 'act_place.json')).json();
      const buf = await (await fetch(BASE + 'act_place.bin')).arrayBuffer();
      ctrl.attachAct(new ActNet(buf, meta));
      if (opt) { opt.disabled = false; opt.textContent = `ACT (learned, k=${meta.k})`; }
    } catch (e) {
      console.warn('ACT weights unavailable:', e);
      if (opt) opt.textContent = 'ACT (unavailable)';
    }
  })();
  $('speed').oninput = (e) => { substeps = parseInt(e.target.value, 10); setV('spdv', String(substeps)); };
  $('btnRotL').onclick = () => ctrl && orbitCam(-25);
  $('btnRotR').onclick = () => orbitCam(25);
  $('btnCam').onclick = () => { camera.position.set(...CAM0); controls.target.set(...TGT0); controls.update(); };
  function orbitCam(deg) {
    const a = deg * Math.PI / 180, t = controls.target;
    const dx = camera.position.x - t.x, dy = camera.position.y - t.y;
    camera.position.x = t.x + dx * Math.cos(a) - dy * Math.sin(a);
    camera.position.y = t.y + dx * Math.sin(a) + dy * Math.cos(a);
    controls.update();
  }

  function animate() {
    requestAnimationFrame(animate);
    if (running) {
      try {
        ctrl.step();
        for (let k = 0; k < substeps; k++) mujoco.mj_step(model, data);
        syncBodies();
      } catch (e) { console.error(e); running = false; setStatus('error: ' + e.message); }
      setStatus(`${ctrl.phase} — ${ctrl.decision}`);
      statusEl.style.color = decisionColor(ctrl.decision);
    }
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
  window.SB = { mujoco, model, data, ctrl, syncBodies, setShape };
}

main().catch((e) => { console.error(e); boot.textContent = 'error: ' + (e.message || e); });
