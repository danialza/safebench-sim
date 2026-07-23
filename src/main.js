// SafeBench — MuJoCo NED3 pick-and-place running fully client-side (WASM + Three.js).
// M1: load our real MJCF into the official @mujoco/mujoco WASM engine, build a Three.js
// scene from the model's geoms, and render. Physics + policy layer added on top of this.
import loadMujoco from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Controller } from './control.js';

const GRIP_OPEN = 0.0112;

THREE.Object3D.DEFAULT_UP = new THREE.Vector3(0, 0, 1); // MuJoCo is Z-up

const boot = document.getElementById('boot');
const statusEl = document.getElementById('status');
const setStatus = (t) => { if (statusEl) statusEl.textContent = t; };

// mjtGeom enum
const G = { PLANE: 0, HFIELD: 1, SPHERE: 2, CAPSULE: 3, ELLIPSOID: 4, CYLINDER: 5, BOX: 6, MESH: 7 };

// Coerce an embind array/vector to something indexable with .length.
function toArr(v) {
  if (v == null) return [];
  if (typeof v.length === 'number') return v;
  if (typeof v.size === 'function' && typeof v.get === 'function') {
    const n = v.size(), o = new Array(n);
    for (let i = 0; i < n; i++) o[i] = v.get(i);
    return o;
  }
  return v;
}

// MuJoCo quat (w,x,y,z) -> THREE quaternion (x,y,z,w)
function mjQuat(arr, i) {
  return new THREE.Quaternion(arr[i * 4 + 1], arr[i * 4 + 2], arr[i * 4 + 3], arr[i * 4 + 0]);
}

async function main() {
  const mujoco = await loadMujoco({ locateFile: (p) => (p.endsWith('.wasm') ? wasmUrl : p) });
  const FS = mujoco.FS;

  // ---- write the multi-file model into the WASM virtual filesystem ----
  const BASE = import.meta.env.BASE_URL || '/';   // works at any deploy path
  FS.mkdir('/w'); FS.mkdir('/w/meshes');
  const fetchBuf = async (u) => new Uint8Array(await (await fetch(u)).arrayBuffer());
  const fetchTxt = async (u) => await (await fetch(u)).text();
  FS.writeFile('/w/scene.xml', await fetchTxt(BASE + 'model/scene.xml'));
  const nedXml = await fetchTxt(BASE + 'model/ned3pro.xml');
  FS.writeFile('/w/ned3pro.xml', nedXml);
  // Fetch every STL the model references.
  const stlNames = Array.from(nedXml.matchAll(/file="([^"]+\.STL)"/gi)).map(m => m[1]);
  for (const name of [...new Set(stlNames)]) {
    try { FS.writeFile('/w/meshes/' + name, await fetchBuf(BASE + 'model/meshes/' + name)); } catch (e) { /* skip */ }
  }

  const model = mujoco.MjModel.from_xml_path('/w/scene.xml');
  const data = new mujoco.MjData(model);
  mujoco.mj_forward(model, data);
  setStatus(`loaded: ${model.nbody} bodies, ${model.ngeom} geoms`);

  // ---- Three.js scene ----
  const app = document.getElementById('app');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.shadowMap.enabled = true;
  app.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1e1f26);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.01, 100);
  camera.position.set(0.75, -0.75, 0.62);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0.12, 0, 0.18);
  controls.update();

  scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 1.1));
  const dir = new THREE.DirectionalLight(0xffffff, 1.6);
  dir.position.set(0.6, -0.5, 1.2); dir.castShadow = true;
  dir.shadow.mapSize.set(1024, 1024); dir.shadow.camera.near = 0.1; dir.shadow.camera.far = 5;
  scene.add(dir);
  const grid = new THREE.GridHelper(2, 40, 0x334155, 0x263040);
  grid.rotation.x = Math.PI / 2; // grid to XY plane (Z-up)
  scene.add(grid);

  // ---- build geometry from the MuJoCo model ----
  const geom_type = toArr(model.geom_type);
  const geom_bodyid = toArr(model.geom_bodyid);
  const geom_dataid = toArr(model.geom_dataid);
  const geom_size = toArr(model.geom_size);
  const geom_pos = toArr(model.geom_pos);
  const geom_quat = toArr(model.geom_quat);
  const geom_rgba = toArr(model.geom_rgba);
  const geom_matid = toArr(model.geom_matid);
  const mat_rgba = toArr(model.mat_rgba);
  const mesh_vert = toArr(model.mesh_vert);
  const mesh_vertadr = toArr(model.mesh_vertadr);
  const mesh_vertnum = toArr(model.mesh_vertnum);
  const mesh_face = toArr(model.mesh_face);
  const mesh_faceadr = toArr(model.mesh_faceadr);
  const mesh_facenum = toArr(model.mesh_facenum);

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
    const va = mesh_vertadr[dataid], vn = mesh_vertnum[dataid];
    const fa = mesh_faceadr[dataid], fn = mesh_facenum[dataid];
    const pos = new Float32Array(vn * 3);
    for (let i = 0; i < vn * 3; i++) pos[i] = mesh_vert[va * 3 + i];
    const idx = new Uint32Array(fn * 3);
    for (let i = 0; i < fn * 3; i++) idx[i] = mesh_face[fa * 3 + i];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setIndex(new THREE.BufferAttribute(idx, 1));
    geo.computeVertexNormals();
    return geo;
  }

  let nRendered = 0;
  for (let g = 0; g < model.ngeom; g++) {
    const t = geom_type[g];
    const sx = geom_size[g * 3], sy = geom_size[g * 3 + 1], sz = geom_size[g * 3 + 2];
    let geo = null, axisFix = false;
    if (t === G.SPHERE) geo = new THREE.SphereGeometry(sx, 24, 16);
    else if (t === G.BOX) geo = new THREE.BoxGeometry(2 * sx, 2 * sy, 2 * sz);
    else if (t === G.CYLINDER) { geo = new THREE.CylinderGeometry(sx, sx, 2 * sy, 24); axisFix = true; }
    else if (t === G.CAPSULE) { geo = new THREE.CapsuleGeometry(sx, 2 * sy, 6, 16); axisFix = true; }
    else if (t === G.ELLIPSOID) { geo = new THREE.SphereGeometry(1, 24, 16); geo.scale(sx, sy, sz); }
    else if (t === G.PLANE) { const s = sx > 0 ? 2 * sx : 4; geo = new THREE.PlaneGeometry(s, sy > 0 ? 2 * sy : 4); }
    else if (t === G.MESH) { const d = geom_dataid[g]; if (d >= 0) geo = meshGeometry(d); }
    if (!geo) continue;
    if (axisFix) geo.rotateX(Math.PI / 2); // MuJoCo cyl/capsule axis = local Z; THREE = Y

    const { color, opacity } = geomColor(g);
    const mat = new THREE.MeshStandardMaterial({
      color, roughness: 0.75, metalness: 0.1,
      transparent: opacity < 1, opacity, side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = t !== G.PLANE; mesh.receiveShadow = true;
    mesh.position.set(geom_pos[g * 3], geom_pos[g * 3 + 1], geom_pos[g * 3 + 2]);
    mesh.quaternion.copy(mjQuat(geom_quat, g));
    mesh.userData.geomId = g;
    bodyGroups[geom_bodyid[g]].add(mesh);
    nRendered++;
  }
  setStatus(`rendered ${nRendered} geoms`);

  // place body groups at their current world transforms
  function syncBodies() {
    const xpos = toArr(data.xpos), xquat = toArr(data.xquat);
    for (let b = 0; b < model.nbody; b++) {
      bodyGroups[b].position.set(xpos[b * 3], xpos[b * 3 + 1], xpos[b * 3 + 2]);
      bodyGroups[b].quaternion.copy(mjQuat(xquat, b));
    }
  }
  syncBodies();

  // ---- live controller (Jacobian servo + carry + obstacle deflection) ----
  const ctrl = new Controller(mujoco, model, data);
  const HOME = [0.00273, -0.41776, -0.60852, 0.0, -0.54452, 0.00273];
  function resetSim() {
    mujoco.mj_resetData(model, data);
    for (let i = 0; i < 6; i++) { data.qpos[ctrl.armQ[i]] = HOME[i]; data.ctrl[i] = HOME[i]; }
    data.qpos[ctrl.gripQ] = GRIP_OPEN; data.ctrl[6] = GRIP_OPEN;
    mujoco.mj_forward(model, data);
    ctrl.reset(); syncBodies();
  }
  resetSim();

  // drop-target marker (green) + live obstacle marker (red)
  const targetMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.004, 24),
    new THREE.MeshStandardMaterial({ color: 0x33cc55, transparent: true, opacity: 0.6 }));
  targetMesh.rotation.x = Math.PI / 2;
  targetMesh.position.set(ctrl.place[0], ctrl.place[1], ctrl.cylZ0 - 0.008);
  scene.add(targetMesh);

  const obsMesh = new THREE.Mesh(new THREE.SphereGeometry(ctrl.obsR, 24, 16),
    new THREE.MeshStandardMaterial({ color: 0xea3d2f, transparent: true, opacity: 0.42 }));
  scene.add(obsMesh);
  let obstacle = { x: 0.20, y: 0.0, on: false };
  function syncObstacle() {
    obsMesh.visible = obstacle.on;
    obsMesh.position.set(obstacle.x, obstacle.y, ctrl.cylZ0 + 0.12);
    ctrl.setObstacle(obstacle.on ? [obstacle.x, obstacle.y] : null);
  }
  syncObstacle();

  boot.style.display = 'none';
  document.getElementById('panel').style.display = 'block';

  addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  });

  let running = false, substeps = 15;
  const decisionColor = { rerouted: '#e0a52f', stopped: '#ea3d2f', 'placed ✓': '#33cc55' };
  function animate() {
    requestAnimationFrame(animate);
    if (running) {
      try {
        ctrl.step();
        for (let k = 0; k < substeps; k++) mujoco.mj_step(model, data);
        syncBodies();
      } catch (e) { console.error(e); running = false; setStatus('error: ' + e.message); }
      const c = decisionColor[ctrl.decision] || '#8fd0b8';
      setStatus(`${ctrl.phase} — ${ctrl.decision}`);
      statusEl.style.color = c;
    }
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
  window.SB = { mujoco, model, data, ctrl, syncBodies };

  document.getElementById('btnReset').onclick = () => { running = false; resetSim(); setStatus('reset — press Pick & place'); statusEl.style.color = '#8fd0b8'; };
  document.getElementById('btnStart').onclick = () => { resetSim(); running = true; };
  document.getElementById('btnDrop').onclick = () => { obstacle.on = !obstacle.on; syncObstacle(); };
  document.getElementById('obsY').oninput = (e) => { obstacle.y = parseFloat(e.target.value); syncObstacle(); };
}

main().catch((e) => {
  console.error(e);
  boot.textContent = 'error: ' + (e.message || e);
});
