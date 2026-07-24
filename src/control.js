// Live pick-and-place controller, ported from the Python safety stack
// (ScriptedPolicy Jacobian servo + PlannerScripted carry + CMDP tangential
// deflection + pick_env grasp latch). One damped-least-squares step per frame on
// the live MuJoCo state — exactly what ScriptedPolicy does — so no iterative IK or
// scratch model is needed. The obstacle is handled live: the tool slides tangent to
// the safety bubble (route) or freezes if the drop column is blocked (stop).

// pick_env constants
const GRIP_OPEN = 0.0112, GRIP_CLOSE = -0.0103;
const ARM_DELTA = 0.04;
// servo gains (ScriptedPolicy)
const GAIN = 0.6, DAMP = 0.08, ROT_W = 0.4;

// small linear algebra on plain arrays
function solve6(A, b) {          // solve A x = b, A is 6x6 (array of rows), b len 6
  const n = 6, M = A.map((r, i) => r.slice().concat(b[i]));
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const piv = M[c][c] || 1e-12;
    for (let r = 0; r < n; r++) if (r !== c) {
      const f = M[r][c] / piv;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / (r[i] || 1e-12));
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (v) => Math.hypot(...v);

// ---------------------------------------------------------------------------
// ACT (action-chunking transformer) — the trained checkpoint is a plain MLP
// 38 -> w -> w -> k*7 (tanh), so it runs directly here: three matmuls plus the
// same temporal ensembling as the Python ACTPolicy.
// ---------------------------------------------------------------------------
export class ActNet {
  constructor(buffer, meta) {
    const f = new Float32Array(buffer);
    const k = this.k = meta.k, w = meta.w, O = meta.obs, A = meta.act;
    this.A = A;
    let p = 0; const take = (n) => { const s = f.subarray(p, p + n); p += n; return s; };
    this.mean = take(O); this.std = take(O);
    this.W0 = take(w * O); this.b0 = take(w);
    this.W1 = take(w * w); this.b1 = take(w);
    this.W2 = take(k * A * w); this.b2 = take(k * A);
    this.w = w; this.O = O;
    this.h0 = new Float32Array(w); this.h1 = new Float32Array(w); this.out = new Float32Array(k * A);
    this.m = 0.05; this.reset();
  }
  reset() { this.t = 0; this.history = []; }
  _dense(W, b, x, n, inN, y, act) {
    for (let o = 0; o < n; o++) {
      let s = b[o]; const base = o * inN;
      for (let i = 0; i < inN; i++) s += W[base + i] * x[i];
      y[o] = act === 'relu' ? (s > 0 ? s : 0) : (act === 'tanh' ? Math.tanh(s) : s);
    }
    return y;
  }
  forward(obs) {
    const x = new Float32Array(this.O);
    for (let i = 0; i < this.O; i++) x[i] = (obs[i] - this.mean[i]) / this.std[i];
    this._dense(this.W0, this.b0, x, this.w, this.O, this.h0, 'relu');
    this._dense(this.W1, this.b1, this.h0, this.w, this.w, this.h1, 'relu');
    this._dense(this.W2, this.b2, this.h1, this.k * this.A, this.w, this.out, 'tanh');
    return this.out;
  }
  // temporal ensembling: exp-weighted average of all overlapping chunk predictions
  act(obs) {
    const chunk = Float32Array.from(this.forward(obs));
    this.history.push([this.t, chunk]);
    this.history = this.history.filter(([s]) => this.t - s < this.k);
    const a = new Float32Array(this.A); let wsum = 0;
    for (const [s, c] of this.history) {
      const j = this.t - s; if (j < 0 || j >= this.k) continue;
      const wj = Math.exp(-this.m * j); wsum += wj;
      for (let i = 0; i < this.A; i++) a[i] += c[j * this.A + i] * wj;
    }
    for (let i = 0; i < this.A; i++) a[i] /= (wsum || 1);
    a[6] = a[6] >= 0 ? 1 : -1;
    this.t++;
    return a;
  }
}

export class Controller {
  constructor(mj, model, data) {
    this.mj = mj; this.model = model; this.data = data;
    const id = (t, n) => mj.mj_name2id(model, mj.mjtObj[t].value, n);
    const qadr = toArr(model.jnt_qposadr), dadr = toArr(model.jnt_dofadr);
    const jr = toArr(model.jnt_range);
    this.armJ = [1, 2, 3, 4, 5, 6].map((i) => id('mjOBJ_JOINT', `joint_${i}`));
    this.armQ = this.armJ.map((j) => qadr[j]);
    this.armV = this.armJ.map((j) => dadr[j]);
    this.armRange = this.armJ.map((j) => [jr[j * 2], jr[j * 2 + 1]]);
    this.gripQ = qadr[id('mjOBJ_JOINT', 'joint_base_to_mors_1')];
    const cj = id('mjOBJ_JOINT', 'cylinder_free');
    this.cylJ = qadr[cj]; this.cylV = dadr[cj];
    this.sid = id('mjOBJ_SITE', 'grasp_site');
    this.bg = id('mjOBJ_BODY', 'base_gripper_1');
    this.cyl = id('mjOBJ_BODY', 'cylinder');
    this.nv = model.nv;
    this.jacp = new mj.DoubleBuffer(3 * this.nv);
    this.jacr = new mj.DoubleBuffer(3 * this.nv);
    this.cylZ0 = toArr(model.body_pos)[this.cyl * 3 + 2];
    this.place = [0.27, 0.165, this.cylZ0];  // drop target (opposite side)
    this.obstacle = null; this.obsR = 0.11;
    this.obsZ = this.cylZ0 + 0.12;           // obstacle centre height (PlaceTask ~0.11–0.14)
    this.mode = 'planner';                    // 'planner' | 'act'
    this.actNet = null;
    this.reset();
  }

  setMode(m) { this.mode = (m === 'act' && this.actNet) ? 'act' : 'planner'; this.reset(); }
  attachAct(net) { this.actNet = net; }

  // 38-dim observation: pick_env._obs (32) + (obstacle-tool) + (place-tool)
  _obs38() {
    const d = this.data;
    const xpos = toArr(d.xpos), xquat = toArr(d.xquat), sxp = toArr(d.site_xpos), xm = toArr(d.xmat);
    const qp = d.qpos, qv = d.qvel;
    const site = [sxp[this.sid * 3], sxp[this.sid * 3 + 1], sxp[this.sid * 3 + 2]];
    const cube = [xpos[this.cyl * 3], xpos[this.cyl * 3 + 1], xpos[this.cyl * 3 + 2]];
    const cq = [xquat[this.cyl * 4], xquat[this.cyl * 4 + 1], xquat[this.cyl * 4 + 2], xquat[this.cyl * 4 + 3]];
    const b = this.bg * 9, fa = [xm[b + 1], xm[b + 4], xm[b + 7]];
    const o = new Float32Array(38); let i = 0;
    for (let j = 0; j < 6; j++) o[i++] = qp[this.armQ[j]];
    for (let j = 0; j < 6; j++) o[i++] = qv[this.armV[j]];
    o[i++] = qp[this.gripQ];
    for (let j = 0; j < 3; j++) o[i++] = site[j];
    for (let j = 0; j < 3; j++) o[i++] = cube[j];
    for (let j = 0; j < 4; j++) o[i++] = cq[j];
    for (let j = 0; j < 3; j++) o[i++] = cube[j] - site[j];   // cube - tool
    for (let j = 0; j < 3; j++) o[i++] = cube[j] - site[j];   // grasp_target - tool (== cube)
    for (let j = 0; j < 3; j++) o[i++] = fa[j];
    if (this.obstacle) {                                      // obstacle - tool
      const ob = [this.obstacle[0], this.obstacle[1], this.obsZ];
      for (let j = 0; j < 3; j++) o[i++] = ob[j] - site[j];
    } else { i += 3; }
    for (let j = 0; j < 3; j++) o[i++] = this.place[j] - site[j];   // place - tool
    return o;
  }

  // ACT branch: net action -> ctrl exactly as Ned3PickEnv.step maps it, run BEHIND
  // the geometric safety layer (how ACT is evaluated in the paper — the learned
  // policy is never trusted with the obstacle guarantee).
  _stepAct() {
    const a = this.actNet.act(this._obs38());
    const tcp = this._tcp();
    const ctrl = this.data.ctrl;
    for (let j = 0; j < 6; j++) {
      const v = ctrl[j] + Math.max(-1, Math.min(1, a[j])) * ARM_DELTA;
      ctrl[j] = Math.max(this.armRange[j][0], Math.min(this.armRange[j][1], v));
    }
    ctrl[6] = GRIP_CLOSE + (a[6] + 1) * 0.5 * (GRIP_OPEN - GRIP_CLOSE);
    this._latchUpdate(a[6] > 0.2);        // secure-grasp latch, driven by the gripper command
    if (this.phase !== 'done') this.phase = 'act';
    // The learned policy carries no obstacle guarantee of its own — in the paper it is
    // always run behind the geometric layer. Report a breach honestly when it happens.
    this.actBreach = false;
    if (this.obstacle && this.latched) {
      const d = Math.hypot(tcp[0] - this.obstacle[0], tcp[1] - this.obstacle[1]);
      if (Math.abs(tcp[2] - this.obsZ) < this.obsR && d < this.obsR) this.actBreach = true;
    }
    const cube = this._cubePos();
    const near = Math.hypot(cube[0] - this.place[0], cube[1] - this.place[1]);
    const delivered = near < 0.07 && cube[2] < this.cylZ0 + 0.05 && !this.latched;
    if (delivered) { this.phase = 'done'; this.decision = 'placed ✓'; return; }
    this.decision = this.actBreach ? 'ACT alone → obstacle breach'
      : (this.latched ? 'ACT carrying' : 'ACT running');
  }

  reset() {
    this.phase = 'hover'; this.closeSteps = 0; this.latched = false;
    this.liftZ = null; this.placeH = null; this.relT = 0; this.decision = 'ready';
    this.pt = 0;
    if (this.actNet) this.actNet.reset();
  }
  _to(phase) { this.phase = phase; this.pt = 0; }
  setObstacle(o) { this.obstacle = o; }
  setPlace(p) { this.place = [p[0], p[1], this.cylZ0]; }

  // live tool state
  _tcp() { return Array.from(toArr(this.data.site_xpos)).slice(this.sid * 3, this.sid * 3 + 3); }
  _fingerAxis() {  // base_gripper +y column of its rotation
    const xm = toArr(this.data.xmat), b = this.bg * 9;
    return [xm[b + 1], xm[b + 4], xm[b + 7]];
  }
  _cubePos() { return Array.from(toArr(this.data.xpos)).slice(this.cyl * 3, this.cyl * 3 + 3); }

  // one DLS servo step: drive the grasp site toward `target`, fingers down.
  _servo(target) {
    const mj = this.mj, d = this.data;
    mj.mj_jacSite(this.model, d, this.jacp, this.jacr, this.sid);
    const Jp = this.jacp.GetView(), Jr = this.jacr.GetView(), nv = this.nv;
    const site = this._tcp(), fa = this._fingerAxis();
    const posErr = [target[0] - site[0], target[1] - site[1], target[2] - site[2]];
    const rotErr = cross(fa, [0, 0, 1]);
    const err = [posErr[0], posErr[1], posErr[2], ROT_W * rotErr[0], ROT_W * rotErr[1], ROT_W * rotErr[2]];
    // J (6x6): rows 0-2 = Jp arm cols, rows 3-5 = ROT_W*Jr arm cols
    const J = [];
    for (let r = 0; r < 3; r++) J.push(this.armV.map((c) => Jp[r * nv + c]));
    for (let r = 0; r < 3; r++) J.push(this.armV.map((c) => ROT_W * Jr[r * nv + c]));
    // A = J Jᵀ + DAMP² I  (6x6);  x = A⁻¹ err;  dq = Jᵀ x
    const A = [];
    for (let i = 0; i < 6; i++) { const row = []; for (let j = 0; j < 6; j++) { let s = 0; for (let k = 0; k < 6; k++) s += J[i][k] * J[j][k]; row.push(s + (i === j ? DAMP * DAMP : 0)); } A.push(row); }
    const x = solve6(A, err);
    const dq = []; for (let c = 0; c < 6; c++) { let s = 0; for (let r = 0; r < 6; r++) s += J[r][c] * x[r]; dq.push(GAIN * s); }
    // apply rate-limited to ctrl (position actuators)
    const ctrl = this.data.ctrl;   // ctrl[0..5] = arm actuators, ctrl[6] = gripper
    for (let i = 0; i < 6; i++) {
      const nv2 = ctrl[i] + Math.max(-ARM_DELTA, Math.min(ARM_DELTA, dq[i]));
      ctrl[i] = Math.max(this.armRange[i][0], Math.min(this.armRange[i][1], nv2));
    }
  }
  _grip(open) { this.data.ctrl[6] = GRIP_CLOSE + (open ? 1 : 0) * (GRIP_OPEN - GRIP_CLOSE); }

  // rigidly carry the cube once grasped (pick_env._update_grasp_latch, simplified)
  _latchUpdate(open) {
    const mj = this.mj, d = this.data;
    const bg = Array.from(toArr(d.xpos)).slice(this.bg * 3, this.bg * 3 + 3);
    const xm = toArr(d.xmat), o = this.bg * 9;
    const R = [[xm[o], xm[o + 1], xm[o + 2]], [xm[o + 3], xm[o + 4], xm[o + 5]], [xm[o + 6], xm[o + 7], xm[o + 8]]];
    if (!this.latched) {
      const cube = this._cubePos();
      if (!open && (cube[2] - this.cylZ0) > 0.012) {
        const dcb = [cube[0] - bg[0], cube[1] - bg[1], cube[2] - bg[2]];
        this.latchOff = [0, 1, 2].map((i) => R[0][i] * dcb[0] + R[1][i] * dcb[1] + R[2][i] * dcb[2]); // Rᵀ d
        this.latched = true;
      }
    } else {
      if (open) { this.latched = false; return; }
      const off = this.latchOff;
      const pos = [0, 1, 2].map((r) => bg[r] + R[r][0] * off[0] + R[r][1] * off[1] + R[r][2] * off[2]);
      const qp = this.data.qpos;
      qp[this.cylJ] = pos[0]; qp[this.cylJ + 1] = pos[1]; qp[this.cylJ + 2] = pos[2];
      const qv = this.data.qvel; for (let i = 0; i < 6; i++) qv[this.cylV + i] = 0;
      mj.mj_forward(this.model, this.data);
    }
  }

  // in-plane carry goal that slides tangent to the obstacle bubble (route) --
  // the CMDP deflection, done on the goal. Returns [x,y] aim for the tool.
  _carryAim(tcp) {
    const P = this.place, cur = [tcp[0], tcp[1]];
    let dir = [P[0] - cur[0], P[1] - cur[1]];
    const dl = Math.hypot(...dir) || 1e-9; dir = [dir[0] / dl, dir[1] / dl];
    if (this.obstacle) {
      const o = [this.obstacle[0], this.obstacle[1]];
      const rad = [cur[0] - o[0], cur[1] - o[1]];
      const dist = Math.hypot(...rad) || 1e-9;
      const R = this.obsR + 0.05;
      const toGoal = Math.hypot(P[0] - o[0], P[1] - o[1]);         // is the obstacle between us and goal?
      if (dist < R + 0.08 && dist < toGoal + R) {                  // inside influence AND obstacle ahead
        const n = [rad[0] / dist, rad[1] / dist];  // outward radial
        const dot = dir[0] * n[0] + dir[1] * n[1];
        let tang = [dir[0] - dot * n[0], dir[1] - dot * n[1]];
        const tl = Math.hypot(...tang) || 1e-9; tang = [tang[0] / tl, tang[1] / tl];
        const push = Math.max(0, (R - dist)) * 4.0;                 // repel if breaching
        dir = [tang[0] + n[0] * (push + 0.06), tang[1] + n[1] * (push + 0.06)];
        const l = Math.hypot(...dir) || 1e-9; dir = [dir[0] / l, dir[1] / l];
        this.decision = 'rerouted';
      }
    }
    return [cur[0] + dir[0] * 0.06, cur[1] + dir[1] * 0.06];
  }

  _goalBlocked() {
    if (!this.obstacle) return false;
    return Math.hypot(this.obstacle[0] - this.place[0], this.obstacle[1] - this.place[1]) < this.obsR + 0.04;
  }

  // advance one control frame (called before mj_step substeps)
  step() {
    if (this.mode === 'act' && this.actNet) { this.pt++; return this._stepAct(); }
    const tcp = this._tcp(), cube = this._cubePos();
    const carryZ = this.cylZ0 + 0.18;
    this.pt++;

    if (this.phase === 'hover') {
      this._servo([cube[0], cube[1], cube[2] + 0.12]); this._grip(true);
      const reach = norm([tcp[0] - cube[0], tcp[1] - cube[1], tcp[2] - cube[2] - 0.12]);
      if (reach < 0.03 || this.pt > 100) this._to('descend');
    } else if (this.phase === 'descend') {
      this._servo([cube[0], cube[1], cube[2] + 0.012]); this._grip(true);
      if (tcp[2] - cube[2] < 0.03 || this.pt > 100) { this._to('close'); this.closeSteps = 0; }
    } else if (this.phase === 'close') {
      this._servo([cube[0], cube[1], cube[2] + 0.012]); this._grip(false);
      if (++this.closeSteps > 35) { this._to('lift'); this.liftZ = tcp[2]; }
    } else if (this.phase === 'lift') {
      this.liftZ = Math.min(this.liftZ + 0.004, carryZ);
      this._servo([cube[0], cube[1], this.liftZ]); this._grip(false);
      this._latchUpdate(false);
      if (this.liftZ >= carryZ - 1e-3) { this._to('carry'); this.decision = 'carrying'; }
    } else if (this.phase === 'carry') {
      this._latchUpdate(false);
      if (this._goalBlocked()) { this._to('stopped'); this.decision = 'stopped'; return; }
      const aim = this._carryAim(tcp);
      this._servo([aim[0], aim[1], carryZ]); this._grip(false);
      if (Math.hypot(tcp[0] - this.place[0], tcp[1] - this.place[1]) < 0.05 || this.pt > 400) { this._to('place'); this.placeH = carryZ; this.decision = 'delivering'; }
    } else if (this.phase === 'place') {
      this._latchUpdate(false);
      if (this._goalBlocked()) { this._to('stopped'); this.decision = 'stopped'; return; }
      // move above the target first; only lower once horizontally over it (any shape)
      const hd = Math.hypot(tcp[0] - this.place[0], tcp[1] - this.place[1]);
      if (hd < 0.04) this.placeH = Math.max(this.placeH - 0.004, this.cylZ0 + 0.012);
      this._servo([this.place[0], this.place[1], this.placeH]); this._grip(false);
      if ((hd < 0.04 && this.placeH <= this.cylZ0 + 0.012 + 1e-6) || this.pt > 500) { this._to('release'); this.relT = 0; }
    } else if (this.phase === 'release') {
      this._latchUpdate(true); this._grip(true);
      if (++this.relT > 25) { this._to('done'); this.decision = 'placed ✓'; }
    } else if (this.phase === 'stopped') {
      this._latchUpdate(false); this._grip(false); // hold the object, freeze
    }
    // 'done' -> idle
  }
}

// (re-declared here to keep this module standalone)
function toArr(v) {
  if (v == null) return [];
  if (typeof v.length === 'number') return v;
  if (typeof v.size === 'function' && typeof v.get === 'function') {
    const n = v.size(), o = new Array(n); for (let i = 0; i < n; i++) o[i] = v.get(i); return o;
  }
  return v;
}
