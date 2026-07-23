# SafeBench — in-browser MuJoCo pick-and-place

**Live demo: https://danialza.github.io/safebench-sim/**

A Niryo NED3 Pro robot doing a full pick-and-place with live obstacle avoidance —
running **entirely in your browser**. The MuJoCo physics engine is compiled to
WebAssembly ([`@mujoco/mujoco`](https://www.npmjs.com/package/@mujoco/mujoco), the official
Google DeepMind bindings); the safety controller runs in JavaScript. No server, no backend.

- **Pick & place** — the arm grasps the object and carries it to the green target.
- **Toggle obstacle** + **Obstacle Y** slider — drop a hazard in the path and watch the
  arm **route around it** (tangential deflection, ≈15 cm clearance) or **freeze** and hold
  the object if the drop point itself is blocked. Same policy, opposite behaviour — the
  route-vs-freeze safety story from the paper, live.
- Drag to orbit · scroll to zoom.

## How it works

- The real MJCF model (`model/scene.xml` + `ned3pro.xml` + STL meshes) is written into the
  WASM virtual filesystem and loaded with `MjModel.from_xml_path`.
- A Three.js scene is built from the model's geoms; each body is repositioned every frame
  from `data.xpos`/`data.xquat`.
- The controller (`src/control.js`) is a port of the Python safety stack: a damped
  least-squares Jacobian servo (`mj_jacSite`, fingers-down), a grasp latch, and the CMDP
  tangential obstacle deflection. One servo step per frame on the live state.

## Develop

```bash
npm install
npm run dev        # http://localhost:5173
```

## Build & deploy (static — free, permanent)

```bash
npm run build      # -> dist/  (self-contained: ~11 MB incl. the wasm)
```

`dist/` is pure static files. Deploy to **GitHub Pages** (this repo's `gh-pages` branch),
Vercel, Netlify, or any static host. `vite.config.js` uses `base: './'` so it works at any
sub-path.

Companion to the paper *Camera-Based Collision-Free Pick-and-Place on a Low-Cost
Manipulator* (Sensors, 2026).
