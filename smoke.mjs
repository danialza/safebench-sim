import loadMujoco from '@mujoco/mujoco';
import fs from 'fs';
const mujoco = await loadMujoco();
const FS = mujoco.FS;
FS.mkdir('/w'); FS.mkdir('/w/meshes');
FS.writeFile('/w/scene.xml', fs.readFileSync('model/scene.xml'));
FS.writeFile('/w/ned3pro.xml', fs.readFileSync('model/ned3pro.xml'));
for (const f of fs.readdirSync('model/meshes')) FS.writeFile('/w/meshes/'+f, fs.readFileSync('model/meshes/'+f));
let model;
try { model = mujoco.MjModel.from_xml_path('/w/scene.xml'); }
catch(e){ console.log('LOAD ERROR:', e.message||e); process.exit(1); }
console.log('LOADED  nq='+model.nq, 'nv='+model.nv, 'nu='+model.nu, 'nbody='+model.nbody, 'ngeom='+model.ngeom, 'nmesh='+model.nmesh);
const data = new mujoco.MjData(model);
for (let i=0;i<50;i++) mujoco.mj_step(model, data);
console.log('STEPPED 50x ok; qpos[0..5]=', Array.from(data.qpos).slice(0,6).map(x=>x.toFixed(3)).join(','));
