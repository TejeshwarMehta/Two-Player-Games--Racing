// The 3D city. Uses WINS_NEEDED, BLOCK and GAP from index.html and the photoscans in textures.js.
//
// Effects, and where to find them:
//   Photoscanned materials ... loadScans()
//   Clearcoat flake paint .... carPaint() in the fragment shader
//   Dynamic reflections ...... drawReflections(): a live cube map around each car
//   Parallax occlusion ....... parallax() in the fragment shader
//   Leaf translucency ........ leaf() in the fragment shader
//   Cascaded shadow maps ..... drawShadows() and shadow() in the fragment shader
//
// Speed, and where to find it:
//   Distance culling ......... collect(): each kind of object has a furthest drawing distance
//   Frustum culling .......... collect(): skips whatever is outside the camera's view
//   Occlusion culling ........ hideOccluded(): skips whatever is behind nearer buildings
//   Level of detail .......... LOD_AT: simpler trees and cars, and plainer walls, further away
//   Chunk streaming .......... stream(): only the street around the cars is kept in memory
//   Instanced rendering ...... drawProps(): all copies of a model in one draw call
//   Object pooling ........... buffers, views and lists are reused, so driving leaves little to clean up
//   Depth pass ............... drawMain(): finds the visible surfaces before doing any lighting
//   Adaptive quality ......... driveEnded(): lowers the drawing resolution only if frames run late
const city = (() => {
  const canvas = document.getElementById('city');
  const gl = canvas.getContext('webgl2', { antialias: true, powerPreference: 'high-performance' });
  // Without WebGL 2 the page background still shows the signal, so the game stays playable.
  if (!gl) { canvas.hidden = true; return { draw() {}, frameTook() {}, driveEnded() {}, setPixel() {}, ready: Promise.resolve() }; }

  const ROAD = 7, WALK = 4, LANE = 2.4;
  const MAX_BLOCKS = WINS_NEEDED * 2;       // the longest possible race
  const START = -40, END = MAX_BLOCKS * BLOCK + 320;
  const STREET = 35, CHUNK = 70;            // metres of road per culled piece, and of city per streamed chunk
  const SHADOW_SIZE = 2048, SPLITS = [16, 48, 150], REFLECTION_SIZE = 256;
  const PLAIN = 0, ASPHALT = 1, BRICK = 2, BRICK_2 = 3, PAVING = 4, LENS = 5, PAINT = 6, LEAF = 7, GLOSS = 8, METAL = 9, MARKING = 10, PLACE = 5;
  const GREY = v => [v, v, v];
  const PIXEL_ROWS = 240;                   // about how many rows of pixels the Pixel look has: fewer means bigger squares
  const LOD_AT = [40, 95];                  // metres where the second and third levels of detail begin
  const REACH = { building: 430, street: 430, tree: 260, car: 200, lamp: 160 };   // furthest drawing distances

  // ---- Small vector and matrix helpers (matrices are column-major) ----
  const add = (a, b, k = 1) => a.map((v, i) => v + b[i] * k);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = v => { const l = Math.hypot(...v) || 1; return v.map(c => c / l); };
  const SUN = norm([-.3, .9, -.8]);

  // Repeatable random numbers, so the city looks the same every time.
  let seed = 7;
  const rnd = (min = 0, max = 1) => {
    seed = (seed * 16807) % 2147483647;
    return min + (seed / 2147483647) * (max - min);
  };

  // ==================== The route ====================
  const route = [];
  for (let s = START, x = 0, z = 0; s <= END; s++) {
    const angle = s < 0 ? 0 : 0.5 * Math.sin(s / 52) * Math.min(1, s / 40);
    route.push({ x, z, angle });
    x += Math.sin(angle);
    z -= Math.cos(angle);
  }
  function at(s) {
    const i = Math.max(0, Math.min(route.length - 2, s - START));
    const a = route[Math.floor(i)], b = route[Math.floor(i) + 1], t = i - Math.floor(i);
    const angle = a.angle + (b.angle - a.angle) * t;
    return { x: a.x + (b.x - a.x) * t, z: a.z + (b.z - a.z) * t, sin: Math.sin(angle), cos: Math.cos(angle) };
  }
  // Turns street coordinates (right, up, back) at distance s into world coordinates.
  const placeAt = s => {
    const p = at(s);
    return (x, y, z) => [p.x + p.cos * x - p.sin * z, y, p.z + p.sin * x + p.cos * z];
  };
  const asIs = (x, y, z) => [x, y, z];

  // ==================== Mesh building ====================
  // Each vertex: position 3, normal 3, colour 3, surface position in metres 2, material, window seed
  const STRIDE = 13;
  const writer = (size = STRIDE * 3000) => ({ f: new Float32Array(size), n: 0 });
  function vertex(mesh, p, n, color, uv, mat, windows = 0) {
    if (mesh.n + STRIDE > mesh.f.length) { const f = new Float32Array(mesh.f.length * 2); f.set(mesh.f); mesh.f = f; }
    const f = mesh.f, i = mesh.n;
    f[i] = p[0]; f[i + 1] = p[1]; f[i + 2] = p[2]; f[i + 3] = n[0]; f[i + 4] = n[1]; f[i + 5] = n[2];
    f[i + 6] = color[0]; f[i + 7] = color[1]; f[i + 8] = color[2]; f[i + 9] = uv[0]; f[i + 10] = uv[1]; f[i + 11] = mat; f[i + 12] = windows;
    mesh.n = i + STRIDE;
  }

  function quad(mesh, pts, inside, color, uv, mat, windows) {
    const [a, b, c] = pts;
    let n = norm(cross(add(b, a, -1), add(c, a, -1)));
    if (dot(n, add(a, inside, -1)) < 0) n = n.map(v => -v);
    for (const i of [0, 1, 2, 0, 2, 3]) vertex(mesh, pts[i], n, color, uv[i], mat, windows);
  }
  const rect = (w, h, y = 0) => [[0, y], [w, y], [w, y + h], [0, y + h]];

  function box(mesh, place, x, y, z, w, h, d, color, mat = PLAIN, windows = 0) {
    const l = x - w / 2, r = x + w / 2, t = y + h, f = z - d / 2, b = z + d / 2, mid = place(x, y + h / 2, z);
    const face = (pts, uv, win) => quad(mesh, pts.map(p => place(...p)), mid, color, uv, mat, win);
    face([[l, y, b], [r, y, b], [r, t, b], [l, t, b]], rect(w, h, y), windows);
    face([[l, y, f], [r, y, f], [r, t, f], [l, t, f]], rect(w, h, y), windows);
    face([[l, y, b], [l, y, f], [l, t, f], [l, t, b]], rect(d, h, y), windows);
    face([[r, y, b], [r, y, f], [r, t, f], [r, t, b]], rect(d, h, y), windows);
    face([[l, t, b], [r, t, b], [r, t, f], [l, t, f]], rect(w, d), 0);
    face([[l, y, b], [r, y, b], [r, y, f], [l, y, f]], rect(w, d), 0);
  }

  // Joins rings of points into a smooth surface. rings[j][i], closed around i.
  function skin(mesh, place, rings, centers, color, mat, capped = true) {
    const N = rings[0].length, M = rings.length;
    const toWorld = (p, n) => { const a = place(...p), b = place(...add(p, n)); return [a, norm(add(b, a, -1))]; };
    const normals = rings.map((ring, j) => ring.map((p, i) => {
      const around = add(ring[(i + 1) % N], ring[(i + N - 1) % N], -1);
      const along = add(rings[Math.min(M - 1, j + 1)][i], rings[Math.max(0, j - 1)][i], -1);
      const n = norm(cross(around, along));
      return dot(n, add(p, centers[j], -1)) < 0 ? n.map(v => -v) : n;
    }));
    const put = (j, i) => { const [p, n] = toWorld(rings[j][i % N], normals[j][i % N]); vertex(mesh, p, n, color, [i, j], mat); };
    for (let j = 0; j < M - 1; j++) for (let i = 0; i < N; i++) {
      put(j, i); put(j, i + 1); put(j + 1, i + 1); put(j, i); put(j + 1, i + 1); put(j + 1, i);
    }
    if (capped) for (const [j, other] of [[0, 1], [M - 1, M - 2]]) {
      const n = norm(add(centers[j], centers[other], -1));
      for (let i = 0; i < N; i++) for (const p of [centers[j], rings[j][i], rings[j][(i + 1) % N]]) {
        const [q, m] = toWorld(p, n); vertex(mesh, q, m, color, [0, 0], mat);
      }
    }
  }
  // A rounded body. Sections run along z: [z, x, half width, bottom, top, squareness]
  function shell(mesh, place, sections, color, mat, N = 20) {
    const curve = (v, e) => Math.sign(v) * Math.abs(v) ** e;
    const rings = sections.map(([z, x, w, y0, y1, p = 2.8]) => Array.from({ length: N }, (_, i) => {
      const a = (i + .5) / N * 2 * Math.PI;
      return [x + w * curve(Math.cos(a), 2 / p), (y0 + y1) / 2 + (y1 - y0) / 2 * curve(Math.sin(a), 2 / p), z];
    }));
    skin(mesh, place, rings, sections.map(([z, x, , y0, y1]) => [x, (y0 + y1) / 2, z]), color, mat);
  }
  function tube(mesh, place, points, radii, color, mat, N = 8) {
    const rings = points.map((p, j) => {
      const d = norm(add(points[Math.min(points.length - 1, j + 1)], points[Math.max(0, j - 1)], -1));
      const a = norm(cross(d, Math.abs(d[1]) > .9 ? [1, 0, 0] : [0, 1, 0])), b = cross(d, a);
      const r = Array.isArray(radii) ? radii[j] : radii;
      return Array.from({ length: N }, (_, i) => {
        const t = i / N * 2 * Math.PI;
        return add(add(p, a, r * Math.cos(t)), b, r * Math.sin(t));
      });
    });
    skin(mesh, place, rings, points, color, mat);
  }
  function wheel(mesh, place, x, z, radius, width, N = 24) {
    const spin = (profile, color, mat) => {
      const side = Math.sign(x);
      const rings = profile.map(([dx, r]) => Array.from({ length: N }, (_, i) => {
        const a = i / N * 2 * Math.PI;
        return [x + side * dx, radius + r * Math.cos(a), z + r * Math.sin(a)];
      }));
      skin(mesh, place, rings, profile.map(([dx]) => [x + side * dx * .5, radius, z]), color, mat);
    };
    const w = width / 2;
    spin([[-w, radius * .6], [-w, radius * .93], [-w * .8, radius], [w * .8, radius], [w, radius * .93], [w, radius * .62]], GREY(.025), PLAIN);
    spin([[w * .7, radius * .64], [w * 1.02, radius * .62], [w * .8, radius * .5], [w * .85, radius * .12]], GREY(.6), METAL);
  }

  // ==================== City geometry ====================
  // The whole city is planned up front (cheap), but its geometry is only built when the cars get near.
  function planCity() {
    const props = [], byChunk = {};
    const chunkFor = s => {
      const k = Math.floor(s / CHUNK);
      return (byChunk[k] ||= { start: k * CHUNK, end: (k + 1) * CHUNK, pieces: [], slot: null });
    };
    for (let k = Math.floor(START / STREET); k * STREET < END - 2; k++) chunkFor(k * STREET).pieces.push({ make: m => buildStreet(m, k), block: null, hidden: 0 });

    // Buildings: a street-front row, then taller towers behind.
    for (const side of [-1, 1]) {
      for (const [front, minH, maxH, depth] of [[ROAD + WALK, 10, 23, 13], [ROAD + WALK + 24, 24, 62, 18]]) {
        for (let s = START; s < END - 24;) {
          const w = rnd(11, 18), mid = s + w / 2;
          if (junction(s) || junction(s + w) || junction(mid)) { s += 2; continue; }
          const h = 4 + 3.2 * Math.round(rnd(minH, maxH) / 3.2) + .6, x = side * (front + depth / 2);
          const wall = rnd() < .5 ? BRICK : BRICK_2, t = rnd(.75, 1.25);
          const tint = rnd() < .35 ? [1.5 * t, 1.45 * t, 1.35 * t] : [t, t * rnd(.9, 1.05), t * rnd(.85, 1.05)];
          const windows = 1 + Math.floor(rnd(0, 50)), roof = rnd() < .6 ? [x + rnd(-2, 2), rnd(-2, 2), rnd(2.5, 5), rnd(1.5, 3), rnd(2.5, 5)] : null;
          // The solid block that can hide things behind it
          const p = placeAt(mid), cw = depth / 2, cd = w / 2 - .15;
          const corners = [[x - cw, cd], [x + cw, cd], [x + cw, -cd], [x - cw, -cd]].map(([a, b]) => p(a, 0, b));
          chunkFor(mid).pieces.push({ make: m => buildHouse(m, mid, x, w, h, depth, wall, tint, windows, roof), block: { corners, height: h }, hidden: 0 });
          s += w;
        }
      }
      const prop = (kind, s, x, yaw = 0, scale = 1, variant = 0) => props.push({ kind, s, x, yaw, scale, variant });
      for (let s = START + (side > 0 ? 12 : 0); s < END - 30; s += 28)
        if (!junction(s)) prop('lamp', s, side * (ROAD + .6), side > 0 ? 0 : Math.PI);
      for (let s = START + 5; s < END - 30; s += 9) {
        if (rnd() < .5 || junction(s - 4) || junction(s) || junction(s + 4)) continue;
        prop('car', s, side * (ROAD - 1.15), 0, 1, Math.floor(rnd(0, 4.999)));
      }
      for (let s = START + 8 + (side > 0 ? 5 : 0); s < END - 40; s += 12) {
        const into = ((s % BLOCK) + BLOCK) % BLOCK;
        if (into > 5 && into < 28) continue;                                        // keep the traffic lights clear
        prop('tree', s, side * (ROAD + 1.7), rnd(0, 2 * Math.PI), rnd(.88, 1.12), Math.floor(rnd(0, 2.999)));
      }
    }
    return { props, chunks: Object.values(byChunk).sort((a, b) => a.start - b.start) };
  }

  function junction(s) {                    // is this distance inside a side street?
    const k = Math.floor(s / BLOCK), into = s - k * BLOCK;
    return k >= 0 && k < MAX_BLOCKS && into >= 12 && into <= 24;
  }

  function buildHouse(m, mid, x, w, h, depth, wall, tint, windows, roof) {
    const p = placeAt(mid);
    box(m, p, x, 0, 0, depth, h, w - .3, tint, wall, windows);
    box(m, p, x, h, 0, depth + .7, .45, w + .1, GREY(.42));                        // cornice
    box(m, p, x, 3.75, 0, depth + .3, .3, w - .1, GREY(.38));                      // band above the shops
    if (roof) box(m, p, roof[0], h + .45, roof[1], roof[2], roof[3], roof[4], GREY(.25));
  }

  function buildStreet(m, k) {              // the road from k * STREET to the next piece, with any traffic lights on it
    const from = Math.max(START, 2 * Math.ceil(k * STREET / 2)), to = Math.min(END - 2, (k + 1) * STREET);
    const flat = (s0, s1, x0, x1, y, color, mat) => {
      const a = placeAt(s0), b = placeAt(s1);
      quad(m, [a(x0, y, 0), a(x1, y, 0), b(x1, y, 0), b(x0, y, 0)], a(0, -9, 0), color, [[x0, s0], [x1, s0], [x1, s1], [x0, s1]], mat);
    };
    for (let s = from; s < to; s += 2) {
      flat(s, s + 2, -ROAD, ROAD, 0, GREY(1), ASPHALT);
      if (junction(s) || junction(s + 2)) continue;
      for (const side of [-1, 1]) {
        const p = placeAt(s), q = placeAt(s + 2), e = side * ROAD, w = side * (ROAD + WALK);
        flat(s, s + 2, Math.min(e + side * .25, w), Math.max(e + side * .25, w), .16, GREY(1), PAVING);
        flat(s, s + 2, Math.min(e, e + side * .25), Math.max(e, e + side * .25), .165, GREY(.42), PLAIN);
        quad(m, [p(e, 0, 0), q(e, 0, 0), q(e, .165, 0), p(e, .165, 0)], p(e + side, 0, 0), GREY(.42), rect(2, .16), PLAIN);
      }
      if (s % 6 === 0) flat(s, s + 3, -.08, .08, .015, GREY(.75), MARKING);
    }
    for (let j = 0; j < MAX_BLOCKS; j++) {
      const s = j * BLOCK;
      if (Math.floor((s + 11) / STREET) !== k) continue;
      const crossing = placeAt(s + 18), p = placeAt(s + 11);
      for (const side of [-1, 1]) {
        const a = side * ROAD, b = side * 70;
        quad(m, [crossing(a, -.01, 6), crossing(b, -.01, 6), crossing(b, -.01, -6), crossing(a, -.01, -6)], crossing(0, -9, 0), GREY(1), [[a, 6], [b, 6], [b, -6], [a, -6]], ASPHALT);
      }
      flat(s + 3.6, s + 4.1, -ROAD, ROAD, .015, GREY(.75), MARKING);                 // stop line
      for (let x = -ROAD + .6; x < ROAD - .4; x += 1.3) flat(s + 6, s + 9, x, x + .65, .015, GREY(.75), MARKING);
      for (const side of [-1, 1]) {
        tube(m, p, [[side * (ROAD + .7), 0, 0], [side * (ROAD + .7), 3, 0], [side * (ROAD + .7), 6.8, 0]], .16, GREY(.05), GLOSS, 12);
        box(m, p, side * LANE, 4.55, 0, 1.75, 1.8, .5, GREY(.02), GLOSS);
        lens(m, p, side * LANE, 5.45, .27, .68);
      }
      box(m, p, 0, 6.5, 0, ROAD * 2 + 1.4, .28, .28, GREY(.05), GLOSS);
    }
  }

  function buildGround() {
    const m = writer(), wide = 900, ahead = END + 500, behind = 500;
    quad(m, [[-wide, -.03, behind], [wide, -.03, behind], [wide, -.03, -ahead], [-wide, -.03, -ahead]], [0, -9, 0], GREY(.8), [[-wide, -behind], [wide, -behind], [wide, ahead], [-wide, ahead]], PAVING);
    return m;
  }

  function lens(mesh, place, x, y, z, r) {
    const N = 28, rim = i => place(x + r * Math.cos(i * 2 * Math.PI / N), y + r * Math.sin(i * 2 * Math.PI / N), z);
    for (let i = 0; i < N; i++) for (const [pt, d] of [[place(x, y, z), 0], [rim(i), 1], [rim(i + 1), 1]]) vertex(mesh, pt, [0, 0, 1], GREY(1), [d, 0], LENS);
  }

  // The models below come in levels of detail: 0 is the full model, 2 the simplest.
  function parkedCar(color, level) {
    const m = writer();
    if (level === 2) {
      box(m, asIs, 0, .28, 0, 1.76, .64, 4.3, color, PAINT);
      box(m, asIs, 0, .9, .25, 1.36, .5, 2.2, GREY(.02), GLOSS);
      return m;
    }
    const body = [[-2.2, .66, .36, .6], [-2.05, .82, .26, .72], [-1, .89, .22, .87], [0, .9, .22, .92], [1.2, .89, .22, .96], [2, .84, .26, .93], [2.2, .7, .38, .82]];
    const cabin = [[-1.15, .6, .8, .86], [-.5, .7, .8, 1.3], [.2, .72, .8, 1.43], [1, .7, .8, 1.38], [1.75, .6, .8, .95]];
    const roof = [[-.38, .5, 1.3, 1.38], [.1, .6, 1.32, 1.47], [.7, .6, 1.32, 1.46], [1.05, .5, 1.3, 1.4]];
    const along = list => list.map(([z, w, a, b]) => [z, 0, w, a, b, 4]), sides = level ? 8 : 16;
    shell(m, asIs, along(body), color, PAINT, sides);
    shell(m, asIs, along(cabin), GREY(.02), GLOSS, sides);
    shell(m, asIs, along(roof), color, PAINT, level ? 8 : 12);
    for (const wx of [-.82, .82]) for (const wz of [-1.35, 1.35]) wheel(m, asIs, wx, wz, .33, .22, level ? 8 : 14);
    for (const lx of [-.6, .6]) box(m, asIs, lx, .66, 2.13, .3, .11, .1, [.25, .01, .01], GLOSS);
    return m;
  }

  function streetLamp() {                   // stands on the right; turned round for the left
    const m = writer();
    tube(m, asIs, [[0, 0, 0], [0, 3, 0], [0, 6.6, 0], [-.5, 7.1, 0], [-1.8, 7.2, 0]], [.1, .07, .05, .045, .04], GREY(.05), GLOSS);
    box(m, asIs, -1.9, 7.1, 0, .8, .1, .28, GREY(.1), METAL);
    return m;
  }

  function tree(variant, level) {
    seed = 1000 + variant * 77;             // the same tree at every level of detail
    const m = writer(), h = rnd(4.6, 5.8), r = rnd(1.7, 2.3), bark = [.09, .07, .05];
    tube(m, asIs, [[0, 0, 0], [.05, h * .5, .05], [0, h, 0], [0, h + r * .6, 0]], [.15, .11, .08, .03], bark, PLAIN, level ? 5 : 8);
    if (level < 2) for (let i = 0; i < 5; i++) {
      const a = i * 1.26 + i * .2, y = h * (.64 + .04 * i);
      tube(m, asIs, [[0, y, 0], [Math.cos(a) * r * .4, y + .7, Math.sin(a) * r * .4], [Math.cos(a) * r * .75, y + 1.5, Math.sin(a) * r * .75]], [.06, .04, .015], bark, PLAIN, level ? 3 : 5);
    }
    if (level === 0) box(m, asIs, 0, .165, 0, 1.2, .01, 1.2, [.05, .035, .025]);
    // Cards of scanned leaves, facing every way, with normals pointing out of the crown.
    // Simpler levels use fewer, larger cards.
    const count = [230, 90, 30][level], bigger = [1, 1.5, 2.4][level];
    for (let i = 0; i < count; i++) {
      const out = norm([rnd(-1, 1), rnd(-.8, 1), rnd(-1, 1)]), d = r * Math.cbrt(rnd(.12, 1)) * [1, .95, .8][level];
      const c = [out[0] * d, h + .5 + out[1] * d * .95, out[2] * d];
      const facing = norm([rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)]);
      const a = norm(cross(facing, [.3, 1, .2])), b = cross(facing, a), size = rnd(.38, .58) * bigger;
      const shade = rnd(.75, 1.2), n = norm(add(out, facing, .35));
      for (const [u, v] of [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]])
        vertex(m, add(add(c, a, (u - .5) * 2 * size), b, (v - .5) * 2 * size), n, [shade, shade, shade * .9], [u, v], LEAF);
    }
    return m;
  }

  function racingCar(color, quality = 1) {
    const m = writer(), carbon = GREY(.018);
    const body = (sections, c = color, mat = PAINT) => shell(m, asIs, sections, c, mat, Math.round(24 * quality));
    body([[-2.75, 0, .07, .24, .33], [-2.6, 0, .12, .22, .38], [-2.2, 0, .18, .21, .46], [-1.5, 0, .27, .19, .6], [-.8, 0, .36, .17, .71], [-.2, 0, .41, .15, .74], [.5, 0, .41, .15, .76], [1.2, 0, .34, .16, .74], [2, 0, .2, .2, .62], [2.4, 0, .1, .3, .5]]);
    body([[.32, 0, .15, .6, 1.08], [.42, 0, .19, .58, 1.15], [.8, 0, .18, .55, 1.12], [1.4, 0, .11, .52, .95], [2.2, 0, .04, .45, .66]]);
    body([[.28, 0, .11, .84, 1.06], [.33, 0, .13, .82, 1.08]], GREY(.005), GLOSS);                    // air intake
    for (const s of [-1, 1]) {
      body([[-.4, s * .6, .2, .22, .52], [-.28, s * .6, .27, .17, .6], [.4, s * .6, .29, .14, .61], [1.1, s * .5, .22, .14, .5], [1.8, s * .34, .1, .16, .36]]);
      body([[-.43, s * .61, .16, .26, .49], [-.38, s * .61, .17, .25, .5]], GREY(.005), GLOSS);
      for (const [z, r, w] of [[1.6, .36, .38], [-1.65, .34, .31]]) {
        wheel(m, asIs, s * .84, z, r, w, Math.round(24 * quality));
        for (const dz of [-.28, .28]) tube(m, asIs, [[s * .2, .45, z + dz], [s * .5, .42, z + dz * .6], [s * .78, .36, z]], .018, carbon, GLOSS, 6);
      }
      box(m, asIs, s * .93, .1, -2.5, .03, .2, .6, color, PAINT);                                    // front wing ends
      box(m, asIs, s * .62, .5, 2.4, .03, .5, .55, color, PAINT);                                    // rear wing ends
    }
    box(m, asIs, 0, .07, .7, 1.45, .04, 2.6, carbon, GLOSS);
    box(m, asIs, 0, .12, -2.6, 1.84, .03, .3, carbon, GLOSS);
    box(m, asIs, 0, .2, -2.38, 1.84, .03, .2, color, PAINT);
    box(m, asIs, 0, .93, 2.35, 1.22, .04, .34, color, PAINT);
    box(m, asIs, 0, .78, 2.5, 1.22, .03, .2, carbon, GLOSS);
    box(m, asIs, 0, .45, 2.4, .05, .42, .2, carbon, GLOSS);
    body([[-.5, 0, .1, .66, .74], [-.3, 0, .24, .64, .78], [.15, 0, .26, .64, .79], [.3, 0, .16, .64, .78]], GREY(.01), GLOSS); // cockpit
    const helmet = [-.98, -.8, -.45, 0, .45, .8, .98].map(t => { const r = .165 * Math.sqrt(1 - t * t); return [.06 + t * .165, 0, r, .88 - r, .88 + r, 2]; });
    body(helmet, GREY(.7));
    const halo = Array.from({ length: 13 }, (_, i) => { const a = i / 12 * Math.PI; return [.3 * Math.cos(a), .78 + .22 * Math.sin(a) ** .5, .28 - .72 * Math.sin(a)]; });
    tube(m, asIs, halo, .032, carbon, GLOSS, 10);
    tube(m, asIs, [[0, .7, -.62], [0, .86, -.52], [0, 1, -.44]], .028, carbon, GLOSS);
    box(m, asIs, 0, .36, 2.42, .14, .1, .05, [.6, .01, .01], GLOSS);
    return m;
  }
  // The chequered arch and line, built around its own centre so it can stand at any set of lights.
  function finishArch() {
    const m = writer();
    for (const side of [-1, 1]) box(m, asIs, side * (ROAD + .7), 0, 0, .5, 7.6, .5, GREY(.05), GLOSS);
    for (let i = 0; i < 16; i++) for (let j = 0; j < 2; j++) {
      const c = GREY((i + j) % 2 ? .02 : .85), x = -ROAD - .5 + i * .94;
      const l = Math.max(-ROAD, x), r = Math.min(ROAD, x + .94);
      box(m, asIs, x + .47, 5.7 + j * .94, 0, .94, .94, .3, c);
      quad(m, [[l, .02, -j], [r, .02, -j], [r, .02, -j - 1], [l, .02, -j - 1]], [0, -9, 0], c, [[l, j], [r, j], [r, j + 1], [l, j + 1]], MARKING);
    }
    return m;
  }
  // ==================== Shaders ====================
  const VERTEX = `#version 300 es
    layout(location=0) in vec3 pos;
    layout(location=1) in vec3 normal;
    layout(location=2) in vec3 color;
    layout(location=3) in vec2 uv;
    layout(location=4) in vec2 info;
    layout(location=5) in vec4 place;       // x, z, then rotation and scale as cosine and sine
    uniform mat4 view;
    invariant gl_Position;                  // the depth pass and the lighting pass must agree exactly
    vec3 turned(vec3 v) { return vec3(place.z * v.x - place.w * v.z, length(place.zw) * v.y, place.w * v.x + place.z * v.z); }
    out vec3 vPos, vLocal, vNormal, vColor;
    out vec2 vUV;
    flat out vec2 vInfo;
    void main() {
      vec4 p = vec4(turned(pos) + vec3(place.x, 0.0, place.y), 1.0);
      vPos = p.xyz; vLocal = pos; vNormal = turned(normal);
      vColor = color; vUV = uv; vInfo = info;
      gl_Position = view * p;
    }`;

  const SKY = `
    uniform vec3 signal, sun;
    uniform float tint;
    float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
    float noise(vec2 p) {
      vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
      return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
    }
    vec3 skyBase(vec3 d) {
      float h = clamp(d.y, 0.0, 1.0);
      vec3 day = mix(vec3(0.80, 0.87, 0.92), vec3(0.30, 0.53, 0.80), pow(h, 0.55));
      day += vec3(1.0, 0.8, 0.5) * pow(max(dot(d, sun), 0.0), 8.0) * 0.16;
      return mix(day, signal * mix(1.04, 0.82, h), tint);
    }
    vec3 skyFull(vec3 d) {
      vec3 c = skyBase(d);
      if (d.y > 0.01) {
        vec2 p = d.xz / (d.y + 0.18) * 1.5;
        float n = noise(p) * 0.5 + noise(p * 2.1 + 5.0) * 0.27 + noise(p * 4.3) * 0.15 + noise(p * 9.0) * 0.08;
        c = mix(c, mix(vec3(0.98), signal * 1.15, tint), smoothstep(0.48, 0.8, n) * smoothstep(0.01, 0.2, d.y) * mix(0.85, 0.3, tint));
      }
      return c + (1.0 - tint) * vec3(1.0, 0.95, 0.8) * smoothstep(0.9993, 0.9997, dot(d, sun));
    }`;

  // The Pixel look: few colours, with a fixed dot pattern where two of them meet
  const PIXEL_LOOK = `
    uniform float pixel;                    // pixel = 1 for the Pixel look
    float dots2(vec2 a) { a = floor(a); return fract(a.x / 2.0 + a.y * a.y * 0.75); }
    vec3 look(vec3 c) {
      if (pixel < 0.5) return c;
      c = mix(vec3(dot(c, vec3(0.3, 0.6, 0.1))), c, 1.2);
      float dots = dots2(gl_FragCoord.xy * 0.5) * 0.25 + dots2(gl_FragCoord.xy);
      return clamp(floor(c * 7.0 + 0.5 + (dots - 0.47) * 0.7) / 7.0, 0.0, 1.0);
    }`;
  const FRAGMENT = `#version 300 es
    precision highp float;
    precision highp sampler2DArray;
    precision highp sampler2DArrayShadow;
    in vec3 vPos, vLocal, vNormal, vColor;
    in vec2 vUV;
    flat in vec2 vInfo;
    out vec4 result;
    uniform sampler2DArray colorMap, normalMap, roughMap, heightMap;
    uniform sampler2DArrayShadow shadowMap;
    uniform sampler2D leafMap;
    uniform samplerCube reflection;
    uniform mat4 lightView[3];
    uniform vec3 splits, texel, eye, viewEye, viewForward, lens;
    uniform float simple;                   // simple = 1 while drawing into a reflection
    ${SKY}
    ${PIXEL_LOOK}
    vec3 linear(vec3 c) { return pow(max(c, 0.0), vec3(2.2)); }

    // ---- Cascaded shadow maps: sharp near the cars, coarser further off ----
    float cascade(int c, vec3 p, vec3 n) {
      vec3 q = (lightView[c] * vec4(p + n * texel[c] * 1.6, 1.0)).xyz * 0.5 + 0.5;
      if (simple > 0.5) return texture(shadowMap, vec4(q.xy, float(c), q.z));
      const vec2 s = vec2(1.1 / ${SHADOW_SIZE}.0, 0.0);
      #define TAP(offset) texture(shadowMap, vec4(q.xy + offset, float(c), q.z))
      float sum = TAP(s.xx) + TAP(-s.xx) + TAP(vec2(s.x, -s.x)) + TAP(vec2(-s.x, s.x)) + TAP(s.yy);
      if (sum < 0.001 || sum > 4.999) return sum / 5.0;            // fully lit or fully in shade: only edges need the rest
      sum += TAP(s.xy) + TAP(-s.xy) + TAP(s.yx) + TAP(-s.yx);
      return sum / 9.0;
    }
    float shadow(vec3 p, vec3 n) {
      float d = dot(p - viewEye, viewForward);
      if (d > splits.z) return 1.0;
      int c = d < splits.x ? 0 : d < splits.y ? 1 : 2;
      float s = cascade(c, p, n), edge = splits[c];
      float blend = smoothstep(edge * 0.88, edge, d);          // hide the seam between cascades
      if (blend > 0.0) s = mix(s, c < 2 ? cascade(c + 1, p, n) : 1.0, blend);
      return s;
    }

    vec3 environment(vec3 d, float rough) {
      if (simple > 0.5) return linear(d.y > 0.0 ? skyBase(d) : vec3(0.3));
      return linear(textureLod(reflection, d, rough * 6.0).rgb) * 1.25;
    }
    vec3 sunColor() { return mix(vec3(3.6, 3.25, 2.75), vec3(1.6) + linear(signal) * 1.6, tint); }
    vec3 ambient(vec3 n) {
      vec3 sky = mix(vec3(0.62, 0.74, 0.92), vec3(0.3) + linear(signal) * 0.9, tint);
      return mix(vec3(0.27, 0.25, 0.23), sky, n.y * 0.5 + 0.5);
    }
    float ggx(vec3 n, vec3 v, vec3 l, float rough) {
      vec3 h = normalize(v + l);
      float a = max(rough * rough, 0.004), a2 = a * a, nh = max(dot(n, h), 0.0);
      float d = nh * nh * (a2 - 1.0) + 1.0, k = (rough + 1.0) * (rough + 1.0) / 8.0;
      float nv = max(dot(n, v), 0.01), nl = max(dot(n, l), 0.0);
      return a2 / (3.1416 * d * d) * nl / (4.0 * (nv * (1.0 - k) + k) * (nl * (1.0 - k) + k));
    }
    float fresnel(float f0, float nv) { return f0 + (1.0 - f0) * pow(1.0 - clamp(nv, 0.0, 1.0), 5.0); }

    vec3 surface(vec3 albedo, vec3 n, vec3 v, float rough, float metal, float sh, float ao) {
      float nv = max(dot(n, v), 0.0);
      vec3 f0 = mix(vec3(0.04), albedo, metal), f = f0 + (1.0 - f0) * pow(1.0 - nv, 5.0) * (1.0 - rough * 0.8);
      vec3 col = albedo * (1.0 - metal) * (sunColor() * max(dot(n, sun), 0.0) * sh * 0.32 + ambient(n) * ao * 0.62);
      col += f * ggx(n, v, sun, rough) * sunColor() * sh;
      if (rough < 0.75) col += f * environment(reflect(-v, n), rough) * ao * (1.0 - rough);
      return col;
    }

    // ---- Clearcoat flake paint: metallic colour, glittering flakes, then a glossy lacquer on top ----
    vec3 carPaint(vec3 color, vec3 n, vec3 v, float sh) {
      float nv = max(dot(n, v), 0.0);
      vec3 base = color * mix(1.25, 0.55, pow(1.0 - nv, 2.0));                    // darker at the edges, as metallic paint is
      vec3 col = base * (sunColor() * max(dot(n, sun), 0.0) * sh * 0.22 + ambient(n) * 0.35);
      col += base * environment(reflect(-v, n), 0.55) * 0.55;
      col += base * ggx(n, v, sun, 0.42) * sunColor() * sh * 0.9;
      if (simple < 0.5) {
        float size = max(length(dFdx(vLocal)), length(dFdy(vLocal)));             // flakes stay about a pixel wide
        float scale = clamp(exp2(floor(log2(0.6 / max(size, 1e-5)))), 30.0, 900.0);
        vec3 cell = floor(vLocal * scale);
        vec3 r = vec3(hash(cell.xy + cell.z * 7.1), hash(cell.yz + cell.x * 3.7), hash(cell.zx + cell.y * 5.3)) - 0.5;
        vec3 fn = normalize(n + r * 0.75), h = normalize(v + sun);
        float spark = pow(max(dot(fn, h), 0.0), 160.0) * sh * 3.0;
        spark += pow(max(dot(fn, normalize(v + vec3(0.0, 1.0, 0.0))), 0.0), 40.0) * 0.16;
        col += (base * 1.6 + 0.12) * spark * step(0.1, r.x + 0.3);
      }
      float coat = min(fresnel(0.05, nv), 0.45);
      col = col * (1.0 - coat) + coat * environment(reflect(-v, n), 0.0) * 1.3;
      return col + ggx(n, v, sun, 0.12) * 0.06 * sunColor() * sh;
    }

    // ---- Leaf translucency: sunlight glowing through leaves seen against the light ----
    vec3 leaf(vec3 albedo, vec3 n, vec3 v, float sh) {
      float front = max(dot(n, sun), 0.0), back = max(-dot(n, sun), 0.0);
      float through = pow(max(dot(-v, normalize(sun - n * 0.25)), 0.0), 3.0);
      vec3 glow = pow(albedo, vec3(0.75)) * vec3(0.85, 0.95, 0.35);
      return albedo * (sunColor() * front * sh * 0.3 + ambient(n) * 0.5)
           + glow * sunColor() * (back * 0.14 + through * 0.4) * mix(0.25, 1.0, sh);
    }

    // ---- Parallax occlusion mapping: walks the view ray into the scanned height map ----
    float heightAt(vec2 m, float layer, float size, vec2 dx, vec2 dy) {
      return textureGrad(heightMap, vec3(vec2(m.x, -m.y) / size, layer), dx, dy).r;
    }
    vec2 parallax(vec2 m, vec3 vt, float layer, float size, float depth, vec2 dx, vec2 dy) {
      float steps = mix(30.0, 10.0, clamp(vt.z, 0.0, 1.0)), level = 1.0, last = 1.0;
      vec2 move = -vt.xy / max(vt.z, 0.2) * depth / steps;
      float h = heightAt(m, layer, size, dx, dy), lastH = h;
      for (int i = 0; i < 30; i++) {
        if (h >= level) break;
        last = level; lastH = h;
        level -= 1.0 / steps; m += move;
        h = heightAt(m, layer, size, dx, dy);
      }
      float over = h - level, under = last - lastH;
      return m - move * clamp(over / max(over + under, 1e-4), 0.0, 1.0);
    }

    void main() {
      int mat = int(vInfo.x + 0.5);
      vec3 toEye = eye - vPos, v = normalize(toEye), n = normalize(vNormal), col;
      float dist = length(toEye);
      if (mat == ${PAINT}) n = normalize(n + v * max(0.0, 0.12 - dot(n, v)));   // stops sparkling outlines on curved edges
      vec3 px = dFdx(vPos), py = dFdy(vPos);
      vec2 ux = dFdx(vUV), uy = dFdy(vUV);

      if (mat == ${LENS}) { result = vec4(look(mix(lens * 1.25 + 0.12, lens * 0.75, smoothstep(0.2, 1.0, vUV.x))), 1.0); return; }
      if (mat == ${LEAF}) {
        vec4 tex = texture(leafMap, vUV);
        
        #ifdef LEAVES
        if (tex.a < mix(0.5, 0.22, clamp(dist / 70.0, 0.0, 1.0))) discard;
        #endif
        col = leaf(linear(tex.rgb) * vColor, n, v, shadow(vPos, vec3(0.0)));
      } else if (mat == ${PAINT}) {
        col = carPaint(vColor, n, v, shadow(vPos, n));
      } else if (mat == ${GLOSS} || mat == ${METAL}) {
        col = surface(vColor, n, v, mat == ${METAL} ? 0.32 : 0.14, mat == ${METAL} ? 1.0 : 0.0, shadow(vPos, n), 1.0);
      } else if (mat == ${PLAIN}) {
        col = surface(vColor, n, v, 0.85, 0.0, shadow(vPos, n), 1.0);
      } else {
        // Photoscanned surfaces
        float layer = mat == ${MARKING} ? 0.0 : float(mat - 1);
        float size = layer < 0.5 ? 3.6 : layer < 2.5 ? 2.3 : 2.4;
        float depth = layer < 0.5 ? 0.035 : layer < 2.5 ? 0.06 : 0.035;
        // Directions along the surface, found from how its coordinates change on screen
        vec3 a = cross(py, n), b = cross(n, px);
        vec3 T = normalize(a * ux.x + b * uy.x + 1e-9), B = normalize(a * ux.y + b * uy.y + 1e-9);
        vec3 vt = vec3(dot(v, T), dot(v, B), max(dot(v, n), 0.02));
        vec2 dx = vec2(ux.x, -ux.y) / size, dy = vec2(uy.x, -uy.y) / size, m = vUV;
        float near = (1.0 - simple) * (1.0 - smoothstep(24.0, 38.0, dist));
        if (near > 0.0 && mat != ${MARKING}) m = parallax(m, vt, layer, size, depth * near, dx, dy);
        vec3 st = vec3(vec2(m.x, -m.y) / size, layer);
        vec3 albedo = linear(textureGrad(colorMap, st, dx, dy).rgb) * vColor;
        vec3 nm = vec3(0.0, 0.0, 1.0);
        float rough = 0.85, high = 0.6;
        if (dist < 130.0) {                                                       // level of detail: far surfaces need only their colour
          nm = textureGrad(normalMap, st, dx, dy).rgb * 2.0 - 1.0;
          rough = textureGrad(roughMap, st, dx, dy).r;
          high = textureGrad(heightMap, st, dx, dy).r;
        }
        if (mat == ${MARKING}) { albedo = mix(albedo * 0.5, vColor, smoothstep(0.25, 0.42, high + 0.12)); rough = 0.6; }
        vec3 bumped = normalize(T * nm.x + B * nm.y + n * max(nm.z, 0.2));
        float sh = shadow(vPos, n), ao = mix(0.55, 1.0, smoothstep(0.1, 0.7, high));
        vec3 lt = vec3(dot(sun, T), dot(sun, B), dot(sun, n));
        if (near > 0.0 && lt.z > 0.05 && mat != ${MARKING}) {                     // the relief shades itself
          float block = 0.0;
          for (int i = 1; i <= 5; i++) {
            float t = float(i) / 5.0;
            block = max(block, heightAt(m + lt.xy / lt.z * depth * t * 0.6, layer, size, dx, dy) - high - t * 0.6);
          }
          sh *= 1.0 - clamp(block * 4.0, 0.0, 0.8) * near;
        }
        col = surface(albedo, bumped, v, clamp(rough, 0.3, 1.0), 0.0, sh, ao);

        if (vInfo.y > 0.5) {                                                       // windows, set back into the wall
          bool shop = vUV.y < 4.0;
          vec2 cellSize = shop ? vec2(4.2, 4.0) : vec2(2.4, 3.2);
          vec2 g = vec2(vUV.x, shop ? vUV.y : vUV.y - 4.0), cell = floor(g / cellSize), f = g - cell * cellSize;
          vec2 lo = shop ? vec2(0.35, 0.5) : vec2(0.45, 0.65), hi = shop ? vec2(3.85, 3.3) : vec2(1.95, 2.7);
          vec2 aa = max(abs(ux) + abs(uy), 1e-4);
          vec2 e = clamp((f - lo) / aa + 0.5, 0.0, 1.0) * clamp((hi - f) / aa + 0.5, 0.0, 1.0);
          float opening = e.x * e.y;
          if (opening > 0.0) {
            const float SET = 0.24;
            vec2 hit = f - vt.xy / max(vt.z, 0.12) * SET * (1.0 - smoothstep(60.0, 110.0, dist));
            vec3 pane;
            if (hit.x < lo.x || hit.y < lo.y || hit.x > hi.x || hit.y > hi.y) {
              pane = vec3(0.32) * ambient(n) * 0.4;                                // the side of the recess
            } else {
              vec2 toFrame = min(hit - lo, hi - hit);
              float bar = shop ? 9.0 : abs(hit.x - (lo.x + hi.x) * 0.5);
              vec2 lit2 = hit + lt.xy / max(lt.z, 0.05) * SET;
              float sunIn = lt.z > 0.0 && all(greaterThan(lit2, lo)) && all(lessThan(lit2, hi)) ? sh : 0.0;
              if (min(min(toFrame.x, toFrame.y), bar) < 0.055) pane = surface(vec3(0.5), n, v, 0.6, 0.0, sunIn, 0.6);
              else {
                float id = hash(cell + vInfo.y * 3.1);
                vec3 inside = id > 0.74 ? vec3(0.95, 0.62, 0.3) * (0.35 + 0.35 * hit.y / hi.y) : vec3(0.02, 0.025, 0.03);
                if (id < 0.3 && hit.y > mix(lo.y, hi.y, 0.45 + id)) inside = vec3(0.35) * ambient(n) * 0.5;   // blinds
                vec3 wobble = normalize(n + 0.012 * vec3(hash(cell) - 0.5, hash(cell + 9.0) - 0.5, hash(cell + 4.0) - 0.5));
                pane = inside + environment(reflect(-v, wobble), 0.05) * fresnel(0.16, dot(n, v));
              }
            }
            col = mix(col, pane, opening);
          }
        }
      }

      col *= 0.95;
      col = clamp(col * (2.51 * col + 0.03) / (col * (2.43 * col + 0.59) + 0.14), 0.0, 1.0);   // film-like contrast
      col = pow(col, vec3(1.0 / 2.2));
      col = mix(col, dot(col, vec3(0.3, 0.6, 0.1)) * (signal * 1.15 + 0.12), tint * 0.42);       // the signal washes over the city
      col = mix(col, skyBase(normalize(vec3(-v.x, max(-v.y, 0.0), -v.z))), smoothstep(60.0, 400.0, dist));
      result = vec4(look(col), 1.0);
    }`;

  const SHADOW_FRAGMENT = `#version 300 es
    precision highp float;
    in vec3 vPos, vLocal, vNormal, vColor;
    in vec2 vUV;
    flat in vec2 vInfo;
    uniform sampler2D leafMap;
    void main() { if (int(vInfo.x + 0.5) == ${LEAF} && texture(leafMap, vUV).a < 0.4) discard; }`;

  const DEPTH_FRAGMENT = `#version 300 es
    precision highp float;
    void main() {}`;
  const DEPTH_LEAVES_FRAGMENT = `#version 300 es
    precision highp float;
    in vec3 vPos, vLocal, vNormal, vColor;
    in vec2 vUV;
    flat in vec2 vInfo;
    uniform sampler2D leafMap;
    uniform vec3 eye;
    void main() {
      float dist = length(eye - vPos), a = texture(leafMap, vUV).a;
      if (int(vInfo.x + 0.5) == ${LEAF} && a < mix(0.5, 0.22, clamp(dist / 70.0, 0.0, 1.0))) discard;
    }`;

  const SKY_VERTEX = `#version 300 es
    uniform vec3 right, up, forward;
    out vec3 dir;
    void main() {
      vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
      dir = forward + right * p.x + up * p.y;
      gl_Position = vec4(p, 1.0, 1.0);
    }`;
  const SKY_FRAGMENT = `#version 300 es
    precision highp float;
    in vec3 dir;
    out vec4 result;
    ${SKY}
    ${PIXEL_LOOK}
    void main() { result = vec4(look(skyFull(normalize(dir))), 1.0); }`;

  function program(vs, fs) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    const u = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
      const name = gl.getActiveUniform(p, i).name;
      u[name] = gl.getUniformLocation(p, name);
    }
    return { p, u };
  }
  // Leaves have holes, which stops the graphics card skipping hidden pixels early, so they get their own version.
  const main = program(VERTEX, FRAGMENT), leafy = program(VERTEX, FRAGMENT.replace('#version 300 es', '#version 300 es\n    #define LEAVES'));
  const caster = program(VERTEX, SHADOW_FRAGMENT), sky = program(SKY_VERTEX, SKY_FRAGMENT);
  const depthOnly = program(VERTEX, DEPTH_FRAGMENT), depthLeaves = program(VERTEX, DEPTH_LEAVES_FRAGMENT);

  // ==================== Models on the graphics card ====================
  function describe(vao, mesh, start = 0, end = mesh.n) {
    const f = mesh.f, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = start; i < end; i += STRIDE) for (let k = 0; k < 3; k++) {
      if (f[i + k] < lo[k]) lo[k] = f[i + k];
      if (f[i + k] > hi[k]) hi[k] = f[i + k];
    }
    return {
      vao, first: start / STRIDE, count: (end - start) / STRIDE, top: hi[1],
      x: (lo[0] + hi[0]) / 2, y: (lo[1] + hi[1]) / 2, z: (lo[2] + hi[2]) / 2,
      radius: Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2,
    };
  }
  function vertexLayout() {
    [3, 3, 3, 2, 2].reduce((offset, size, i) => {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, size, gl.FLOAT, false, STRIDE * 4, offset * 4);
      return offset + size;
    }, 0);
  }
  // Puts the levels of detail of one model into one buffer.
  function upload(...meshes) {
    const vao = gl.createVertexArray(), total = meshes.reduce((sum, m) => sum + m.n, 0), all = writer(total);
    const out = meshes.map(m => {
      const start = all.n;
      all.f.set(m.f.subarray(0, m.n), start);
      all.n += m.n;
      return describe(vao, all, start, all.n);
    });
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, all.f.subarray(0, all.n), gl.STATIC_DRAW);
    vertexLayout();
    return out;
  }

  const plan = planCity();
  const levelsOf = build => upload(build(0), build(1), build(2));
  const models3D = {
    tree: [0, 1, 2].map(v => levelsOf(level => tree(v, level))),
    car: [[.45, .45, .46], [.05, .05, .055], [.2, .2, .21], [.32, .29, .25], [.08, .1, .13]].map(c => levelsOf(level => parkedCar(c, level))),
    lamp: [upload(streetLamp())],
  };
  // Racing cars: the full model, and a lighter one for shadows, reflections and long distances
  const carMeshes = [[.62, .66, .72], [.2, .025, .42]].map(c => upload(racingCar(c), racingCar(c, .4)));   // silver and violet: never signal colours
  const [archMesh] = upload(finishArch()), [groundMesh] = upload(buildGround());
  const emptyVao = gl.createVertexArray();

  // ---- Instanced rendering: every copy of a model at one level of detail is drawn in a single call ----
  const groups = [];                        // one per model and level of detail
  const instanceBuffer = gl.createBuffer();
  let instances = new Float32Array(4 * 4096), instanceCount = 0;
  gl.bindBuffer(gl.ARRAY_BUFFER, instanceBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, instances.byteLength, gl.DYNAMIC_DRAW);
  for (const [kind, variants] of Object.entries(models3D)) for (const levels of variants) {
    levels.base = groups.length;
    for (const mesh of levels) groups.push({ vao: mesh.vao, first: mesh.first, count: mesh.count, leafy: kind === 'tree' });
    gl.bindVertexArray(levels[0].vao);
    gl.enableVertexAttribArray(PLACE);
    gl.vertexAttribDivisor(PLACE, 1);
  }
  const props = plan.props.map(({ kind, s, x, yaw, scale: k, variant }) => {
    const levels = models3D[kind][variant], street = at(s), [px, , pz] = placeAt(s)(x, 0, 0), mesh = levels[0];
    const angle = Math.atan2(street.sin, street.cos) + yaw, c = Math.cos(angle) * k, n = Math.sin(angle) * k;
    return {
      s, px, pz, c, n, base: levels.base, levels: levels.length, reach: REACH[kind], top: mesh.top * k, radius: mesh.radius * k, hidden: 0,
      x: px + c * mesh.x - n * mesh.z, y: mesh.y * k, z: pz + n * mesh.x + c * mesh.z,
    };
  }).sort((a, b) => a.s - b.s);

  // ==================== Chunk streaming ====================
  // Only the street around the cars is kept on the graphics card. Chunks ahead are built a little at a
  // time, and the buffers of chunks left behind are reused, so a drive never has to stop to load.
  const KEEP_BEHIND = 170, NEED_AHEAD = 450, FETCH_AHEAD = 640;
  const scratch = writer(STRIDE * 12000), freeSlots = [];
  const active = [];                        // chunks on the graphics card, in street order
  let building = null, nextPiece = 0, center = 0, startToo = false, version = 0, propFrom = 0, propTo = 0;

  const within = (chunk, s, ahead) => chunk.end > s - KEEP_BEHIND && chunk.start < s + ahead;
  const wanted = (chunk, ahead) => within(chunk, center, ahead) || (startToo && within(chunk, 0, NEED_AHEAD));

  function finishChunk(chunk) {
    let slot = freeSlots.pop();
    if (!slot) {
      slot = { vao: gl.createVertexArray(), buffer: gl.createBuffer(), size: 0 };
      gl.bindVertexArray(slot.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, slot.buffer);
      vertexLayout();
    }
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, slot.buffer);
    if (slot.size < scratch.n) {
      slot.size = Math.ceil(scratch.n * 1.15);
      gl.bufferData(gl.ARRAY_BUFFER, slot.size * 4, gl.STATIC_DRAW);
    }
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, scratch.f, 0, scratch.n);
    chunk.slot = slot;
    let i = active.length;
    active.push(chunk);
    for (; i > 0 && active[i - 1].start > chunk.start; i--) active[i] = active[i - 1];
    active[i] = chunk;
    version++;
  }
  // Builds until the time budget runs out. Returns true while there is more to do.
  function buildSome(budget, ahead) {
    const began = performance.now();
    for (;;) {
      if (!building) {
        for (const chunk of plan.chunks) if (!chunk.slot && wanted(chunk, ahead)) { building = chunk; break; }
        if (!building) return false;
        nextPiece = scratch.n = 0;
      }
      while (nextPiece < building.pieces.length) {
        const piece = building.pieces[nextPiece++], start = scratch.n;
        piece.make(scratch);
        Object.assign(piece, describe(null, scratch, start));
        if (performance.now() - began > budget) return true;
      }
      finishChunk(building);
      building = null;
    }
  }
  function stream(s) {
    center = s;
    for (let i = active.length - 1; i >= 0; i--) if (!wanted(active[i], FETCH_AHEAD)) {
      freeSlots.push(active[i].slot);
      active[i].slot = null;
      active.splice(i, 1);
      version++;
    }
    let missing = false;                    // only after a jump, such as a new race
    for (const chunk of plan.chunks) if (!chunk.slot && within(chunk, s, NEED_AHEAD)) missing = true;
    if (missing) buildSome(Infinity, NEED_AHEAD);
    propFrom = 0;
    while (propFrom < props.length && props[propFrom].s < s - KEEP_BEHIND) propFrom++;
    propTo = propFrom;
    while (propTo < props.length && props[propTo].s < s + 290) propTo++;
  }
  // Fetches chunks while nobody is driving.
  let idle = 0;
  function fetchIdle() {
    if (idle) return;
    idle = setTimeout(() => { idle = 0; if (buildSome(3, FETCH_AHEAD)) fetchIdle(); }, 30);
  }

  // Texture units: 0-3 scans, 4 shadows, 5 leaves, 6 reflections
  const texture = (unit, target, setup) => {
    const t = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(target, t);
    setup();
    return t;
  };
  const filter = (target, min, mag, wrap) => {
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, min);
    gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, mag);
    gl.texParameteri(target, gl.TEXTURE_WRAP_S, wrap);
    gl.texParameteri(target, gl.TEXTURE_WRAP_T, wrap);
  };

  const shadowTex = texture(4, gl.TEXTURE_2D_ARRAY, () => {
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE, 3);
    filter(gl.TEXTURE_2D_ARRAY, gl.LINEAR, gl.LINEAR, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
  });
  const shadowBuffers = [0, 1, 2].map(i => {
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, shadowTex, 0, i);
    return fb;
  });

  const cube = size => texture(6, gl.TEXTURE_CUBE_MAP, () => {
    gl.texStorage2D(gl.TEXTURE_CUBE_MAP, Math.log2(size) + 1, gl.RGBA8, size, size);
    filter(gl.TEXTURE_CUBE_MAP, gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR, gl.CLAMP_TO_EDGE);
  });
  const blankCube = cube(1), cubes = [cube(REFLECTION_SIZE), cube(REFLECTION_SIZE)];
  const cubeDepth = gl.createRenderbuffer();
  gl.bindRenderbuffer(gl.RENDERBUFFER, cubeDepth);
  gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, REFLECTION_SIZE, REFLECTION_SIZE);
  const cubeBuffer = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, cubeBuffer);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, cubeDepth);
  const FACES = [[[1, 0, 0], [0, -1, 0]], [[-1, 0, 0], [0, -1, 0]], [[0, 1, 0], [0, 0, 1]], [[0, -1, 0], [0, 0, -1]], [[0, 0, 1], [0, -1, 0]], [[0, 0, -1], [0, -1, 0]]];

  async function loadScans() {
    const open = async src => { const img = new Image(); img.src = src; await img.decode(); return img; };
    const surfaces = await Promise.all(['asphalt', 'brick', 'brick2', 'paving'].map(n => Promise.all(SCANS[n].map(open))));
    const [leafColor, leafShape] = await Promise.all(SCANS.leaf.map(open));
    const aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    const sharpen = target => aniso && gl.texParameterf(target, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    for (let map = 0; map < 4; map++) texture(map, gl.TEXTURE_2D_ARRAY, () => {
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 11, gl.RGBA8, 1024, 1024, 4);
      surfaces.forEach((maps, layer) => gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, layer, 1024, 1024, 1, gl.RGBA, gl.UNSIGNED_BYTE, maps[map]));
      gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
      filter(gl.TEXTURE_2D_ARRAY, gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR, gl.REPEAT);
      sharpen(gl.TEXTURE_2D_ARRAY);
    });
    const S = 512, c = Object.assign(document.createElement('canvas'), { width: S, height: S }).getContext('2d', { willReadFrequently: true });
    const pixels = img => { c.drawImage(img, 0, 0, S, S); return c.getImageData(0, 0, S, S).data; };
    const rgba = pixels(leafColor), shape = pixels(leafShape);
    for (let i = 0; i < rgba.length; i += 4) rgba[i + 3] = shape[i];
    texture(5, gl.TEXTURE_2D, () => {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, S, S, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(rgba.buffer));
      gl.generateMipmap(gl.TEXTURE_2D);
      filter(gl.TEXTURE_2D, gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR, gl.CLAMP_TO_EDGE);
    });
    loaded = true;
  }

  for (const prog of [main, leafy, caster, depthLeaves]) {
    gl.useProgram(prog.p);
    Object.entries({ colorMap: 0, normalMap: 1, roughMap: 2, heightMap: 3, shadowMap: 4, leafMap: 5, reflection: 6 })
      .forEach(([name, unit]) => prog.u[name] && gl.uniform1i(prog.u[name], unit));
  }

  // ==================== Culling ====================
  // Everything below runs many times per frame, so it reuses the same arrays and objects throughout.
  const multi = gl.getExtension('WEBGL_multi_draw');
  const newView = () => ({
    m: new Float32Array(16), planes: new Float32Array(24), eye: new Float32Array(3), f: new Float32Array(3), r: new Float32Array(3), u: new Float32Array(3),
    tanX: 1, tanY: 1, firsts: new Int32Array(256), counts: new Int32Array(256), chunks: 0, slots: new Array(24).fill(null), from: new Int32Array(25),
    groupFrom: new Int32Array(groups.length), groupCount: new Int32Array(groups.length),
  });
  const mainView = newView(), shadowViews = SPLITS.map(newView), cubeViews = [0, 1].map(() => Array.from({ length: 6 }, newView));
  let pickedProp = new Int32Array(1024), pickedGroup = new Int32Array(1024);
  const filled = new Int32Array(groups.length);
  let frame = 0;

  function setPlanes(view) {
    const { m, planes } = view;
    for (let i = 0; i < 6; i++) {
      const row = i >> 1, sign = i & 1 ? -1 : 1;
      const a = m[3] + sign * m[row], b = m[7] + sign * m[4 + row], c = m[11] + sign * m[8 + row], d = m[15] + sign * m[12 + row], l = Math.hypot(a, b, c);
      planes[i * 4] = a / l; planes[i * 4 + 1] = b / l; planes[i * 4 + 2] = c / l; planes[i * 4 + 3] = d / l;
    }
  }
  function aim(view, ex, ey, ez, fx, fy, fz, ux, uy, uz, tanY, aspect) {
    const { m, eye, f, r, u } = view;
    let l = Math.hypot(fx, fy, fz);
    f[0] = fx / l; f[1] = fy / l; f[2] = fz / l;
    r[0] = f[1] * uz - f[2] * uy; r[1] = f[2] * ux - f[0] * uz; r[2] = f[0] * uy - f[1] * ux;
    l = Math.hypot(r[0], r[1], r[2]);
    r[0] /= l; r[1] /= l; r[2] /= l;
    u[0] = r[1] * f[2] - r[2] * f[1]; u[1] = r[2] * f[0] - r[0] * f[2]; u[2] = r[0] * f[1] - r[1] * f[0];
    eye[0] = ex; eye[1] = ey; eye[2] = ez;
    view.tanY = tanY; view.tanX = tanY * aspect;
    const near = .3, far = 700, A = (far + near) / (near - far), B = 2 * far * near / (near - far);
    for (let i = 0; i < 3; i++) { m[i * 4] = r[i] / view.tanX; m[i * 4 + 1] = u[i] / tanY; m[i * 4 + 2] = -f[i] * A; m[i * 4 + 3] = f[i]; }
    const re = r[0] * ex + r[1] * ey + r[2] * ez, ue = u[0] * ex + u[1] * ey + u[2] * ez, fe = f[0] * ex + f[1] * ey + f[2] * ez;
    m[12] = -re / view.tanX; m[13] = -ue / tanY; m[14] = fe * A + B; m[15] = -fe;
    setPlanes(view);
  }
  function inside(p, item) {
    const { x, y, z } = item, edge = -item.radius;
    for (let i = 0; i < 24; i += 4) if (p[i] * x + p[i + 1] * y + p[i + 2] * z + p[i + 3] <= edge) return false;
    return true;
  }

  // Lists what one view needs: building and street ranges per chunk, and props grouped by model.
  // reach shortens every drawing distance; coarser skips that many levels of detail.
  function collect(view, eye, reach, coarser, occlusion) {
    const { planes, firsts, counts, groupFrom, groupCount } = view;
    if (occlusion) hideOccluded(planes, eye);
    const ex = eye[0], ey = eye[1], ez = eye[2];
    let r = 0;
    view.chunks = 0;
    for (let k = 0; k < active.length; k++) {
      const pieces = active[k].pieces, from = r;
      let end = -1;
      for (let i = 0; i < pieces.length; i++) {
        const p = pieces[i], dx = p.x - ex, dy = p.y - ey, dz = p.z - ez, far = REACH.building * reach + p.radius;
        if (dx * dx + dy * dy + dz * dz > far * far || !inside(planes, p) || (occlusion && p.hidden === frame)) continue;
        if (p.first === end) counts[r - 1] += p.count;                             // neighbours join into one range
        else { firsts[r] = p.first; counts[r++] = p.count; }
        end = p.first + p.count;
      }
      if (r > from) { view.slots[view.chunks] = active[k].slot; view.from[view.chunks++] = from; }
    }
    view.from[view.chunks] = r;

    groupCount.fill(0);
    let n = 0;
    for (let i = propFrom; i < propTo; i++) {
      const p = props[i], dist = Math.hypot(p.x - ex, p.y - ey, p.z - ez) - p.radius;
      if (dist > p.reach * reach || !inside(planes, p) || (occlusion && p.hidden === frame)) continue;
      const level = Math.min((dist < LOD_AT[0] ? 0 : dist < LOD_AT[1] ? 1 : 2) + coarser, p.levels - 1);
      pickedProp[n] = i;
      pickedGroup[n++] = p.base + level;
      groupCount[p.base + level]++;
    }
    if ((instanceCount + n) * 4 > instances.length) { const bigger = new Float32Array(instances.length * 2); bigger.set(instances); instances = bigger; }
    for (let g = 0; g < groups.length; g++) { groupFrom[g] = instanceCount; filled[g] = instanceCount; instanceCount += groupCount[g]; }
    for (let i = 0; i < n; i++) {
      const p = props[pickedProp[i]], o = filled[pickedGroup[i]]++ * 4;
      instances[o] = p.px; instances[o + 1] = p.pz; instances[o + 2] = p.c; instances[o + 3] = p.n;
    }
  }

  // Occlusion culling. Buildings stand on the ground, so in each compass direction it is enough to
  // remember how high the nearer ones reach. Anything lower than that all the way across is hidden.
  const BINS = 720, PER_BIN = 2 * Math.PI / BINS, horizon = new Float32Array(BINS);
  const bin = i => ((i % BINS) + BINS) % BINS;
  const newPool = make => ({ list: [], n: 0, next() { return this.list[this.n++] || (this.list[this.n - 1] = make()); } });
  const blocks = newPool(() => ({ from: 0, to: 0, key: 0, rise: 0 })), queue = newPool(() => ({ item: null, dist: 0, angle: 0, key: 0 }));
  function sortPool({ list, n }) {          // insertion sort: no memory use, and quick because the order barely changes
    for (let i = 1; i < n; i++) {
      const v = list[i];
      let j = i - 1;
      for (; j >= 0 && list[j].key > v.key; j--) list[j + 1] = list[j];
      list[j + 1] = v;
    }
  }
  function consider(item, planes, eye) {
    const x = item.x - eye[0], z = item.z - eye[2], dist = Math.hypot(x, z);
    if (dist - item.radius > REACH.building || !inside(planes, item)) return;
    const q = queue.next(), angle = Math.atan2(z, x);
    q.item = item; q.dist = dist; q.angle = angle; q.key = dist - item.radius;
    if (!item.block) return;
    let lo = Infinity, hi = -Infinity, far = 0;
    const c = item.block.corners;
    for (let i = 0; i < 4; i++) {
      const cx = c[i][0] - eye[0], cz = c[i][2] - eye[2];
      let turn = Math.atan2(cz, cx) - angle;
      turn -= 2 * Math.PI * Math.round(turn / (2 * Math.PI));
      if (turn < lo) lo = turn;
      if (turn > hi) hi = turn;
      far = Math.max(far, Math.hypot(cx, cz));
    }
    if (hi - lo >= Math.PI) return;
    const b = blocks.next();
    b.from = Math.ceil((angle + lo) / PER_BIN); b.to = Math.floor((angle + hi) / PER_BIN); b.key = far; b.rise = (item.block.height - eye[1]) / far;
  }
  function hideOccluded(planes, eye) {
    horizon.fill(-1e9);
    blocks.n = queue.n = 0;
    for (let k = 0; k < active.length; k++) { const { pieces } = active[k]; for (let i = 0; i < pieces.length; i++) consider(pieces[i], planes, eye); }
    for (let i = propFrom; i < propTo; i++) consider(props[i], planes, eye);
    sortPool(blocks);
    sortPool(queue);
    let next = 0;
    for (let q = 0; q < queue.n; q++) {
      const { item, dist, angle, key } = queue.list[q];
      if (key <= 0) continue;
      for (; next < blocks.n && blocks.list[next].key <= key; next++) {             // only buildings wholly in front can hide it
        const b = blocks.list[next];
        for (let i = b.from; i < b.to; i++) { const j = bin(i); if (b.rise > horizon[j]) horizon[j] = b.rise; }
      }
      const above = item.top - eye[1], rise = above / (above > 0 ? key : dist + item.radius);
      const spread = Math.asin(Math.min(1, item.radius / dist)), end = Math.floor((angle + spread) / PER_BIN);
      let seen = false;
      for (let i = Math.floor((angle - spread) / PER_BIN); i <= end && !seen; i++) seen = horizon[bin(i)] < rise;
      if (!seen) item.hidden = frame;
    }
  }

  // ==================== Drawing ====================
  let loaded = false, archAt = null;
  const cars = [0, 1].map(() => ({ x: 0, z: 0, cos: 1, sin: 0 })), arch = { x: 0, z: 0, cos: 1, sin: 0 };
  function stand(out, s, x) {
    const i = Math.max(0, Math.min(route.length - 2, s - START)), k = Math.floor(i), t = i - k, a = route[k], b = route[k + 1];
    const angle = a.angle + (b.angle - a.angle) * t;
    out.cos = Math.cos(angle); out.sin = Math.sin(angle);
    out.x = a.x + (b.x - a.x) * t + out.cos * x;
    out.z = a.z + (b.z - a.z) * t + out.sin * x;
    return out;
  }

  function drawOne(mesh, place) {
    gl.vertexAttrib4f(PLACE, place.x, place.z, place.cos, place.sin);
    gl.bindVertexArray(mesh.vao);
    gl.drawArrays(gl.TRIANGLES, mesh.first, mesh.count);
  }
  function drawStreet(view, ground) {
    gl.vertexAttrib4f(PLACE, 0, 0, 1, 0);
    for (let k = 0; k < view.chunks; k++) {
      gl.bindVertexArray(view.slots[k].vao);
      const from = view.from[k], n = view.from[k + 1] - from;
      if (multi) multi.multiDrawArraysWEBGL(gl.TRIANGLES, view.firsts, from, view.counts, from, n);
      else for (let i = from; i < from + n; i++) gl.drawArrays(gl.TRIANGLES, view.firsts[i], view.counts[i]);
    }
    if (ground) { gl.bindVertexArray(groundMesh.vao); gl.drawArrays(gl.TRIANGLES, 0, groundMesh.count); }
  }
  function drawProps(view, leaves) {
    for (let g = 0; g < groups.length; g++) {
      const group = groups[g], n = view.groupCount[g];
      if (!n || group.leafy !== leaves) continue;
      gl.bindVertexArray(group.vao);
      gl.vertexAttribPointer(PLACE, 4, gl.FLOAT, false, 0, view.groupFrom[g] * 16);
      gl.drawArraysInstanced(gl.TRIANGLES, group.first, group.count, n);
    }
  }
  function use(prog, view) {
    gl.useProgram(prog.p);
    gl.uniformMatrix4fv(prog.u.view, false, view.m);
    if (prog.u.eye) gl.uniform3fv(prog.u.eye, view.eye);
  }

  const SHADOW_X = norm(cross([0, 1, 0], SUN)), SHADOW_Y = cross(SUN, SHADOW_X), SHADOW_DEPTH = 220;
  const lightMatrices = new Float32Array(48), texels = new Float32Array(3);
  function aimShadows(cam) {
    const wide = Math.hypot(cam.tanX, cam.tanY), X = SHADOW_X, Y = SHADOW_Y;
    for (let i = 0; i < 3; i++) {
      const far = SPLITS[i], near = i ? SPLITS[i - 1] * .85 : .3, mid = (near + far) / 2, { m } = shadowViews[i];
      const radius = Math.ceil(Math.hypot(far - mid, far * wide)), step = 2 * radius / SHADOW_SIZE;
      const x = cam.eye[0] + cam.f[0] * mid, y = cam.eye[1] + cam.f[1] * mid, z = cam.eye[2] + cam.f[2] * mid;
      // whole-pixel steps stop shadows shimmering as the camera moves
      const cx = Math.round((x * X[0] + y * X[1] + z * X[2]) / step) * step, cy = Math.round((x * Y[0] + y * Y[1] + z * Y[2]) / step) * step;
      for (let k = 0; k < 3; k++) { m[k * 4] = X[k] / radius; m[k * 4 + 1] = Y[k] / radius; m[k * 4 + 2] = -SUN[k] / SHADOW_DEPTH; m[k * 4 + 3] = 0; }
      m[12] = -cx / radius; m[13] = -cy / radius; m[14] = (x * SUN[0] + y * SUN[1] + z * SUN[2]) / SHADOW_DEPTH; m[15] = 1;
      setPlanes(shadowViews[i]);
      lightMatrices.set(m, i * 16);
      texels[i] = step;
      collect(shadowViews[i], cam.eye, .7, i, false);
    }
  }
  function drawShadows() {
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    gl.viewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1.5, 3);
    for (let i = 0; i < 3; i++) {
      const view = shadowViews[i];
      gl.bindFramebuffer(gl.FRAMEBUFFER, shadowBuffers[i]);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      use(depthOnly, view);
      drawStreet(view, false);
      drawOne(carMeshes[0][1], cars[0]);
      drawOne(carMeshes[1][1], cars[1]);
      if (archAt !== null) drawOne(archMesh, arch);
      drawProps(view, false);
      use(caster, view);
      drawProps(view, true);
    }
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, shadowTex);
    gl.activeTexture(gl.TEXTURE6);
  }

  const skyAxis = new Float32Array(3);
  function drawSky(view) {
    gl.useProgram(sky.p);
    gl.uniform3fv(sky.u.forward, view.f);
    for (let i = 0; i < 3; i++) skyAxis[i] = view.r[i] * view.tanX;
    gl.uniform3fv(sky.u.right, skyAxis);
    for (let i = 0; i < 3; i++) skyAxis[i] = view.u[i] * view.tanY;
    gl.uniform3fv(sky.u.up, skyAxis);
    gl.bindVertexArray(emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function aimReflections(i) {
    for (let face = 0; face < 6; face++) {
      const [f, u] = FACES[face], view = cubeViews[i][face];
      aim(view, cars[i].x, 1, cars[i].z, f[0], f[1], f[2], u[0], u[1], u[2], 1, 1);
      collect(view, view.eye, .35, 1, false);
    }
  }
  function drawReflections(i) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, cubeBuffer);
    gl.viewport(0, 0, REFLECTION_SIZE, REFLECTION_SIZE);
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, blankCube);
    for (let face = 0; face < 6; face++) {
      const view = cubeViews[i][face];
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + face, cubes[i], 0);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      use(main, view);
      gl.uniform1f(main.u.simple, 1);
      drawOne(carMeshes[1 - i][1], cars[1 - i]);
      if (archAt !== null) drawOne(archMesh, arch);
      drawStreet(view, true);
      drawProps(view, false);
      use(leafy, view);
      gl.uniform1f(leafy.u.simple, 1);
      drawProps(view, true);
      drawSky(view);
    }
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, cubes[i]);
    gl.generateMipmap(gl.TEXTURE_CUBE_MAP);
  }

  function drawMain() {
    const view = mainView, level = i => Math.hypot(cars[i].x - view.eye[0], cars[i].z - view.eye[2]) > 60 ? 1 : 0;
    const near0 = carMeshes[0][level(0)], near1 = carMeshes[1][level(1)];
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    // First find out which surface is in front at every pixel, which is cheap...
    gl.colorMask(false, false, false, false);
    use(depthOnly, view);
    drawOne(near0, cars[0]);
    drawOne(near1, cars[1]);
    if (archAt !== null) drawOne(archMesh, arch);
    drawStreet(view, true);
    drawProps(view, false);
    use(depthLeaves, view);
    drawProps(view, true);
    gl.colorMask(true, true, true, true);
    // ...then do the expensive lighting only for those.
    gl.depthMask(false);
    gl.depthFunc(gl.EQUAL);
    use(main, view);
    gl.uniform1f(main.u.simple, 0);
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, cubes[0]);                                  // each car mirrors its own surroundings
    drawOne(near0, cars[0]);
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, cubes[1]);
    drawOne(near1, cars[1]);
    if (archAt !== null) drawOne(archMesh, arch);
    drawStreet(view, true);
    drawProps(view, false);
    drawProps(view, true);
    gl.depthFunc(gl.LEQUAL);
    drawSky(view);
    gl.depthMask(true);
  }

  // moving: true during a drive. finishAt: where the finish arch stands, or null.
  const lensOff = [.12, .12, .13], eyeAt = { x: 0, z: 0, cos: 1, sin: 0 }, targetAt = { x: 0, z: 0, cos: 1, sin: 0 };
  let turn = 0, detail = 1, still = '', pixel = false;
  function draw(distances, signal, moving, finishAt) {
    if (!loaded || gl.isContextLost()) return;
    const ratio = pixel ? 1 / Math.max(2, Math.round(canvas.clientHeight / PIXEL_ROWS)) : Math.min(devicePixelRatio || 1, 1) * detail;
    const w = Math.max(1, Math.round(canvas.clientWidth * ratio)), h = Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

    // Chase camera: behind the car in last place, so both cars are in view.
    const last = Math.min(distances[0], distances[1]), back = 9.5 * Math.max(1, Math.min(1.6, 1.5 * h / w));     // further back in narrow windows
    startToo = finishAt !== null;           // a new race may start soon
    stream(last);
    if (moving) buildSome(1, FETCH_AHEAD); else fetchIdle();
    frame++;
    instanceCount = 0;
    archAt = finishAt;
    if (finishAt !== null) stand(arch, finishAt, 0);
    stand(cars[0], distances[0], -LANE);
    stand(cars[1], distances[1], LANE);
    stand(eyeAt, last - back, 0);
    stand(targetAt, last + 14, 0);
    const eyeY = 3.7 * Math.sqrt(back / 9.5);
    aim(mainView, eyeAt.x, eyeY, eyeAt.z, targetAt.x - eyeAt.x, 2.6 - eyeY, targetAt.z - eyeAt.z, 0, 1, 0, Math.tan(.47), w / h);

    // When only the signal colour changed, last time's shadows are still right.
    const scene = moving ? '' : `${distances[0]} ${distances[1]} ${w} ${h} ${finishAt} ${version}`;
    const newShadows = moving || scene !== still;
    still = scene;
    // While driving, refresh one car's reflections per frame to keep the speed up.
    const first = moving ? turn++ % 2 : 0, both = !moving;
    if (newShadows) aimShadows(mainView);
    aimReflections(first);
    if (both) aimReflections(1);
    collect(mainView, mainView.eye, 1, 0, true);

    gl.bindBuffer(gl.ARRAY_BUFFER, instanceBuffer);                                 // stays bound: drawProps() points into it
    gl.bufferData(gl.ARRAY_BUFFER, instances, gl.DYNAMIC_DRAW, 0, Math.max(4, instanceCount * 4));

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.activeTexture(gl.TEXTURE6);
    if (newShadows) drawShadows();
    const tint = signal ? 1 : 0, colour = signal || DAY;
    gl.useProgram(sky.p);
    gl.uniform3fv(sky.u.signal, colour);
    gl.uniform3fv(sky.u.sun, SUN);
    gl.uniform1f(sky.u.tint, tint);
    gl.uniform1f(sky.u.pixel, pixel ? 1 : 0);
    for (const prog of LIT) {
      const { p, u } = prog;
      gl.useProgram(p);
      gl.uniform3fv(u.signal, colour);
      gl.uniform3fv(u.sun, SUN);
      gl.uniform1f(u.tint, tint);
      gl.uniform1f(u.pixel, pixel ? 1 : 0);
      gl.uniformMatrix4fv(u['lightView[0]'], false, lightMatrices);
      gl.uniform3fv(u.texel, texels);
      gl.uniform3fv(u.splits, SPLITS);
      gl.uniform3fv(u.viewEye, mainView.eye);
      gl.uniform3fv(u.viewForward, mainView.f);
      gl.uniform3fv(u.lens, signal || lensOff);
    }
    drawReflections(first);
    if (both) drawReflections(1);
    drawMain();
  }
  const LIT = [main, leafy], DAY = [.8, .84, .87];

  // ==================== Adaptive quality ====================
  // Only the drawing resolution adapts. It changes between drives, where a change can't cause a stutter,
  // unless a drive is running very badly. The full resolution comes back when there is time to spare.
  const times = new Float32Array(400);
  let timed = 0, terrible = 0, smooth = 0;
  function resize(to) { detail = Math.max(.6, Math.min(1, to)); terrible = smooth = 0; }
  function frameTook(msPerFrame) {
    if (pixel) return;                      // already very few pixels
    if (timed < times.length) times[timed++] = msPerFrame;
    terrible = msPerFrame > 45 ? terrible + 1 : 0;
    if (terrible >= 12) { resize(detail * .8); timed = 0; }
  }
  function driveEnded() {
    if (timed > 20) {
      const sorted = times.subarray(0, timed).sort(), typical = sorted[timed >> 1], slow = sorted[Math.floor(timed * .85)];
      if (typical > 18.5 || slow > 26) resize(detail * .87);
      else if (slow < 18.5 && detail < 1 && ++smooth >= 2) resize(detail / .93);
    }
    timed = 0;
  }

  stream(0);
  function setPixel(on) { pixel = on; }
  return { draw, frameTook, driveEnded, setPixel, ready: loadScans() };
})();
