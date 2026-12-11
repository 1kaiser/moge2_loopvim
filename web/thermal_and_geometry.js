/**
 * Pure ES module for LoopViM + MoGe-3/2 geometry unprojection, greedy max-overlap panoramic fusion,
 * HT-203U raw radiometric thermal calibration/fusion, 0%-grey Thermal-Only triangulation,
 * and binary GLB / Radiometric PLY exporters (zero DOM dependencies).
 */

export const RAW_W = 256;
export const RAW_H = 192;
export const MOGE_OUT_H = 480;
export const MOGE_OUT_W = 640;
export const SOLV_H = 378;
export const SOLV_W = 504;
export const MIN_DEPTH_M = 0.05;

export const RGB_CALIB = {
  fx: 508.10822476827457,
  cx: 320.0,
  cy: 240.0,
  k1: -0.0032288857425019535,
};

export const DEPTH_F2_13DOF = {
  params9: [296.03216, 131.9643, 99.99364, -0.00195, -0.02535, -0.01666, -0.09915, 0.00784, -0.07232],
  dist4: [-0.42366, 0.10111, -0.00368, -0.00013],
};

export const COOL_GRAY_RGB = [196, 202, 214];
export const PANO_R_MAX_M = 26.0;
export const PANO_Y_MIN_M = -1.2;
export const PANO_Y_MAX_M = 11.5;

export const IRONBOW_WHITE_BG_ANCHORS = [
  [0.00, [0, 0, 10]],
  [0.15, [20, 0, 90]],
  [0.30, [90, 0, 120]],
  [0.45, [180, 0, 100]],
  [0.60, [230, 60, 20]],
  [0.75, [250, 150, 0]],
  [0.90, [250, 220, 100]],
  [1.00, [255, 236, 130]],
];

export function percentileOf(arr, qPct) {
  if (!arr || !arr.length) return 0;
  const sorted = Float64Array.from(arr).sort();
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * (qPct / 100.0))));
  return sorted[idx];
}

export function medianOf(arr) {
  if (!arr || !arr.length) return 0;
  const sorted = Float64Array.from(arr).sort();
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

export function rawToCelsius(rawU16Val) {
  return (rawU16Val - 4405.0) * 0.0373349 + 3.9;
}

export function parseRawThermalU16(arrayBuffer) {
  const expectedBytes = RAW_W * RAW_H * 2;
  const view = arrayBuffer instanceof Uint8Array
    ? new DataView(arrayBuffer.buffer, arrayBuffer.byteOffset, arrayBuffer.byteLength)
    : new DataView(arrayBuffer);
  if (view.byteLength !== expectedBytes) {
    throw new Error(`Invalid HT-203U .raw byte length: expected ${expectedBytes}, got ${view.byteLength}`);
  }
  const n = RAW_W * RAW_H;
  const rawU16 = new Uint16Array(n);
  const tempC = new Float32Array(n);
  let minC = Infinity;
  let maxC = -Infinity;
  for (let i = 0; i < n; i++) {
    const u = view.getUint16(i * 2, true);
    rawU16[i] = u;
    const t = rawToCelsius(u);
    tempC[i] = t;
    if (t < minC) minC = t;
    if (t > maxC) maxC = t;
  }
  return { rawU16, tempC, minC, medianC: medianOf(tempC), maxC };
}

export function ironbowWhiteBgColor(tNorm) {
  const x = Math.max(0.0, Math.min(1.0, tNorm));
  for (let i = 0; i < IRONBOW_WHITE_BG_ANCHORS.length - 1; i++) {
    const [x0, c0] = IRONBOW_WHITE_BG_ANCHORS[i];
    const [x1, c1] = IRONBOW_WHITE_BG_ANCHORS[i + 1];
    if (x <= x1 || i === IRONBOW_WHITE_BG_ANCHORS.length - 2) {
      const f = Math.max(0.0, Math.min(1.0, (x - x0) / Math.max(x1 - x0, 1e-6)));
      return [
        Math.round(c0[0] + f * (c1[0] - c0[0])),
        Math.round(c0[1] + f * (c1[1] - c0[1])),
        Math.round(c0[2] + f * (c1[2] - c0[2])),
      ];
    }
  }
  return [255, 236, 130];
}

export function applyIronbowWhiteBg(tempC, tLo, tHi) {
  const n = tempC.length;
  const out = new Uint8Array(n * 3);
  const span = Math.max(tHi - tLo, 0.5);
  for (let i = 0; i < n; i++) {
    const t = tempC[i];
    if (!Number.isFinite(t)) {
      out[3 * i] = COOL_GRAY_RGB[0];
      out[3 * i + 1] = COOL_GRAY_RGB[1];
      out[3 * i + 2] = COOL_GRAY_RGB[2];
    } else {
      const [r, g, b] = ironbowWhiteBgColor((t - tLo) / span);
      out[3 * i] = r;
      out[3 * i + 1] = g;
      out[3 * i + 2] = b;
    }
  }
  return out;
}

export function unitVectorNormDeviation(vec3Array, stride = 4) {
  const nVec = Math.floor(vec3Array.length / 3);
  if (nVec === 0) return Infinity;
  let sumDev = 0.0;
  let count = 0;
  const step = Math.max(1, stride | 0);
  for (let i = 0; i < nVec; i += step) {
    const x = vec3Array[3 * i], y = vec3Array[3 * i + 1], z = vec3Array[3 * i + 2];
    const norm = Math.hypot(x, y, z);
    if (!Number.isFinite(norm)) return Infinity;
    sumDev += Math.abs(norm - 1.0);
    count++;
  }
  return count > 0 ? sumDev / count : Infinity;
}

export function disambiguateMoGeOutputs(arrays, H = MOGE_OUT_H, W = MOGE_OUT_W, requireScalar = false) {
  const nPix = H * W;
  const vec3Idx = [];
  let idxMask = -1;
  let idxScalar = -1;
  for (let i = 0; i < arrays.length; i++) {
    const len = arrays[i] ? arrays[i].length : 0;
    if (len === nPix * 3) vec3Idx.push(i);
    else if (len === nPix) idxMask = i;
    else if (len === 1) idxScalar = i;
  }
  if (vec3Idx.length !== 2 || idxMask < 0) {
    throw new Error(`Unexpected MoGe output lengths: ${arrays.map((a) => (a ? a.length : 0)).join(",")}`);
  }
  if (requireScalar && idxScalar < 0) {
    throw new Error(`Missing metric_scale scalar in MoGe outputs`);
  }
  const dev0 = unitVectorNormDeviation(arrays[vec3Idx[0]], 4);
  const dev1 = unitVectorNormDeviation(arrays[vec3Idx[1]], 4);
  const idxNrm = dev0 <= dev1 ? vec3Idx[0] : vec3Idx[1];
  const idxPts = dev0 <= dev1 ? vec3Idx[1] : vec3Idx[0];
  return {
    idxPts,
    idxNrm,
    idxMask,
    idxScale: idxScalar,
    normalDev: Math.min(dev0, dev1),
    pointsDev: Math.max(dev0, dev1),
  };
}

export function rawCoordAndDeltaToPoints(rawCoord, deltaLogZ, H = MOGE_OUT_H, W = MOGE_OUT_W) {
  const nPix = H * W;
  const out = new Float32Array(nPix * 3);
  for (let i = 0; i < nPix; i++) {
    const rx = rawCoord[3 * i], ry = rawCoord[3 * i + 1], rzLog = rawCoord[3 * i + 2];
    const dl = deltaLogZ && Number.isFinite(deltaLogZ[i]) ? deltaLogZ[i] : 0.0;
    const logZ = Math.max(-20.0, Math.min(15.0, rzLog + dl));
    const z = Math.exp(logZ);
    out[3 * i] = rx * z;
    out[3 * i + 1] = ry * z;
    out[3 * i + 2] = z;
  }
  return out;
}

export function recoverFocalShift(points, mask, H = MOGE_OUT_H, W = MOGE_OUT_W) {
  const ar = W / H;
  const denom = Math.sqrt(1 + ar * ar);
  const spanX = ar / denom;
  const spanY = 1.0 / denom;
  const xs = [], ys = [], zs = [], us = [], vs = [];
  let zMin = Infinity, zMax = -Infinity;
  const strideY = Math.max(1, Math.floor(H / 48));
  const strideX = Math.max(1, Math.floor(W / 64));
  for (let y = 0; y < H; y += strideY) {
    const vCoord = ((2 * y) / Math.max(1, H - 1) - 1) * spanY * ((H - 1) / H);
    for (let x = 0; x < W; x += strideX) {
      const idx = y * W + x;
      if (mask[idx] <= 0.5) continue;
      const px = points[3 * idx], py = points[3 * idx + 1], pz = points[3 * idx + 2];
      if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) continue;
      const uCoord = ((2 * x) / Math.max(1, W - 1) - 1) * spanX * ((W - 1) / W);
      xs.push(px); ys.push(py); zs.push(pz); us.push(uCoord); vs.push(vCoord);
      if (pz < zMin) zMin = pz;
      if (pz > zMax) zMax = pz;
    }
  }
  if (xs.length < 16 || !Number.isFinite(zMin)) {
    return { focal: 1.0, shift: 0.0, fovXDeg: 60.0, fovYDeg: 45.0 };
  }
  function evalShift(shift) {
    let num = 0.0, den = 0.0;
    for (let i = 0; i < xs.length; i++) {
      const dz = zs[i] + shift;
      if (dz <= 1e-4) return { err: 1e18, focal: 1.0 };
      const xp = xs[i] / dz, yp = ys[i] / dz;
      num += xp * us[i] + yp * vs[i];
      den += xp * xp + yp * yp;
    }
    if (den <= 1e-12 || num <= 1e-12) return { err: 1e18, focal: 1.0 };
    const f = num / den;
    let err = 0.0;
    for (let i = 0; i < xs.length; i++) {
      const dz = zs[i] + shift;
      const dx = (f * xs[i]) / dz - us[i];
      const dy = (f * ys[i]) / dz - vs[i];
      err += dx * dx + dy * dy;
    }
    return { err, focal: f };
  }
  const zSpan = Math.max(0.1, zMax - zMin);
  const loBound = -zMin * 0.95 + 1e-3;
  const hiBound = Math.max(8.0, 4.0 * zSpan);
  const grid = [];
  for (let i = 0; i < 80; i++) grid.push(loBound + (hiBound - loBound) * (i / 79));
  grid.push(0.0);
  grid.sort((a, b) => a - b);
  let bestIdx = 0, bestErr = Infinity;
  for (let i = 0; i < grid.length; i++) {
    const { err } = evalShift(grid[i]);
    if (err < bestErr) { bestErr = err; bestIdx = i; }
  }
  let a = grid[Math.max(0, bestIdx - 1)];
  let b = grid[Math.min(grid.length - 1, bestIdx + 1)];
  const phi = (Math.sqrt(5) - 1) / 2;
  let c = b - phi * (b - a), d = a + phi * (b - a);
  let fc = evalShift(c).err, fd = evalShift(d).err;
  for (let it = 0; it < 36; it++) {
    if (fc < fd) {
      b = d; d = c; fd = fc; c = b - phi * (b - a); fc = evalShift(c).err;
    } else {
      a = c; c = d; fc = fd; d = a + phi * (b - a); fd = evalShift(d).err;
    }
  }
  const shift = 0.5 * (a + b);
  const { focal } = evalShift(shift);
  return {
    focal,
    shift,
    fovXDeg: (2 * Math.atan(spanX / Math.max(focal, 1e-4)) * 180) / Math.PI,
    fovYDeg: (2 * Math.atan(spanY / Math.max(focal, 1e-4)) * 180) / Math.PI,
  };
}

export function rawCoordToMetricPoints(rawCoord, deltaLogZ, mask, metricScale, H = MOGE_OUT_H, W = MOGE_OUT_W) {
  const affine = rawCoordAndDeltaToPoints(rawCoord, deltaLogZ, H, W);
  const { focal, shift, fovXDeg, fovYDeg } = recoverFocalShift(affine, mask, H, W);
  const n = H * W;
  const metricPts = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    metricPts[3 * i] = affine[3 * i] * metricScale;
    metricPts[3 * i + 1] = affine[3 * i + 1] * metricScale;
    metricPts[3 * i + 2] = (affine[3 * i + 2] + shift) * metricScale;
  }
  return { pointsCv: metricPts, focal, shift, fovXDeg, fovYDeg };
}

export function safeUnprojectMoGeGltf(points, normal, mask, metricScale, rgbU8, H = MOGE_OUT_H, W = MOGE_OUT_W, alreadyMetric = false) {
  let shift = 0.0, focal = 1.0, fovXDeg = 60.0, fovYDeg = 45.0;
  if (!alreadyMetric) {
    const fs = recoverFocalShift(points, mask, H, W);
    shift = fs.shift; focal = fs.focal; fovXDeg = fs.fovXDeg; fovYDeg = fs.fovYDeg;
  }
  const sc = alreadyMetric ? 1.0 : metricScale;
  const N = H * W;
  const depthSafe = new Float32Array(N);
  const validCandidates = new Uint8Array(N);
  const finiteDepths = [];
  for (let i = 0; i < N; i++) {
    if (mask[i] <= 0.5) continue;
    const px = points[3 * i], py = points[3 * i + 1], pz = points[3 * i + 2];
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) continue;
    const Zc = (pz + shift) * sc;
    if (Number.isFinite(Zc) && Zc > MIN_DEPTH_M) {
      depthSafe[i] = Zc;
      validCandidates[i] = 1;
      finiteDepths.push(Zc);
    }
  }
  finiteDepths.sort((a, b) => a - b);
  const farCap = finiteDepths.length ? finiteDepths[Math.floor(finiteDepths.length * 0.985)] : 50.0;

  const validMask = new Uint8Array(N);
  const ptsGridGltf = new Float32Array(N * 3);
  const ptsGridCv = new Float32Array(N * 3);
  const ptsOut = [], uvsOut = [], colsOut = [];
  for (let y = 0; y < H; y++) {
    const vNorm = H > 1 ? y / (H - 1) : 0.0;
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (!validCandidates[idx]) continue;
      const d = depthSafe[idx];
      if (d <= MIN_DEPTH_M || d > farCap) continue;
      let dMin = d, dMax = d;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const yy = Math.max(0, Math.min(H - 1, y + dy));
          const xx = Math.max(0, Math.min(W - 1, x + dx));
          const dn = depthSafe[yy * W + xx] || farCap;
          if (dn < dMin) dMin = dn;
          if (dn > dMax) dMax = dn;
        }
      }
      const span = dMax - dMin;
      const relRange = span / Math.max(dMax, 1e-5);
      const normDist = span > 1e-6 ? Math.abs(d - 0.5 * (dMax + dMin)) / (0.5 * span) : 1.0;
      if (relRange > 0.045 && normDist < 0.5) continue;

      const cx = points[3 * idx] * sc;
      const cy = points[3 * idx + 1] * sc;
      const cz = d;
      validMask[idx] = 1;
      ptsGridCv[3 * idx] = cx; ptsGridCv[3 * idx + 1] = cy; ptsGridCv[3 * idx + 2] = cz;
      ptsGridGltf[3 * idx] = cx; ptsGridGltf[3 * idx + 1] = -cy; ptsGridGltf[3 * idx + 2] = -cz;
      ptsOut.push(cx, -cy, -cz);
      uvsOut.push(W > 1 ? x / (W - 1) : 0.0, vNorm);
      colsOut.push(rgbU8[3 * idx] / 255, rgbU8[3 * idx + 1] / 255, rgbU8[3 * idx + 2] / 255);
    }
  }
  return {
    H, W, depthSafe, validMask, ptsGridGltf, ptsGridCv, rgbU8, farCap, focal, shift, fovXDeg, fovYDeg,
    ptsCamGltf: new Float32Array(ptsOut),
    uvs: new Float32Array(uvsOut),
    cols: new Float32Array(colsOut),
  };
}

export function c2wCvToGltf3x3(R_cv, t_cv) {
  const s = [1.0, -1.0, -1.0];
  const R_gl = [
    [s[0] * s[0] * R_cv[0][0], s[0] * s[1] * R_cv[0][1], s[0] * s[2] * R_cv[0][2]],
    [s[1] * s[0] * R_cv[1][0], s[1] * s[1] * R_cv[1][1], s[1] * s[2] * R_cv[1][2]],
    [s[2] * s[0] * R_cv[2][0], s[2] * s[1] * R_cv[2][1], s[2] * s[2] * R_cv[2][2]],
  ];
  const t_gl = [t_cv[0], -t_cv[1], -t_cv[2]];
  return { R_gl, t_gl };
}

export function poseEncToExtriIntri(poseEnc9, H = SOLV_H, W = SOLV_W) {
  const [tx, ty, tz, qx, qy, qz, qw, rawFh, rawFw] = poseEnc9;
  const qn = Math.hypot(qx, qy, qz, qw) || 1.0;
  const i = qx / qn, j = qy / qn, k = qz / qn, r = qw / qn;
  const twoS = 2.0 / (i * i + j * j + k * k + r * r);
  const R_cv = [
    [1 - twoS * (j * j + k * k), twoS * (i * j - k * r), twoS * (i * k + j * r)],
    [twoS * (i * j + k * r), 1 - twoS * (i * i + k * k), twoS * (j * k - i * r)],
    [twoS * (i * k - j * r), twoS * (j * k + i * r), 1 - twoS * (i * i + j * j)],
  ];
  const t_cv = [tx, ty, tz];
  const { R_gl, t_gl } = c2wCvToGltf3x3(R_cv, t_cv);
  const fovH = Math.max(1e-3, Math.min(Math.PI - 1e-3, rawFh));
  const fovW = Math.max(1e-3, Math.min(Math.PI - 1e-3, rawFw));
  return {
    R_cv, t_cv, R_gl, t_gl,
    fx: (0.5 * W) / Math.tan(0.5 * fovW),
    fy: (0.5 * H) / Math.tan(0.5 * fovH),
    cx: 0.5 * W,
    cy: 0.5 * H,
  };
}

export function unprojectLoopViMViewGltf(depth, poseEnc9, H = SOLV_H, W = SOLV_W) {
  const { R_cv, t_cv, fx, fy, cx, cy } = poseEncToExtriIntri(poseEnc9, H, W);
  const out = new Float32Array(H * W * 3);
  for (let y = 0; y < H; y++) {
    const ycBase = (y - cy) / fy;
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      const d = depth[idx];
      const xc = ((x - cx) / fx) * d;
      const yc = ycBase * d;
      const zc = d;
      out[3 * idx] = R_cv[0][0] * xc + R_cv[0][1] * yc + R_cv[0][2] * zc + t_cv[0];
      out[3 * idx + 1] = -(R_cv[1][0] * xc + R_cv[1][1] * yc + R_cv[1][2] * zc + t_cv[1]);
      out[3 * idx + 2] = -(R_cv[2][0] * xc + R_cv[2][1] * yc + R_cv[2][2] * zc + t_cv[2]);
    }
  }
  return out;
}

function jacobiEigen3x3(mat) {
  const A = [[mat[0][0], mat[0][1], mat[0][2]], [mat[1][0], mat[1][1], mat[1][2]], [mat[2][0], mat[2][1], mat[2][2]]];
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let iter = 0; iter < 40; iter++) {
    let p = 0, q = 1, maxVal = Math.abs(A[0][1]);
    if (Math.abs(A[0][2]) > maxVal) { maxVal = Math.abs(A[0][2]); p = 0; q = 2; }
    if (Math.abs(A[1][2]) > maxVal) { maxVal = Math.abs(A[1][2]); p = 1; q = 2; }
    if (maxVal < 1e-12) break;
    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t), s = t * c;
    A[p][p] = app - t * apq; A[q][q] = aqq + t * apq; A[p][q] = 0; A[q][p] = 0;
    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = A[r][p], arq = A[r][q];
        A[r][p] = c * arp - s * arq; A[p][r] = A[r][p];
        A[r][q] = s * arp + c * arq; A[q][r] = A[r][q];
      }
    }
    for (let r = 0; r < 3; r++) {
      const vrp = V[r][p], vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }
  const idx = [0, 1, 2].sort((i, j) => A[j][j] - A[i][i]);
  return { vals: idx.map((k) => Math.max(0, A[k][k])), vecs: idx.map((k) => [V[0][k], V[1][k], V[2][k]]) };
}

function det3(M) {
  return (
    M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
    M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
    M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
  );
}

export function mulMat3(A, B) {
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      C[r][c] = A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c];
    }
  }
  return C;
}

export function transpose3(M) {
  return [
    [M[0][0], M[1][0], M[2][0]],
    [M[0][1], M[1][1], M[2][1]],
    [M[0][2], M[1][2], M[2][2]],
  ];
}

export function solveWeightedUmeyamaSim3(src, dst, weights, scaleBounds = [0.02, 50.0]) {
  const N = weights.length;
  let wSum = 0;
  for (let i = 0; i < N; i++) wSum += weights[i];
  wSum = Math.max(wSum, 1e-12);
  const muS = [0, 0, 0], muD = [0, 0, 0];
  for (let i = 0; i < N; i++) {
    const w = weights[i] / wSum;
    muS[0] += w * src[3 * i]; muS[1] += w * src[3 * i + 1]; muS[2] += w * src[3 * i + 2];
    muD[0] += w * dst[3 * i]; muD[1] += w * dst[3 * i + 1]; muD[2] += w * dst[3 * i + 2];
  }
  const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let varS = 0;
  for (let i = 0; i < N; i++) {
    const w = weights[i] / wSum;
    const sx = src[3 * i] - muS[0], sy = src[3 * i + 1] - muS[1], sz = src[3 * i + 2] - muS[2];
    const dx = dst[3 * i] - muD[0], dy = dst[3 * i + 1] - muD[1], dz = dst[3 * i + 2] - muD[2];
    varS += w * (sx * sx + sy * sy + sz * sz);
    cov[0][0] += w * dx * sx; cov[0][1] += w * dx * sy; cov[0][2] += w * dx * sz;
    cov[1][0] += w * dy * sx; cov[1][1] += w * dy * sy; cov[1][2] += w * dy * sz;
    cov[2][0] += w * dz * sx; cov[2][1] += w * dz * sy; cov[2][2] += w * dz * sz;
  }
  const ctC = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) ctC[r][c] = cov[0][r] * cov[0][c] + cov[1][r] * cov[1][c] + cov[2][r] * cov[2][c];
  }
  const { vals, vecs: Vcols } = jacobiEigen3x3(ctC);
  const sigmas = vals.map((v) => Math.sqrt(Math.max(v, 1e-16)));
  const Ucols = [];
  for (let k = 0; k < 3; k++) {
    if (sigmas[k] > 1e-7) {
      const vk = Vcols[k];
      Ucols.push([
        (cov[0][0] * vk[0] + cov[0][1] * vk[1] + cov[0][2] * vk[2]) / sigmas[k],
        (cov[1][0] * vk[0] + cov[1][1] * vk[1] + cov[1][2] * vk[2]) / sigmas[k],
        (cov[2][0] * vk[0] + cov[2][1] * vk[1] + cov[2][2] * vk[2]) / sigmas[k],
      ]);
    } else Ucols.push(null);
  }
  if (!Ucols[1] && Ucols[0]) {
    const a = Ucols[0];
    const ref = Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    const b = [a[1] * ref[2] - a[2] * ref[1], a[2] * ref[0] - a[0] * ref[2], a[0] * ref[1] - a[1] * ref[0]];
    const bn = Math.hypot(b[0], b[1], b[2]) || 1;
    Ucols[1] = [b[0] / bn, b[1] / bn, b[2] / bn];
  }
  if (!Ucols[2] && Ucols[0] && Ucols[1]) {
    const a = Ucols[0], b = Ucols[1];
    Ucols[2] = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  if (!Ucols[0]) {
    Ucols[0] = [1, 0, 0]; Ucols[1] = [0, 1, 0]; Ucols[2] = [0, 0, 1];
  }
  const U = [[Ucols[0][0], Ucols[1][0], Ucols[2][0]], [Ucols[0][1], Ucols[1][1], Ucols[2][1]], [Ucols[0][2], Ucols[1][2], Ucols[2][2]]];
  const V = [[Vcols[0][0], Vcols[1][0], Vcols[2][0]], [Vcols[0][1], Vcols[1][1], Vcols[2][1]], [Vcols[0][2], Vcols[1][2], Vcols[2][2]]];
  const signFlip = det3(U) * det3(V) < 0 ? -1.0 : 1.0;
  const Sdiag = [1.0, 1.0, signFlip];
  const R = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) R[r][c] = U[r][0] * Sdiag[0] * V[c][0] + U[r][1] * Sdiag[1] * V[c][1] + U[r][2] * Sdiag[2] * V[c][2];
  }
  const traceSD = sigmas[0] * Sdiag[0] + sigmas[1] * Sdiag[1] + sigmas[2] * Sdiag[2];
  const scale = Math.max(scaleBounds[0], Math.min(scaleBounds[1], traceSD / Math.max(varS, 1e-12)));
  const t = [
    muD[0] - scale * (R[0][0] * muS[0] + R[0][1] * muS[1] + R[0][2] * muS[2]),
    muD[1] - scale * (R[1][0] * muS[0] + R[1][1] * muS[1] + R[1][2] * muS[2]),
    muD[2] - scale * (R[2][0] * muS[0] + R[2][1] * muS[1] + R[2][2] * muS[2]),
  ];
  return { scale, R, t };
}

export function solveRobustUmeyamaSim3(src, dst, weights, scaleBounds = [0.02, 50.0]) {
  const N = weights.length;
  if (N < 15) return solveWeightedUmeyamaSim3(src, dst, weights, scaleBounds);
  const sim1 = solveWeightedUmeyamaSim3(src, dst, weights, scaleBounds);
  const res = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const sx = src[3 * i], sy = src[3 * i + 1], sz = src[3 * i + 2];
    const ax = sim1.scale * (sim1.R[0][0] * sx + sim1.R[0][1] * sy + sim1.R[0][2] * sz) + sim1.t[0];
    const ay = sim1.scale * (sim1.R[1][0] * sx + sim1.R[1][1] * sy + sim1.R[1][2] * sz) + sim1.t[1];
    const az = sim1.scale * (sim1.R[2][0] * sx + sim1.R[2][1] * sy + sim1.R[2][2] * sz) + sim1.t[2];
    res[i] = Math.hypot(ax - dst[3 * i], ay - dst[3 * i + 1], az - dst[3 * i + 2]);
  }
  const huberScale = Math.max(1.5 * medianOf(res), 1e-4);
  const w2 = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const r = res[i] / huberScale;
    w2[i] = weights[i] / (1.0 + r * r);
  }
  return solveWeightedUmeyamaSim3(src, dst, w2, scaleBounds);
}

class SpatialHash3D {
  constructor(ptsFloat32, cellSize) {
    this.pts = ptsFloat32;
    this.n = ptsFloat32.length / 3;
    this.invCell = 1.0 / Math.max(cellSize, 1e-3);
    this.buckets = new Map();
    for (let i = 0; i < this.n; i++) {
      const ix = Math.floor(ptsFloat32[3 * i] * this.invCell);
      const iy = Math.floor(ptsFloat32[3 * i + 1] * this.invCell);
      const iz = Math.floor(ptsFloat32[3 * i + 2] * this.invCell);
      if (ix < -1000 || ix > 1000 || iy < -1000 || iy > 1000 || iz < -1000 || iz > 1000) continue;
      const key = (ix + 1024) + 2048 * ((iy + 1024) + 2048 * (iz + 1024));
      let arr = this.buckets.get(key);
      if (!arr) { arr = [i]; this.buckets.set(key, arr); } else arr.push(i);
    }
  }
  nearest(x, y, z, maxRadius) {
    const ix = Math.floor(x * this.invCell), iy = Math.floor(y * this.invCell), iz = Math.floor(z * this.invCell);
    const steps = Math.min(2, Math.max(1, Math.ceil(maxRadius * this.invCell)));
    let bestD2 = maxRadius * maxRadius, bestIdx = -1;
    const pts = this.pts;
    for (let dz = -steps; dz <= steps; dz++) {
      for (let dy = -steps; dy <= steps; dy++) {
        for (let dx = -steps; dx <= steps; dx++) {
          const key = (ix + dx + 1024) + 2048 * ((iy + dy + 1024) + 2048 * (iz + dz + 1024));
          const bucket = this.buckets.get(key);
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k++) {
            const idx = bucket[k];
            const ex = pts[3 * idx] - x, ey = pts[3 * idx + 1] - y, ez = pts[3 * idx + 2] - z;
            const d2 = ex * ex + ey * ey + ez * ez;
            if (d2 < bestD2) { bestD2 = d2; bestIdx = idx; }
          }
        }
      }
    }
    return { idx: bestIdx, dist: bestIdx >= 0 ? Math.sqrt(bestD2) : Infinity };
  }
}

export function smoothWarpGrid(gridD, gridW, gh, gw, sigma = 1.35, radius = 2) {
  const kern = [];
  for (let r = -radius; r <= radius; r++) kern.push(Math.exp(-(r * r) / (2 * sigma * sigma)));
  const tmpW = new Float32Array(gh * gw), outW = new Float32Array(gh * gw);
  const tmpD = new Float32Array(gh * gw * 3), outD = new Float32Array(gh * gw * 3);
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      let sw = 0, sdx = 0, sdy = 0, sdz = 0;
      for (let k = -radius; k <= radius; k++) {
        const xx = Math.max(0, Math.min(gw - 1, x + k)), kw = kern[k + radius], wi = gridW[y * gw + xx];
        if (wi > 0) {
          sw += kw * wi;
          sdx += kw * gridD[3 * (y * gw + xx)]; sdy += kw * gridD[3 * (y * gw + xx) + 1]; sdz += kw * gridD[3 * (y * gw + xx) + 2];
        }
      }
      tmpW[y * gw + x] = sw;
      tmpD[3 * (y * gw + x)] = sdx; tmpD[3 * (y * gw + x) + 1] = sdy; tmpD[3 * (y * gw + x) + 2] = sdz;
    }
  }
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      let sw = 0, sdx = 0, sdy = 0, sdz = 0;
      for (let k = -radius; k <= radius; k++) {
        const yy = Math.max(0, Math.min(gh - 1, y + k)), kw = kern[k + radius], wi = tmpW[yy * gw + x];
        sw += kw * wi;
        sdx += kw * tmpD[3 * (yy * gw + x)]; sdy += kw * tmpD[3 * (yy * gw + x) + 1]; sdz += kw * tmpD[3 * (yy * gw + x) + 2];
      }
      outW[y * gw + x] = sw;
      if (sw > 1e-5) { outD[3 * (y * gw + x)] = sdx / sw; outD[3 * (y * gw + x) + 1] = sdy / sw; outD[3 * (y * gw + x) + 2] = sdz / sw; }
    }
  }
  return outD;
}

export function sampleGridWarp(smoothD, gh, gw, u, v) {
  const gx = Math.max(0, Math.min(gw - 1.0001, u * (gw - 1)));
  const gy = Math.max(0, Math.min(gh - 1.0001, v * (gh - 1)));
  const x0 = Math.floor(gx), y0 = Math.floor(gy), x1 = Math.min(gw - 1, x0 + 1), y1 = Math.min(gh - 1, y0 + 1);
  const fx = gx - x0, fy = gy - y0;
  const w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
  const i00 = 3 * (y0 * gw + x0), i01 = 3 * (y0 * gw + x1), i10 = 3 * (y1 * gw + x0), i11 = 3 * (y1 * gw + x1);
  return [
    w00 * smoothD[i00] + w01 * smoothD[i01] + w10 * smoothD[i10] + w11 * smoothD[i11],
    w00 * smoothD[i00 + 1] + w01 * smoothD[i01 + 1] + w10 * smoothD[i10 + 1] + w11 * smoothD[i11 + 1],
    w00 * smoothD[i00 + 2] + w01 * smoothD[i01 + 2] + w10 * smoothD[i10 + 2] + w11 * smoothD[i11 + 2],
  ];
}

export function computeYawSpanDeg(rotMatricesGl) {
  if (!rotMatricesGl || rotMatricesGl.length <= 1) return 0.0;
  const R0 = rotMatricesGl[0];
  const f0 = [-R0[0][2], -R0[1][2], -R0[2][2]];
  const r0 = [R0[0][0], R0[1][0], R0[2][0]];
  const yaws = rotMatricesGl.map((R) => {
    const f = [-R[0][2], -R[1][2], -R[2][2]];
    const dotF = f[0] * f0[0] + f[1] * f0[1] + f[2] * f0[2];
    const dotR = f[0] * r0[0] + f[1] * r0[1] + f[2] * r0[2];
    return Math.atan2(dotR, dotF);
  });
  // Unwrap angles cleanly across +/- pi
  const sorted = [...yaws].sort((a, b) => a - b);
  let maxGap = 0;
  for (let i = 0; i < sorted.length; i++) {
    const next = i + 1 < sorted.length ? sorted[i + 1] : sorted[0] + 2 * Math.PI;
    const gap = next - sorted[i];
    if (gap > maxGap) maxGap = gap;
  }
  return Number((((2 * Math.PI - maxGap) * 180) / Math.PI).toFixed(2));
}

export function runMultiViewFusionPanoramic(unprojViews, poseViews, { sampleStep = 5, cloudStride = 3, svH = SOLV_H, svW = SOLV_W } = {}) {
  const S = unprojViews.length;
  const confStats = poseViews.map((sv) => ({
    p10: percentileOf(sv.conf, 10),
    p30: percentileOf(sv.conf, 30),
    p90: percentileOf(sv.conf, 90),
  }));

  const simAs = [];
  const initScales = [];
  for (let s = 0; s < S; s++) {
    const uv = unprojViews[s], sv = poseViews[s], st = confStats[s];
    const confSpan = Math.max(st.p90 - st.p10, 1e-4);
    const srcCorresp = [], dstCorresp = [], wCorresp = [];
    for (let y = 0; y < uv.H; y += sampleStep) {
      const sy = Math.min(svH - 1, Math.round((y / (uv.H - 1)) * (svH - 1)));
      for (let x = 0; x < uv.W; x += sampleStep) {
        const idxSrc = y * uv.W + x;
        if (!uv.validMask[idxSrc]) continue;
        const sx = Math.min(svW - 1, Math.round((x / (uv.W - 1)) * (svW - 1)));
        const idxS = sy * svW + sx;
        const conf = sv.conf[idxS];
        if (conf < st.p30) continue;
        const wx = sv.worldPtsGl[3 * idxS], wy = sv.worldPtsGl[3 * idxS + 1], wz = sv.worldPtsGl[3 * idxS + 2];
        if (!Number.isFinite(wx) || !Number.isFinite(wy) || !Number.isFinite(wz)) continue;
        srcCorresp.push(uv.ptsGridGltf[3 * idxSrc], uv.ptsGridGltf[3 * idxSrc + 1], uv.ptsGridGltf[3 * idxSrc + 2]);
        dstCorresp.push(wx, wy, wz);
        wCorresp.push(Math.max(0.15, Math.min(1.0, (conf - st.p10) / confSpan)));
      }
    }
    const simA = solveRobustUmeyamaSim3(srcCorresp, dstCorresp, wCorresp, [0.05, 50.0]);
    simAs.push(simA);
    initScales.push(simA.scale);
  }

  const globalMetricScale = 1.0 / Math.max(medianOf(initScales), 1e-4);
  const fwds = simAs.map((sa) => {
    const vx = -sa.R[0][2], vy = -sa.R[1][2], vz = -sa.R[2][2];
    const vn = Math.hypot(vx, vy, vz) || 1.0;
    return [vx / vn, vy / vn, vz / vn];
  });

  // Greedy max-overlap registration order starting at view 0
  const order = [0];
  const visited = new Set([0]);
  while (order.length < S) {
    let bestU = -1, bestDot = -Infinity;
    for (let u = 0; u < S; u++) {
      if (visited.has(u)) continue;
      let maxDotA = -Infinity;
      for (const a of order) {
        const d = fwds[u][0] * fwds[a][0] + fwds[u][1] * fwds[a][1] + fwds[u][2] * fwds[a][2];
        if (d > maxDotA) maxDotA = d;
      }
      if (maxDotA > bestDot) { bestDot = maxDotA; bestU = u; }
    }
    order.push(bestU);
    visited.add(bestU);
  }

  let anchorPts = [];
  let hash = null;
  let ovRad = 0.6;
  const GH = 18, GW = 24;
  const viewTransforms = new Array(S);
  const effCvXforms = new Array(S);
  const dAList = [], dBList = [], dCList = [];

  for (let stepIdx = 0; stepIdx < order.length; stepIdx++) {
    const s = order[stepIdx];
    const uv = unprojViews[s];
    const simA = simAs[s];
    let sTot = simA.scale * globalMetricScale;
    let tTot = [simA.t[0] * globalMetricScale, simA.t[1] * globalMetricScale, simA.t[2] * globalMetricScale];
    let Rtot = [
      [simA.R[0][0], simA.R[0][1], simA.R[0][2]],
      [simA.R[1][0], simA.R[1][1], simA.R[1][2]],
      [simA.R[2][0], simA.R[2][1], simA.R[2][2]],
    ];
    let viewSmoothD = null;

    const nTotal = uv.ptsCamGltf.length / 3;
    const subPos = [], subUvs = [];
    for (let i = 0; i < nTotal; i += cloudStride) {
      const px = uv.ptsCamGltf[3 * i], py = uv.ptsCamGltf[3 * i + 1], pz = uv.ptsCamGltf[3 * i + 2];
      subPos.push(
        sTot * (Rtot[0][0] * px + Rtot[0][1] * py + Rtot[0][2] * pz) + tTot[0],
        sTot * (Rtot[1][0] * px + Rtot[1][1] * py + Rtot[1][2] * pz) + tTot[1],
        sTot * (Rtot[2][0] * px + Rtot[2][1] * py + Rtot[2][2] * pz) + tTot[2]
      );
      subUvs.push(uv.uvs[2 * i], uv.uvs[2 * i + 1]);
    }
    const posCur = new Float32Array(subPos);
    const nSub = posCur.length / 3;
    const evalStride = Math.max(1, Math.floor(nSub / 2200));

    if (stepIdx === 0) {
      const aStride = Math.max(1, Math.floor(nSub / 4500));
      const xs = [], ys = [], zs = [];
      for (let i = 0; i < nSub; i += aStride) {
        const px = posCur[3 * i], py = posCur[3 * i + 1], pz = posCur[3 * i + 2];
        anchorPts.push(px, py, pz);
        xs.push(px); ys.push(py); zs.push(pz);
      }
      const mx = medianOf(xs), my = medianOf(ys), mz = medianOf(zs);
      const rads = xs.map((_, i) => Math.hypot(xs[i] - mx, ys[i] - my, zs[i] - mz));
      const sceneSpan = Math.max(0.15, percentileOf(rads, 90));
      ovRad = Math.max(0.14 * sceneSpan, sceneSpan < 1.5 ? 0.035 : 0.35);
      hash = new SpatialHash3D(new Float32Array(anchorPts), ovRad);
    } else {
      const measureErr = (arr) => {
        const inl = [], all = [];
        for (let i = 0; i < nSub; i += evalStride) {
          const nn = hash.nearest(arr[3 * i], arr[3 * i + 1], arr[3 * i + 2], ovRad * 1.8);
          if (nn.idx >= 0) {
            all.push(nn.dist);
            if (nn.dist < ovRad) inl.push(nn.dist);
          }
        }
        const chosen = inl.length >= 20 ? inl : all;
        return chosen.length ? medianOf(chosen) * 100.0 : ovRad * 100.0;
      };

      dAList.push(measureErr(posCur));
      for (const mult of [1.8, 1.4, 1.15, 0.95, 0.80, 0.65]) {
        const radCur = ovRad * mult;
        const srcB = [], dstB = [], wB = [];
        for (let i = 0; i < nSub; i += evalStride) {
          const px = posCur[3 * i], py = posCur[3 * i + 1], pz = posCur[3 * i + 2];
          const nn = hash.nearest(px, py, pz, radCur);
          if (nn.idx >= 0 && nn.dist < radCur) {
            srcB.push(px, py, pz);
            dstB.push(hash.pts[3 * nn.idx], hash.pts[3 * nn.idx + 1], hash.pts[3 * nn.idx + 2]);
            wB.push(1.0 / Math.sqrt(1.0 + Math.pow(nn.dist / (0.35 * radCur), 2)));
          }
        }
        if (wB.length >= 60) {
          const su = solveWeightedUmeyamaSim3(srcB, dstB, wB, [0.70, 1.45]);
          const tr = Math.max(-1.0, Math.min(1.0, 0.5 * (su.R[0][0] + su.R[1][1] + su.R[2][2] - 1.0)));
          const angDeg = (Math.acos(tr) * 180) / Math.PI;
          if (su.scale >= 0.82 && su.scale <= 1.22 && angDeg <= 8.0) {
            sTot = su.scale * sTot;
            Rtot = mulMat3(su.R, Rtot);
            tTot = [
              su.scale * (su.R[0][0] * tTot[0] + su.R[0][1] * tTot[1] + su.R[0][2] * tTot[2]) + su.t[0],
              su.scale * (su.R[1][0] * tTot[0] + su.R[1][1] * tTot[1] + su.R[1][2] * tTot[2]) + su.t[1],
              su.scale * (su.R[2][0] * tTot[0] + su.R[2][1] * tTot[1] + su.R[2][2] * tTot[2]) + su.t[2],
            ];
            for (let i = 0; i < nSub; i++) {
              const px = posCur[3 * i], py = posCur[3 * i + 1], pz = posCur[3 * i + 2];
              posCur[3 * i] = su.scale * (su.R[0][0] * px + su.R[0][1] * py + su.R[0][2] * pz) + su.t[0];
              posCur[3 * i + 1] = su.scale * (su.R[1][0] * px + su.R[1][1] * py + su.R[1][2] * pz) + su.t[1];
              posCur[3 * i + 2] = su.scale * (su.R[2][0] * px + su.R[2][1] * py + su.R[2][2] * pz) + su.t[2];
            }
          }
        }
      }
      dBList.push(measureErr(posCur));

      const gridD = new Float32Array(GH * GW * 3);
      const gridW = new Float32Array(GH * GW);
      const warpStride = Math.max(1, Math.floor(nSub / 8000));
      const radC = ovRad * 1.15;
      let corrC = 0;
      for (let i = 0; i < nSub; i += warpStride) {
        const px = posCur[3 * i], py = posCur[3 * i + 1], pz = posCur[3 * i + 2];
        const nn = hash.nearest(px, py, pz, radC);
        if (nn.idx >= 0 && nn.dist < radC) {
          corrC++;
          const w = 1.0 / Math.sqrt(1.0 + Math.pow(nn.dist / (0.35 * ovRad), 2));
          const gx = Math.min(GW - 1, Math.max(0, Math.round(subUvs[2 * i] * (GW - 1))));
          const gy = Math.min(GH - 1, Math.max(0, Math.round(subUvs[2 * i + 1] * (GH - 1))));
          const cell = gy * GW + gx;
          gridD[3 * cell] += (hash.pts[3 * nn.idx] - px) * w;
          gridD[3 * cell + 1] += (hash.pts[3 * nn.idx + 1] - py) * w;
          gridD[3 * cell + 2] += (hash.pts[3 * nn.idx + 2] - pz) * w;
          gridW[cell] += w;
        }
      }
      if (corrC >= 40) {
        const smoothD = smoothWarpGrid(gridD, gridW, GH, GW, 1.35, 2);
        viewSmoothD = smoothD;
        for (let i = 0; i < nSub; i++) {
          const [wx, wy, wz] = sampleGridWarp(smoothD, GH, GW, subUvs[2 * i], subUvs[2 * i + 1]);
          posCur[3 * i] += wx;
          posCur[3 * i + 1] += wy;
          posCur[3 * i + 2] += wz;
        }
      }
      dCList.push(measureErr(posCur));

      if (stepIdx < order.length - 1) {
        const addStride = Math.max(1, Math.floor(nSub / 1800));
        for (let i = 0; i < nSub; i += addStride) anchorPts.push(posCur[3 * i], posCur[3 * i + 1], posCur[3 * i + 2]);
        hash = new SpatialHash3D(new Float32Array(anchorPts), ovRad);
      }
    }

    viewTransforms[s] = { sTot, Rtot, tTot, smoothD: viewSmoothD, gh: GH, gw: GW };
    const { R_gl: Rcv, t_gl: tcv } = c2wCvToGltf3x3(Rtot, tTot);
    effCvXforms[s] = { s: sTot, Rcv, tcv };
  }

  return {
    viewTransforms,
    effCvXforms,
    registrationOrder: order,
    globalMetricScale,
    yawSpanDeg: computeYawSpanDeg(viewTransforms.map((v) => v.Rtot)),
    stageAMedianCm: dAList.length ? Number(medianOf(dAList).toFixed(2)) : 0,
    stageBMedianCm: dBList.length ? Number(medianOf(dBList).toFixed(2)) : 0,
    stageCMedianCm: dCList.length ? Number(medianOf(dCList).toFixed(2)) : 0,
  };
}

export function eulerRotMat(rx, ry, rz) {
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  const Rz = [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]];
  const Ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]];
  const Rx = [[1, 0, 0], [0, cx, -sx], [0, sx, cx]];
  return mulMat3(Rz, mulMat3(Ry, Rx));
}

export function calibrateMoge3PtsToRgbRays(ptsCv, validMask, H = MOGE_OUT_H, W = MOGE_OUT_W, rgbCalib = RGB_CALIB) {
  const { fx: fRgb, cx: cxRgb, cy: cyRgb, k1: k1Rgb } = rgbCalib;
  const fEstSamples = [];
  for (let y = 0; y < H; y += 2) {
    for (let x = 0; x < W; x += 2) {
      const idx = y * W + x;
      if (!validMask[idx]) continue;
      const px = ptsCv[3 * idx], py = ptsCv[3 * idx + 1], pz = ptsCv[3 * idx + 2];
      if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz) || pz <= 0.2) continue;
      if (Math.abs(px) > 0.2 && Math.abs(x - cxRgb) > 40.0) {
        fEstSamples.push(((x - cxRgb) * pz) / px);
      }
    }
  }
  const fMoge3 = fEstSamples.length >= 25 ? medianOf(fEstSamples) : fRgb;
  const ptsCal = new Float32Array(H * W * 3);
  const zRatio = fRgb / fMoge3;
  for (let y = 0; y < H; y++) {
    const ry0 = (y - cyRgb) / fRgb;
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (!validMask[idx]) continue;
      const pz = ptsCv[3 * idx + 2];
      if (!Number.isFinite(pz) || pz <= 0.05) continue;
      const rx0 = (x - cxRgb) / fRgb;
      const sc = 1.0 / (1.0 + k1Rgb * (rx0 * rx0 + ry0 * ry0));
      const zr = pz * zRatio;
      ptsCal[3 * idx] = rx0 * sc * zr;
      ptsCal[3 * idx + 1] = ry0 * sc * zr;
      ptsCal[3 * idx + 2] = zr;
    }
  }
  return { ptsCal, fMoge3 };
}

export function projectThermalBrownConrady(xn, yn, fTh, cxTh, cyTh, dist4 = DEPTH_F2_13DOF.dist4) {
  const [k1, k2, p1, p2] = dist4 || [0, 0, 0, 0];
  const r2Raw = xn * xn + yn * yn;
  const inR = r2Raw <= 0.65;
  const r2 = Math.min(r2Raw, 0.65);
  const rad = 1.0 + k1 * r2 + k2 * r2 * r2;
  const xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
  const yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
  return { u: fTh * xd + cxTh, v: fTh * yd + cyTh, inR };
}

export function bilinearSample(imgHw, H, W, u, v) {
  const u0 = Math.max(0, Math.min(W - 2, Math.floor(u)));
  const v0 = Math.max(0, Math.min(H - 2, Math.floor(v)));
  const du = Math.max(0, Math.min(1, u - u0));
  const dv = Math.max(0, Math.min(1, v - v0));
  return (
    imgHw[v0 * W + u0] * (1 - du) * (1 - dv) +
    imgHw[v0 * W + (u0 + 1)] * du * (1 - dv) +
    imgHw[(v0 + 1) * W + u0] * (1 - du) * dv +
    imgHw[(v0 + 1) * W + (u0 + 1)] * du * dv
  );
}

function erodeMin3x3(zbuf, H, W) {
  const out = new Float32Array(H * W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let m = 1e6;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = Math.max(0, Math.min(H - 1, y + dy));
        for (let dx = -1; dx <= 1; dx++) {
          const xx = Math.max(0, Math.min(W - 1, x + dx));
          const v = zbuf[yy * W + xx];
          if (v < m) m = v;
        }
      }
      out[y * W + x] = m;
    }
  }
  return out;
}

function sobelMag(gray, H, W) {
  const out = new Float32Array(H * W);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const gx = -gray[(y - 1) * W + x - 1] + gray[(y - 1) * W + x + 1] - 2 * gray[y * W + x - 1] + 2 * gray[y * W + x + 1] - gray[(y + 1) * W + x - 1] + gray[(y + 1) * W + x + 1];
      const gy = -gray[(y - 1) * W + x - 1] - 2 * gray[(y - 1) * W + x] - gray[(y - 1) * W + x + 1] + gray[(y + 1) * W + x - 1] + 2 * gray[(y + 1) * W + x] + gray[(y + 1) * W + x + 1];
      out[y * W + x] = Math.hypot(gx, gy);
    }
  }
  return out;
}

export function optimizeF3PerViewRot(ptsCalAll, validMasks, rgbU8All, rawTempsAll, baseP9, dist4) {
  const H = MOGE_OUT_H, W = MOGE_OUT_W;
  const fTh = baseP9[0], cxTh = baseP9[1], cyTh = baseP9[2];
  const baseRot = [baseP9[3], baseP9[4], baseP9[5]];
  const tRig = [baseP9[6], baseP9[7], baseP9[8]];
  const perViewP9 = [];
  const accepted = [];

  for (let vIdx = 0; vIdx < ptsCalAll.length; vIdx++) {
    const ptsCal = ptsCalAll[vIdx];
    const mask = validMasks[vIdx];
    const rgb = rgbU8All[vIdx];
    const rawT = rawTempsAll[vIdx];

    // Half-res grayscale Sobel (240x320 step 2) for rapid browser F3 evaluation
    const rgbGray = new Float32Array(H * W);
    for (let i = 0; i < H * W; i++) rgbGray[i] = 0.299 * rgb[3 * i] + 0.587 * rgb[3 * i + 1] + 0.114 * rgb[3 * i + 2];
    const re = sobelMag(rgbGray, H, W);
    const tMin = percentileOf(rawT, 1), tMax = percentileOf(rawT, 99);
    const tSpan = Math.max(tMax - tMin, 0.5);
    const thNorm = new Float32Array(RAW_H * RAW_W);
    for (let i = 0; i < thNorm.length; i++) thNorm[i] = Math.max(0, Math.min(255, ((rawT[i] - tMin) / tSpan) * 255));
    const te = sobelMag(thNorm, RAW_H, RAW_W);

    const scoreRot = (r3) => {
      const R = eulerRotMat(r3[0], r3[1], r3[2]);
      const xs = [], ys = [];
      for (let y = 0; y < H; y += 2) {
        for (let x = 0; x < W; x += 2) {
          const i = y * W + x;
          if (!mask[i]) continue;
          const px = ptsCal[3 * i], py = ptsCal[3 * i + 1], pz = ptsCal[3 * i + 2];
          if (pz <= 0.08) continue;
          const prx = R[0][0] * px + R[0][1] * py + R[0][2] * pz;
          const pry = R[1][0] * px + R[1][1] * py + R[1][2] * pz;
          const prz = R[2][0] * px + R[2][1] * py + R[2][2] * pz;
          if (prz <= 0.08) continue;
          const ptx = prx + tRig[0], pty = pry + tRig[1], ptz = prz + tRig[2];
          if (ptz <= 0.08) continue;
          const { u, v, inR } = projectThermalBrownConrady(ptx / ptz, pty / ptz, fTh, cxTh, cyTh, dist4);
          if (!inR || u < 0.5 || u > RAW_W - 1.5 || v < 0.5 || v > RAW_H - 1.5) continue;
          xs.push(re[i]);
          ys.push(bilinearSample(te, RAW_H, RAW_W, u, v));
        }
      }
      if (xs.length < 500) return -1.0;
      let mx = 0, my = 0;
      for (let k = 0; k < xs.length; k++) { mx += xs[k]; my += ys[k]; }
      mx /= xs.length; my /= xs.length;
      let num = 0, ax = 0, ay = 0;
      for (let k = 0; k < xs.length; k++) {
        const dx = xs[k] - mx, dy = ys[k] - my;
        num += dx * dy; ax += dx * dx; ay += dy * dy;
      }
      return num / (Math.sqrt(ax * ay) + 1e-8);
    };

    const baseNcc = scoreRot(baseRot);
    let cur = [...baseRot], curNcc = baseNcc;
    for (const step of [0.015, 0.006, 0.0025]) {
      for (let axis = 0; axis < 3; axis++) {
        for (const dir of [-1, 1]) {
          const cand = [...cur];
          cand[axis] = Math.max(baseRot[axis] - 0.052, Math.min(baseRot[axis] + 0.052, cand[axis] + dir * step));
          const s = scoreRot(cand);
          if (s > curNcc) { curNcc = s; cur = cand; }
        }
      }
    }
    if (curNcc > baseNcc + 0.002) {
      perViewP9.push([fTh, cxTh, cyTh, cur[0], cur[1], cur[2], tRig[0], tRig[1], tRig[2]]);
      accepted.push(true);
    } else {
      perViewP9.push([...baseP9]);
      accepted.push(false);
    }
  }
  return { perViewP9, accepted };
}

export function fuseDualTierThermalMesh(unprojViews, fusionRes, rawTempsAll, { meshStride = 2, enableF3 = true, panoCrop = true, baseCalib = DEPTH_F2_13DOF } = {}) {
  const S = unprojViews.length;
  const dist4 = baseCalib.dist4;
  const ptsCalAll = [], fMoge3All = [];
  for (let i = 0; i < S; i++) {
    const { ptsCal, fMoge3 } = calibrateMoge3PtsToRgbRays(unprojViews[i].ptsGridCv, unprojViews[i].validMask, unprojViews[i].H, unprojViews[i].W, RGB_CALIB);
    ptsCalAll.push(ptsCal);
    fMoge3All.push(fMoge3);
  }
  const perViewP9 = enableF3 && rawTempsAll?.length === S
    ? optimizeF3PerViewRot(ptsCalAll, unprojViews.map((u) => u.validMask), unprojViews.map((u) => u.rgbU8), rawTempsAll, baseCalib.params9, dist4).perViewP9
    : new Array(S).fill(null).map(() => [...baseCalib.params9]);

  // 1. Build structured-grid fused mesh per view
  const viewPos = [], viewNrm = [], viewColRgb = [], viewFaces = [], viewGridVertMap = [], viewIds = [];
  const viewBounds = [0];
  let vertOffset = 0;

  for (let s = 0; s < S; s++) {
    const uv = unprojViews[s];
    const tr = fusionRes.viewTransforms[s];
    const ghS = Math.ceil(uv.H / meshStride), gwS = Math.ceil(uv.W / meshStride);
    const gridN = ghS * gwS;
    const gPos = new Float32Array(gridN * 3);
    const gCol = new Uint8Array(gridN * 3);
    const gOk = new Uint8Array(gridN);
    const depths = [];

    for (let r = 0; r < ghS; r++) {
      const y = r * meshStride;
      const vNorm = y / Math.max(1, uv.H - 1);
      for (let c = 0; c < gwS; c++) {
        const x = c * meshStride;
        const uNorm = x / Math.max(1, uv.W - 1);
        const srcIdx = y * uv.W + x;
        const gIdx = r * gwS + c;
        if (!uv.validMask[srcIdx]) continue;
        const d = uv.depthSafe[srcIdx];
        const px = uv.ptsGridGltf[3 * srcIdx], py = uv.ptsGridGltf[3 * srcIdx + 1], pz = uv.ptsGridGltf[3 * srcIdx + 2];
        let wx = tr.sTot * (tr.Rtot[0][0] * px + tr.Rtot[0][1] * py + tr.Rtot[0][2] * pz) + tr.tTot[0];
        let wy = tr.sTot * (tr.Rtot[1][0] * px + tr.Rtot[1][1] * py + tr.Rtot[1][2] * pz) + tr.tTot[1];
        let wz = tr.sTot * (tr.Rtot[2][0] * px + tr.Rtot[2][1] * py + tr.Rtot[2][2] * pz) + tr.tTot[2];
        if (tr.smoothD) {
          const [dx, dy, dz] = sampleGridWarp(tr.smoothD, tr.gh, tr.gw, uNorm, vNorm);
          wx += dx; wy += dy; wz += dz;
        }
        if (panoCrop && (Math.hypot(wx, wz) > PANO_R_MAX_M || wy < PANO_Y_MIN_M || wy > PANO_Y_MAX_M)) continue;
        gPos[3 * gIdx] = wx; gPos[3 * gIdx + 1] = wy; gPos[3 * gIdx + 2] = wz;
        gCol[3 * gIdx] = uv.rgbU8[3 * srcIdx]; gCol[3 * gIdx + 1] = uv.rgbU8[3 * srcIdx + 1]; gCol[3 * gIdx + 2] = uv.rgbU8[3 * srcIdx + 2];
        gOk[gIdx] = 1;
        depths.push(d);
      }
    }
    const medD = medianOf(depths) * Math.abs(tr.sTot);
    const jumpMax = Math.max(0.02, (0.032 + 0.005 * meshStride) * medD);
    const rawTris = [];
    const used = new Uint8Array(gridN);
    for (let r = 0; r < ghS - 1; r++) {
      for (let c = 0; c < gwS - 1; c++) {
        const i00 = r * gwS + c, i01 = i00 + 1, i10 = i00 + gwS, i11 = i10 + 1;
        if (!(gOk[i00] && gOk[i01] && gOk[i10] && gOk[i11])) continue;
        const maxE = Math.max(
          Math.hypot(gPos[3 * i01] - gPos[3 * i00], gPos[3 * i01 + 1] - gPos[3 * i00 + 1], gPos[3 * i01 + 2] - gPos[3 * i00 + 2]),
          Math.hypot(gPos[3 * i11] - gPos[3 * i10], gPos[3 * i11 + 1] - gPos[3 * i10 + 1], gPos[3 * i11 + 2] - gPos[3 * i10 + 2]),
          Math.hypot(gPos[3 * i10] - gPos[3 * i00], gPos[3 * i10 + 1] - gPos[3 * i00 + 1], gPos[3 * i10 + 2] - gPos[3 * i00 + 2]),
          Math.hypot(gPos[3 * i11] - gPos[3 * i01], gPos[3 * i11 + 1] - gPos[3 * i01 + 1], gPos[3 * i11 + 2] - gPos[3 * i01 + 2]),
          Math.hypot(gPos[3 * i11] - gPos[3 * i00], gPos[3 * i11 + 1] - gPos[3 * i00 + 1], gPos[3 * i11 + 2] - gPos[3 * i00 + 2]),
          Math.hypot(gPos[3 * i10] - gPos[3 * i01], gPos[3 * i10 + 1] - gPos[3 * i01 + 1], gPos[3 * i10 + 2] - gPos[3 * i01 + 2])
        );
        if (!(maxE > 1e-7 && maxE <= jumpMax)) continue;
        rawTris.push(i00, i10, i01, i01, i10, i11);
        used[i00] = used[i01] = used[i10] = used[i11] = 1;
      }
    }
    const remap = new Int32Array(gridN).fill(-1);
    let vc = 0;
    for (let i = 0; i < gridN; i++) if (used[i]) remap[i] = vc++;
    const pArr = new Float32Array(vc * 3), cArr = new Uint8Array(vc * 3), srcMap = new Int32Array(vc);
    for (let r = 0; r < ghS; r++) {
      for (let c = 0; c < gwS; c++) {
        const i = r * gwS + c, v = remap[i];
        if (v < 0) continue;
        pArr[3 * v] = gPos[3 * i]; pArr[3 * v + 1] = gPos[3 * i + 1]; pArr[3 * v + 2] = gPos[3 * i + 2];
        cArr[3 * v] = gCol[3 * i]; cArr[3 * v + 1] = gCol[3 * i + 1]; cArr[3 * v + 2] = gCol[3 * i + 2];
        srcMap[v] = (r * meshStride) * uv.W + (c * meshStride);
      }
    }
    const fArr = new Uint32Array(rawTris.length);
    for (let t = 0; t < rawTris.length; t++) fArr[t] = remap[rawTris[t]] + vertOffset;
    const nAcc = new Float64Array(vc * 3);
    for (let t = 0; t < rawTris.length; t += 3) {
      const a = remap[rawTris[t]], b = remap[rawTris[t + 1]], c = remap[rawTris[t + 2]];
      const abx = pArr[3 * b] - pArr[3 * a], aby = pArr[3 * b + 1] - pArr[3 * a + 1], abz = pArr[3 * b + 2] - pArr[3 * a + 2];
      const acx = pArr[3 * c] - pArr[3 * a], acy = pArr[3 * c + 1] - pArr[3 * a + 1], acz = pArr[3 * c + 2] - pArr[3 * a + 2];
      const fx = aby * acz - abz * acy, fy = abz * acx - abx * acz, fz = abx * acy - aby * acx;
      for (const k of [a, b, c]) { nAcc[3 * k] += fx; nAcc[3 * k + 1] += fy; nAcc[3 * k + 2] += fz; }
    }
    const nArr = new Float32Array(vc * 3);
    for (let v = 0; v < vc; v++) {
      let nx = nAcc[3 * v], ny = nAcc[3 * v + 1], nz = nAcc[3 * v + 2];
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      if (nx * (tr.tTot[0] - pArr[3 * v]) + ny * (tr.tTot[1] - pArr[3 * v + 1]) + nz * (tr.tTot[2] - pArr[3 * v + 2]) < 0) {
        nx = -nx; ny = -ny; nz = -nz;
      }
      nArr[3 * v] = nx; nArr[3 * v + 1] = ny; nArr[3 * v + 2] = nz;
    }
    viewPos.push(pArr); viewNrm.push(nArr); viewColRgb.push(cArr); viewFaces.push(fArr); viewGridVertMap.push(srcMap);
    viewIds.push(new Uint16Array(vc).fill(s));
    vertOffset += vc;
    viewBounds.push(vertOffset);
  }

  const totalVerts = vertOffset;
  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const colorsRgbU8 = new Uint8Array(totalVerts * 3);
  const totalIdx = viewFaces.reduce((acc, f) => acc + f.length, 0);
  const indicesRgb = new Uint32Array(totalIdx);
  let pOff = 0, iOff = 0;
  for (let s = 0; s < S; s++) {
    positions.set(viewPos[s], pOff * 3);
    normals.set(viewNrm[s], pOff * 3);
    colorsRgbU8.set(viewColRgb[s], pOff * 3);
    indicesRgb.set(viewFaces[s], iOff);
    pOff += viewPos[s].length / 3;
    iOff += viewFaces[s].length;
  }

  // 2. Dual-Tier Focal-Harmonized Radiometric Thermal Fusion (if raw thermal provided)
  const tempC = new Float32Array(totalVerts).fill(NaN);
  const crossTSum = new Float64Array(totalVerts);
  const crossWSum = new Float64Array(totalVerts);
  const dtDiffs = [];
  let coveragePct = 0.0;
  let tLo = 20.0, tHi = 45.0;

  if (rawTempsAll && rawTempsAll.length === S) {
    const ownZbufs = [];
    for (let i = 0; i < S; i++) {
      const p9 = perViewP9[i];
      const [fTh, cxTh, cyTh, rx, ry, rz, tx, ty, tz] = p9;
      const Rrig = eulerRotMat(rx, ry, rz);
      const ptsCal = ptsCalAll[i];
      const H = unprojViews[i].H, W = unprojViews[i].W;
      const zb = new Float32Array(RAW_W * RAW_H).fill(1e6);
      const uArr = new Float32Array(H * W).fill(-10);
      const vArr = new Float32Array(H * W).fill(-10);
      const zThArr = new Float32Array(H * W).fill(1e6);
      const fovFlag = new Uint8Array(H * W);

      for (let p = 0; p < H * W; p++) {
        if (!unprojViews[i].validMask[p]) continue;
        const px = ptsCal[3 * p], py = ptsCal[3 * p + 1], pz = ptsCal[3 * p + 2];
        if (pz <= 0.08) continue;
        const prx = Rrig[0][0] * px + Rrig[0][1] * py + Rrig[0][2] * pz;
        const pry = Rrig[1][0] * px + Rrig[1][1] * py + Rrig[1][2] * pz;
        const prz = Rrig[2][0] * px + Rrig[2][1] * py + Rrig[2][2] * pz;
        const ptx = prx + tx, pty = pry + ty, ptz = prz + tz;
        if (prz <= 0.08 || ptz <= 0.08) continue;
        const { u, v, inR } = projectThermalBrownConrady(ptx / ptz, pty / ptz, fTh, cxTh, cyTh, dist4);
        if (!inR || u < 0.5 || u > RAW_W - 1.5 || v < 0.5 || v > RAW_H - 1.5) continue;
        uArr[p] = u; vArr[p] = v; zThArr[p] = ptz; fovFlag[p] = 1;
        const ui = Math.max(0, Math.min(RAW_W - 1, Math.round(u)));
        const vi = Math.max(0, Math.min(RAW_H - 1, Math.round(v)));
        if (ptz < zb[vi * RAW_W + ui]) zb[vi * RAW_W + ui] = ptz;
      }
      const zbMin = erodeMin3x3(zb, RAW_H, RAW_W);
      // Tier-1 own-view attribution on mesh vertices from camera i
      const a = viewBounds[i], b = viewBounds[i + 1];
      const srcMap = viewGridVertMap[i];
      for (let v = a; v < b; v++) {
        const sp = srcMap[v - a];
        if (!fovFlag[sp]) continue;
        const ui = Math.max(0, Math.min(RAW_W - 1, Math.round(uArr[sp])));
        const vi = Math.max(0, Math.min(RAW_H - 1, Math.round(vArr[sp])));
        if (zThArr[sp] <= zbMin[vi * RAW_W + ui] * 1.15 + 0.12) {
          tempC[v] = bilinearSample(rawTempsAll[i], RAW_H, RAW_W, uArr[sp], vArr[sp]);
        }
      }
      // Metric scaled Z-buffer for Tier-2 cross-view visibility check
      const zbWorld = new Float32Array(RAW_W * RAW_H);
      const si = fusionRes.effCvXforms[i].s;
      for (let q = 0; q < RAW_W * RAW_H; q++) zbWorld[q] = zbMin[q] < 1e5 ? zbMin[q] * si : 1e6;
      ownZbufs.push(zbWorld);
    }

    // Tier-2 cross-view projection for holes + overlap consistency check
    for (let j = 0; j < S; j++) {
      const { s: sj, Rcv: RcvJ, tcv: tcvJ } = fusionRes.effCvXforms[j];
      const RT = transpose3(RcvJ);
      const [fTh, cxTh, cyTh, rx, ry, rz, tx, ty, tz] = perViewP9[j];
      const Rrig = eulerRotMat(rx, ry, rz);
      const focalScale = RGB_CALIB.fx / fMoge3All[j];
      const zbJ = ownZbufs[j];

      for (let v = 0; v < totalVerts; v++) {
        const vcx = positions[3 * v] - tcvJ[0];
        const vcy = -positions[3 * v + 1] - tcvJ[1];
        const vcz = -positions[3 * v + 2] - tcvJ[2];
        const mx = (RT[0][0] * vcx + RT[0][1] * vcy + RT[0][2] * vcz) / sj;
        const my = (RT[1][0] * vcx + RT[1][1] * vcy + RT[1][2] * vcz) / sj;
        const mz = ((RT[2][0] * vcx + RT[2][1] * vcy + RT[2][2] * vcz) / sj) * focalScale;
        if (mz <= 0.15) continue;
        const ptx = Rrig[0][0] * mx + Rrig[0][1] * my + Rrig[0][2] * mz + tx;
        const pty = Rrig[1][0] * mx + Rrig[1][1] * my + Rrig[1][2] * mz + ty;
        const ptz = Rrig[2][0] * mx + Rrig[2][1] * my + Rrig[2][2] * mz + tz;
        if (ptz <= 0.15) continue;
        const { u, v: vv, inR } = projectThermalBrownConrady(ptx / ptz, pty / ptz, fTh, cxTh, cyTh, dist4);
        if (!inR || u < 0.5 || u > RAW_W - 1.5 || vv < 0.5 || vv > RAW_H - 1.5) continue;
        const ui = Math.max(0, Math.min(RAW_W - 1, Math.round(u)));
        const vi = Math.max(0, Math.min(RAW_H - 1, Math.round(vv)));
        const zb = zbJ[vi * RAW_W + ui];
        const zWorld = ptz * sj;
        if (!(zb < 1e5 && zWorld <= zb * 1.22 + 0.40)) continue;
        const tSamp = bilinearSample(rawTempsAll[j], RAW_H, RAW_W, u, vv);
        if (Number.isFinite(tempC[v]) && (v < viewBounds[j] || v >= viewBounds[j + 1])) {
          dtDiffs.push(Math.abs(tSamp - tempC[v]));
        }
        const rc2 = Math.pow((u - 128) / 128, 2) + Math.pow((vv - 96) / 96, 2);
        const w = Math.exp(-1.5 * rc2) / Math.max(zWorld, 1.0);
        crossTSum[v] += tSamp * w;
        crossWSum[v] += w;
      }
    }

    const validTemps = [];
    for (let v = 0; v < totalVerts; v++) {
      if (!Number.isFinite(tempC[v]) && crossWSum[v] > 0) tempC[v] = crossTSum[v] / crossWSum[v];
      if (Number.isFinite(tempC[v])) validTemps.push(tempC[v]);
    }
    coveragePct = Number(((validTemps.length / Math.max(totalVerts, 1)) * 100.0).toFixed(2));
    if (validTemps.length > 0) {
      tLo = percentileOf(validTemps, 2);
      tHi = percentileOf(validTemps, 98);
      if (tHi <= tLo + 0.2) tHi = tLo + 0.5;
    }
  }

  const colorsThermalU8 = applyIronbowWhiteBg(tempC, tLo, tHi);

  // 3. Strictly filter 0%-grey Thermal-Only submesh (all 3 vertices must have finite tempC)
  const thFacesList = [];
  for (let t = 0; t < indicesRgb.length; t += 3) {
    const a = indicesRgb[t], b = indicesRgb[t + 1], c = indicesRgb[t + 2];
    if (Number.isFinite(tempC[a]) && Number.isFinite(tempC[b]) && Number.isFinite(tempC[c])) {
      thFacesList.push(a, b, c);
    }
  }
  const usedTh = new Int32Array(totalVerts).fill(-1);
  let thVertCount = 0;
  for (let i = 0; i < thFacesList.length; i++) {
    const vi = thFacesList[i];
    if (usedTh[vi] < 0) usedTh[vi] = thVertCount++;
  }
  const thOnlyPositions = new Float32Array(thVertCount * 3);
  const thOnlyNormals = new Float32Array(thVertCount * 3);
  const thOnlyColorsU8 = new Uint8Array(thVertCount * 3);
  for (let v = 0; v < totalVerts; v++) {
    const tv = usedTh[v];
    if (tv < 0) continue;
    thOnlyPositions[3 * tv] = positions[3 * v]; thOnlyPositions[3 * tv + 1] = positions[3 * v + 1]; thOnlyPositions[3 * tv + 2] = positions[3 * v + 2];
    thOnlyNormals[3 * tv] = normals[3 * v]; thOnlyNormals[3 * tv + 1] = normals[3 * v + 1]; thOnlyNormals[3 * tv + 2] = normals[3 * v + 2];
    thOnlyColorsU8[3 * tv] = colorsThermalU8[3 * v]; thOnlyColorsU8[3 * tv + 1] = colorsThermalU8[3 * v + 1]; thOnlyColorsU8[3 * tv + 2] = colorsThermalU8[3 * v + 2];
  }
  const thOnlyIndices = new Uint32Array(thFacesList.length);
  for (let i = 0; i < thFacesList.length; i++) thOnlyIndices[i] = usedTh[thFacesList[i]];

  return {
    positions, normals, colorsRgbU8, colorsThermalU8, indicesRgb, tempC,
    thOnlyPositions, thOnlyNormals, thOnlyColorsU8, thOnlyIndices,
    stats: {
      vertexCount: totalVerts,
      triCountRgb: Math.floor(indicesRgb.length / 3),
      thOnlyVertCount: thVertCount,
      triCountThOnly: Math.floor(thOnlyIndices.length / 3),
      coveragePct,
      medianAbsDt: dtDiffs.length ? Number(medianOf(dtDiffs).toFixed(2)) : null,
      tLo: Number(tLo.toFixed(2)),
      tHi: Number(tHi.toFixed(2)),
    },
  };
}

export function exportMeshToGlb(positions, colorsU8, indices, opts = {}) {
  const { nodeName = "LoopViMMesh", normals = null, generator = "loopvim-moge3-thermal-webgpu-v1" } = opts;
  const vCount = positions.length / 3;
  const pad4 = (n) => (n + 3) & ~3;
  const rgbaU16 = new Uint16Array(vCount * 4);
  for (let i = 0; i < vCount; i++) {
    for (let ch = 0; ch < 3; ch++) {
      const s = colorsU8[3 * i + ch] / 255.0;
      const lin = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
      rgbaU16[4 * i + ch] = Math.min(65535, Math.max(0, Math.round(lin * 65535)));
    }
    rgbaU16[4 * i + 3] = 65535;
  }
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < vCount; i++) {
    for (let d = 0; d < 3; d++) {
      const val = positions[3 * i + d];
      if (val < min[d]) min[d] = val;
      if (val > max[d]) max[d] = val;
    }
  }
  const chunks = [];
  let cursor = 0;
  const bvs = [];
  const push = (u8, target) => {
    const idx = bvs.length;
    bvs.push({ buffer: 0, byteOffset: cursor, byteLength: u8.byteLength, target });
    chunks.push({ u8, offset: cursor });
    cursor += pad4(u8.byteLength);
    return idx;
  };
  const bvPos = push(new Uint8Array(positions.buffer, positions.byteOffset, positions.byteLength), 34962);
  const bvCol = push(new Uint8Array(rgbaU16.buffer, rgbaU16.byteOffset, rgbaU16.byteLength), 34962);
  const idxTyped = indices instanceof Uint32Array ? indices : new Uint32Array(indices);
  const bvIdx = push(new Uint8Array(idxTyped.buffer, idxTyped.byteOffset, idxTyped.byteLength), 34963);
  const attrs = { POSITION: 0, COLOR_0: 1 };
  const accessors = [
    { bufferView: bvPos, componentType: 5126, count: vCount, type: "VEC3", min, max },
    { bufferView: bvCol, componentType: 5123, normalized: true, count: vCount, type: "VEC4" },
  ];
  if (normals && normals.length === positions.length) {
    const bvNrm = push(new Uint8Array(normals.buffer, normals.byteOffset, normals.byteLength), 34962);
    attrs.NORMAL = accessors.length;
    accessors.push({ bufferView: bvNrm, componentType: 5126, count: vCount, type: "VEC3" });
  }
  const accIdx = accessors.length;
  accessors.push({ bufferView: bvIdx, componentType: 5125, count: idxTyped.length, type: "SCALAR" });

  const gltf = {
    asset: { version: "2.0", generator },
    extensionsUsed: ["KHR_materials_unlit"],
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ name: nodeName, mesh: 0 }],
    meshes: [{ name: nodeName, primitives: [{ attributes: attrs, indices: accIdx, material: 0, mode: 4 }] }],
    materials: [{
      name: nodeName,
      pbrMetallicRoughness: { metallicFactor: 0.0, roughnessFactor: 1.0 },
      extensions: { KHR_materials_unlit: {} },
      doubleSided: true,
    }],
    buffers: [{ byteLength: cursor }],
    bufferViews: bvs,
    accessors,
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(gltf));
  const jsonPad = pad4(jsonBytes.byteLength);
  const totalLen = 12 + 8 + jsonPad + 8 + cursor;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);
  dv.setUint32(12, jsonPad, true);
  dv.setUint32(16, 0x4e4f534a, true);
  out.set(jsonBytes, 20);
  out.fill(0x20, 20 + jsonBytes.byteLength, 20 + jsonPad);
  const binOff = 20 + jsonPad;
  dv.setUint32(binOff, cursor, true);
  dv.setUint32(binOff + 4, 0x004e4942, true);
  for (const ch of chunks) out.set(ch.u8, binOff + 8 + ch.offset);
  return out;
}

export function exportRadiometricPly(positions, colorsU8, tempC) {
  const n = Math.floor(positions.length / 3);
  const header = [
    "ply",
    "format binary_little_endian 1.0",
    `element vertex ${n}`,
    "property float x",
    "property float y",
    "property float z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
    "property float temperature_c",
    "end_header\n",
  ].join("\n");
  const hdrBytes = new TextEncoder().encode(header);
  const stride = 19; // 3*f32 (12B) + 3*u8 (3B) + 1*f32 (4B)
  const out = new Uint8Array(hdrBytes.byteLength + n * stride);
  out.set(hdrBytes, 0);
  const dv = new DataView(out.buffer, hdrBytes.byteLength);
  for (let i = 0; i < n; i++) {
    const b = i * stride;
    dv.setFloat32(b, positions[3 * i], true);
    dv.setFloat32(b + 4, positions[3 * i + 1], true);
    dv.setFloat32(b + 8, positions[3 * i + 2], true);
    out[hdrBytes.byteLength + b + 12] = colorsU8[3 * i];
    out[hdrBytes.byteLength + b + 13] = colorsU8[3 * i + 1];
    out[hdrBytes.byteLength + b + 14] = colorsU8[3 * i + 2];
    dv.setFloat32(b + 15, Number.isFinite(tempC[i]) ? tempC[i] : NaN, true);
  }
  return out;
}
