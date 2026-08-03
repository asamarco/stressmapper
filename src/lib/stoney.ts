/**
 * stoney.ts — Thin-film stress from wafer curvature.
 *
 * PHYSICAL PIPELINE (overview)
 * ----------------------------
 * 1. Parse a Filmetrics .fimap CSV: extract (x, y) in mm, focus height in µm,
 *    and optionally per-point film thickness (auto-detected nm or µm, stored in nm).
 * 2. Convert focus height → substrate height:
 *       z_substrate [mm] = -focus_height [µm] / 1000
 *    (higher focus = objective travelled down more = surface is lower).
 * 3. Fit a biquadratic surface z = z0 + px·dx + py·dy + a3·dx² + a4·dy² + a5·dx·dy
 *    to the substrate heights. The mean curvature is κ = a3 + a4, and the
 *    radius of curvature is R = 1/κ. Tilt terms (px, py) absorb stage tilt.
 * 4. Differential curvature: κ_eff = κ_post − κ_pre  (κ_pre = 0 if reference is FLAT).
 *    This subtracts any intrinsic substrate bow that was present before deposition.
 * 5. Stoney equation gives film stress from κ_eff, substrate thickness hs,
 *    film thickness hf, and biaxial modulus E/(1−ν) of the substrate.
 * 6. Local stress map: repeat the biquadratic fit inside a k-NN neighbourhood
 *    around every point → per-point κ_local → per-point R_local → per-point σ.
 */

import { Matrix, solve } from "ml-matrix";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface DataPoint {
  x: number; // mm
  y: number; // mm
  z: number; // focus height (µm) — higher = objective moved down more (surface is lower)
  thickness?: number; // nm (film thickness), normalized on parse
}

export interface Material {
  name: string;
  E: number; // Young's modulus (Pa)
  nu: number; // Poisson ratio
}

/** Common substrate materials. E and ν are biaxial-modulus inputs for Stoney. */
export const MATERIAL_PRESETS: Record<string, Material> = {
  "si-100": { name: "Silicon (100)", E: 130e9, nu: 0.28 },
  "si-111": { name: "Silicon (111)", E: 169e9, nu: 0.262 },
  gaas: { name: "GaAs", E: 85.9e9, nu: 0.31 },
  ge: { name: "Germanium", E: 103e9, nu: 0.26 },
  glass: { name: "Fused Silica / Glass", E: 73e9, nu: 0.17 },
  custom: { name: "Custom", E: 130e9, nu: 0.28 },
};

/** Result of the global biquadratic surface fit. */
export interface SphereFit {
  cx: number;
  cy: number;
  cz: number;
  R: number; // |1/κ| — unsigned radius, same length units as input coords
  signedR: number; // signed 1/κ (sign encodes concave-up vs convex-up)
  residuals: number[]; // per-point vertical residual (z_measured − z_fit)
  rms: number; // sqrt(mean(residuals²))
  // Biquadratic coefficients around centroid (mx, my):
  //   z = z0 + px·(x−mx) + py·(y−my) + a3·(x−mx)² + a4·(y−my)² + a5·(x−mx)(y−my)
  mx: number;
  my: number;
  z0: number;
  px: number;
  py: number;
  a3: number;
  a4: number;
  a5: number;
}

// ---------------------------------------------------------------------------
// Global biquadratic surface fit
// ---------------------------------------------------------------------------

/**
 * Least-squares biquadratic fit over all points.
 *
 * Model (centered on centroid to keep the normal equations well-conditioned):
 *     z ≈ z0 + px·dx + py·dy + a3·dx² + a4·dy² + a5·dx·dy
 *
 * Mean curvature of that surface is κ = a3 + a4, and the radius of the
 * equivalent sphere is R = 1/κ. Tilt terms (px, py) and offset (z0) absorb
 * stage tilt / z-offset without polluting curvature.
 */
export function fitSphere(points: { x: number; y: number; z: number }[]): SphereFit {
  const n = points.length;
  if (n < 6) throw new Error("Need at least 6 points to fit curvature (biquadratic model).");

  // Step 1 — centroid: recentering (dx = x − mx, dy = y − my) improves conditioning
  // of AᵀA and makes z0 a physical intercept (fit value at the centroid).
  const mx = points.reduce((s, p) => s + p.x, 0) / n;
  const my = points.reduce((s, p) => s + p.y, 0) / n;

  // Step 2 — build design matrix A (n × 6) and observation vector b.
  // Each row is [1, dx, dy, dx², dy², dx·dy] with b = z.
  const A = new Matrix(n, 6);
  const bv = new Matrix(n, 1);
  for (let i = 0; i < n; i++) {
    const dx = points[i].x - mx;
    const dy = points[i].y - my;
    A.set(i, 0, 1);
    A.set(i, 1, dx);
    A.set(i, 2, dy);
    A.set(i, 3, dx * dx);
    A.set(i, 4, dy * dy);
    A.set(i, 5, dx * dy);
    bv.set(i, 0, points[i].z);
  }

  // Step 3 — normal equations: (AᵀA) · p = Aᵀ · b, solve for coefficients.
  const AtA = A.transpose().mmul(A);
  const Atb = A.transpose().mmul(bv);
  const p = solve(AtA, Atb);

  const z0 = p.get(0, 0); // constant offset
  const px = p.get(1, 0); // tilt along x (stage tilt, discarded from curvature)
  const py = p.get(2, 0); // tilt along y
  const a3 = p.get(3, 0); // ½ · ∂²z/∂x²
  const a4 = p.get(4, 0); // ½ · ∂²z/∂y²
  const a5 = p.get(5, 0); // ∂²z/∂x∂y (cross curvature)

  // Step 4 — mean curvature κ = a3 + a4 (equivalent to ½·(∂²z/∂x² + ∂²z/∂y²)
  //          times 2; the "times 2" cancels because the second derivatives of
  //          a3·x² and a4·y² are 2·a3 and 2·a4).
  const kappa = a3 + a4;
  const R = kappa !== 0 ? Math.abs(1 / kappa) : Infinity;
  const signedR = kappa !== 0 ? 1 / kappa : Infinity;

  // Step 5 — pseudo sphere-center for visualization only (paraxial approx:
  // sit along +z from the centroid at signed distance R).
  const cx = mx;
  const cy = my;
  const cz = Number.isFinite(signedR) ? z0 + signedR : z0;

  // Step 6 — residuals and RMS: how well the biquadratic actually matches data.
  const residuals = points.map((pt) => {
    const dx = pt.x - mx;
    const dy = pt.y - my;
    const zFit = z0 + px * dx + py * dy + a3 * dx * dx + a4 * dy * dy + a5 * dx * dy;
    return pt.z - zFit;
  });
  const rms = Math.sqrt(residuals.reduce((s, r) => s + r * r, 0) / n);

  return { cx, cy, cz, R, signedR, residuals, rms, mx, my, z0, px, py, a3, a4, a5 };
}

// ---------------------------------------------------------------------------
// Stoney equation
// ---------------------------------------------------------------------------

/**
 * Stoney formula for thin-film biaxial stress:
 *
 *     σ_film = [ E_s / (1 − ν_s) ] · h_s² / (6 · h_f · R)
 *
 * where E_s, ν_s are substrate elastic properties, h_s = substrate thickness,
 * h_f = film thickness, R = radius of curvature (all SI: Pa, m, m, m → Pa).
 *
 * Sign of R (and therefore σ) encodes tensile (+) vs compressive (−).
 */
export function stoney(E: number, nu: number, hs_m: number, hf_m: number, R_m: number): number {
  return (E / (1 - nu)) * (hs_m * hs_m) / (6 * hf_m * R_m);
}

// ---------------------------------------------------------------------------
// Filmetrics .fimap parser
// ---------------------------------------------------------------------------

export interface ParsedFile {
  points: DataPoint[];
  hasThickness: boolean;
  headerInfo: Record<string, string>;
  /** Wafer diameter in mm, from the "Wafer Width (mm)" metadata line (if present). */
  waferWidth?: number;
}

/**
 * Parse a Filmetrics .fimap CSV file.
 *
 * Format outline:
 *   - Header section with metadata rows "Key,Value,...".
 *   - A data header row starting with `"Die x (mm)"` that names the columns.
 *   - Data rows follow, one measurement site per row.
 *
 * We extract:
 *   - Die x (mm), Die y (mm), Site 1 Focus Height (µm) — required.
 *   - Site 1 Layer 1 Thickness — optional. Header may be "(nm)" or "(um)/(µm)";
 *     values in µm are multiplied by 1000 so `thickness` is always in nm.
 */
export function parseFimap(text: string): ParsedFile {
  const lines = text.split(/\r?\n/);
  const headerInfo: Record<string, string> = {};
  let dataHeaderIdx = -1;
  let headers: string[] = [];

  // Step 1 — walk the header rows until we hit the data header (starts with
  // "Die x (mm)"). Preceding rows are stored as key/value metadata.
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.startsWith('"Die x (mm)"')) {
      dataHeaderIdx = i;
      headers = parseCsvLine(line);
      break;
    }
    const parts = parseCsvLine(line);
    if (parts.length >= 2 && parts[0]) {
      headerInfo[parts[0]] = parts.slice(1).join(", ");
    }
  }
  if (dataHeaderIdx < 0) throw new Error('Could not find data header row starting with "Die x (mm)".');

  // Step 2 — locate column indexes by header name.
  const idx = (name: string) => headers.findIndex((h) => h.trim().toLowerCase() === name.toLowerCase());
  const xi = idx("Die x (mm)");
  const yi = idx("Die y (mm)");
  const zi = idx("Site 1 Focus Height");
  const ti = headers.findIndex((h) => /Site 1 Layer 1 Thickness/i.test(h));

  // Step 3 — infer thickness unit from header text and pick a scale to nm.
  let thicknessScale = 1;
  if (ti >= 0) {
    const h = headers[ti];
    if (/\((?:um|µm|μm)\)/i.test(h)) thicknessScale = 1000; // µm → nm
    else if (/\(nm\)/i.test(h)) thicknessScale = 1;
  }

  if (xi < 0 || yi < 0 || zi < 0)
    throw new Error("Required columns Die x, Die y, or Site 1 Focus Height not found.");

  // Step 4 — parse each data row; stop as soon as a non-numeric row appears.
  const points: DataPoint[] = [];
  for (let i = dataHeaderIdx + 1; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (!raw) continue;
    const cells = parseCsvLine(raw);
    const x = Number(cells[xi]);
    const y = Number(cells[yi]);
    const z = Number(cells[zi]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) break;
    const traw = ti >= 0 ? Number(cells[ti]) : undefined;
    const t = Number.isFinite(traw as number) ? (traw as number) * thicknessScale : undefined;
    points.push({ x, y, z, thickness: t });
  }

  const hasThickness = ti >= 0 && points.some((p) => p.thickness !== undefined);

  // Step 5 — wafer diameter from the metadata header, e.g. `"Wafer Width (mm)",200`.
  const wwKey = Object.keys(headerInfo).find((k) => /wafer\s*width/i.test(k));
  const wwRaw = wwKey ? Number(String(headerInfo[wwKey]).split(",")[0].trim()) : NaN;
  const waferWidth = Number.isFinite(wwRaw) && wwRaw > 0 ? wwRaw : undefined;

  return { points, hasThickness, headerInfo, waferWidth };
}

/** Minimal CSV line splitter that honors double-quoted fields. */
function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      inQ = !inQ;
    } else if (ch === "," && !inQ) {
      out.push(cur);
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out.map((s) => s.trim());
}

// ---------------------------------------------------------------------------
// Utility statistics
// ---------------------------------------------------------------------------

/** min / max / mean / population standard deviation of a numeric array. */
export function stats(values: number[]) {
  if (values.length === 0) return { min: 0, max: 0, mean: 0, std: 0 };
  const min = Math.min(...values);
  const max = Math.max(...values);
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const std = Math.sqrt(values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length);
  return { min, max, mean, std };
}

// ---------------------------------------------------------------------------
// Local curvature (per-point)
// ---------------------------------------------------------------------------

/**
 * Local curvature at every point via a k-nearest-neighbor biquadratic fit.
 *
 * For each point i:
 *   1. Find the k nearest points (including i itself) by Euclidean distance in (x, y).
 *   2. Fit z = a0 + a1·dx + a2·dy + a3·dx² + a4·dy² + a5·dx·dy on that neighborhood,
 *      with (dx, dy) taken relative to point i.
 *   3. Local mean curvature κ_i = a3 + a4; signed local radius R_i = 1/κ_i.
 *
 * Same sign convention as the global fit: +κ → locally concave-up substrate.
 */
export function localCurvatures(
  pts: { x: number; y: number; z: number }[],
  k = 12,
): { R: number[]; kappa: number[] } {
  const n = pts.length;
  const kk = Math.min(k, n);
  const R: number[] = new Array(n);
  const kappa: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const pi = pts[i];
    // 1) k nearest neighbors of point i.
    const d = pts.map((q, j) => ({ j, d: (q.x - pi.x) ** 2 + (q.y - pi.y) ** 2 }));
    d.sort((a, b) => a.d - b.d);
    const neigh = d.slice(0, kk).map((e) => pts[e.j]);
    const m = neigh.length;

    // 2) Build local design matrix / observation vector (relative to pi).
    const A = new Matrix(m, 6);
    const bv = new Matrix(m, 1);
    for (let r = 0; r < m; r++) {
      const dx = neigh[r].x - pi.x;
      const dy = neigh[r].y - pi.y;
      A.set(r, 0, 1);
      A.set(r, 1, dx);
      A.set(r, 2, dy);
      A.set(r, 3, dx * dx);
      A.set(r, 4, dy * dy);
      A.set(r, 5, dx * dy);
      bv.set(r, 0, neigh[r].z);
    }
    try {
      // 3) Solve normal equations and read κ = a3 + a4.
      const AtA = A.transpose().mmul(A);
      const Atb = A.transpose().mmul(bv);
      const p = solve(AtA, Atb);
      const a3 = p.get(3, 0);
      const a4 = p.get(4, 0);
      const k_signed = a3 + a4;
      const R_signed = k_signed !== 0 ? 1 / k_signed : Infinity;
      kappa[i] = k_signed;
      R[i] = R_signed;
    } catch {
      // Degenerate neighborhood (e.g., collinear points) → treat as flat.
      kappa[i] = 0;
      R[i] = Infinity;
    }
  }
  return { R, kappa };
}

// ---------------------------------------------------------------------------
// Differential curvature (post − pre)
// ---------------------------------------------------------------------------

export interface CurvatureDifferentialResult {
  fitPost: SphereFit;
  fitPre: SphereFit | null;
  R_m_post: number;
  R_m_pre: number;
  R_m_eff: number;
  kappa_m_post: number;
  kappa_m_pre: number;
  kappa_m_eff: number;
  points: {
    x: number;
    y: number;
    postFocus_um: number;
    thickness?: number;
    R_local_m: number;
    kappa_local_m: number;
  }[];
}

/**
 * Robust curvature subtraction: film stress derives from the CHANGE in
 * substrate curvature caused by the film, not from the absolute post-deposition
 * bow. Subtracting curvatures (κ_eff = κ_post − κ_pre) is invariant to any
 * stage tilt or z-offset (linear terms ax + by + c), which the biquadratic
 * fit already absorbs into (px, py, z0).
 *
 * Steps
 * -----
 * 1. Convert post focus heights (µm) to substrate height (mm) via z = -focus/1000.
 * 2. Fit the global biquadratic to the post surface → R_post, κ_post.
 * 3. If a pre-deposition map is provided (and has enough points), repeat
 *    for the pre surface → R_pre, κ_pre. Otherwise treat pre as flat (κ = 0).
 * 4. Effective curvature: κ_eff = κ_post − κ_pre, and R_eff = 1/κ_eff.
 *    (Units: /m and m respectively — mm-based mean curvature is scaled by 1000.)
 * 5. Local per-point curvatures on the post surface, minus the local
 *    curvature of the nearest pre-deposition point (within tol_mm). If no
 *    pre map is available, the subtracted term is zero.
 *
 * Sign convention: the top-level curvature/radius signs are flipped
 * (`-fitPost.signedR`, `-kappa_post_mm * 1000`) so that downstream Stoney
 * produces the conventional tensile (+) / compressive (−) sign.
 */
export function computeCurvatureDifferential(
  post: DataPoint[],
  pre: DataPoint[] | null,
  tol_mm = 0.05,
): CurvatureDifferentialResult {
  // 1) Post surface: focus height (µm) → substrate height (mm).
  const postPts = post.map((p) => ({ x: p.x, y: p.y, z: -p.z / 1000, thickness: p.thickness, postFocus_um: p.z }));

  // 2) Global fit on post. Flip sign to match the tensile/compressive convention.
  const fitPost = fitSphere(postPts);
  const R_mm_post = -fitPost.signedR;
  const R_m_post = R_mm_post / 1000; // mm → m
  const kappa_m_post = Number.isFinite(R_m_post) && R_m_post !== 0 ? 1 / R_m_post : 0;

  // 3) Optional pre map.
  let fitPre: SphereFit | null = null;
  let R_m_pre = Infinity;
  let kappa_m_pre = 0;
  let prePts: { x: number; y: number; z: number; preFocus_um: number }[] | null = null;

  if (pre && pre.length >= 4) {
    prePts = pre.map((q) => ({ x: q.x, y: q.y, z: -q.z / 1000, preFocus_um: q.z }));
    fitPre = fitSphere(prePts);
    const R_mm_pre = -fitPre.signedR;
    R_m_pre = R_mm_pre / 1000;
    kappa_m_pre = Number.isFinite(R_m_pre) && R_m_pre !== 0 ? 1 / R_m_pre : 0;
  }

  // 4) Global effective curvature and radius.
  const kappa_m_eff = kappa_m_post - kappa_m_pre;
  const R_m_eff = kappa_m_eff !== 0 ? 1 / kappa_m_eff : Infinity;

  // 5) Per-point local curvatures (in 1/mm because coords are mm).
  const { kappa: kappa_post_mm } = localCurvatures(postPts, 12);
  const kappa_pre_mm: number[] = new Array(postPts.length).fill(0);

  // Match each post site to the nearest pre site within tol_mm and copy its
  // local pre curvature so we can subtract it point by point.
  if (prePts) {
    const { kappa: preLocal_mm } = localCurvatures(prePts, 12);
    for (let i = 0; i < postPts.length; i++) {
      const p = postPts[i];
      let bestIdx = -1;
      let bestD = Infinity;
      for (let j = 0; j < prePts.length; j++) {
        const q = prePts[j];
        const d = (p.x - q.x) ** 2 + (p.y - q.y) ** 2;
        if (d < bestD) {
          bestD = d;
          bestIdx = j;
        }
      }
      if (bestIdx >= 0 && Math.sqrt(bestD) <= tol_mm) {
        kappa_pre_mm[i] = preLocal_mm[bestIdx];
      }
    }
  }

  // Build the per-point record. Convert κ from 1/mm to 1/m (×1000) and flip
  // sign for the tensile/compressive convention used by the UI.
  const points = postPts.map((p, i) => {
    const k_post_m = -kappa_post_mm[i] * 1000;
    const k_pre_m = -kappa_pre_mm[i] * 1000;
    const k_eff_m = k_post_m - k_pre_m;
    const R_local_m = k_eff_m !== 0 ? 1 / k_eff_m : Infinity;

    return {
      x: p.x,
      y: p.y,
      postFocus_um: p.postFocus_um,
      thickness: p.thickness,
      R_local_m,
      kappa_local_m: k_eff_m,
    };
  });

  return {
    fitPost,
    fitPre,
    R_m_post,
    R_m_pre,
    R_m_eff,
    kappa_m_post,
    kappa_m_pre,
    kappa_m_eff,
    points,
  };
}
