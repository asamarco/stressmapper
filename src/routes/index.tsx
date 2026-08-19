import { createFileRoute } from "@tanstack/react-router";
import { useMemo, useRef, useEffect, useState } from "react";
import { AlertTriangle, Check, Copy, Download, Info, Layers, Trash2, Upload } from "lucide-react";
import {
  MATERIAL_PRESETS,
  computeCurvatureDifferential,
  fitSphere,
  localCurvatures,
  parseFimap,
  stoney,
  type ParsedFile,
  type SphereFit,
} from "@/lib/stoney";

const SAG_RMS_WARNING_THRESHOLD = 5; //the higher the stricter

// Warn when RMS residual is large compared to the sag the fitted curvature actually
// predicts across the wafer: sag ≈ |1/R| · (D/2)², with D the wafer width from the
// .fimap metadata (falls back to the measured span when it is missing).
// If RMS > sag / SAG_RMS_WARNING_THRESHOLD, a warning is raised.
function fitSagUm(
  fit: SphereFit | null,
  points: { x: number; y: number }[],
  waferWidth?: number,
): number {
  if (!fit || !Number.isFinite(fit.signedR) || fit.signedR === 0) return 0;
  let halfD_mm: number;
  if (waferWidth && waferWidth > 0) {
    halfD_mm = waferWidth / 2;
  } else {
    let maxD2 = 0;
    for (const p of points) {
      const dx = p.x - fit.mx;
      const dy = p.y - fit.my;
      const d2 = dx * dx + dy * dy;
      if (d2 > maxD2) maxD2 = d2;
    }
    halfD_mm = Math.sqrt(maxD2);
  }
  const sag_mm = Math.abs(1 / fit.signedR) * halfD_mm * halfD_mm; // mm
  return sag_mm * 1000; // µm
}

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Stressmapper" },
      {
        name: "description",
        content:
          "Upload pre/post Filmetrics wafer maps, fit a spherical surface to the differential bow, and compute intrinsic thin-film stress with the Stoney equation.",
      },
      { property: "og:title", content: "Stressmapper" },
      {
        property: "og:description",
        content: "Differential wafer-map spherical fit and Stoney thin-film stress analysis.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary" },
    ],
  }),
  component: Page,
});

type Mode = "differential" | "flat";

function Page() {
  const [postParsed, setPostParsed] = useState<ParsedFile | null>(null);
  const [preParsed, setPreParsed] = useState<ParsedFile | null>(null);
  const [postName, setPostName] = useState<string>("");
  const [preName, setPreName] = useState<string>("");
  const [mode, setMode] = useState<Mode>("flat");
  const [error, setError] = useState<string>("");

  const [presetKey, setPresetKey] = useState<string>("si-100");
  const preset = MATERIAL_PRESETS[presetKey];
  const [E, setE] = useState<number>(preset.E);
  const [nu, setNu] = useState<number>(preset.nu);
  const [hs_um, setHsUm] = useState<number>(675);
  const [hf_nm, setHfNm] = useState<number>(100);
  const [useLocalThickness, setUseLocalThickness] = useState<boolean>(false);
  const [mapView, setMapView] = useState<"stress" | "thickness">("stress");

  useEffect(() => {
    if (postParsed?.hasThickness) {
      setUseLocalThickness(true);
    } else {
      setUseLocalThickness(false);
      setMapView("stress");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [postParsed]);

  useEffect(() => {
    if (useLocalThickness && postParsed?.points) {
      const valid = postParsed.points
        .map((p) => p.thickness)
        .filter((t): t is number => t !== undefined && t > 0);
      if (valid.length > 0) {
        const avg = valid.reduce((a, b) => a + b, 0) / valid.length;
        setHfNm(Number(avg.toFixed(2)));
      }
    }
  }, [useLocalThickness, postParsed]);

  function applyPreset(key: string) {
    setPresetKey(key);
    const p = MATERIAL_PRESETS[key];
    if (key !== "custom") {
      setE(p.E);
      setNu(p.nu);
    }
  }

  async function onFile(f: File, which: "post" | "pre") {
    setError("");
    try {
      const text = await f.text();
      const p = parseFimap(text);
      if (p.points.length < 4) throw new Error("Not enough data points to fit a sphere.");
      if (which === "post") {
        setPostParsed(p);
        setPostName(f.name);
      } else {
        setPreParsed(p);
        setPreName(f.name);
        setMode("differential");
      }
    } catch (e) {
      setError((e as Error).message);
    }
  }

  const result = useMemo(() => {
    if (!postParsed) return null;
    try {
      const preToUse = mode === "differential" && preParsed ? preParsed.points : null;
      const curvRes = computeCurvatureDifferential(postParsed.points, preToUse);

      const hs_m = hs_um * 1e-6;
      const hf_m_default = hf_nm * 1e-9;

      const stress3D_Pa = stoney(E, nu, hs_m, hf_m_default, curvRes.R_m_eff);

      const local = curvRes.points.map((p) => {
        const hf_local_nm =
          useLocalThickness && p.thickness !== undefined && p.thickness > 0 ? p.thickness : hf_nm;
        const hf_local_m = hf_local_nm * 1e-9;
        const sigma_Pa = Number.isFinite(p.R_local_m) ? stoney(E, nu, hs_m, hf_local_m, p.R_local_m) : 0;
        return {
          x: p.x,
          y: p.y,
          z: p.postFocus_um,
          thickness_nm: p.thickness,
          hf_used_nm: hf_local_nm,
          R_local_m: p.R_local_m,
          sigma_MPa: sigma_Pa / 1e6,
        };
      });

      // Center point: nearest to (0,0)
      let centerIdx = 0;
      let bestD = Infinity;
      for (let i = 0; i < local.length; i++) {
        const d = local[i].x * local[i].x + local[i].y * local[i].y;
        if (d < bestD) {
          bestD = d;
          centerIdx = i;
        }
      }

      const sigmaVals = local.map((l) => l.sigma_MPa).filter(Number.isFinite);
      const rVals = local.map((l) => l.R_local_m).filter((v) => Number.isFinite(v));

      const avgSigma = sigmaVals.reduce((a, b) => a + b, 0) / (sigmaVals.length || 1);
      const maxSigma = sigmaVals.reduce(
        (m, v) => (Math.abs(v) > Math.abs(m) ? v : m),
        sigmaVals[0] ?? 0,
      );
      const avgR = rVals.reduce((a, b) => a + b, 0) / (rVals.length || 1);
      const maxR = rVals.reduce(
        (m, v) => (Math.abs(v) < Math.abs(m) ? v : m),
        rVals[0] ?? 0,
      );

      const thickVals = local
        .map((l) => l.thickness_nm)
        .filter((t): t is number => t !== undefined && Number.isFinite(t) && t > 0);
      let thicknessStats: {
        avg: number;
        std: number;
        uniformity: number;
        range: number;
        min: number;
        max: number;
      } | null = null;
      if (thickVals.length > 0) {
        const avg = thickVals.reduce((a, b) => a + b, 0) / thickVals.length;
        const variance =
          thickVals.reduce((s, v) => s + (v - avg) ** 2, 0) / thickVals.length;
        const std = Math.sqrt(variance);
        const min = Math.min(...thickVals);
        const max = Math.max(...thickVals);
        thicknessStats = {
          avg,
          std,
          uniformity: avg > 0 ? std / avg : 0,
          range: max - min,
          min,
          max,
        };
      }

      return {
        fitPost: curvRes.fitPost,
        fitPre: curvRes.fitPre,
        R_m_post: curvRes.R_m_post,
        R_m_pre: curvRes.R_m_pre,
        R_m_eff: curvRes.R_m_eff,
        stress3D_MPa: stress3D_Pa / 1e6,
        local,
        centerIdx,
        summary: {
          avgSigma,
          maxSigma,
          centerSigma: local[centerIdx].sigma_MPa,
          avgR,
          maxR,
          centerR: local[centerIdx].R_local_m,
        },
        thicknessStats,
        nPoints: curvRes.points.length,
      };
    } catch (e) {
      setError((e as Error).message);
      return null;
    }
  }, [postParsed, preParsed, mode, E, nu, hs_um, hf_nm, useLocalThickness]);

  const canDifferential = !!preParsed;
  // Wafer diameter (mm) from the post-deposition file metadata ("Wafer Width (mm)").
  const waferWidth = postParsed?.waferWidth ?? preParsed?.waferWidth;

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b border-border">
        <div className="mx-auto max-w-7xl px-6 py-5">
          <h1 className="text-2xl font-semibold tracking-tight">Stressmapper</h1>
          <div className="mt-1 flex flex-col gap-1">
            <p className="flex items-center gap-2 text-sm text-muted-foreground">
              Compute thin-film intrinsic stress from .fimap data files generated by Filmetrics® reflectometers using the Stoney equation:
              <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 490 100" aria-label="Stoney equation" className="inline-block h-14 w-auto shrink-0 align-middle">
                <style>{`.math-text{font-family:'Cambria Math','STIX Two Math','Latin Modern Math','Times New Roman',serif;fill:currentColor}.math-line{stroke:currentColor;stroke-width:2;stroke-linecap:round}`}</style>
                <text x="15" y="58" fontSize="28" fontStyle="italic" className="math-text">σ</text>
                <text x="31" y="66" fontSize="18" fontStyle="normal" className="math-text">f</text>
                <text x="52" y="58" fontSize="26" fontStyle="normal" className="math-text">=</text>
                <line x1="80" y1="50" x2="155" y2="50" className="math-line" />
                <text x="107" y="36" fontSize="24" fontStyle="italic" className="math-text">E</text>
                <text x="122" y="42" fontSize="16" fontStyle="normal" className="math-text">s</text>
                <text x="88" y="78" fontSize="22" fontStyle="normal" className="math-text">1</text>
                <text x="102" y="78" fontSize="22" fontStyle="normal" className="math-text">−</text>
                <text x="122" y="78" fontSize="22" fontStyle="italic" className="math-text">ν</text>
                <text x="135" y="83" fontSize="15" fontStyle="normal" className="math-text">s</text>
                <text x="170" y="58" fontSize="26" className="math-text">·</text>
                <line x1="188" y1="50" x2="248" y2="50" className="math-line" />
                <text x="205" y="36" fontSize="24" fontStyle="italic" className="math-text">h</text>
                <text x="218" y="42" fontSize="15" fontStyle="normal" className="math-text">s</text>
                <text x="218" y="24" fontSize="15" fontStyle="normal" className="math-text">2</text>
                <text x="203" y="78" fontSize="22" fontStyle="normal" className="math-text">6</text>
                <text x="218" y="78" fontSize="22" fontStyle="italic" className="math-text">h</text>
                <text x="230" y="83" fontSize="15" fontStyle="normal" className="math-text">f</text>
                <path d="M 262,12 C 250,32 250,68 262,88" fill="none" className="math-line" strokeWidth="2.2" />
                <line x1="278" y1="50" x2="352" y2="50" className="math-line" />
                <text x="310" y="36" fontSize="22" fontStyle="normal" className="math-text">1</text>
                <text x="290" y="78" fontSize="22" fontStyle="italic" className="math-text">R</text>
                <text x="305" y="83" fontSize="15" fontStyle="normal" className="math-text">post</text>
                <text x="366" y="58" fontSize="24" fontStyle="normal" className="math-text">−</text>
                <line x1="388" y1="50" x2="455" y2="50" className="math-line" />
                <text x="417" y="36" fontSize="22" fontStyle="normal" className="math-text">1</text>
                <text x="399" y="78" fontSize="22" fontStyle="italic" className="math-text">R</text>
                <text x="414" y="83" fontSize="15" fontStyle="normal" className="math-text">pre</text>
                <path d="M 468,12 C 480,32 480,68 468,88" fill="none" className="math-line" strokeWidth="2.2" />
              </svg>
            </p>
            <p className="text-xs text-muted-foreground/80">
              Stressmapper is not affiliated with, endorsed by, or sponsored by Filmetrics or KLA Corporation.
            </p>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl gap-6 px-6 py-8 lg:grid-cols-[380px_1fr]">
        <aside className="space-y-6">
          <Card title="Post-deposition map (required)">
            <input
              type="file"
              accept=".fimap,.csv,.txt"
              onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0], "post")}
              className="block w-full text-sm file:mr-3 file:rounded-md file:border-0 file:bg-primary file:px-3 file:py-2 file:text-sm file:font-medium file:text-primary-foreground hover:file:bg-primary/90"
            />
            {postName && (
              <p className="mt-2 text-xs text-muted-foreground">
                <span className="font-medium text-foreground">{postName}</span> ·{" "}
                {postParsed?.points.length ?? 0} points
              </p>
            )}
          </Card>

          <Card title="Pre-deposition Reference">
            <div className="space-y-2">
              <div
                onClick={() => setMode("flat")}
                className={`group flex cursor-pointer items-start gap-3 rounded-lg border p-3 transition-all ${mode === "flat"
                  ? "border-primary bg-primary/5 text-foreground shadow-xs"
                  : "border-border bg-card/50 hover:bg-accent/50 text-muted-foreground"
                  }`}
              >
                <input
                  type="radio"
                  name="ref-mode"
                  checked={mode === "flat"}
                  onChange={() => setMode("flat")}
                  className="mt-0.5 h-4 w-4 text-primary focus:ring-primary"
                />
                <div className="flex-1 text-xs">
                  <div className="font-medium text-sm text-foreground flex items-center gap-1.5">
                    <Layers className="h-4 w-4 text-primary shrink-0" />
                    Flat Surface (Ideal Zero Bow)
                  </div>
                  <p className="mt-1 text-muted-foreground leading-relaxed">
                    Compares post-deposition map against an ideal flat reference plane (R = ∞). Use when no pre-deposition measurement exists.
                  </p>
                </div>
              </div>

              <div
                onClick={() => setMode("differential")}
                className={`group flex cursor-pointer items-start gap-3 rounded-lg border p-3 transition-all ${mode === "differential"
                  ? "border-primary bg-primary/5 text-foreground shadow-xs"
                  : "border-border bg-card/50 hover:bg-accent/50 text-muted-foreground"
                  }`}
              >
                <input
                  type="radio"
                  name="ref-mode"
                  checked={mode === "differential"}
                  onChange={() => setMode("differential")}
                  className="mt-0.5 h-4 w-4 text-primary focus:ring-primary"
                />
                <div className="flex-1 text-xs">
                  <div className="font-medium text-sm text-foreground flex items-center justify-between gap-1.5">
                    <span className="flex items-center gap-1.5">
                      <Upload className="h-4 w-4 text-primary shrink-0" />
                      Pre-deposition Wafer Map
                    </span>
                    {preParsed && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-600 dark:text-emerald-400">
                        <Check className="h-3 w-3" /> Ready
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-muted-foreground leading-relaxed">
                    True differential measurement. Measures curvature difference against actual pre-deposition wafer shape.
                  </p>
                </div>
              </div>
            </div>

            {(mode === "differential" || preParsed) && (
              <div className="mt-3 space-y-2 border-t border-border/60 pt-3">
                <label className="block text-xs font-medium text-foreground">
                  Pre-deposition File
                </label>
                <div className="flex items-center gap-2">
                  <input
                    type="file"
                    accept=".fimap,.csv,.txt"
                    onChange={(e) => {
                      if (e.target.files?.[0]) {
                        onFile(e.target.files[0], "pre");
                      }
                    }}
                    className="block w-full text-xs file:mr-2 file:rounded-md file:border-0 file:bg-secondary file:px-2.5 file:py-1.5 file:text-xs file:font-medium file:text-secondary-foreground hover:file:bg-secondary/80 cursor-pointer"
                  />
                  {preParsed && (
                    <button
                      type="button"
                      title="Clear pre-deposition map"
                      onClick={() => {
                        setPreParsed(null);
                        setPreName("");
                        setMode("flat");
                      }}
                      className="inline-flex items-center justify-center rounded-md border border-border bg-background p-1.5 text-muted-foreground hover:bg-destructive/10 hover:text-destructive transition-colors shrink-0"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  )}
                </div>

                {preName && preParsed && (
                  <div className="flex items-center justify-between rounded-md bg-muted/40 px-3 py-2 text-xs">
                    <span className="font-medium text-foreground truncate max-w-[200px]" title={preName}>
                      {preName}
                    </span>
                    <span className="text-muted-foreground text-[11px]">
                      {preParsed.points.length} points
                    </span>
                  </div>
                )}

                {!preParsed && mode === "differential" && (
                  <p className="text-xs text-amber-600 dark:text-amber-400 flex items-center gap-1 mt-1">
                    <Info className="h-3.5 w-3.5 shrink-0" />
                    Upload a pre-deposition map file above to compute differential bow.
                  </p>
                )}
              </div>
            )}
          </Card>

          {error && (
            <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs text-destructive">
              {error}
            </div>
          )}

          <Card title="Substrate material">
            <Field label="Preset">
              <select
                value={presetKey}
                onChange={(e) => applyPreset(e.target.value)}
                className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm"
              >
                {Object.entries(MATERIAL_PRESETS).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v.name}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Young's modulus Eₛ (GPa)">
              <NumInput
                value={E / 1e9}
                onChange={(v) => setE(v * 1e9)}
                disabled={presetKey !== "custom"}
              />
            </Field>
            <Field label="Poisson's ratio νₛ">
              <NumInput value={nu} onChange={setNu} step={0.001} disabled={presetKey !== "custom"} />
            </Field>
          </Card>

          <Card title="Thickness">
            <Field label="Substrate thickness h_s (µm)">
              <NumInput value={hs_um} onChange={setHsUm} />
            </Field>
            <Field label="Film thickness h_f (nm)">
              <NumInput value={hf_nm} onChange={setHfNm} disabled={useLocalThickness} />
            </Field>
            <label className="mt-2 flex items-start gap-2 text-sm">
              <input
                type="checkbox"
                checked={useLocalThickness}
                disabled={!postParsed?.hasThickness}
                onChange={(e) => setUseLocalThickness(e.target.checked)}
                className="mt-1"
              />
              <span>
                Use film thickness from file for local stress
                {!postParsed?.hasThickness ? (
                  <span className="block text-xs text-muted-foreground">
                    (Column not present in post file)
                  </span>
                ) : (
                  useLocalThickness && (
                    <span className="block text-xs text-primary font-medium mt-0.5">
                      (Input set to average measured thickness: {hf_nm.toFixed(2)} nm)
                    </span>
                  )
                )}
              </span>
            </label>
          </Card>
        </aside>

        <section className="space-y-6">
          {!result ? (
            <div className="rounded-lg border border-dashed border-border p-10 text-center text-sm text-muted-foreground">
              Upload a post-deposition Filmetrics wafer map (.fimap) to begin. Add a pre-deposition
              map for a true differential measurement.
            </div>
          ) : (
            <>
              <div className="rounded-md border border-border bg-muted/30 px-4 py-2 text-xs text-muted-foreground">
                Fit mode: <span className="font-medium text-foreground">
                  {mode === "differential" ? "Curvature Subtraction Δκ (post − pre)" : "post vs flat reference"}
                </span>{" "}
                · {result.nPoints} points
              </div>

              <Card
                title={mapView === "stress" ? "Local stress map" : "Film thickness map"}
                action={
                  <div className="inline-flex rounded-md border border-border overflow-hidden text-xs">
                    <button
                      type="button"
                      onClick={() => setMapView("stress")}
                      className={`px-2.5 py-1.5 font-medium transition-colors ${mapView === "stress"
                        ? "bg-primary text-primary-foreground"
                        : "bg-background hover:bg-accent"
                        }`}
                    >
                      Stress
                    </button>
                    <button
                      type="button"
                      disabled={!result.thicknessStats}
                      title={
                        result.thicknessStats
                          ? "Show film thickness map"
                          : "Thickness column not present in post file"
                      }
                      onClick={() => result.thicknessStats && setMapView("thickness")}
                      className={`px-2.5 py-1.5 font-medium transition-colors border-l border-border ${mapView === "thickness"
                        ? "bg-primary text-primary-foreground"
                        : result.thicknessStats
                          ? "bg-background hover:bg-accent"
                          : "bg-muted text-muted-foreground cursor-not-allowed"
                        }`}
                    >
                      Thickness
                    </button>
                  </div>
                }
              >
                {mapView === "stress" || !result.thicknessStats ? (
                  <HeatMap
                    points={result.local.map((p) => ({ x: p.x, y: p.y, value: p.sigma_MPa }))}
                    unit="MPa"
                    decimals={0}
                    fileLabel="stress-map"
                    waferWidth={waferWidth}
                  />
                ) : (
                  <HeatMap
                    points={result.local
                      .filter((p) => p.thickness_nm !== undefined && Number.isFinite(p.thickness_nm))
                      .map((p) => ({ x: p.x, y: p.y, value: p.thickness_nm as number }))}
                    unit="nm"
                    decimals={1}
                    fileLabel="thickness-map"
                    waferWidth={waferWidth}
                  />
                )}
              </Card>

              <Card
                title="3D fit view"
                action={(() => {
                  const xy = result.local.map((p) => ({ x: p.x, y: p.y }));
                  const postSag = fitSagUm(result.fitPost, xy, waferWidth);
                  const preSag = result.fitPre ? fitSagUm(result.fitPre, xy, waferWidth) : 0;
                  const postRmsUm = result.fitPost.rms * 1000;
                  const preRmsUm = result.fitPre ? result.fitPre.rms * 1000 : 0;
                  const postWarn = postRmsUm > postSag / SAG_RMS_WARNING_THRESHOLD;
                  const preWarn = !!result.fitPre && preRmsUm > preSag / SAG_RMS_WARNING_THRESHOLD;
                  return (
                    <span className="text-xs text-muted-foreground">
                      <span className={postWarn ? "text-destructive font-medium" : ""}>
                        Post fit RMS: {postRmsUm.toFixed(3)} µm (sag {postSag.toFixed(3)} µm)
                      </span>
                      {result.fitPre && (
                        <>
                          {" · "}
                          <span className={preWarn ? "text-destructive font-medium" : ""}>
                            Pre fit RMS: {preRmsUm.toFixed(3)} µm (sag {preSag.toFixed(3)} µm)
                          </span>
                        </>
                      )}
                    </span>
                  );
                })()}
              >
                <Mesh3D
                  points={result.local.map((p) => ({ x: p.x, y: p.y, z: -p.z / 1000 }))}
                  fit={result.fitPost}
                  values={mapView === "stress" ? result.local.map((p) => p.sigma_MPa) : result.local.map((p) => p.thickness_nm ?? NaN)}
                  valueUnit={mapView === "stress" ? "MPa" : "nm"}
                  prePoints={mode === "differential" && preParsed ? preParsed.points.map((p) => ({ x: p.x, y: p.y, z: -p.z / 1000 })) : undefined}
                  preFit={result.fitPre}
                />
              </Card>

              <Card title="Summary">
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-border text-left">
                        <Th>Parameter</Th>
                        <Th>Value</Th>
                        <Th>Unit</Th>
                      </tr>
                    </thead>
                    <tbody>
                      {mapView === "thickness" && result.thicknessStats ? (
                        <>
                          <SummaryRow
                            label="Average thickness"
                            value={result.thicknessStats.avg.toFixed(2)}
                            unit="nm"
                            emphasize
                          />
                          <SummaryRow
                            label="Standard deviation (σ)"
                            value={result.thicknessStats.std.toFixed(3)}
                            unit="nm"
                          />
                          <SummaryRow
                            label="Uniformity (σ / avg)"
                            value={
                              Number.isFinite(result.thicknessStats.uniformity)
                                ? (result.thicknessStats.uniformity * 100).toFixed(2)
                                : "∞"
                            }
                            unit="%"
                          />
                          <SummaryRow
                            label="Range (Max − Min)"
                            value={result.thicknessStats.range.toFixed(3)}
                            unit="nm"
                            sub={`min ${result.thicknessStats.min.toFixed(2)} · max ${result.thicknessStats.max.toFixed(2)} nm`}
                          />
                        </>
                      ) : (
                        <>
                          <SummaryRow
                            label={`Average stress (${result.summary.avgSigma > 0 ? "Tensile" : "Compressive"})`}
                            value={result.summary.avgSigma.toFixed(0)}
                            unit="MPa"
                          />
                          <SummaryRow
                            label={`Maximum stress (${result.summary.maxSigma > 0 ? "Tensile" : "Compressive"})`}
                            value={result.summary.maxSigma.toFixed(0)}
                            unit="MPa"
                          />
                          <SummaryRow
                            label={`Center stress (${result.summary.centerSigma > 0 ? "Tensile" : "Compressive"})`}
                            value={result.summary.centerSigma.toFixed(0)}
                            unit="MPa"
                          />
                          <SummaryRow
                            label="Post-deposition Radius (R_post)"
                            value={fmtRadius(result.R_m_post)}
                            unit="m"
                          />
                          {mode === "differential" && (
                            <SummaryRow
                              label="Pre-deposition Radius (R_pre)"
                              value={fmtRadius(result.R_m_pre)}
                              unit="m"
                            />
                          )}
                          {(() => {
                            const xy = result.local.map((p) => ({ x: p.x, y: p.y }));
                            let halfD_mm: number;
                            if (waferWidth && waferWidth > 0) {
                              halfD_mm = waferWidth / 2;
                            } else {
                              let maxD2 = 0;
                              for (const p of xy) {
                                const dx = p.x - result.fitPost.mx;
                                const dy = p.y - result.fitPost.my;
                                const d2 = dx * dx + dy * dy;
                                if (d2 > maxD2) maxD2 = d2;
                              }
                              halfD_mm = Math.sqrt(maxD2);
                            }
                            const halfD_m = halfD_mm / 1000;
                            const effSagUm = Number.isFinite(result.R_m_eff) && result.R_m_eff !== 0
                              ? Math.abs(1 / result.R_m_eff) * halfD_m * halfD_m * 1e6
                              : 0;
                            const postRmsUm = result.fitPost.rms * 1000;
                            const preRmsUm = result.fitPre ? result.fitPre.rms * 1000 : 0;
                            const combinedRmsUm = Math.sqrt(postRmsUm * postRmsUm + preRmsUm * preRmsUm);
                            const warn = combinedRmsUm > effSagUm / SAG_RMS_WARNING_THRESHOLD;
                            return (
                              <>
                                <SummaryRow
                                  label="Effective 3D Differential Radius (R_eff)"
                                  value={fmtRadius(result.R_m_eff)}
                                  unit="m"
                                  emphasize
                                  warn={warn}
                                  sub="Δκ = 1/R_post − 1/R_pre"
                                />
                                <SummaryRow
                                  label={`Effective 3D Stress (${result.stress3D_MPa > 0 ? "Tensile" : "Compressive"})`}
                                  value={result.stress3D_MPa.toFixed(0)}
                                  unit="MPa"
                                  emphasize
                                  warn={warn}
                                  sub={
                                    warn
                                      ? `⚠ fit RMS ${combinedRmsUm.toFixed(3)} µm is comparable to predicted sag ${effSagUm.toFixed(3)} µm`
                                      : `fit RMS ${combinedRmsUm.toFixed(3)} µm · predicted sag ${effSagUm.toFixed(3)} µm`
                                  }
                                />
                              </>
                            );
                          })()}

                        </>
                      )}
                    </tbody>
                  </table>
                </div>
              </Card>

              <Card title="Per-point data" action={
                <button
                  type="button"
                  onClick={() => exportPointsCsv(result.local, postName || "stressmap")}
                  className="inline-flex items-center gap-1.5 rounded-md border border-border bg-background px-2.5 py-1.5 text-xs font-medium hover:bg-accent transition-colors"
                >
                  <Download className="h-3.5 w-3.5" /> Export CSV
                </button>
              }>
                <div className="max-h-[420px] overflow-auto">
                  <table className="w-full text-sm">
                    <thead className="sticky top-0 bg-background">
                      <tr className="border-b border-border text-left">
                        <Th>#</Th>
                        <Th>x (mm)</Th>
                        <Th>y (mm)</Th>
                        <Th>Focus (µm)</Th>
                        <Th>h_f used (nm)</Th>
                        <Th>R_local (m)</Th>
                        <Th>σ_local (MPa)</Th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.local.map((p, i) => (
                        <tr
                          key={i}
                          className={`border-b border-border/50 ${i === result.centerIdx ? "bg-primary/5" : ""}`}
                        >
                          <Td>{i}</Td>
                          <Td>{p.x.toFixed(3)}</Td>
                          <Td>{p.y.toFixed(3)}</Td>
                          <Td>{p.z.toFixed(3)}</Td>
                          <Td>{p.hf_used_nm.toFixed(2)}</Td>
                          <Td>{fmtRadius(p.R_local_m)}</Td>
                          <Td className="font-medium">{p.sigma_MPa.toFixed(1)}</Td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          )}
        </section>
      </main>
    </div>
  );
}

function signedFixed(v: number, d: number) {
  return (v >= 0 ? "+" : "") + v.toFixed(d);
}

function fmtStress(mpa: number): string {
  const s = mpa >= 0 ? "+" : "";
  if (Math.abs(mpa) >= 1000) return `${s}${(mpa / 1000).toFixed(3)} GPa`;
  return `${s}${mpa.toFixed(2)} MPa`;
}

function fmtRadius(m: number): string {
  if (!Number.isFinite(m)) return "∞";
  if (Math.abs(m) >= 1000) return `${signedFixed(m / 1000, 2)}k`;
  if (Math.abs(m) >= 10) return signedFixed(m, 1);
  return signedFixed(m, 2);
}

function exportPointsCsv(
  points: {
    x: number;
    y: number;
    z: number;
    hf_used_nm: number;
    R_local_m: number;
    sigma_MPa: number;
  }[],
  baseName: string,
) {
  const header = [
    "index",
    "x_mm",
    "y_mm",
    "focus_um",
    "hf_used_nm",
    "R_local_m",
    "sigma_local_MPa",
  ];
  const rows = points.map((p, i) =>
    [
      i,
      p.x.toFixed(4),
      p.y.toFixed(4),
      p.z.toFixed(4),
      p.hf_used_nm.toFixed(3),
      Number.isFinite(p.R_local_m) ? p.R_local_m.toFixed(4) : "Infinity",
      p.sigma_MPa.toFixed(3),
    ].join(","),
  );
  const csv = [header.join(","), ...rows].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const clean = baseName.replace(/\.(fimap|csv|txt)$/i, "");
  a.href = url;
  a.download = `${clean || "stressmap"}_points.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function Card({ title, action, children }: { title: string; action?: React.ReactNode; children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-border bg-card p-4 text-card-foreground">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold tracking-tight">{title}</h2>
        {action}
      </div>
      <div className="space-y-3">{children}</div>
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-medium text-muted-foreground">{label}</span>
      {children}
    </label>
  );
}

function NumInput({
  value,
  onChange,
  step,
  disabled,
}: {
  value: number;
  onChange: (v: number) => void;
  step?: number;
  disabled?: boolean;
}) {
  return (
    <input
      type="number"
      value={Number.isFinite(value) ? value : ""}
      step={step ?? "any"}
      disabled={disabled}
      onChange={(e) => onChange(Number(e.target.value))}
      className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm disabled:opacity-60"
    />
  );
}

function Th({ children }: { children: React.ReactNode }) {
  return <th className="px-2 py-1.5 text-xs font-semibold text-muted-foreground">{children}</th>;
}
function Td({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <td className={`px-2 py-1 tabular-nums ${className}`}>{children}</td>;
}

function SummaryRow({
  label,
  value,
  unit,
  emphasize,
  warn,
  sub,
}: {
  label: string;
  value: string;
  unit: string;
  emphasize?: boolean;
  warn?: boolean;
  sub?: string;
}) {
  const bg = warn ? "bg-destructive/10" : emphasize ? "bg-primary/5" : "";
  const valColor = warn ? "text-destructive" : "";
  return (
    <tr className={`border-b border-border/50 ${bg}`}>
      <td className="px-2 py-1.5 text-sm">
        <div className={`${emphasize ? "font-semibold" : ""} ${warn ? "text-destructive" : ""}`}>
          {label}
        </div>
        {sub && (
          <div className={`text-xs ${warn ? "text-destructive/80" : "text-muted-foreground"}`}>
            {sub}
          </div>
        )}
      </td>
      <td className={`px-2 py-1.5 text-right font-medium tabular-nums ${valColor}`}>{value}</td>
      <td className={`px-2 py-1.5 text-xs ${warn ? "text-destructive/80" : "text-muted-foreground"}`}>{unit}</td>
    </tr>
  );
}


// Jet-like colormap: blue → cyan → green → yellow → red → white
function jet(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  // stops
  const stops: [number, [number, number, number]][] = [
    [0.0, [0, 0, 128]],
    [0.15, [0, 60, 220]],
    [0.3, [0, 180, 220]],
    [0.5, [60, 200, 90]],
    [0.65, [230, 220, 60]],
    [0.8, [230, 90, 40]],
    [0.95, [180, 20, 20]],
    [1.0, [255, 240, 240]],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [ta, ca] = stops[i];
    const [tb, cb] = stops[i + 1];
    if (x >= ta && x <= tb) {
      const u = (x - ta) / (tb - ta || 1);
      return [
        Math.round(ca[0] + (cb[0] - ca[0]) * u),
        Math.round(ca[1] + (cb[1] - ca[1]) * u),
        Math.round(ca[2] + (cb[2] - ca[2]) * u),
      ];
    }
  }
  return [255, 255, 255];
}

function HeatMap({
  points,
  unit,
  decimals = 0,
  fileLabel = "map",
  waferWidth,
}: {
  points: { x: number; y: number; value: number }[];
  unit: string;
  decimals?: number;
  fileLabel?: string;
  /** Wafer diameter in mm; when known the map spans the full wafer. */
  waferWidth?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [copied, setCopied] = useState(false);
  const [showPoints, setShowPoints] = useState(true);
  const size = 480;

  const { xmin, xmax, ymin, ymax, smin, smax, cxData, cyData, wr } = useMemo(() => {
    if (points.length === 0) {
      return { xmin: 0, xmax: 0, ymin: 0, ymax: 0, smin: 0, smax: 0, cxData: 0, cyData: 0, wr: 1 };
    }
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    const vs = points.map((p) => p.value);
    const xmin = Math.min(...xs);
    const xmax = Math.max(...xs);
    const ymin = Math.min(...ys);
    const ymax = Math.max(...ys);
    const cxData = (xmin + xmax) / 2;
    const cyData = (ymin + ymax) / 2;
    // Map radius: the true wafer radius when the file declares "Wafer Width (mm)",
    // otherwise the farthest measured site from the data centre.
    const wr =
      (waferWidth && waferWidth > 0
        ? waferWidth / 2
        : Math.max(...points.map((p) => Math.hypot(p.x - cxData, p.y - cyData)))) || 1;
    return {
      xmin,
      xmax,
      ymin,
      ymax,
      smin: Math.min(...vs),
      smax: Math.max(...vs),
      cxData,
      cyData,
      wr,
    };
  }, [points, waferWidth]);

  /**
   * Typical site-to-site spacing (median nearest-neighbour distance). Sets the
   * width of the smoothing kernel so the interpolation blends over roughly one
   * inter-point distance instead of collapsing onto each measured site.
   */
  const spacing = useMemo(() => {
    if (points.length < 2) return 1;
    const nn: number[] = [];
    for (let i = 0; i < points.length; i++) {
      let best = Infinity;
      for (let j = 0; j < points.length; j++) {
        if (i === j) continue;
        const d2 = (points[i].x - points[j].x) ** 2 + (points[i].y - points[j].y) ** 2;
        if (d2 < best) best = d2;
      }
      if (Number.isFinite(best)) nn.push(Math.sqrt(best));
    }
    if (nn.length === 0) return 1;
    nn.sort((a, b) => a - b);
    return nn[Math.floor(nn.length / 2)] || 1;
  }, [points]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || points.length === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const N = size;
    canvas.width = N;
    canvas.height = N;
    const img = ctx.createImageData(N, N);
    const srange = smax - smin || 1;
    const pad = 8;
    const rpx = N / 2 - pad;

    // Moving least-squares: at every pixel fit a LOCAL PLANE
    //   v ≈ c0 + c1·dx + c2·dy
    // to the measured sites, weighted by a Gaussian kernel of width sigma.
    // A plane fit (instead of inverse-distance averaging) makes the value vary
    // linearly between neighbouring sites, which removes the abrupt colour
    // steps that appear with sparse 41-point reflectometry maps.
    const sigma = spacing * 0.85;
    const twoSigma2 = 2 * sigma * sigma;

    for (let py = 0; py < N; py++) {
      for (let px = 0; px < N; px++) {
        const dx = px - N / 2;
        const dy = py - N / 2;
        const rp = Math.hypot(dx, dy);
        const idx = (py * N + px) * 4;
        if (rp > rpx) {
          img.data[idx] = 255;
          img.data[idx + 1] = 255;
          img.data[idx + 2] = 255;
          img.data[idx + 3] = 0;
          continue;
        }
        const xData = cxData + (dx / rpx) * wr;
        const yData = cyData - (dy / rpx) * wr;

        // Weighted normal equations for [1, dx, dy] (symmetric 3×3 system).
        let m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0;
        let b0 = 0, b1 = 0, b2 = 0;
        let wsum = 0;
        let vsum = 0;
        for (let k = 0; k < points.length; k++) {
          const p = points[k];
          const ex = p.x - xData;
          const ey = p.y - yData;
          const d2 = ex * ex + ey * ey;
          const w = Math.exp(-d2 / twoSigma2) + 1e-9 / (1 + d2);
          wsum += w;
          vsum += w * p.value;
          m00 += w;
          m01 += w * ex;
          m02 += w * ey;
          m11 += w * ex * ex;
          m12 += w * ex * ey;
          m22 += w * ey * ey;
          b0 += w * p.value;
          b1 += w * ex * p.value;
          b2 += w * ey * p.value;
        }

        // Solve the 3×3 system by Cramer's rule; c0 is the value at the pixel
        // (the local coordinates are centred on the pixel, so dx = dy = 0).
        const det =
          m00 * (m11 * m22 - m12 * m12) -
          m01 * (m01 * m22 - m12 * m02) +
          m02 * (m01 * m12 - m11 * m02);
        let s: number;
        if (Math.abs(det) > 1e-12) {
          const c0 =
            b0 * (m11 * m22 - m12 * m12) -
            m01 * (b1 * m22 - m12 * b2) +
            m02 * (b1 * m12 - m11 * b2);
          s = c0 / det;
        } else {
          s = vsum / (wsum || 1);
        }
        // Keep the extrapolated plane inside the measured value range.
        if (s < smin) s = smin;
        else if (s > smax) s = smax;

        const t = (s - smin) / srange;
        const [r, g, b] = jet(t);
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = b;
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    ctx.beginPath();
    ctx.arc(N / 2, N / 2, rpx, 0, Math.PI * 2);
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Optional overlay: the measured sites themselves, as small black dots with
    // their numeric value printed just above in a small, unobtrusive font.
    if (showPoints) {
      ctx.font = "9px ui-sans-serif, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      for (const p of points) {
        const px = N / 2 + ((p.x - cxData) / wr) * rpx;
        const py = N / 2 - ((p.y - cyData) / wr) * rpx;
        ctx.beginPath();
        ctx.arc(px, py, 1.6, 0, Math.PI * 2);
        ctx.fillStyle = "#000000";
        ctx.fill();
        const label = p.value.toFixed(decimals);
        ctx.lineWidth = 2;
        ctx.strokeStyle = "rgba(255,255,255,0.75)";
        ctx.strokeText(label, px, py - 3);
        ctx.fillText(label, px, py - 3);
      }
      ctx.textAlign = "start";
      ctx.textBaseline = "alphabetic";
    }
  }, [points, cxData, cyData, wr, smin, smax, spacing, showPoints, decimals]);


  async function copyImage() {
    const src = canvasRef.current;
    if (!src) return;
    const N = size;
    const legendW = 110;
    const gap = 12;
    const pad = 16;
    const W = N + gap + legendW + pad * 2;
    const H = N + pad * 2;
    const out = document.createElement("canvas");
    out.width = W;
    out.height = H;
    const c = out.getContext("2d");
    if (!c) return;
    c.fillStyle = "#ffffff";
    c.fillRect(0, 0, W, H);
    c.drawImage(src, pad, pad, N, N);
    const barX = pad + N + gap;
    const barY = pad + 10;
    const barW = 20;
    const barH = N - 20;
    const steps = 128;
    for (let i = 0; i < steps; i++) {
      const t = 1 - i / (steps - 1);
      const [r, g, b] = jet(t);
      c.fillStyle = `rgb(${r},${g},${b})`;
      c.fillRect(barX, barY + (i * barH) / steps, barW, barH / steps + 1);
    }
    c.strokeStyle = "#334155";
    c.lineWidth = 1;
    c.strokeRect(barX, barY, barW, barH);
    c.fillStyle = "#0f172a";
    c.font = "12px ui-sans-serif, system-ui, sans-serif";
    c.textBaseline = "middle";
    const ticks = 5;
    for (let i = 0; i < ticks; i++) {
      const v = smin + ((smax - smin) * i) / (ticks - 1);
      const y = barY + barH - (i * barH) / (ticks - 1);
      c.beginPath();
      c.moveTo(barX + barW, y);
      c.lineTo(barX + barW + 4, y);
      c.stroke();
      c.fillText(`${v.toFixed(decimals)} ${unit}`, barX + barW + 8, y);
    }
    await new Promise<void>((resolve) => {
      out.toBlob(async (blob) => {
        if (!blob) return resolve();
        try {
          await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        } catch {
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `${fileLabel}.png`;
          document.body.appendChild(a);
          a.click();
          document.body.removeChild(a);
          URL.revokeObjectURL(url);
        }
        resolve();
      }, "image/png");
    });
  }

  if (points.length === 0) {
    return (
      <div className="rounded-md border border-dashed border-border p-6 text-center text-sm text-muted-foreground">
        No thickness data available in the uploaded file.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-3">
        <label className="inline-flex items-center gap-2 text-xs text-muted-foreground">
          <input
            type="checkbox"
            checked={showPoints}
            onChange={(e) => setShowPoints(e.target.checked)}
            className="h-3.5 w-3.5 accent-primary"
          />
          Show data points and values
        </label>
        <button
          type="button"
          onClick={copyImage}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-background px-2.5 py-1.5 text-xs font-medium hover:bg-accent transition-colors"
        >
          {copied ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
          {copied ? "Copied" : "Copy image"}
        </button>
      </div>

      <div className="flex flex-col gap-3 md:flex-row md:items-center">
        <div className="relative" style={{ width: size, height: size }}>
          <canvas ref={canvasRef} className="rounded-md" style={{ width: size, height: size }} />
        </div>
        <ColorLegend min={smin} max={smax} unit={unit} decimals={decimals} />
        <div className="text-xs text-muted-foreground">
          {waferWidth && waferWidth > 0 ? (
            <div>Wafer diameter: {waferWidth.toFixed(0)} mm</div>
          ) : (
            <>
              <div>x range: {xmin.toFixed(1)} … {xmax.toFixed(1)} mm</div>
              <div>y range: {ymin.toFixed(1)} … {ymax.toFixed(1)} mm</div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function ColorLegend({
  min,
  max,
  unit,
  decimals = 0,
}: {
  min: number;
  max: number;
  unit: string;
  decimals?: number;
}) {
  const steps = 40;
  const arr = Array.from({ length: steps }, (_, i) => i / (steps - 1));
  const ticks = 5;
  return (
    <div className="flex items-stretch gap-2">
      <div className="flex w-6 flex-col-reverse overflow-hidden rounded" style={{ height: 320 }}>
        {arr.map((t, i) => {
          const [r, g, b] = jet(t);
          return <div key={i} className="flex-1" style={{ background: `rgb(${r},${g},${b})` }} />;
        })}
      </div>
      <div className="flex flex-col-reverse justify-between text-xs text-muted-foreground" style={{ height: 320 }}>
        {Array.from({ length: ticks }, (_, i) => {
          const v = min + ((max - min) * i) / (ticks - 1);
          return <span key={i}>{v.toFixed(decimals)} {unit}</span>;
        })}
      </div>
    </div>
  );
}

function Mesh3D({
  points,
  fit,
  values,
  valueUnit,
  prePoints,
  preFit,
}: {
  points: { x: number; y: number; z: number }[]; // z in mm (substrate height)
  fit: SphereFit;
  values: number[];
  valueUnit: string;
  prePoints?: { x: number; y: number; z: number }[];
  preFit?: SphereFit | null;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [yaw, setYaw] = useState(0.6);
  const [pitch, setPitch] = useState(0.45);
  const [view, setView] = useState<"post" | "pre" | "diff">("post");
  const hasPre = !!(prePoints && prePoints.length && preFit);

  // Point-by-point height difference (post − pre) with its own biquadratic fit.
  const diff = useMemo(() => {
    if (!hasPre) return null;
    const pre = prePoints!;
    const out: { x: number; y: number; z: number }[] = [];
    for (const p of points) {
      let bestD = Infinity;
      let bestZ = NaN;
      for (const q of pre) {
        const d = (p.x - q.x) ** 2 + (p.y - q.y) ** 2;
        if (d < bestD) {
          bestD = d;
          bestZ = q.z;
        }
      }
      if (Math.sqrt(bestD) <= 1 && Number.isFinite(bestZ)) out.push({ x: p.x, y: p.y, z: p.z - bestZ });
    }
    if (out.length < 6) return null;
    try {
      return { pts: out, fit: fitSphere(out) };
    } catch {
      return null;
    }
  }, [points, prePoints, hasPre]);

  const hasDiff = !!diff;
  const effView = view === "diff" && !hasDiff ? "post" : view === "pre" && !hasPre ? "post" : view;
  const activePoints = effView === "pre" ? prePoints! : effView === "diff" ? diff!.pts : points;
  const activeFit = effView === "pre" ? (preFit as SphereFit) : effView === "diff" ? diff!.fit : fit;
  const activeValues =
    effView === "pre"
      ? activePoints.map((p) => p.z)
      : effView === "diff"
        ? activePoints.map((p) => p.z * 1000)
        : values;
  const activeUnit = effView === "pre" ? "mm (height)" : effView === "diff" ? "µm (Δheight)" : valueUnit;
  const dragRef = useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);
  const W = 520;
  const H = 420;

  const data = useMemo(() => {
    if (activePoints.length === 0) return null;
    const xs = activePoints.map((p) => p.x);
    const ys = activePoints.map((p) => p.y);
    const cxD = (Math.min(...xs) + Math.max(...xs)) / 2;
    const cyD = (Math.min(...ys) + Math.max(...ys)) / 2;
    const rw = Math.max(...activePoints.map((p) => Math.hypot(p.x - cxD, p.y - cyD))) || 1;

    const N = 28;
    type V = { x: number; y: number; z: number };
    const grid: (V | null)[][] = [];
    // Evaluate biquadratic fit: z = z0 + px*dx + py*dy + a3*dx^2 + a4*dy^2 + a5*dx*dy
    const evalFit = (x: number, y: number) => {
      const dx = x - activeFit.mx;
      const dy = y - activeFit.my;
      return (
        activeFit.z0 +
        activeFit.px * dx +
        activeFit.py * dy +
        activeFit.a3 * dx * dx +
        activeFit.a4 * dy * dy +
        activeFit.a5 * dx * dy
      );
    };
    for (let i = 0; i <= N; i++) {
      const row: (V | null)[] = [];
      for (let j = 0; j <= N; j++) {
        const x = cxD + ((i / N) * 2 - 1) * rw;
        const y = cyD + ((j / N) * 2 - 1) * rw;
        const inDisc = Math.hypot(x - cxD, y - cyD) <= rw + 1e-9;
        if (!inDisc) row.push(null);
        else row.push({ x, y, z: evalFit(x, y) });
      }
      grid.push(row);
    }

    const allZ: number[] = activePoints.map((p) => p.z);
    for (const row of grid) for (const v of row) if (v) allZ.push(v.z);
    const zmin = Math.min(...allZ);
    const zmax = Math.max(...allZ);
    const zh = Math.max(1e-9, (zmax - zmin) / 2);
    const zcen = (zmin + zmax) / 2;

    const norm = (v: V) => ({
      x: (v.x - cxD) / rw,
      y: (v.y - cyD) / rw,
      z: ((v.z - zcen) / zh) * 0.55,
    });

    const nPoints = activePoints.map((p) => norm(p));
    const nGrid = grid.map((row) => row.map((v) => (v ? norm(v) : null)));

    const finiteVals = activeValues.filter((v) => Number.isFinite(v));
    const vmin = finiteVals.length ? Math.min(...finiteVals) : 0;
    const vmax = finiteVals.length ? Math.max(...finiteVals) : 1;
    const vrange = vmax - vmin || 1;

    return { nPoints, nGrid, N, activeValues, vmin, vmax, vrange, rw, zh };
  }, [activePoints, activeValues, activeFit]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    const project = (v: { x: number; y: number; z: number }) => {
      const x1 = v.x * cy - v.y * sy;
      const y1 = v.x * sy + v.y * cy;
      const z1 = v.z;
      const y2 = y1 * cp - z1 * sp;
      const z2 = y1 * sp + z1 * cp;
      return { x: x1, y: y2, depth: z2 };
    };
    const scale = Math.min(W, H) * 0.38;
    const ox = W / 2;
    const oy = H / 2 + 20;
    const to2d = (p: { x: number; y: number }) => ({ px: ox + p.x * scale, py: oy - p.y * scale });

    // Ground axes
    const axes: [[number, number, number], [number, number, number]][] = [
      [[-1.1, 0, 0], [1.1, 0, 0]],
      [[0, -1.1, 0], [0, 1.1, 0]],
    ];
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#94a3b8";
    ctx.setLineDash([4, 4]);
    for (const [a, b] of axes) {
      const A = to2d(project({ x: a[0], y: a[1], z: a[2] }));
      const B = to2d(project({ x: b[0], y: b[1], z: b[2] }));
      ctx.beginPath();
      ctx.moveTo(A.px, A.py);
      ctx.lineTo(B.px, B.py);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Sphere calotte triangles (painter's algorithm)
    type Tri = { pts: { px: number; py: number }[]; depth: number };
    const tris: Tri[] = [];
    const g = data.nGrid;
    for (let i = 0; i < data.N; i++) {
      for (let j = 0; j < data.N; j++) {
        const v00 = g[i][j];
        const v10 = g[i + 1][j];
        const v01 = g[i][j + 1];
        const v11 = g[i + 1][j + 1];
        if (!v00 || !v10 || !v01 || !v11) continue;
        const q = [v00, v10, v11, v01].map(project);
        const t1 = [q[0], q[1], q[2]];
        const t2 = [q[0], q[2], q[3]];
        for (const t of [t1, t2]) {
          const d = (t[0].depth + t[1].depth + t[2].depth) / 3;
          tris.push({ pts: t.map(to2d), depth: d });
        }
      }
    }
    tris.sort((a, b) => b.depth - a.depth);

    for (const t of tris) {
      ctx.beginPath();
      ctx.moveTo(t.pts[0].px, t.pts[0].py);
      ctx.lineTo(t.pts[1].px, t.pts[1].py);
      ctx.lineTo(t.pts[2].px, t.pts[2].py);
      ctx.closePath();
      ctx.fillStyle = "rgba(59, 130, 246, 0.14)";
      ctx.fill();
      ctx.strokeStyle = "rgba(59, 130, 246, 0.55)";
      ctx.lineWidth = 0.6;
      ctx.stroke();
    }

    // Data points sorted by depth
    const projPts = data.nPoints
      .map((p, i) => ({ p: project(p), i }))
      .sort((a, b) => b.p.depth - a.p.depth);
    for (const { p, i } of projPts) {
      const s = to2d(p);
      const v = data.activeValues[i];
      let color = "#334155";
      if (Number.isFinite(v)) {
        const t = (v - data.vmin) / data.vrange;
        const [r, gg, b] = jet(t);
        color = `rgb(${r},${gg},${b})`;
      }
      ctx.beginPath();
      ctx.arc(s.px, s.py, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 0.6;
      ctx.stroke();
    }

    ctx.fillStyle = "#64748b";
    ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText(
      `${effView === "pre" ? "Pre" : effView === "diff" ? "Diff" : "Post"}: R = ${fmtRadius(activeFit.signedR / 1000)} m · RMS ${(activeFit.rms * 1000).toFixed(3)} µm`,
      10,
      16,
    );
    ctx.fillText(`z exaggeration ≈ ${((data.rw / data.zh) * 0.55).toFixed(0)}×`, 10, 32);
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("drag to rotate · points colored by " + activeUnit, 10, H - 10);
  }, [data, yaw, pitch, activeFit, activeUnit, effView]);

  function onMouseDown(e: React.MouseEvent) {
    dragRef.current = { x: e.clientX, y: e.clientY, yaw, pitch };
  }
  function onMouseMove(e: React.MouseEvent) {
    const d = dragRef.current;
    if (!d) return;
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    setYaw(d.yaw + dx * 0.01);
    setPitch(Math.max(-1.4, Math.min(1.4, d.pitch + dy * 0.01)));
  }
  function onMouseUp() {
    dragRef.current = null;
  }

  if (!data) {
    return (
      <div className="rounded-md border border-dashed border-border p-6 text-center text-sm text-muted-foreground">
        No data.
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2">
      {hasPre && (
        <div className="inline-flex rounded-md border border-border p-0.5 text-xs w-fit">
          {([
            { key: "post" as const, label: "Post", enabled: true },
            { key: "pre" as const, label: "Pre", enabled: true },
            { key: "diff" as const, label: "Diff", enabled: hasDiff },
          ]).map((b) => (
            <button
              key={b.key}
              type="button"
              disabled={!b.enabled}
              title={b.enabled ? undefined : "No matching pre/post sites for a difference map"}
              onClick={() => setView(b.key)}
              className={`px-2.5 py-1 rounded-sm transition ${effView === b.key ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:bg-accent"} ${b.enabled ? "" : "opacity-50 cursor-not-allowed"}`}
            >
              {b.label}
            </button>
          ))}
        </div>
      )}
      <canvas
        ref={canvasRef}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onMouseLeave={onMouseUp}
        className="rounded-md border border-border bg-background cursor-grab active:cursor-grabbing"
        style={{ width: W, height: H, touchAction: "none" }}
      />
      <div className="flex flex-wrap items-center gap-4 text-xs text-muted-foreground">

        <label className="flex items-center gap-2">
          <span>Yaw</span>
          <input
            type="range"
            min={-Math.PI}
            max={Math.PI}
            step={0.01}
            value={yaw}
            onChange={(e) => setYaw(Number(e.target.value))}
          />
        </label>
        <label className="flex items-center gap-2">
          <span>Pitch</span>
          <input
            type="range"
            min={-1.4}
            max={1.4}
            step={0.01}
            value={pitch}
            onChange={(e) => setPitch(Number(e.target.value))}
          />
        </label>
        <button
          type="button"
          onClick={() => {
            setYaw(0.6);
            setPitch(0.45);
          }}
          className="rounded-md border border-border px-2 py-1 hover:bg-accent"
        >
          Reset view
        </button>
      </div>
    </div>
  );
}

