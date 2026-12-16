const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/tsohail/.claude/skills/synced/1ee3144d-0395-40b6-b300-e238c9329fa7_20a6ce57-d29e-4362-b538-da9799d397b5/pptx/scripts/apply_theme.js");
const D = "/tmp/claude-17351/s/859822262002/scratchpad/deck", F = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/figures/ensemble", H = "/tmp/claude-17351/s/859822262002/scratchpad/hogg_pdf";
const THEME = { name: "Southern Ocean", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2430", lt1: "FFFFFF", dk2: "0B2545", lt2: "EEF3F8", accent1: "13315C", accent2: "E0A100",
            accent3: "8DA9C4", accent4: "5B2A86", accent5: "2E6F95", accent6: "C0504D", hlink: "2E6F95", folHlink: "5B2A86" } };
const pres = new pptxgen(); pres.layout = "LAYOUT_WIDE"; pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Hogg et al. (2022) replication";
const C = pres.SchemeColor;
pres.defineSlideMaster({ title: "TITLE", background: { color: C.text2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 11.7, h: 1.6, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.05, w: 11.7, h: 1.4, fontSize: 18, color: C.accent3, align: "left", valign: "top" }, text: "" } } ] });
pres.defineSlideMaster({ title: "FIGURE", background: { color: C.background1 }, slideNumber: { x: 12.2, y: 7.05, fontSize: 10, color: C.accent5 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.9, h: 0.75, fontSize: 28, bold: true, color: C.text2, align: "left", valign: "middle" }, text: "" } } ] });

function fit(path, pw, ph, box) { const s = Math.min(box.w / pw, box.h / ph); const w = pw * s, h = ph * s;
  return { path, x: box.x + (box.w - w) / 2, y: box.y + (box.h - h) / 2, w, h }; }
const BOX = { x: 0.5, y: 1.2, w: 12.33, h: 5.55 };
function figSlide(title, tag, img, pw, ph, caption, notes, section) {
  const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addText(tag, { x: 10.6, y: 0.42, w: 2.2, h: 0.5, shape: pres.ShapeType.roundRect, rectRadius: 0.12, fill: { color: tag.startsWith("Hogg") ? C.accent2 : C.accent5 },
    color: C.background1, fontSize: 14, bold: true, align: "center", valign: "middle", isTextBox: true, objectName: "source tag" });
  s.addImage({ ...fit(img, pw, ph, BOX), altText: title + " (" + tag + ")", objectName: "figure" });
  s.addText(caption, { x: 0.5, y: 6.8, w: 11.8, h: 0.5, fontSize: 11, color: C.accent5, italic: true, isTextBox: true, margin: 0 });
  if (notes) s.addNotes(notes);
}
pres.addSection({ title: "Title" });
let t = pres.addSlide({ masterName: "TITLE", sectionTitle: "Title" });
t.addText("Replicating Hogg et al. (2022)", { placeholder: "title" });
t.addText("Forced vs intrinsic Southern Ocean eddy kinetic energy in our 1/6° IAF ensemble (4 members, 1960–1968)", { placeholder: "body" });

const figs = [
 ["Figure 1: EKE snapshot and ensemble-mean EKE", H + "/../deck/hogg_fig1.png", 1511, 801, F + "/hogg2022_fig1_matched_modelvel_ryfdriftmean.png", 1511, 801,
  "Hogg et al.: 1/4° OCCIPUT, 50 members, EKE from 5-day SSH (geostrophic)", "Ours: 1/6° IAF, 4 members, model surface velocities; u' relative to the RYF climatology and drift; same colour map and layout as Hogg",
  "Mean EKE over 40-60° S: 0.0159 m²/s² (model velocities), 0.0127 (SSH version: hogg2022_fig1_copy_ryfdriftmean.png)."],
 ["Figure 2: EKE anomaly and its lag correlation with wind", H + "/hogg2022_fig2_original.png", 1530, 640, F + "/hogg2022_fig2_copy_modelvel.png", 1820, 728,
  "Hogg et al.: 40–60° S, deseasonalised, 4-month rolling mean, 1980–2015", "Ours: same averaging, 1960–1968 with model surface velocities; wind stress from JRA55-do",
  "SSH-based version: hogg2022_fig2_copy.png. Our R_i is 0.48 (Hogg 0.82) because all members share a downward EKE drift during the spin-up; 0.65/0.57 after detrending."],
 ["Figure 6: fraction of intrinsic variance R_i", H + "/hogg2022_fig6.png", 1560, 905, F + "/hogg2022_fig6_level_0000m_modelvel_ryfdriftmean.png", 1800, 950,
  "Hogg et al.: 4°×4° boxes, 12-month rolling mean, 50 members", "Ours: 4°×4° boxes, 365-day rolling mean of 5-day EKE, 4 members, no small-ensemble correction; median R_i over 40–60° S = 0.72",
  "No ε²/N correction: with 4 members about 80% of σ_F² is leftover member noise (σ_I²/4), so R_i is biased low; the median was 0.87 with the correction. SSH version: hogg2022_fig6_copy_ryfdriftmean.png (median 0.74)."],
];
for (const [title, hi, hw, hh, oi, ow, oh, hc, oc, note] of figs) {
  const sec = title.split(":")[0]; pres.addSection({ title: sec });
  figSlide(title, "Hogg et al. 2022", hi, hw, hh, hc, "Screenshot from Hogg et al. (2022), JGR Oceans, doi:10.1029/2022JC018440.", sec);
  figSlide(title, "Our ensemble", oi, ow, oh, oc, note, sec);
}

pres.addSection({ title: "Ocean heat content" });
figSlide("Global OHC: RYF control and the IAF members", "Our ensemble", F + "/ohc_control_members_branch.png", 1800, 1200,
  "Each member starts on the control day its seed was taken (17–26 Mar or 19–28 Sep of year 89); all 20 sit ~40–70 ZJ below the control within a few years",
  "OHC = rho0 cp ∫T dV from the 5-day global integrals, relative to the control's first saved record (year 1.1). Control on Spartan ends at model year 95.3. m01/m02/m11/m12 have reached Nov 1970; Gadi members to 1963–64 as of 15 Dec. Script: claude-notes/scripts/ohc_control_members_branch.jl", "Ocean heat content");

pres.addSection({ title: "De-drifting" });
figSlide("De-drifting surface speed against the RYF control", "Our ensemble", F + "/speed_ryf_detrend_series.png", 1920, 1380,
  "Area-mean surface speed south of 28° S: (a) RYF control, its drift line and the members; (b) RYF tiled climatology; (c) members minus RYF climatology and drift",
  "RYF drift is tiny (-0.7% per decade). After de-drifting, members sit ~0.002 m/s (1.6%) below the RYF climatology: a shared, forced IAF-minus-RYF offset that stays in u_m. Climatology from the 10 RYF files year_0078-0087 (model years ~85-95). Script: claude-notes/scripts/speed_ryf_detrend_series.jl", "De-drifting");

// equations
pres.addSection({ title: "Definitions" });
const k = 1 / 400; // inches per rendered pixel
function eq(slide, name, pw, ph, x, y, cx, scale) { const f = k * (scale || 1), w = pw * f, h = ph * f; slide.addImage({ path: D + "/" + name + ".png", x: cx ? x - w / 2 : x, y, w, h, altText: name, objectName: name }); return h; }
function label(slide, text, x, y, w, opts) { slide.addText(text, { x, y, w, h: 0.35, fontSize: 14, color: C.accent5, isTextBox: true, margin: 0, ...(opts || {}) }); }
const s = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Definitions" });
s.addText("Eddy velocity: de-drifted against the RYF control", { placeholder: "title" });
s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 1.2, w: 12.1, h: 2.55, rectRadius: 0.15, fill: { color: C.background2 }, line: { type: "none" }, objectName: "step 1 card" });
s.addText("1  Remove the RYF control's normal year and its drift", { x: 0.9, y: 1.32, w: 11.5, h: 0.4, fontSize: 18, bold: true, color: C.accent1, isTextBox: true, margin: 0 });
eq(s, "eq_um", 2232, 228, 0.95, 1.8, false, 0.9); eq(s, "eq_vm", 2206, 228, 0.95, 2.35, false, 0.9);
s.addText("u: member m's 5-day surface velocity. ū^RYF(d): the control's 5-day climatology for day of year d (control years 85–95), repeated every year. b^RYF: the control's own linear drift at each point, fitted over the same years; τ_m(t): where the member's record sits on the control timeline (seed day + time since its start).",
  { x: 0.9, y: 2.9, w: 11.6, h: 0.75, fontSize: 12, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 3.95, w: 5.9, h: 2.3, rectRadius: 0.15, fill: { color: C.background2 }, line: { type: "none" }, objectName: "step 2 card" });
s.addText("2  Eddy part: minus the member's own time mean", { x: 0.9, y: 4.07, w: 5.5, h: 0.4, fontSize: 16, bold: true, color: C.accent1, isTextBox: true, margin: 0 });
eq(s, "eq_up2", 1108, 226, 0.95, 4.6); eq(s, "eq_vp2", 1080, 226, 0.95, 5.3);
s.addShape(pres.ShapeType.roundRect, { x: 6.8, y: 3.95, w: 5.9, h: 2.3, rectRadius: 0.15, fill: { color: C.background2 }, line: { type: "none" }, objectName: "step 3 card" });
s.addText("3  Eddy kinetic energy", { x: 7.1, y: 4.07, w: 5.5, h: 0.4, fontSize: 16, bold: true, color: C.accent1, isTextBox: true, margin: 0 });
eq(s, "eq_eke", 1166, 332, 9.75, 4.75, true);
s.addText("⟨·⟩_t: mean over the member's whole record (1960–68). After step 1, u_m = forced + intrinsic signal without model drift. Hogg et al. instead removed each member's own LOWESS drift.",
  { x: 0.6, y: 6.4, w: 12.1, h: 0.55, fontSize: 12, italic: true, color: C.accent5, isTextBox: true, margin: 0 });
s.addNotes("Same steps for SSH-based EKE, with η in place of u and v, then u' = -(g/f) ∂η'/∂y and v' = (g/f) ∂η'/∂x. Code: claude-notes/scripts/ryf_clim.jl (EDDY=ryfdrift_mean).");

const e = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Definitions" });
e.addText("From EKE to the forced and intrinsic maps (Fig 6)", { placeholder: "title" });
const cards = [
  ["1  A 365-day rolling mean of the 5-day EKE", "eq_roll", 2292, 414, "73 five-day records, centred; the one-year window also removes the seasonal cycle of E."],
  ["2  Forced variance: the ensemble mean through time", "eq_sF", 1362, 422, "Variance over time (n − 1) of the ensemble-mean EKE."],
  ["3  Intrinsic variance: the spread between members", "eq_sI", 1076, 266, "Variance across the N members (n − 1) in each 365-day window, averaged over time."],
  ["4  Intrinsic fraction", "eq_Ri", 730, 404, "1 = all chaotic, 0 = all forced. No ε²/N correction (biased low with 4 members)."] ];
cards.forEach(([head, img, pw, ph, txt], q) => {
  const x = q % 2 ? 6.8 : 0.6, y = q < 2 ? 1.2 : 3.55;
  e.addShape(pres.ShapeType.roundRect, { x, y, w: 5.9, h: 2.15, rectRadius: 0.15, fill: { color: C.background2 }, line: { type: "none" }, objectName: "card " + (q + 1) });
  e.addText(head, { x: x + 0.25, y: y + 0.12, w: 5.4, h: 0.4, fontSize: 15, bold: true, color: C.accent1, isTextBox: true, margin: 0 });
  eq(e, img, pw, ph, x + 2.95, y + 0.55, true, pw > 2000 ? 0.62 : 0.8);
  e.addText(txt, { x: x + 0.25, y: y + 1.6, w: 5.4, h: 0.45, fontSize: 12, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
});
e.addText("5  Binning: σ_F, σ_I and R_i are computed at every 1/6° grid point, then averaged over the ocean points in each 4° × 4° box (as Hogg et al.). Binning comes after the statistics, so eddies moving around inside a box still count as intrinsic.",
  { x: 0.6, y: 5.9, w: 12.1, h: 0.75, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
e.addNotes("Fig 2 (circumpolar 40-60° S average) instead averages E over the band first and uses a 4-month rolling mean, so it does need the seasonal cycle of E removed. Code: claude-notes/scripts/hogg_fig6.jl with EDDY=ryfdrift_mean.");

// ---- eddy heat flux definitions ----
const hd = pres.addSlide({ masterName: "FIGURE", sectionTitle: "Definitions" });
hd.addText("Eddy heat flux: temperature treated exactly like velocity", { placeholder: "title" });
hd.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 1.2, w: 12.1, h: 2.0, rectRadius: 0.15, fill: { color: C.background2 }, line: { type: "none" }, objectName: "T card" });
hd.addText("1  Remove the RYF control's normal year and drift from T, then the member's own time mean", { x: 0.9, y: 1.32, w: 11.5, h: 0.4, fontSize: 18, bold: true, color: C.accent1, isTextBox: true, margin: 0 });
eq(hd, "eq_Tm", 3298, 228, 0.95, 1.95, false, 0.9);
hd.addText("Same RYF years (85–95), same 73-slot climatology and same per-point linear drift as for u and v, at every saved depth.", { x: 0.9, y: 2.65, w: 11.5, h: 0.4, fontSize: 12, color: C.text1, isTextBox: true, margin: 0 });
hd.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 3.45, w: 5.9, h: 2.3, rectRadius: 0.15, fill: { color: C.background2 }, line: { type: "none" }, objectName: "flux card" });
hd.addText("2  Multiply at each 5-day record", { x: 0.9, y: 3.57, w: 5.5, h: 0.4, fontSize: 16, bold: true, color: C.accent1, isTextBox: true, margin: 0 });
eq(hd, "eq_ehf", 1234, 226, 0.95, 4.15);
hd.addText("v is averaged onto the cell centre where T sits. Negative = southward. Only covariance between 5-day means is seen.", { x: 0.9, y: 4.85, w: 5.4, h: 0.8, fontSize: 12, color: C.text1, isTextBox: true, margin: 0, valign: "top" });
hd.addShape(pres.ShapeType.roundRect, { x: 6.8, y: 3.45, w: 5.9, h: 2.3, rectRadius: 0.15, fill: { color: C.background2 }, line: { type: "none" }, objectName: "stats card" });
hd.addText("3  Then exactly as for EKE", { x: 7.1, y: 3.57, w: 5.5, h: 0.4, fontSize: 16, bold: true, color: C.accent1, isTextBox: true, margin: 0 });
hd.addText([{ text: "Fig 1: a 5-day snapshot of one member and the time-mean, ensemble-mean F", options: { bullet: true, breakLine: true } },
            { text: "Fig 6: 365-day rolling means, σ_F, σ_I, R_i (n − 1, no ε²/N correction), 4° × 4° boxes", options: { bullet: true, breakLine: true } },
            { text: "Latitude circles: ρ₀c_p ∮ v′T′ dx, in TW per metre of depth", options: { bullet: true } }],
  { x: 7.1, y: 4.1, w: 5.4, h: 1.5, fontSize: 13, color: C.text1, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 4 });
hd.addText("Over the whole record the cross terms ⟨v′⟩T̄ and v̄⟨T′⟩ vanish, so the time-mean F is the complete eddy heat flux.", { x: 0.6, y: 6.0, w: 12.1, h: 0.5, fontSize: 14, color: C.text1, isTextBox: true, margin: 0 });

// ---- one slide per depth ----
const LV = ["0000m", "0030m", "0100m", "0200m", "0500m", "1000m"];
const dn = l => l === "0000m" ? "surface" : l.replace(/^0+/, "").replace("m", " m");
const RIe = { "0000m": 0.72, "0030m": 0.74, "0100m": 0.74, "0200m": 0.74, "0500m": 0.75, "1000m": 0.75 };
const RIh = { "0000m": 0.77, "0030m": 0.78, "0100m": 0.79, "0200m": 0.79, "0500m": 0.80, "1000m": 0.80 };
const MH = { "0000m": -43, "0030m": -32, "0100m": -20, "0200m": -13, "0500m": -6.5, "1000m": -3.1 };
pres.addSection({ title: "EKE Fig 6 by depth" });
for (const l of LV) figSlide("EKE forced vs intrinsic: " + dn(l), "Our ensemble", F + `/hogg2022_fig6_level_${l}_modelvel_ryfdriftmean.png`, 1800, 950,
  `Model velocities at ${dn(l)}; 365-day rolling means; 4° × 4° boxes; median R_i over 40–60° S = ${RIe[l].toFixed(2)}`,
  "Script: claude-notes/scripts/hogg_fig6_levels.jl, EDDY=ryfdrift_mean. RYF climatology and drift at this depth from outputs/_hogg_derived/ryf_clim_" + l + ".jld2.", "EKE Fig 6 by depth");
pres.addSection({ title: "Eddy heat flux Fig 1 by depth" });
for (const l of LV) figSlide("Eddy heat flux: " + dn(l), "Our ensemble", F + `/eddy_heat_flux_fig1_level_${l}_ryfdriftmean.png`, 1250, 680,
  `ρ₀c_p v′T′ at ${dn(l)}: 5-day snapshot (left) and time-mean ensemble mean (right); 40–60° S mean ${MH[l]} kW/m²; blue = southward`,
  "Script: claude-notes/scripts/hogg_eht_maps.jl, EDDY=ryfdrift_mean. Snapshot colour range is 5× the mean panel's.", "Eddy heat flux Fig 1 by depth");
const DIR = { "0000m": "91% south, 0% north, 8% unclear", "0030m": "86% south, 2% north, 13% unclear", "0100m": "71% south, 5% north, 24% unclear",
              "0200m": "51% south, 13% north, 36% unclear", "0500m": "51% south, 16% north, 33% unclear", "1000m": "56% south, 21% north, 23% unclear" };
pres.addSection({ title: "Eddy heat flux Fig 6 by depth" });
for (const l of LV) figSlide("Eddy heat flux forced vs intrinsic: " + dn(l), "Our ensemble", F + `/eddy_heat_flux_fig6_level_${l}_ryfdriftmean.png`, 1620, 765,
  `ρ₀c_p v′T′ at ${dn(l)}; R_i signed by mean flux direction (blue south, red north, grey not significant); 40–60° S: ${DIR[l]}; median |R_i| ${RIh[l].toFixed(2)} (EKE ${RIe[l].toFixed(2)})`,
  "Sign = sign of the box-mean, time-mean, ensemble-mean v′T′; grey where |mean| < 2 standard errors (SE² = σ_F²/years + σ_I²/(N·years), ~7 independent years). Magnitude = R_i, no ε²/N correction. Script: claude-notes/scripts/hogg_eht_maps.jl, EDDY=ryfdrift_mean.", "Eddy heat flux Fig 6 by depth");
pres.addSection({ title: "Eddy heat transport" });
figSlide("Eddy heat transport around latitude circles, by depth", "Our ensemble", F + "/eht_latitude_levels.png", 1560, 910,
  "ρ₀c_p ∮ v′T′ dx, time and ensemble mean: southward at every depth, peaking near 42° S (49° S at 1000 m); 40–60° S mean falls from 1.1 TW/m at the surface to 0.07 TW/m at 1000 m",
  "Ocean points only: north of ~35° S the sum covers the basins, not a closed circle. Script: claude-notes/scripts/eht_latitude_levels.jl", "Eddy heat transport");

figSlide("Does the eddy heat flux follow EKE at each depth?", "Our ensemble", F + "/eke_ehf_depth_correlation.png", 2040, 1250,
  "Box-scale link is weak at every depth (r ≈ 0.1–0.25); around latitude circles the intrinsic link is strong (r ≈ 0.35–0.7); heat flux per unit EKE falls ~3× from the surface to 1000 m",
  "Intrinsic = member minus ensemble mean; forced = ensemble mean minus its time mean; 365-day means; southward flux positive. Panel (d) R_i is computed from box-mean series, so it is lower (0.58-0.64 for EKE) than the Fig 6 maps, where R_i is computed at each grid point and then averaged into boxes. Only ~7 independent years, so band correlations are rough. Script: claude-notes/scripts/eke_ehf_depth_correlation.jl", "Eddy heat transport");

(async () => { const out = D + "/hogg2022_replication.pptx"; await pres.writeFile({ fileName: out }); await applyTheme(out, THEME); console.log("wrote", out); })();
