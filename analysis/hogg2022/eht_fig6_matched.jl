# Eddy heat flux version of Fig 6 on the Hogg et al. (2022) Fig 6 canvas, one figure per depth (2026-12-15):
# (a) R_i signed by the direction of the box-mean, time-mean, ensemble-mean ρ₀c_p v'T' (− = southward; 0 = direction
#     not significant, |mean| < 2 standard errors), on a plain diverging bar from −1 to +1;
# (b) forced and (c) intrinsic amplitude in kW/m². Layout as in the Hogg-matched EKE Fig 6 below:
# same canvas (1560 × 905 px), same circles ((a) 751 px across at (753.5, 414); (b) and (c) 399 px across at (287, 617)
# and (1260, 617), measured from the top-left, drawn on top of (a)), same titles, and the same two vertical colour bars
# at the top right: R_i 0.6–1.0 (cmocean "dense") and amplitude 0–0.010 m²/s² (cmocean "matter").
# Reads the saved maps of hogg_fig6_levels.jl (agreed eddy method, 365-day rolling means, no ε²/N correction) and draws
# one figure per depth. Below 0000m the amplitude colour range shrinks with depth (stated on the colour bar).
# Usage: julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_fig6_matched.jl
using JLD2, CairoMakie, GeoMakie, Statistics
const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
maps, levels = load(joinpath(G, "figures", "ensemble", "eddy_heat_flux_maps_data_ryfdriftmean.jld2"), "res", "levels")
rows = jldopen(fh -> fh["rows"], first(sort(readdir(joinpath(G, "outputs", "_hogg_vel", "IAF_m01"); join = true))))

r_of(φ) = tand((90 + φ) / 2) / tand((90 - 30) / 2)            # 1 at 30° S, 0 at the pole
xy(λ, φ) = (r_of(φ) * sind(λ), r_of(φ) * cosd(λ))
const PAD = 1.01                                               # axis limits just outside the circle, so its outline is not clipped
function polarmap!(ax, F; crange, cmap, lowclip = nothing, highclip = nothing)
    lon = Float64.(c["lon"][:, rows]); lat = Float64.(c["lat"][:, rows])
    lon = vcat(lon, lon[1:1, :]); lat = vcat(lat, lat[1:1, :]); F = vcat(F, F[1:1, :])
    X = r_of.(lat) .* sind.(lon); Y = r_of.(lat) .* cosd.(lon)
    keep = vec(all(lat .< -30.0; dims = 1))                    # rows inside the 30° S edge
    poly!(ax, Circle(Point2f(0, 0), 1f0); color = :gray50)     # land colour underneath (also hides panel (a) under (b), (c))
    surface!(ax, X[:, keep], Y[:, keep], zeros(size(X[:, keep])); color = F[:, keep], shading = NoShading, colormap = cmap,
             colorrange = crange, lowclip = something(lowclip, Makie.automatic), highclip = something(highclip, Makie.automatic), nan_color = :transparent)
    for φ in -80:10:-40; lines!(ax, [Point2f(xy(λ, φ)...) for λ in 0:2:360]; color = (:gray65, 0.9), linewidth = 0.8); end
    for λ in -180:60:120; lines!(ax, [Point2f(xy(λ, φ)...) for φ in -90:1:-30]; color = (:gray65, 0.9), linewidth = 0.8); end
    for ring in GeoMakie.coastlines()
        pts = [Point2f(xy(p[1], p[2])...) for p in GeoMakie.GeometryBasics.coordinates(ring) if p[2] <= -30]
        length(pts) > 1 && lines!(ax, pts; color = :black, linewidth = 0.8)
    end
    lines!(ax, [Point2f(cosd(a), sind(a)) for a in 0:1:360]; color = :black, linewidth = 1.0)
    hidedecorations!(ax); hidespines!(ax); limits!(ax, -PAD, PAD, -PAD, PAD)
end

const W, H = 1560, 905
circle_axis(fig, cx, cy, d) = (h = PAD * d / 2; Axis(fig; bbox = BBox(cx - h, cx + h, H - cy - h, H - cy + h), aspect = DataAspect(), backgroundcolor = :transparent))
nicetop(x) = (p = 10.0^floor(log10(x)); m = x / p; (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p)
dense = :dense; matter = :matter; lowR = Makie.to_colormap(:dense)[1]; topM = Makie.to_colormap(:matter)[end]
for l in levels
    r = maps[l]
    sure = abs.(r.Fb4) .>= 2 .* r.se4
    Rs = ifelse.(isfinite.(r.Ri4), ifelse.(sure, sign.(r.Fb4) .* r.Ri4, 0f0), NaN32)
    σF = r.σF4 ./ 1000; σI = r.σI4 ./ 1000                                   # kW/m²
    top = nicetop(quantile(filter(isfinite, vec(σI)), 0.97))
    fig = Figure(size = (W, H), fontsize = 18, figure_padding = 0)
    ax = circle_axis(fig, 753.5, 414, 751); polarmap!(ax, Rs; crange = (-1.0, 1.0), cmap = :balance)
    ax = circle_axis(fig, 287, 617, 399);   polarmap!(ax, σF; crange = (0, top), cmap = matter, highclip = topM)
    ax = circle_axis(fig, 1260, 617, 399);  polarmap!(ax, σI; crange = (0, top), cmap = matter, highclip = topM)
    depth = l == "0000m" ? "surface" : lstrip(l, '0')
    Label(fig, "(a) Signed fraction of intrinsic variance, R_i, $depth"; bbox = BBox(403, 1103, H - 36, H - 6), fontsize = 20)
    Label(fig, "(b) Forced: σ_F\n(kW/m²)"; bbox = BBox(115, 415, H - 412, H - 362), fontsize = 20)
    Label(fig, "(c) Intrinsic: √ε²\n(kW/m²)"; bbox = BBox(1110, 1410, H - 412, H - 362), fontsize = 20)
    Colorbar(fig; bbox = BBox(1175, 1190, H - 320, H - 57), colormap = :balance, limits = (-1.0, 1.0), ticks = -1:0.25:1,
             tickformat = v -> [string(round(x; digits = 2)) for x in v], ticklabelsize = 16)
    Colorbar(fig; bbox = BBox(1330, 1345, H - 320, H - 57), colormap = matter, limits = (0, top), highclip = topM, ticks = range(top / 5, top; length = 5),
             tickformat = v -> [abs(x) >= 10 ? string(round(Int, x)) : string(round(x; sigdigits = 3)) for x in v], ticklabelsize = 16)
    Label(fig, "Eddy heat flux ρ₀c_p v'T' at $depth (v', T' relative to the RYF climatology and drift, then the time mean); 365-day rolling means; 4° × 4° boxes; 4 members, 1960–1968; no ε²/N correction. " *
          "(a) R_i × sign of the mean flux: − southward, + northward, 0 where the direction is not significant (|mean| < 2 standard errors).";
          bbox = BBox(20, W - 20, 10, 70), fontsize = 16, color = :gray25, word_wrap = true)
    out = joinpath(G, "figures", "ensemble", "eddy_heat_flux_fig6_matched_$(l)_ryfdriftmean.png"); save(out, fig; px_per_unit = 1); println("saved ", out)
end
