# Our Fig 6 redrawn to sit exactly on top of the Hogg et al. (2022) Fig 6 screenshot in the slides (2026-12-15):
# same canvas (1560 × 905 px), same circles ((a) 751 px across at (753.5, 414); (b) and (c) 399 px across at (287, 617)
# and (1260, 617), measured from the top-left, drawn on top of (a)), same titles, and the same two vertical colour bars
# at the top right: R_i 0.6–1.0 (cmocean "dense") and amplitude 0–0.010 m²/s² (cmocean "matter").
# Reads the saved maps of hogg_fig6_levels.jl (agreed eddy method, 365-day rolling means, no ε²/N correction) and draws
# one figure per depth. Below 0000m the amplitude colour range shrinks with depth (stated on the colour bar).
# Usage: julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_fig6_matched.jl
using JLD2, CairoMakie, GeoMakie, Statistics
const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
maps, rows, levels = load(joinpath(G, "figures", "ensemble", "hogg2022_fig6_levels_modelvel_data_ryfdriftmean.jld2"), "maps", "rows", "levels")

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
    top = l == "0000m" ? 0.010 : nicetop(quantile(filter(isfinite, vec(r.σI4)), 0.97))   # surface: Hogg's 0.010
    fig = Figure(size = (W, H), fontsize = 18, figure_padding = 0)
    ax = circle_axis(fig, 753.5, 414, 751); polarmap!(ax, r.Ri4; crange = (0.6, 1.0), cmap = dense, lowclip = lowR, highclip = Makie.to_colormap(:dense)[end])
    ax = circle_axis(fig, 287, 617, 399);   polarmap!(ax, r.σF4; crange = (0, top), cmap = matter, highclip = topM)
    ax = circle_axis(fig, 1260, 617, 399);  polarmap!(ax, r.σI4; crange = (0, top), cmap = matter, highclip = topM)
    depth = l == "0000m" ? "" : ", $(lstrip(l, '0'))"
    Label(fig, "(a) Fraction of intrinsic variance, R_i$depth"; bbox = BBox(453, 1053, H - 36, H - 6), fontsize = 20)
    Label(fig, "(b) Forced: σ_F\n(m²/s²)"; bbox = BBox(115, 415, H - 412, H - 362), fontsize = 20)
    Label(fig, "(c) Intrinsic: √ε²\n(m²/s²)"; bbox = BBox(1110, 1410, H - 412, H - 362), fontsize = 20)
    Colorbar(fig; bbox = BBox(1175, 1190, H - 320, H - 57), colormap = dense, limits = (0.6, 1.0), ticks = 0.6:0.05:1.0,
             tickformat = v -> [string(round(x; digits = 2)) * (length(string(round(x; digits = 2))) < 4 ? "0" : "") for x in v], ticklabelsize = 16)
    Colorbar(fig; bbox = BBox(1330, 1345, H - 320, H - 57), colormap = matter, limits = (0, top), ticks = range(top / 5, top; length = 5),
             tickformat = v -> [string(round(x; sigdigits = 3)) for x in v], ticklabelsize = 16)
    Label(fig, "Our ensemble" * (l == "0000m" ? " (surface)" : " at $(lstrip(l, '0'))") * ": EKE from model velocities, eddy part relative to the RYF climatology and drift; 365-day rolling means; 4° × 4° boxes; 4 members, 1960–1968; no ε²/N correction" *
          (l == "0000m" ? "." : "; amplitude colour range 0–$(top) m²/s²."); bbox = BBox(20, W - 20, 10, 60), fontsize = 16, color = :gray25, word_wrap = true)
    out = joinpath(G, "figures", "ensemble", "hogg2022_fig6_matched_$(l)_ryfdriftmean.png"); save(out, fig; px_per_unit = 1); println("saved ", out)
end
