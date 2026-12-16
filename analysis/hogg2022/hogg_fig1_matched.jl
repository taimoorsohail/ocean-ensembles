# Our Fig 1 redrawn to sit exactly on top of the Hogg et al. (2022) Fig 1 screenshot in the slides (2026-12-15):
# same canvas (1511 × 801 px), same circle centres and size (628 px across, centres at x = 408 and 1105, y = 397 from
# the top), same title and colour-bar positions, and the same colour map (cmocean "thermal", 0–0.2 m²/s², values above
# 0.2 shown in the top colour). Reads the saved maps of hogg_fig1_surface.jl (agreed eddy method, EDDY=ryfdrift_mean).
# Usage: julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_fig1_matched.jl
using JLD2, Dates, CairoMakie, GeoMakie
const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
snap, meanE, rowsof, snapdate = load(joinpath(G, "figures", "ensemble", "hogg2022_fig1_data_ryfdriftmean.jld2"), "snap", "meanE", "rowsof", "snapdate")
const CMAP = :thermal; const TOP = Makie.to_colormap(:thermal)[end]

r_of(φ) = tand((90 + φ) / 2) / tand((90 - 30) / 2)            # 1 at 30° S, 0 at the pole
xy(λ, φ) = (r_of(φ) * sind(λ), r_of(φ) * cosd(λ))
function polarmap!(ax, F, rows)
    lon = Float64.(c["lon"][:, rows]); lat = Float64.(c["lat"][:, rows])
    lon = vcat(lon, lon[1:1, :]); lat = vcat(lat, lat[1:1, :]); F = vcat(F, F[1:1, :])
    X = r_of.(lat) .* sind.(lon); Y = r_of.(lat) .* cosd.(lon)
    keep = vec(any(lat .>= -29.0; dims = 1)) .== false
    poly!(ax, Circle(Point2f(0, 0), 1f0); color = :gray55)
    surface!(ax, X[:, keep], Y[:, keep], zeros(size(X[:, keep])); color = F[:, keep], shading = NoShading,
             colormap = CMAP, colorrange = (0, 0.2), highclip = TOP, nan_color = :transparent)
    for φ in -80:10:-40
        lines!(ax, [Point2f(xy(λ, φ)...) for λ in 0:2:360]; color = (:white, 0.7), linewidth = 0.8)
    end
    for λ in -180:60:120
        lines!(ax, [Point2f(xy(λ, φ)...) for φ in -90:1:-30]; color = (:white, 0.7), linewidth = 0.8)
    end
    for ring in GeoMakie.coastlines()
        pts = [Point2f(xy(p[1], p[2])...) for p in GeoMakie.GeometryBasics.coordinates(ring) if p[2] <= -30]
        length(pts) > 1 && lines!(ax, pts; color = :black, linewidth = 0.6)
    end
    outer = [Point2f(1.6cosd(a), 1.6sind(a)) for a in 0:1:360]; inner = [Point2f(cosd(a), sind(a)) for a in 360:-1:0]
    poly!(ax, Makie.Polygon(outer, [inner]); color = :white)  # hide model rows that reach past the 30° S edge
    for φ in -80:10:-40; text!(ax, Point2f(xy(152, φ)...); text = "$(-φ)°S", color = :orange, fontsize = 16); end
    for λ in -120:60:120
        λ == -180 && continue
        lab = λ == 0 ? "0°" : λ > 0 ? "$(λ)°E" : "$(-λ)°W"
        p = 1.09 .* xy(λ, -30); text!(ax, Point2f(p...); text = lab, align = (:center, :center), fontsize = 18)
    end
    lines!(ax, [Point2f(cosd(a), sind(a)) for a in 0:1:360]; color = :black, linewidth = 1.2)
    hidedecorations!(ax); hidespines!(ax); limits!(ax, -1.15, 1.15, -1.15, 1.15)
end

const W, H = 1511, 801; const D = 628; const CY = H - 397          # Makie measures y from the bottom
half = D * 2.3 / 2 / 2                                             # axis half-width: circle radius 1 inside limits ±1.15
fig = Figure(size = (W, H), fontsize = 18, figure_padding = 0)
for (cx, F, title) in ((408, snap["vel"], "(a) EKE Snapshot"), (1105.5, meanE["vel"], "(b) Ensemble Mean EKE"))
    ax = Axis(fig; bbox = BBox(cx - half, cx + half, CY - half, CY + half), aspect = DataAspect(), backgroundcolor = :transparent)
    polarmap!(ax, F, rowsof["vel"])
    Label(fig, title; bbox = BBox(cx - 300, cx + 300, H - 46, H - 10), fontsize = 23)
end
Colorbar(fig; bbox = BBox(613, 898, H - 663, H - 645), colormap = CMAP, limits = (0, 0.2), highclip = TOP, vertical = false,
         flipaxis = false, ticks = 0:0.05:0.2, tickformat = v -> [string(round(x; digits = 2)) for x in v], label = "m²/s²", labelsize = 18, ticklabelsize = 18)
Label(fig, "Our ensemble: model surface velocities, eddy part relative to the RYF climatology and drift. (a) IAF_m01, 5 days around $(snapdate["vel"]); (b) time mean 1960-03 to 1968-08 of 4 members.";
      bbox = BBox(20, W - 20, 8, 50), fontsize = 15, color = :gray25)
out = joinpath(G, "figures", "ensemble", "hogg2022_fig1_matched_modelvel_ryfdriftmean.png"); save(out, fig; px_per_unit = 1); println("saved ", out)
