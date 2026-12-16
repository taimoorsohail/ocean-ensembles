# Eddy heat flux Fig 1 (5-day snapshot and time-mean ensemble mean of ρ₀c_p v'T') at every depth, drawn on one fixed
# canvas so the circles never move between depths (2026-12-15). Same canvas and circle positions as the Hogg-matched
# EKE Fig 1 (1511 × 801 px; circles 628 px across, centres x = 408 and 1105.5, y = 397 from the top), so these slides
# also line up with the Fig 1 slides. Colour bars sit in fixed places under each circle; units kW/m².
# Reads the maps saved by hogg_eht_maps.jl (EDDY=ryfdrift_mean).
# Usage: julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/eht_fig1_matched.jl
using JLD2, Statistics, CairoMakie, GeoMakie
const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
res, levels, snapdate = load(joinpath(G, "figures", "ensemble", "eddy_heat_flux_maps_data_ryfdriftmean.jld2"), "res", "levels", "snapdate")
rows = jldopen(fh -> fh["rows"], first(sort(readdir(joinpath(G, "outputs", "_hogg_vel", "IAF_m01"); join = true))))

r_of(φ) = tand((90 + φ) / 2) / tand((90 - 30) / 2)
xy(λ, φ) = (r_of(φ) * sind(λ), r_of(φ) * cosd(λ))
function polarmap!(ax, F, top)
    lon = Float64.(c["lon"][:, rows]); lat = Float64.(c["lat"][:, rows])
    lon = vcat(lon, lon[1:1, :]); lat = vcat(lat, lat[1:1, :]); F = vcat(F, F[1:1, :])
    X = r_of.(lat) .* sind.(lon); Y = r_of.(lat) .* cosd.(lon)
    keep = vec(any(lat .>= -29.0; dims = 1)) .== false
    poly!(ax, Circle(Point2f(0, 0), 1f0); color = :gray55)
    surface!(ax, X[:, keep], Y[:, keep], zeros(size(X[:, keep])); color = F[:, keep], shading = NoShading, colormap = :balance,
             colorrange = (-top, top), lowclip = :navy, highclip = :darkred, nan_color = :transparent)
    for φ in -80:10:-40; lines!(ax, [Point2f(xy(λ, φ)...) for λ in 0:2:360]; color = (:gray40, 0.5), linewidth = 0.8); end
    for λ in -180:60:120; lines!(ax, [Point2f(xy(λ, φ)...) for φ in -90:1:-30]; color = (:gray40, 0.5), linewidth = 0.8); end
    for ring in GeoMakie.coastlines()
        pts = [Point2f(xy(p[1], p[2])...) for p in GeoMakie.GeometryBasics.coordinates(ring) if p[2] <= -30]
        length(pts) > 1 && lines!(ax, pts; color = :black, linewidth = 0.6)
    end
    outer = [Point2f(1.6cosd(a), 1.6sind(a)) for a in 0:1:360]; inner = [Point2f(cosd(a), sind(a)) for a in 360:-1:0]
    poly!(ax, Makie.Polygon(outer, [inner]); color = :white)   # hide model rows that reach past the 30° S edge
    for φ in -80:10:-40; text!(ax, Point2f(xy(152, φ)...); text = "$(-φ)°S", color = :darkorange, fontsize = 16); end
    for λ in -120:60:120
        lab = λ == 0 ? "0°" : λ > 0 ? "$(λ)°E" : "$(-λ)°W"
        p = 1.09 .* xy(λ, -30); text!(ax, Point2f(p...); text = lab, align = (:center, :center), fontsize = 18)
    end
    lines!(ax, [Point2f(cosd(a), sind(a)) for a in 0:1:360]; color = :black, linewidth = 1.2)
    hidedecorations!(ax); hidespines!(ax); limits!(ax, -1.15, 1.15, -1.15, 1.15)
end
nicetop(x) = (p = 10.0^floor(log10(x)); m = x / p; (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p)
depthname(l) = l == "0000m" ? "surface" : lstrip(l, '0')

const W, H = 1511, 801; const D = 628; const CY = H - 397
half = D * 2.3 / 2 / 2
for l in levels
    r = res[l]; snap = r.snap ./ 1000; mn = r.mean ./ 1000                    # kW/m²
    top = nicetop(quantile(filter(isfinite, vec(abs.(mn))), 0.995)); stop = 5 * top
    fig = Figure(size = (W, H), fontsize = 18, figure_padding = 0)
    for (cx, F, t, title) in ((408, snap, stop, "(a) Eddy heat flux snapshot, $(depthname(l))"), (1105.5, mn, top, "(b) Ensemble mean eddy heat flux, $(depthname(l))"))
        ax = Axis(fig; bbox = BBox(cx - half, cx + half, CY - half, CY + half), aspect = DataAspect(), backgroundcolor = :transparent)
        polarmap!(ax, F, t)
        Label(fig, title; bbox = BBox(cx - 340, cx + 340, H - 46, H - 10), fontsize = 23)
        Colorbar(fig; bbox = BBox(cx - 210, cx + 210, H - 742, H - 728), colormap = :balance, limits = (-t, t), lowclip = :navy, highclip = :darkred,
                 vertical = false, flipaxis = false, ticks = range(-t, t; length = 5), tickformat = v -> [abs(x) >= 10 ? string(round(Int, x)) : string(round(x; sigdigits = 3)) for x in v], ticklabelsize = 16)
        Label(fig, "kW/m²"; bbox = BBox(cx + 220, cx + 290, H - 748, H - 722), fontsize = 16, halign = :left)
    end
    Label(fig, "ρ₀c_p v'T' at $(depthname(l)); v', T' relative to the RYF climatology and drift, then the time mean; blue = southward. (a) IAF_m01, 5 days around $(snapdate); (b) time mean 1960-03 to 1968-08 of 4 members. Snapshot range = 5 × mean range.";
          bbox = BBox(20, W - 20, 4, 34), fontsize = 14, color = :gray25)
    out = joinpath(G, "figures", "ensemble", "eddy_heat_flux_fig1_matched_$(l)_ryfdriftmean.png"); save(out, fig; px_per_unit = 1); println("saved ", out)
end
