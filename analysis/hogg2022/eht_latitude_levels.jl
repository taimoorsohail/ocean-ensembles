# Meridional eddy heat transport around latitude circles at each saved depth (2026-12-15):
#   EHT(φ, z) = ρ₀c_p ∮ v'T' dx  (W per metre of depth), from the time-mean, ensemble-mean ρ₀c_p v'T' maps of
#   hogg_eht_maps.jl with the agreed method (v', T' relative to the RYF climatology and drift, then the time mean).
#   dx = R cos φ Δλ along each grid row (the rows are latitude circles); land points are skipped, so north of ~35° S
#   the sum covers the ocean basins only. Negative = southward.
# Usage: julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/eht_latitude_levels.jl
using JLD2, CairoMakie, Statistics, Printf
const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
res, levels = load(joinpath(G, "figures", "ensemble", "eddy_heat_flux_maps_data_ryfdriftmean.jld2"), "res", "levels")
rows = findall(l -> l <= -28, c["lat"][1, :]); φ = c["lat"][1, rows]; nx = size(c["lat"], 1)
dx = 6.371e6 .* cosd.(φ) .* deg2rad(360 / nx)
fig = Figure(size = (1200, 700), fontsize = 17)
ax = Axis(fig[1, 1]; xlabel = "latitude", ylabel = "eddy heat transport (TW per metre of depth)",
          title = "Meridional eddy heat transport ρ₀c_p ∮ v'T' dx at each saved depth (time mean, ensemble mean)")
hlines!(ax, [0]; color = :gray60)
cols = cgrad(:viridis, length(levels); categorical = true)
for (k, l) in enumerate(levels)
    M = res[l].mean
    eht = [sum(x for x in M[:, j] if isfinite(x); init = 0.0) * dx[j] for j in eachindex(rows)] ./ 1e12
    lines!(ax, φ, eht; color = cols[k], linewidth = 2.5, label = l == "0000m" ? "surface" : lstrip(l, '0'))
    s = -60 .<= φ .<= -40
    @printf("%s: 40–60° S mean %.3f TW/m, most southward %.3f TW/m at %.1f° S\n", l, mean(eht[s]), minimum(eht), -φ[argmin(eht)])
end
xlims!(ax, -78, -30); axislegend(ax; position = :rb, title = "depth")
Label(fig[2, 1], "v', T' = departures from the time mean after removing the RYF control's 5-day climatology and linear drift (agreed method); 5-day means; 4 members (IAF_m01, m02, m11, m12), 1960-03 to 1968-08. Ocean points only, so north of ~35° S the sum covers the basins, not a closed circle.",
      fontsize = 12, color = :gray30, tellwidth = false, word_wrap = true, width = 1150)
out = joinpath(G, "figures", "ensemble", "eht_latitude_levels.png"); save(out, fig; px_per_unit = 1.3); println("saved ", out)
