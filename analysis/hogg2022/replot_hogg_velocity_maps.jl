# Redraw the per-level maps from hogg_velocity_heat.jl's saved data: compact rows, and intrinsic σ of EKE on a
# log scale so the surface (large) and 1000 m (small) can share one colour bar.  (2026-12-14)
using JLD2, CairoMakie, GeoMakie
G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/figures/ensemble"
d = load(joinpath(G, "hogg_velocity_heat_data.jld2")); results = d["results"]; levels = d["levels"]
lonc = collect(d["lon_e"][1:end-1] .+ 2); latc = collect(d["lat_e"][1:end-1] .+ 2)
nl = length(levels)
fig = Figure(size = (1650, 175 * nl + 230), fontsize = 13)
hms = Any[nothing, nothing, nothing]
for (k, l) in enumerate(levels), (col, (F, name, cmap, cr)) in enumerate((
        (results[l].RiE, "R_i of EKE", Reverse(:dense), (0.5, 1.0)),
        (log10.(results[l].σIE), "intrinsic σ of EKE (log₁₀ m² s⁻²)", :magma, (-4.5, -2.0)),
        (results[l].RiF, "R_i of v'T'", Reverse(:dense), (0.5, 1.0))))
    ax = Axis(fig[k, col]; title = "$l: $name", aspect = DataAspect(), xticks = -180:90:180, yticks = [-70, -50, -30],
              xticklabelsvisible = k == nl)
    hms[col] = heatmap!(ax, lonc, latc, F; colormap = cmap, colorrange = cr, nan_color = :gray85)
    lines!(ax, GeoMakie.coastlines(); color = :black, linewidth = 0.5); xlims!(ax, -180, 180); ylims!(ax, -70, -30)
end
for (col, lab) in enumerate(("R_i", "log₁₀ intrinsic σ (m² s⁻²)", "R_i"))
    Colorbar(fig[nl + 1, col], hms[col]; label = lab, vertical = false, flipaxis = false)
end
rowgap!(fig.layout, 6)
Label(fig[0, :], "Hogg et al. (2022) Fig. 6 with the model's own velocities, surface to 1000 m (IAF_m01, m02, m11, m12, 1960–1968)", fontsize = 17)
Label(fig[nl + 2, :], "Eddy parts = each member's departure from its own mean, linear trend and seasonal cycle at each point; 5-day E = ½(u'²+v'²) and v'T', monthly, ensemble-mean seasonal cycle removed, " *
      "12-month rolling means; R_i = ε²/(ε² + σ²_forced), σ²_forced = time variance of the ensemble mean minus ε²/N; averaged onto 4° × 4°. Only 4 members and ~8 years, so the maps are rough.",
      fontsize = 11, color = :gray30, tellwidth = false, word_wrap = true)
out = joinpath(G, "hogg2022_eke_realvel_levels.png"); save(out, fig; px_per_unit = 1.1); println("saved ", out)
