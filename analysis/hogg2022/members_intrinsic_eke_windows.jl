# Eddy kinetic energy of the ensemble spread for several averaging windows L (2026-12-14).
# For each window: average each member's surface velocity over L, take the spread (variance, n − 1) of those
# averages across the members, and EKE_L = ½ (σ²(u_L) + σ²(v_L)). It measures how much of the ocean's own
# chaotic (intrinsic) eddy energy is still there after averaging over L.
#   L = 90 days: the members' quarterly mean maps (Jan–Mar, Apr–Jun, Jul–Sep, Oct–Dec; post-processed seasonal/)
#   L = 1 year:  the members' annual mean maps (annual/)
#   L = 5 years: the mean of 5 consecutive annual maps, sliding by one year
# Only complete years are used. Output: figures/ensemble/members_intrinsic_eke_windows.png
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   MEMBERS="IAF_m01 IAF_m02 IAF_m11 IAF_m12" YEARS="1960:1967" julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/members_intrinsic_eke_windows.jl
include("/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/analysis/latlon_regridding.jl")
using CairoMakie, Statistics, JLD2

const PP = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/postprocessed"
members = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
years = eval(Meta.parse(get(ENV, "YEARS", "1960:1967")))
coords = load(joinpath(PP, "grid_coords.jld2"))
ocean = coords["bottom"] .< -0.5
w = ifelse.(ocean, coords["area"], 0.0)
area_mean(A) = (good = isfinite.(A) .& ocean; sum(A[good] .* w[good]) / sum(w[good]))
surface(fh, n) = Float64.(fh[n][:, 1:1080])
yearfile(kind, m, y) = joinpath(PP, m, kind, "year_$(lpad(y - 1958, 4, '0')).jld2")
complete(fh, key, n) = haskey(fh, key * "_times") && length(fh[key * "_times"]) >= n

# ½ (σ²u + σ²v) across members, from a list of per-member (u, v) maps
function eke_spread(uv)
    u = cat(first.(uv)...; dims = 3); v = cat(last.(uv)...; dims = 3)
    return 0.5 .* (var(u; dims = 3)[:, :, 1] .+ var(v; dims = 3)[:, :, 1])
end

series = Dict{String, Tuple{Vector{Float64}, Vector{Float64}}}()
maps = Dict{String, Matrix{Float64}}()
addmap!(k, M) = (maps[k] = get(maps, k, zeros(size(M))) .+ M; nothing)
counts = Dict{String, Int}()

# 90 days (quarters)
t90, e90 = Float64[], Float64[]
for y in years, q in 1:4
    uv = Tuple{Matrix{Float64}, Matrix{Float64}}[]
    for m in members
        f = yearfile("seasonal", m, y); isfile(f) || break
        jldopen(f) do fh
            complete(fh, "u_0000m_Q$q", 17) && push!(uv, (surface(fh, "u_0000m_Q$q"), surface(fh, "v_0000m_Q$q")))
        end
    end
    length(uv) == length(members) || continue
    E = eke_spread(uv); push!(t90, y + (q - 0.5) / 4); push!(e90, area_mean(E)); addmap!("90 days", E); counts["90 days"] = get(counts, "90 days", 0) + 1
end
series["90 days"] = (t90, e90)

# 1 year, and the annual maps kept for the 5-year windows
annual = Dict{Tuple{String, Int}, Tuple{Matrix{Float64}, Matrix{Float64}}}()
for y in years, m in members
    f = yearfile("annual", m, y); isfile(f) || continue
    jldopen(f) do fh
        complete(fh, "u_0000m", 72) && (annual[(m, y)] = (surface(fh, "u_0000m"), surface(fh, "v_0000m")))
    end
end
full = [y for y in years if all(m -> haskey(annual, (m, y)), members)]
t1, e1 = Float64[], Float64[]
for y in full
    E = eke_spread([annual[(m, y)] for m in members]); push!(t1, y + 0.5); push!(e1, area_mean(E)); addmap!("1 year", E); counts["1 year"] = get(counts, "1 year", 0) + 1
end
series["1 year"] = (t1, e1)

# 5 years, sliding by one year
t5, e5 = Float64[], Float64[]
for y0 in full
    ys = y0:y0 + 4
    all(in(full), ys) || continue
    uv = [(mean(first(annual[(m, y)]) for y in ys), mean(last(annual[(m, y)]) for y in ys)) for m in members]
    E = eke_spread(uv); push!(t5, y0 + 2.5); push!(e5, area_mean(E)); addmap!("5 years", E); counts["5 years"] = get(counts, "5 years", 0) + 1
end
series["5 years"] = (t5, e5)

for (k, n) in counts; println(k, ": ", n, " windows, global mean ", round(1e4 * mean(series[k][2]); sigdigits = 3), " cm² s⁻²"); end

# Figure: global-mean series (top), then the time-mean map for each window
windows = ["90 days", "1 year", "5 years"]
colors = Dict("90 days" => :steelblue, "1 year" => :darkorange, "5 years" => :firebrick)
fig = Figure(size = (1500, 1750), fontsize = 15)
ax = Axis(fig[1, 1:2]; title = "Global-mean EKE of the ensemble spread, for averaging windows L", xlabel = "year", ylabel = "cm² s⁻²", yscale = log10)
for k in windows
    t, e = series[k]; isempty(t) && continue
    scatterlines!(ax, t, 1e4 .* e; color = colors[k], label = "L = $k", markersize = 7)
end
axislegend(ax; position = :rt, framevisible = false)
lon = collect(range(-180 + 1 / 12; step = 1 / 6, length = 2160)); lat = collect(range(-90 + 1 / 12; step = 1 / 6, length = 1080))
coast = replace(wet_fraction(1 / 6), NaN => 0.0)
for (i, k) in enumerate(windows)
    haskey(maps, k) || continue
    M = 1e4 .* maps[k] ./ counts[k]; M[.!ocean] .= NaN
    L = log10.(max.(to_latlon(M, 1 / 6), 1e-6))
    r, c = 1 + cld(i, 2), mod1(i, 2)
    a = Axis(fig[r, c]; title = "L = $k: mean over $(counts[k]) windows", aspect = DataAspect())
    hidedecorations!(a)
    hm = heatmap!(a, lon, lat, L; colormap = :magma, colorrange = (-1, 3), nan_color = :gray80)
    contour!(a, lon, lat, coast; levels = [0.5], color = :black, linewidth = 0.4); ylims!(a, -80, 90)
    i == 1 && Colorbar(fig[2:3, 3], hm; label = "log₁₀ EKE of the spread (cm² s⁻²)")
end
Label(fig[0, :], "Intrinsic (chaotic) eddy energy that survives averaging: EKE_L = ½(σ²(u_L) + σ²(v_L)) across $(join(members, ", ")), $(first(years))–$(last(years))", fontsize = 17)
Label(fig[end+1, :], "u_L, v_L: each member's surface velocity averaged over L (90 days: calendar quarters; 1 year: calendar years; 5 years: 5 consecutive years, sliding by 1 year). " *
      "σ² is the variance across members (n − 1). The two seed groups started 6 months apart, so early years include their difference. Remapped conservatively to 1/6°.",
      fontsize = 11, color = :gray30, tellwidth = false)
out = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/figures/ensemble/members_intrinsic_eke_windows.png"
save(out, fig; px_per_unit = 1.3); println("saved ", out)
