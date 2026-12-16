# Repeat Hogg et al. (2022, JGR Oceans, "Circumpolar variations in the chaotic nature of Southern Ocean eddy
# dynamics") with our 1/6° ensemble (2026-12-14). Their ensemble: OCCIPUT, 50 members at 1/4°, 1980–2015.
# Their method, followed here step by step:
#   1. 5-day sea surface height η of each member, minus its global mean at each time.
#   2. Sea level anomaly η' = η − (slow part of η). They use a LOWESS filter; with only ~8 years we remove each
#      member's own mean and linear trend at every point.
#   3. Surface geostrophic eddy velocity u' = −(g/f) ∂η'/∂y, v' = (g/f) ∂η'/∂x; points next to land left out.
#   4. Eddy kinetic energy E = ½(u'² + v'²), averaged to months.
#   5. Remove the mean seasonal cycle (ensemble-mean climatology of each calendar month).
#   6. Fig. 6 (interannual): 12-month rolling mean, then at each point
#        forced variance    σ²_⟨E⟩ = variance in time of the ensemble mean (minus ε²/N, see below)
#        intrinsic variance ε²      = spread across members, averaged over time
#        R_i = ε² / (ε² + σ²_⟨E⟩), and all three averaged onto a 4° × 4° grid.
#      With only N = 4 members the ensemble mean still carries ε²/N of member noise, so we subtract it from σ²_⟨E⟩
#      (negligible for their 50 members).
#   7. Fig. 2a: EKE averaged over 40–60° S, seasonal cycle removed, 4-month rolling mean, members and ensemble mean.
# Input: gadi-ensembles/outputs/_hogg_ssh/<member>/*.jld2 (gadi-ensembles/analysis/hogg2022/fetch_so_ssh.sh).
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_eke_comparison.jl
using JLD2, Statistics, Dates, Printf, CairoMakie, GeoMakie

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const MEMBERS = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
const FIRST = DateTime(get(ENV, "FIRST", "1960-03-01")); const LAST = DateTime(get(ENV, "LAST", "1968-08-31"))
const g = 9.81; const Ω = 7.292e-5; const Rearth = 6.371e6
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))

# ---- 1. read one member: 5-day SSH south of 25° S, global mean removed, one record per 5-day window ----
function read_member(m)
    dir = joinpath(G, "outputs", "_hogg_ssh", m)
    found = Dict{Int, Matrix{Float32}}(); rows = Int[]
    for f in sort(readdir(dir))
        d = load(joinpath(dir, f)); isempty(d["times"]) && continue
        rows = d["rows"]
        for (k, t) in enumerate(d["times"])
            date = DateTime(1958, 1, 1) + Second(round(Int, t))
            FIRST <= date <= LAST || continue
            found[round(Int, t / (5 * 86400))] = d["ssh"][:, :, k] .- Float32(d["gmean"][k])
        end
    end
    slots = sort(collect(keys(found)))
    return slots, cat((found[s] for s in slots)...; dims = 3), rows
end

lon = c["lon"]; lat_all = c["lat"]; ocean_all = c["bottom"] .< -0.5
months = collect(Date(FIRST):Month(1):Date(LAST))
EKE = Dict{String, Array{Float32, 3}}()          # member => lon × lat × month
rows = Int[]
for m in MEMBERS
    slots, η, r = read_member(m); global rows = r
    nx, ny, nt = size(η)
    println(m, ": ", nt, " five-day records")
    # ---- 2. remove each point's mean and linear trend ----
    τ = Float32.(slots .- mean(slots)); τ ./= sqrt(sum(τ .^ 2))
    for j in 1:ny, i in 1:nx
        x = @view η[i, j, :]
        μ = mean(x); x .-= μ
        b = sum(x .* τ); x .-= b .* τ
    end
    # ---- 3–4. geostrophic eddy velocity and EKE, averaged to months ----
    φ = deg2rad.(lat_all[:, rows]); f = 2Ω .* sin.(φ)
    ocean = ocean_all[:, rows]
    good = falses(nx, ny)                                     # the point and its four neighbours are ocean
    for j in 2:ny - 1, i in 1:nx
        good[i, j] = ocean[i, j] && ocean[mod1(i - 1, nx), j] && ocean[mod1(i + 1, nx), j] && ocean[i, j - 1] && ocean[i, j + 1]
    end
    dλ = deg2rad(360 / nx)
    sums = zeros(Float32, nx, ny, length(months)); counts = zeros(Int, length(months))
    for k in 1:nt
        date = Date(DateTime(1958, 1, 1) + Second(round(Int, (slots[k] + 0.5) * 5 * 86400)))
        im = findfirst(==(Date(year(date), month(date), 1)), months); isnothing(im) && continue
        e = zeros(Float32, nx, ny)
        for j in 2:ny - 1, i in 1:nx
            good[i, j] || continue
            ∂x = (η[mod1(i + 1, nx), j, k] - η[mod1(i - 1, nx), j, k]) / (2 * Rearth * cos(φ[i, j]) * dλ)
            ∂y = (η[i, j + 1, k] - η[i, j - 1, k]) / (Rearth * (φ[i, j + 1] - φ[i, j - 1]))
            u = -g / f[i, j] * ∂y; v = g / f[i, j] * ∂x
            e[i, j] = 0.5f0 * (u^2 + v^2)
        end
        sums[:, :, im] .+= e; counts[im] += 1
    end
    for im in eachindex(months)
        sums[:, :, im] ./= max(counts[im], 1)
        counts[im] == 0 && (sums[:, :, im] .= NaN32)
        sums[.!good, im] .= NaN32
    end
    EKE[m] = sums
end
ny = length(rows); lat = lat_all[:, rows]; N = length(MEMBERS)

# ---- 5. remove the ensemble-mean seasonal cycle ----
ensmean = mean(EKE[m] for m in MEMBERS)
clim = [mean(ensmean[:, :, [month(d) == mo for d in months]]; dims = 3)[:, :, 1] for mo in 1:12]
time_mean_E = dropdims(mean(ensmean; dims = 3); dims = 3)
anom = Dict(m => EKE[m] .- cat((clim[month(d)] for d in months)...; dims = 3) for m in MEMBERS)

rolling(A, k) = (h = k ÷ 2; B = fill(NaN32, size(A)); for t in 1 + h:size(A, 3) - (k - 1 - h); B[:, :, t] = mean(A[:, :, t - h:t + (k - 1 - h)]; dims = 3)[:, :, 1]; end; B)

# ---- 6. interannual statistics at each point ----
A12 = Dict(m => rolling(anom[m], 12) for m in MEMBERS)
ts = [t for t in eachindex(months) if all(m -> any(isfinite, A12[m][:, :, t]), MEMBERS)]   # months with a full 12-month window
X = cat((A12[m][:, :, ts] for m in MEMBERS)...; dims = 4)        # lon × lat × time × member
EM = dropdims(mean(X; dims = 4); dims = 4)
ε2 = dropdims(mean(dropdims(var(X; dims = 4); dims = 4); dims = 3); dims = 3)
σ2raw = dropdims(var(EM; dims = 3); dims = 3)
σ2 = max.(σ2raw .- ε2 ./ N, 0)
Ri = ε2 ./ (ε2 .+ σ2)
println("interannual statistics from ", length(ts), " months of 12-month means (", months[ts[1]], " to ", months[ts[end]], ")")

# average onto a 4° × 4° grid (as Hogg et al. Fig. 6)
lon_e = -180:4:180; lat_e = -70:4:-30
box_a = [floor(Int, (mod(lon[i, rows[j]] + 180, 360)) / 4) + 1 for i in axes(lat, 1), j in axes(lat, 2)]
box_b = [floor(Int, (lat[i, j] + 70) / 4) + 1 for i in axes(lat, 1), j in axes(lat, 2)]
function boxes(F)
    S = zeros(length(lon_e) - 1, length(lat_e) - 1); C = zeros(Int, size(S))
    for j in axes(F, 2), i in axes(F, 1)
        a, b = box_a[i, j], box_b[i, j]
        (1 <= a <= size(S, 1) && 1 <= b <= size(S, 2) && isfinite(F[i, j])) || continue
        S[a, b] += F[i, j]; C[a, b] += 1
    end
    return ifelse.(C .> 0, S ./ max.(C, 1), NaN)
end
Ri4 = boxes(Ri); σF4 = boxes(sqrt.(σ2)); σI4 = boxes(sqrt.(ε2))
band = [-60 <= lat_e[b] < -40 for b in 1:length(lat_e) - 1]
@printf("40–60° S: median R_i %.2f (box values), mean forced σ %.2e, mean intrinsic σ %.2e m²/s²\n",
        median(filter(isfinite, Ri4[:, band])), mean(filter(isfinite, σF4[:, band])), mean(filter(isfinite, σI4[:, band])))

# ---- 7. Southern Ocean (40–60° S) mean EKE anomaly, 4-month rolling mean ----
so = [(-60 <= lat[i, j] <= -40) for i in axes(lat, 1), j in axes(lat, 2)]
area = c["area"][:, rows]
somean(A) = [(s = so .& isfinite.(A[:, :, t]); any(s) ? sum(A[:, :, t][s] .* area[s]) / sum(area[s]) : NaN) for t in 1:size(A, 3)]
A4 = Dict(m => rolling(anom[m], 4) for m in MEMBERS)
series = Dict(m => somean(A4[m]) for m in MEMBERS)
emseries = mean(series[m] for m in MEMBERS)
spread = [std([series[m][t] for m in MEMBERS]) for t in eachindex(months)]
ok = isfinite.(emseries)
@printf("40–60° S mean EKE anomaly (4-month means): forced σ %.2e, intrinsic σ %.2e m²/s², R_i %.2f\n",
        std(emseries[ok]), sqrt(mean(spread[ok] .^ 2)), mean(spread[ok] .^ 2) / (mean(spread[ok] .^ 2) + max(var(emseries[ok]) - mean(spread[ok] .^ 2) / N, 0)))

# ---- figure ----
fig = Figure(size = (1600, 1250), fontsize = 15)
proj = "+proj=stere +lat_0=-90 +lat_ts=-71 +lon_0=0"
lonc = collect(lon_e[1:end-1] .+ 2); latc = collect(lat_e[1:end-1] .+ 2)
function polar(pos, F, title, cmap, crange, label)
    ga = GeoAxis(fig[pos...]; dest = proj, title = title)
    hm = surface!(ga, lonc, latc, F; shading = NoShading, colormap = cmap, colorrange = crange, nan_color = :gray90)
    lines!(ga, GeoMakie.coastlines(); color = :black, linewidth = 0.6)
    ylims!(ga, -90, -28); hidedecorations!(ga)
    Colorbar(fig[pos[1], pos[2] + 1], hm; label = label, height = Relative(0.7))
    return ga
end
polar((1, 1), Ri4, "(a) Fraction of intrinsic variance R_i (interannual)", Reverse(:dense), (0.6, 1.0), "R_i")
polar((1, 3), σF4, "(b) Forced: σ_⟨E⟩ (m² s⁻²)", :magma, (0, 0.01), "m² s⁻²")
polar((1, 5), σI4, "(c) Intrinsic: √ε² (m² s⁻²)", :magma, (0, 0.01), "m² s⁻²")
ax = Axis(fig[2, 1:6]; title = "(d) EKE anomaly averaged over 40–60° S, seasonal cycle removed, 4-month rolling mean", ylabel = "m² s⁻²", xlabel = "year")
yrs = [year(d) + (month(d) - 0.5) / 12 for d in months]
for m in MEMBERS; lines!(ax, yrs, series[m]; color = :gray55, linewidth = 1); end
lines!(ax, yrs, emseries; color = :red, linewidth = 2.5, label = "ensemble mean")
axislegend(ax; position = :lt, framevisible = false)
Label(fig[0, :], "Repeating Hogg et al. (2022) Fig. 6 and Fig. 2a with the 1/6° ensemble: $(join(MEMBERS, ", ")), $(Date(FIRST))–$(Date(LAST))", fontsize = 18)
Label(fig[3, :], "Surface geostrophic EKE from 5-day SSH (global mean removed, each member's mean and linear trend removed at every point), monthly, ensemble-mean seasonal cycle removed. " *
      "(a–c): 12-month rolling means; σ_⟨E⟩² = time variance of the ensemble mean minus ε²/N; ε² = time-mean spread across members (n − 1); averaged onto 4° × 4°. " *
      "Hogg et al. used 50 members over 1980–2015 and a LOWESS filter for the slow part of SSH; here 4 members and ~8 years, so the maps are rough.",
      fontsize = 11, color = :gray30, tellwidth = false, word_wrap = true)
out = joinpath(G, "figures", "ensemble", "hogg2022_eke_comparison.png")
save(out, fig; px_per_unit = 1.2); println("saved ", out)
jldsave(joinpath(G, "figures", "ensemble", "hogg2022_eke_comparison_data.jld2"); Ri4, σF4, σI4, lon_e, lat_e, months, series, emseries)
