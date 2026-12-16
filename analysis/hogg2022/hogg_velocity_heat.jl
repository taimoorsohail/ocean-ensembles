# Hogg et al. (2022) analysis repeated with the model's own velocities (not SSH), at the surface and at depth,
# plus the meridional eddy heat transport and its link to eddy kinetic energy (2026-12-14).
#
# For every saved level (0, 30, 100, 200, 500, 1000 m, and deeper ones when present) and every member:
#   1. u, v, T at cell centres every 5 days, 72–28° S (gadi-ensembles/analysis/hogg2022/extract_so_vel.jl).
#   2. Eddy parts u', v', T' = each member's value minus its own mean, linear trend and mean seasonal cycle at that
#      point (Hogg et al. used a LOWESS filter on longer records). Removing the seasonal cycle matters for v'T': without
#      it the seasonal swing of wind-driven surface flow times the seasonal swing of temperature would count as eddy flux.
#   3. Eddy kinetic energy E = ½(u'² + v'²) and eddy heat flux v'T', averaged to months.
#   4. Remove the ensemble-mean seasonal cycle.
#   5. 12-month rolling means, then forced variance (variance in time of the ensemble mean, minus ε²/N for the
#      member noise left in a 4-member mean) and intrinsic variance ε² (spread across members, averaged in time);
#      R_i = ε² / (ε² + σ²_forced), shown on a 4° × 4° grid as in Hogg et al. Fig. 6.
#   6. Eddy heat transport across each latitude, per metre of depth: ρ₀ c_p ∮ v'T' dx (W per m of depth),
#      with the same forced / intrinsic split by latitude.
#   7. The link Hogg et al. did not draw: in each member, the intrinsic part (member minus ensemble mean) of the
#      40–60° S mean EKE against the intrinsic part of the 40–60° S eddy heat transport, correlated at lags of
#      −12 to +12 months (4-month rolling means), pooled over members.
# Limits: v'T' only sees covariance between 5-day means (most of the mesoscale flux, not faster motions), and the
# transport is per level, not a full-depth total.
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_velocity_heat.jl
using JLD2, Statistics, Dates, Printf, CairoMakie, GeoMakie

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const MEMBERS = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
const FIRST = DateTime(get(ENV, "FIRST", "1960-03-01")); const LAST = DateTime(get(ENV, "LAST", "1968-08-31"))
const Rearth = 6.371e6; const ρ₀ = 1026.0; const cₚ = 3991.87
const N = length(MEMBERS)
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
months = collect(Date(FIRST):Month(1):Date(LAST)); nm = length(months)
monthof(t) = (d = Date(DateTime(1958, 1, 1) + Second(round(Int, t))); findfirst(==(Date(year(d), month(d), 1)), months))

firstfile = first(sort(readdir(joinpath(G, "outputs", "_hogg_vel", MEMBERS[1]); join = true)))
rows, levels = jldopen(firstfile) do fh
    fh["rows"], sort(unique(replace.(filter(k -> startswith(k, "u_"), collect(keys(fh))), "u_" => "")))
end
lat = Float64.(c["lat"][:, rows]); lon = Float64.(c["lon"][:, rows]); area = Float64.(c["area"][:, rows])
nx, ny = size(lat)
dx = Rearth .* cosd.(lat) .* (2π / nx)                       # east–west width of each cell (m)
depth_m(l) = l == "bottom" ? 0.0 : parse(Float64, replace(l, "m" => ""))
println("levels: ", levels)

# ---- read one member at one level: monthly EKE and v'T' ----
function member_level(m, l)
    files = sort(readdir(joinpath(G, "outputs", "_hogg_vel", m); join = true))
    found = Dict{Int, NTuple{3, Matrix{Float32}}}()           # 5-day slot => (u, v, T)
    for f in files
        jldopen(f) do fh
            haskey(fh, "u_$l") || return
            u, v, T = fh["u_$l"], fh["v_$l"], fh["T_$l"]            # read each field once per file
            for (k, t) in enumerate(fh["times"])
                FIRST <= DateTime(1958, 1, 1) + Second(round(Int, t)) <= LAST || continue
                found[round(Int, t / (5 * 86400))] = (u[:, :, k], v[:, :, k], T[:, :, k])
            end
        end
    end
    slots = sort(collect(keys(found))); nt = length(slots)
    U = Array{Float32}(undef, nx, ny, nt); V = similar(U); T = similar(U)
    for (k, s) in enumerate(slots); U[:, :, k], V[:, :, k], T[:, :, k] = found[s]; end
    empty!(found)
    # remove each point's mean and linear trend
    τ = Float32.(slots .- mean(slots)); τ ./= sqrt(sum(τ .^ 2))
    moy = [month(Date(DateTime(1958, 1, 1) + Second(round(Int, (s + 0.5) * 5 * 86400)))) for s in slots]   # calendar month
    groups = [findall(==(mo), moy) for mo in 1:12]
    Threads.@threads for j in 1:ny
        for i in 1:nx, A in (U, V, T)
            x = @view A[i, j, :]
            x .-= mean(x); x .-= sum(x .* τ) .* τ
            for g in groups; isempty(g) || (x[g] .-= mean(x[g])); end          # this member's own seasonal cycle
        end
    end
    E = zeros(Float32, nx, ny, nm); F = zeros(Float32, nx, ny, nm); cnt = zeros(Int, nm)
    for (k, s) in enumerate(slots)
        im = monthof((s + 0.5) * 5 * 86400); isnothing(im) && continue
        @views E[:, :, im] .+= 0.5f0 .* (U[:, :, k] .^ 2 .+ V[:, :, k] .^ 2)
        @views F[:, :, im] .+= V[:, :, k] .* T[:, :, k]
        cnt[im] += 1
    end
    for im in 1:nm
        E[:, :, im] ./= max(cnt[im], 1); F[:, :, im] ./= max(cnt[im], 1)
        cnt[im] == 0 && (E[:, :, im] .= NaN32; F[:, :, im] .= NaN32)
    end
    println("  $m $l: $nt five-day records")
    return E, F
end

nanmean3(A) = (s = isfinite.(A); dropdims(sum(ifelse.(s, A, 0f0); dims = 3) ./ sum(s; dims = 3); dims = 3))   # skips missing months
deseason(D) = (em = mean(D[m] for m in MEMBERS);
               clim = [nanmean3(em[:, :, [month(d) == mo for d in months]]) for mo in 1:12];
               Dict(m => D[m] .- cat((clim[month(d)] for d in months)...; dims = 3) for m in MEMBERS))
rolling(A, k) = (h = k ÷ 2; B = fill(NaN32, size(A)); for t in 1 + h:size(A, 3) - (k - 1 - h); B[:, :, t] = mean(A[:, :, t - h:t + (k - 1 - h)]; dims = 3)[:, :, 1]; end; B)

# forced and intrinsic variance from a Dict of member arrays (any shape, time last)
function split_var(D)
    X = cat((D[m] for m in MEMBERS)...; dims = ndims(D[MEMBERS[1]]) + 1); d = ndims(X)
    tdim = d - 1
    ok = [all(m -> any(isfinite, selectdim(D[m], tdim, t)), MEMBERS) for t in 1:size(X, tdim)]   # times every member has data
    X = selectdim(X, tdim, ok)
    ε2 = dropdims(mean(var(X; dims = d); dims = tdim); dims = (tdim, d))
    σ2 = max.(dropdims(var(dropdims(mean(X; dims = d); dims = d); dims = tdim); dims = tdim) .- ε2 ./ N, 0)
    return ε2, σ2
end

lon_e = -180:4:180; lat_e = -70:4:-30
box_a = [floor(Int, mod(lon[i, j] + 180, 360) / 4) + 1 for i in 1:nx, j in 1:ny]
box_b = [floor(Int, (lat[i, j] + 70) / 4) + 1 for i in 1:nx, j in 1:ny]
function boxes(Fm)
    S = zeros(length(lon_e) - 1, length(lat_e) - 1); C = zeros(Int, size(S))
    for j in 1:ny, i in 1:nx
        a, b = box_a[i, j], box_b[i, j]
        (1 <= a <= size(S, 1) && 1 <= b <= size(S, 2) && isfinite(Fm[i, j])) || continue
        S[a, b] += Fm[i, j]; C[a, b] += 1
    end
    return ifelse.(C .> 0, S ./ max.(C, 1), NaN)
end
band = -60 .<= lat[1, :] .<= -40

results = Dict{String, Any}()
for l in levels
    println("level ", l)
    ocean = l == "bottom" ? c["bottom"][:, rows] .< -0.5 : c["bottom"][:, rows] .< -(depth_m(l) + 20)
    E = Dict{String, Array{Float32, 3}}(); F = Dict{String, Array{Float32, 3}}()
    for m in MEMBERS
        E[m], F[m] = member_level(m, l)
        E[m][.!ocean, :] .= NaN32; F[m][.!ocean, :] .= NaN32
    end
    Ea = deseason(E); Fa = deseason(F)
    time_mean_E = dropdims(mean(mean(E[m] for m in MEMBERS); dims = 3); dims = 3)
    # maps: 12-month rolling means
    ε2E, σ2E = split_var(Dict(m => rolling(Ea[m], 12) for m in MEMBERS))
    ε2F, σ2F = split_var(Dict(m => rolling(Fa[m], 12) for m in MEMBERS))
    # eddy heat transport across each latitude (W per m of depth), monthly anomalies
    eht(A) = [(s = isfinite.(A[:, j, t]); any(s) ? sum(A[s, j, t] .* dx[s, j]) * ρ₀ * cₚ : NaN) for j in 1:ny, t in 1:nm]
    H = Dict(m => eht(Fa[m]) for m in MEMBERS)
    Hall = mean(eht(F[m]) for m in MEMBERS); Hmean = [mean(filter(isfinite, Hall[j, :])) for j in 1:ny]  # time-mean eddy heat transport per latitude
    roll1(A, k) = (h = k ÷ 2; B = fill(NaN, size(A)); for t in 1 + h:size(A, 2) - (k - 1 - h); B[:, t] = mean(A[:, t - h:t + (k - 1 - h)]; dims = 2); end; B)
    ε2H, σ2H = split_var(Dict(m => roll1(H[m], 12) for m in MEMBERS))
    # link: intrinsic 40–60° S EKE vs intrinsic 40–60° S eddy heat transport (4-month means)
    bandE(A) = [(s = isfinite.(A[:, band, t]); sum(A[:, band, t][s] .* area[:, band][s]) / sum(area[:, band][s])) for t in 1:nm]
    sE = Dict(m => vec(roll1(reshape(bandE(Ea[m]), 1, :), 4)) for m in MEMBERS)
    sH = Dict(m => vec(roll1(reshape(vec(mean(H[m][band, :]; dims = 1)), 1, :), 4)) for m in MEMBERS)
    emE = mean(sE[m] for m in MEMBERS); emH = mean(sH[m] for m in MEMBERS)
    lags = -12:12
    corr = map(lags) do L
        x = Float64[]; y = Float64[]
        for m in MEMBERS, t in 1:nm
            1 <= t + L <= nm || continue
            a = sE[m][t] - emE[t]; b = sH[m][t + L] - emH[t + L]
            isfinite(a) && isfinite(b) && (push!(x, a); push!(y, b))
        end
        cor(x, y)
    end
    results[l] = (; RiE = boxes(ε2E ./ (ε2E .+ σ2E)), σIE = boxes(sqrt.(ε2E)), meanE = boxes(time_mean_E),
                    RiF = boxes(ε2F ./ (ε2F .+ σ2F)), Hmean, σIH = sqrt.(ε2H), σFH = sqrt.(σ2H), lags, corr,
                    RiE_band = median(filter(isfinite, (ε2E ./ (ε2E .+ σ2E))[:, band])))
    @printf("  %s: 40–60° S median R_i EKE %.2f, v'T' %.2f; intrinsic EKE ↔ intrinsic EHT: r(0) = %.2f, max |r| %.2f at lag %d months\n",
            l, results[l].RiE_band, median(filter(isfinite, (ε2F ./ (ε2F .+ σ2F))[:, band])), corr[13], maximum(abs, corr), lags[argmax(abs.(corr))])
    GC.gc()
end
jldsave(joinpath(G, "figures", "ensemble", "hogg_velocity_heat_data.jld2"); results, levels, lon_e, lat_e, latrow = lat[1, :])

# ---- figure 1: R_i of EKE from real velocities at each level ----
lonc = collect(lon_e[1:end-1] .+ 2); latc = collect(lat_e[1:end-1] .+ 2)
function polar(fig, pos, Fm, title, cmap, crange)   # plain longitude–latitude panel
    ax = Axis(fig[pos...]; title = title, aspect = DataAspect(), xticks = -180:90:180, yticks = -70:20:-30)
    hm = heatmap!(ax, lonc, latc, Fm; colormap = cmap, colorrange = crange, nan_color = :gray85)
    lines!(ax, GeoMakie.coastlines(); color = :black, linewidth = 0.5); xlims!(ax, -180, 180); ylims!(ax, -70, -30)
    return hm
end
nl = length(levels)
fig = Figure(size = (1500, 330 * nl + 150), fontsize = 13)
for (k, l) in enumerate(levels)
    global hm1, hm2, hm3
    r = results[l]
    hm1 = polar(fig, (k, 1), r.RiE, "$l: R_i (EKE)", Reverse(:dense), (0.5, 1.0))
    hm2 = polar(fig, (k, 2), r.σIE, "$l: intrinsic σ (EKE)", :magma, (0, k <= 3 ? 0.005 : 0.001))
    hm3 = polar(fig, (k, 3), r.RiF, "$l: R_i (v'T')", Reverse(:dense), (0.5, 1.0))
end
Colorbar(fig[nl + 1, 1], hm1; label = "R_i", vertical = false); Colorbar(fig[nl + 1, 2], hm2; label = "m² s⁻² (rows 4–6: 0–0.001)", vertical = false); Colorbar(fig[nl + 1, 3], hm3; label = "R_i", vertical = false)
Label(fig[0, :], "Hogg et al. (2022) Fig. 6 with the model's own velocities, surface to depth: $(join(MEMBERS, ", ")), $(Date(FIRST))–$(Date(LAST))", fontsize = 17)
Label(fig[nl + 2, :], "Eddy parts = each member's departure from its own mean, linear trend and seasonal cycle at each point; 5-day E = ½(u'²+v'²) and v'T', monthly, ensemble-mean seasonal cycle removed, 12-month rolling means; " *
      "R_i = ε²/(ε² + σ²_forced), σ²_forced = time variance of the ensemble mean minus ε²/N; averaged onto 4° × 4°. Only 4 members and ~8 years, so the maps are rough.",
      fontsize = 11, color = :gray30, tellwidth = false, word_wrap = true)
out1 = joinpath(G, "figures", "ensemble", "hogg2022_eke_realvel_levels.png"); save(out1, fig; px_per_unit = 1.1); println("saved ", out1)

# ---- figure 2: eddy heat transport, forced vs intrinsic, and its link to intrinsic EKE ----
latrow = lat[1, :]
fig = Figure(size = (1600, 1000), fontsize = 15)
cols = Makie.wong_colors()
axs = [Axis(fig[1, 1]; title = "(a) Time-mean eddy heat transport ρ₀c_p∮v'T'dx", ylabel = "MW per m of depth", xlabel = "latitude"),
       Axis(fig[1, 2]; title = "(b) Year-to-year variability (12-month means)", ylabel = "σ, MW per m of depth", xlabel = "latitude"),
       Axis(fig[2, 1]; title = "(c) Intrinsic share of variance ε²/(ε²+σ²_forced)", ylabel = "R_i", xlabel = "latitude"),
       Axis(fig[2, 2]; title = "(d) Intrinsic EKE vs intrinsic eddy heat transport, 40–60° S (4-month means)", ylabel = "correlation", xlabel = "lag (months, + = heat transport later)")]
for (k, l) in enumerate(levels)
    r = results[l]; col = cols[mod1(k, length(cols))]
    lines!(axs[1], latrow, r.Hmean ./ 1e6; color = col, label = l)
    lines!(axs[2], latrow, r.σIH ./ 1e6; color = col, label = "$l intrinsic")
    lines!(axs[2], latrow, r.σFH ./ 1e6; color = col, linestyle = :dash)
    lines!(axs[3], latrow, r.σIH .^ 2 ./ (r.σIH .^ 2 .+ r.σFH .^ 2); color = col)
    lines!(axs[4], collect(r.lags), r.corr; color = col, label = l)
end
hlines!(axs[1], [0]; color = :gray60); hlines!(axs[4], [0]; color = :gray60)
axislegend(axs[1]; position = :lb, framevisible = false); axislegend(axs[4]; position = :lt, framevisible = false)
Label(fig[1, 2], "solid: intrinsic   dashed: forced"; tellwidth = false, tellheight = false, halign = :right, valign = :top, padding = (0, 10, 0, 30), fontsize = 12)
Label(fig[0, :], "Meridional eddy heat transport at each level: forced vs intrinsic, and its link to intrinsic EKE ($(join(MEMBERS, ", ")), $(Date(FIRST))–$(Date(LAST)))", fontsize = 17)
Label(fig[3, :], "Eddy heat transport per metre of depth at each saved level from 5-day v'T' (eddy = departure from each member's own mean, linear trend and seasonal cycle); negative = southward. " *
      "(b, c) 12-month rolling means, forced variance corrected for member noise (minus ε²/N). (d) correlation of member-minus-ensemble-mean 40–60° S EKE with member-minus-ensemble-mean 40–60° S eddy heat transport, pooled over members. " *
      "Only covariance between 5-day means is seen; 4 members and ~8 years.",
      fontsize = 11, color = :gray30, tellwidth = false, word_wrap = true)
out2 = joinpath(G, "figures", "ensemble", "eddy_heat_transport_forced_intrinsic.png"); save(out2, fig; px_per_unit = 1.1); println("saved ", out2)
