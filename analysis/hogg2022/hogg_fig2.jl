# Hogg et al. (2022) Fig. 2 with the 1/6° ensemble (2026-12-14).
#  (a) EKE averaged over 40–60° S, seasonal cycle removed, 4-month rolling mean: each member (grey), ensemble
#      mean (red), and the wind stress magnitude |τ| over the same belt, treated the same way (black, right axis).
#  (b) Correlation between |τ| and EKE with EKE lagging by 0–36 months, for the ensemble mean (red; thick pale red
#      where significant) and each member (grey). Significance as Hogg et al.: effective sample size
#      Nₑ = N(1 − r₁r₂)/(1 + r₁r₂) (r₁, r₂ = lag-1 autocorrelations of EKE and |τ|), significant when r√Nₑ/√(1−r²) > 2.
# EKE as in Hogg et al.: surface geostrophic velocity from 5-day SSH (global mean removed; eddy part = departure from
# each member's mean and linear trend), E = ½(u'² + v'²), monthly. A second figure repeats it with the model's own
# surface velocities.
# Wind stress: Hogg et al. used the wind stress applied to the model, identical for all members. Ours was not saved,
# so |τ| = ρₐ C_D(U) U² from the JRA55-do 10 m winds that drive every member (3-hourly; C_D from Large & Yeager 2004),
# averaged over 40–60° S (all longitudes, weighted by cos latitude), monthly. It ignores sea ice and ocean currents.
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_fig2.jl
using JLD2, NCDatasets, Statistics, Dates, Printf, CairoMakie

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const JRA = "/data/gpfs/projects/punim2499/taimoor/forcing/JRA55-do-1-5-0"
const MEMBERS = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
const FIRST = DateTime(get(ENV, "FIRST", "1960-03-01")); const LAST = DateTime(get(ENV, "LAST", "1968-08-31"))
const g = 9.81; const Ω = 7.292e-5; const Rearth = 6.371e6
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
date_of(t) = DateTime(1958, 1, 1) + Second(round(Int, t))
months = collect(Date(FIRST):Month(1):Date(LAST)); nm = length(months)
monthidx(d) = findfirst(==(Date(year(d), month(d), 1)), months)

# ---- wind stress magnitude over 40–60° S, monthly ----
CD(U) = 1e-3 * (2.7 / max(U, 0.5) + 0.142 + 0.0764 * U)        # neutral drag coefficient, Large & Yeager (2004)
τsum = zeros(nm); τcnt = zeros(Int, nm)
for yr in year(FIRST):year(LAST)
    fu = joinpath(JRA, "uas_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-5-0_gr_$(yr)01010000-$(yr)12312100.nc")
    NCDataset(fu) do du; NCDataset(replace(fu, "uas_" => "vas_")) do dv
        lat = du["lat"][:]; js = findall(l -> -60 <= l <= -40, lat); w = cosd.(lat[js]) ./ sum(cosd.(lat[js]))
        times = du["time"][:]
        u = Float32.(du["uas"][:, js, :]); v = Float32.(dv["vas"][:, js, :])
        for k in eachindex(times)
            im = monthidx(times[k]); isnothing(im) && continue
            τ = 0.0
            for (jj, wj) in enumerate(w)
                s = 0.0
                for i in axes(u, 1)
                    U = sqrt(u[i, jj, k]^2 + v[i, jj, k]^2); s += 1.22 * CD(U) * U^2
                end
                τ += wj * s / size(u, 1)
            end
            τsum[im] += τ; τcnt[im] += 1
        end
    end; end
    println("wind $yr done")
end
τm = τsum ./ max.(τcnt, 1)

# ---- monthly 40–60° S EKE for each member ----
function read_stack(dir, names)
    found = Dict{Int, Any}(); rows = Int[]
    for f in sort(readdir(dir; join = true))
        jldopen(f) do fh
            isempty(fh["times"]) && return
            rows = fh["rows"]; arrays = [fh[n] for n in names]; gm = haskey(fh, "gmean") ? fh["gmean"] : nothing
            for (k, t) in enumerate(fh["times"])
                FIRST <= date_of(t) <= LAST || continue
                found[round(Int, t / (5 * 86400))] = [gm === nothing ? A[:, :, k] : A[:, :, k] .- Float32(gm[k]) for A in arrays]
            end
        end
    end
    slots = sort(collect(keys(found)))
    return slots, [cat((found[s][q] for s in slots)...; dims = 3) for q in eachindex(names)], rows
end
include(joinpath(@__DIR__, "ryf_clim.jl"))      # EDDY=ryfclim: eddy part relative to the RYF climatology
const EDDYTXT = get(ENV, "EDDY", "trend") == "ryfdrift_mean" ? "u' = u_m minus its time mean over the whole record, where u_m = u minus the RYF control's 5-day climatology (years 78–87) and its linear drift" : get(ENV, "EDDY", "trend") == "ryfdrift" ? "departure from the RYF control's 5-day climatology (years 78–87) for the same day of the year plus the control's own linear drift" : get(ENV, "EDDY", "trend") == "ryfclim_trend" ? "departure from the RYF control's 5-day climatology (years 78–87) for the same day of the year, then from each member's own mean and linear trend of what is left" : get(ENV, "EDDY", "trend") == "ryfclim" ? "departure from the RYF control's 5-day climatology (years 78–87) for the same day of the year" : "departure from each member's own mean and linear trend"
function remove_slow!(A, slots)
    τ = Float32.(slots .- mean(slots)); τ ./= sqrt(sum(τ .^ 2))
    Threads.@threads for j in axes(A, 2)
        for i in axes(A, 1); x = @view A[i, j, :]; x .-= mean(x); x .-= sum(x .* τ) .* τ; end
    end
end
function band_eke_series(kind, m)
    names = kind == "ssh" ? ["ssh"] : ["u_0000m", "v_0000m"]
    slots, st, rows = read_stack(joinpath(G, "outputs", kind == "ssh" ? "_hogg_ssh" : "_hogg_vel", m), names)
    (get(ENV, "EDDY", "trend") in ("ryfclim", "ryfclim_trend", "ryfdrift", "ryfdrift_mean") && subtract_ryf_clim!(st, slots, rows, names, m); get(ENV, "EDDY", "trend") in ("trend", "ryfclim_trend") && foreach(A -> remove_slow!(A, slots), st))
    nx = size(st[1], 1); ny = length(rows)
    φ = deg2rad.(c["lat"][:, rows]); f = 2Ω .* sin.(φ); ocean = c["bottom"][:, rows] .< -0.5; area = c["area"][:, rows]
    good = falses(nx, ny)
    for j in 2:ny - 1, i in 1:nx
        good[i, j] = ocean[i, j] && ocean[mod1(i - 1, nx), j] && ocean[mod1(i + 1, nx), j] && ocean[i, j - 1] && ocean[i, j + 1]
    end
    good .&= (-60 .<= rad2deg.(φ) .<= -40)
    W = area .* good; W ./= sum(W); dλ = deg2rad(360 / nx)
    e5 = zeros(length(slots))
    Threads.@threads for k in eachindex(slots)
        s = 0.0
        for j in 2:ny - 1, i in 1:nx
            good[i, j] || continue
            if kind == "ssh"
                η = st[1]
                ∂x = (η[mod1(i + 1, nx), j, k] - η[mod1(i - 1, nx), j, k]) / (2 * Rearth * cos(φ[i, j]) * dλ)
                ∂y = (η[i, j + 1, k] - η[i, j - 1, k]) / (Rearth * (φ[i, j + 1] - φ[i, j - 1]))
                s += W[i, j] * 0.5 * ((g / f[i, j] * ∂y)^2 + (g / f[i, j] * ∂x)^2)
            else
                s += W[i, j] * 0.5 * (st[1][i, j, k]^2 + st[2][i, j, k]^2)
            end
        end
        e5[k] = s
    end
    em = zeros(nm); cnt = zeros(Int, nm)                         # monthly: average of the 5-day records in each month
    for (k, sl) in enumerate(slots)
        im = monthidx(Date(date_of((sl + 0.5) * 5 * 86400)))
        isnothing(im) || (em[im] += e5[k]; cnt[im] += 1)
    end
    return ifelse.(cnt .> 0, em ./ max.(cnt, 1), NaN)
end

roll4(x) = [t - 2 >= 1 && t + 1 <= length(x) ? mean(x[t - 2:t + 1]) : NaN for t in eachindex(x)]
deseason(x, clim_from) = (cl = [mean(filter(isfinite, clim_from[[month(d) == mo for d in months]])) for mo in 1:12];
                          x .- [cl[month(d)] for d in months])
lag1(x) = cor(x[1:end-1], x[2:end])
function lagcorr(τa, e, L)                                        # EKE lags wind by L months
    ok = [t for t in 1:nm - L if isfinite(τa[t]) && isfinite(e[t + L])]
    x = τa[ok]; y = e[ok .+ L]; r = cor(x, y)
    r1, r2 = lag1(y), lag1(x); Ne = length(ok) * (1 - r1 * r2) / (1 + r1 * r2)
    return r, r * sqrt(Ne) / sqrt(1 - r^2)
end

τa = roll4(deseason(τm, τm))
lags = 0:36
for kind in ("ssh", "vel")
    E = Dict(m => band_eke_series(kind, m) for m in MEMBERS)
    emraw = mean(E[m] for m in MEMBERS)
    A = Dict(m => roll4(deseason(E[m], emraw)) for m in MEMBERS)       # ensemble-mean seasonal cycle removed
    EM = mean(A[m] for m in MEMBERS)
    ok = isfinite.(EM)
    ε2 = mean([var([A[m][t] for m in MEMBERS]) for t in findall(ok)]); σ2 = max(var(EM[ok]) - ε2 / length(MEMBERS), 0)
    @printf("%s: 40–60° S EKE anomaly (4-month means): R_i = %.2f (Hogg et al.: 0.82); mean EKE %.4f m²/s²\n", kind, ε2 / (ε2 + σ2), mean(filter(isfinite, emraw)))
    rEM = [lagcorr(τa, EM, L) for L in lags]
    @printf("   ensemble mean: max r %.2f at lag %d months (T = %.1f)\n", maximum(first.(rEM)), lags[argmax(first.(rEM))], rEM[argmax(first.(rEM))][2])

    fig = Figure(size = (1400, 560), fontsize = 15)
    yrs = [year(d) + (month(d) - 0.5) / 12 for d in months]
    ax = Axis(fig[1, 1]; title = "(a) Eddy Kinetic Energy Anomaly", ylabel = "Eddy KE (m²/s²)", xlabel = "Year",
              ylabelcolor = :red, yticklabelcolor = :red)
    axw = Axis(fig[1, 1]; yaxisposition = :right, ylabel = "Wind Stress (N/m²)")
    hidespines!(axw); hidexdecorations!(axw); linkxaxes!(ax, axw)
    for m in MEMBERS; lines!(ax, yrs, A[m]; color = :gray55, linewidth = 1); end
    lines!(ax, yrs, EM; color = :red, linewidth = 3, label = "EKE")
    lines!(axw, yrs, τa; color = :black, linewidth = 1.5, label = "wind")
    axislegend(ax; position = :lt, framevisible = true); axislegend(axw; position = :rt, framevisible = true)
    emax = maximum(abs, filter(isfinite, vcat((A[m] for m in MEMBERS)...))); ylims!(ax, -1.1emax, 1.1emax)
    wmax = maximum(abs, filter(isfinite, τa)); ylims!(axw, -1.1wmax, 1.1wmax)
    ax2 = Axis(fig[1, 2]; title = "(b) Lag Correlation", xlabel = "Months", ylabel = "Correlation", xticks = 0:12:36)
    for m in MEMBERS; lines!(ax2, collect(lags), first.([lagcorr(τa, A[m], L) for L in lags]); color = :gray55, linewidth = 1); end
    sig = [abs(T) > 2 for (r, T) in rEM]
    for k in findall(sig)                                            # pale thick band where significant
        k < length(lags) && sig[k + 1] && lines!(ax2, [lags[k], lags[k + 1]], [rEM[k][1], rEM[k + 1][1]]; color = (:red, 0.35), linewidth = 9)
    end
    lines!(ax2, collect(lags), first.(rEM); color = :red, linewidth = 2.5, label = "Ensemble mean")
    lines!(ax2, [NaN], [NaN]; color = (:red, 0.35), linewidth = 9, label = "Significant")
    lines!(ax2, [NaN], [NaN]; color = :gray55, label = "Members")
    hlines!(ax2, [0]; color = :gray70); axislegend(ax2; position = :rt)
    colsize!(fig.layout, 1, Relative(0.68))
    Label(fig[2, :], "Southern Ocean (40–60° S). EKE " * (kind == "ssh" ? "from 5-day SSH (geostrophic), as in Hogg et al." : "from the model's own 5-day surface velocities") *
          "; eddy part = " * EDDYTXT * "; $(length(MEMBERS)) members ($(join(MEMBERS, ", "))), $(Date(FIRST))–$(Date(LAST)); seasonal cycle removed, 4-month rolling mean. " *
          "Wind stress |τ| from the JRA55-do 10 m winds (bulk formula, same for all members). No observed EKE: satellite altimetry starts in 1993.",
          fontsize = 11, color = :gray30, tellwidth = false, word_wrap = true)
    out = eddy_sfx(joinpath(G, "figures", "ensemble", kind == "ssh" ? "hogg2022_fig2_copy.png" : "hogg2022_fig2_copy_modelvel.png"))
    save(out, fig; px_per_unit = 1.3); println("saved ", out)
    jldsave(replace(out, ".png" => "_data.jld2"); months, A, EM, τa, lags, rEM)
end
