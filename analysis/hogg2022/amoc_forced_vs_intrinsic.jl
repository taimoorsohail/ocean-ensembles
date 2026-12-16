# Forced versus intrinsic (chaotic) variability of the Atlantic overturning (AMOC) at 26.5° N (2026-12-14).
# Every member feels the same atmosphere, so:
#   forced signal      = the ensemble mean, ⟨ψ⟩(t)
#   intrinsic variance = the spread across members at each date, σ²(t) (n − 1), averaged over time
#   forced variance    = the variance in time of the ensemble mean, minus σ²/n (the part of the mean's wiggles
#                        that is only left-over member noise, because n is finite)
# Both are computed after averaging each member over a sliding window L (5 days up to 2 years), so the figure shows
# which timescales the atmosphere sets and which the ocean's own chaos sets.
# ψ = maximum of the Atlantic overturning streamfunction in depth at 26.5° N, 5-day means (latitude_transports files).
# Two member sets, because the members have reached different dates:
#   "wide": every date where at least MIN_WIDE members have data (about 14-16 members, 1960-1962)
#   "long": the four leading members m01, m02, m11, m12 (1960-1968)
# The RYF control (repeated 1990-91 atmosphere, run 50, ~1.8 years) gives the intrinsic variance with no
# year-to-year forcing, as a check.
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/amoc_forced_vs_intrinsic.jl
include("/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/analysis/ensemble/EnsembleToolkit.jl")
using .EnsembleToolkit
using CairoMakie, Statistics, Printf

const YEAR = 365 * 86400.0
const DT = 5 * 86400.0
const MIN_WIDE = parse(Int, get(ENV, "MIN_WIDE", "12"))
const START = 1960 + 2 / 12          # skip 1958-59: the two seed groups were still adjusting from their start
spartan = ["IAF_m$(lpad(i, 2, '0'))" for i in (1, 2, 3, 4, 7, 8, 9, 10, 11, 12)]
gadi = ["IAF_m$(lpad(i, 2, '0'))" for i in (5, 6, 13, 14, 15, 16, 17, 18, 19, 20)]   # copied to outputs/_gadi_lt
long_set = ["IAF_m01", "IAF_m02", "IAF_m11", "IAF_m12"]

function amoc(run)
    s = overturning_series(run)
    good = s.seconds .> 4.5 * 86400                    # full 5-day windows only
    return (t = s.t[good], values = s.ψ[good])
end
series = Dict{String, Any}()
for m in spartan; series[m] = amoc(m); end
for m in gadi; series[m] = amoc("_gadi_lt/$m"); end
filter!(kv -> !isempty(kv[2].t), series)
E = ensemble_matrix(series)
years = 1958 .+ E.dates ./ YEAR
println("members with AMOC data: ", length(E.members), "; dates ", round(first(years); digits = 2), "–", round(last(years); digits = 2))

# centred sliding mean of window k records along time; NaN unless the whole window has data
function sliding(X, k)
    k == 1 && return copy(X)
    Y = fill(NaN, size(X)); h = k ÷ 2
    for j in axes(X, 2), i in 1 + h:size(X, 1) - (k - 1 - h)
        w = @view X[i - h:i + (k - 1 - h), j]
        all(isfinite, w) && (Y[i, j] = mean(w))
    end
    return Y
end

# Forced and intrinsic variance from a (date × member) matrix: use dates where at least nmin members are present
function partition(X, nmin)
    rows = [i for i in axes(X, 1) if count(isfinite, X[i, :]) >= nmin]
    length(rows) < 3 && return (forced = NaN, forced_noseason = NaN, intrinsic = NaN, nrows = 0, n = 0)
    μ = [mean(filter(isfinite, X[i, :])) for i in rows]
    σ² = [var(filter(isfinite, X[i, :])) for i in rows]
    n = [count(isfinite, X[i, :]) for i in rows]
    intrinsic = mean(σ²)
    forced = var(μ) - mean(σ² ./ n)
    # the same with the mean seasonal cycle of the ensemble mean taken out (73 five-day slots per year)
    slot = [mod(round(Int, E.dates[i] / DT), 73) for i in rows]
    clim = Dict(s => mean(μ[slot .== s]) for s in unique(slot))
    anomaly = μ .- [clim[s] for s in slot]
    forced_noseason = var(anomaly) - mean(σ² ./ n)
    return (; forced, forced_noseason, intrinsic, nrows = length(rows), n = round(Int, mean(n)))
end

after = years .>= START
windows = [(1, "5 d"), (6, "30 d"), (18, "90 d"), (73, "1 yr"), (146, "2 yr")]
wide_X = E.X[after, :]; wide_X[[count(isfinite, wide_X[i, :]) < MIN_WIDE for i in axes(wide_X, 1)], :] .= NaN
long_cols = [findfirst(==(m), E.members) for m in long_set]
long_X = E.X[after, long_cols]
E = (dates = E.dates[after], members = E.members, X = E.X[after, :])      # partition() reads the dates
results = Dict{String, Any}()
for (name, X, nmin) in (("wide", wide_X, MIN_WIDE), ("long", long_X, 4))
    results[name] = [partition(sliding(X, k), nmin) for (k, _) in windows]
    span = [i for i in axes(X, 1) if count(isfinite, X[i, :]) >= nmin]
    @printf("%s set: %d members on average, %.2f–%.2f\n", name, round(Int, mean(count(isfinite, X[i, :]) for i in span)),
            1958 + E.dates[first(span)] / YEAR, 1958 + E.dates[last(span)] / YEAR)
    for ((k, label), r) in zip(windows, results[name])
        @printf("  L = %-5s intrinsic σ %.2f Sv | forced σ %.2f Sv (%.2f without the seasonal cycle) | intrinsic share %.0f%% (%.0f%%) | %d dates\n",
                label, sqrt(max(r.intrinsic, 0)), sqrt(max(r.forced, 0)), sqrt(max(r.forced_noseason, 0)),
                100 * r.intrinsic / (r.intrinsic + max(r.forced, 0)), 100 * r.intrinsic / (r.intrinsic + max(r.forced_noseason, 0)), r.nrows)
    end
end

# Control: its variance about its own mean seasonal cycle is all intrinsic (the atmosphere repeats every year)
c = amoc("RYF_control")
control_sd = Float64[]
for (k, label) in windows
    y = sliding(reshape(c.values, :, 1), k)[:, 1]
    slot = mod.(round.(Int, c.t ./ DT), 73)
    good = isfinite.(y)
    if count(good) < 30 || k * DT > 0.5 * (c.t[end] - c.t[1])
        push!(control_sd, NaN); continue
    end
    a = y[good]; s = slot[good]
    clim = Dict(q => mean(a[s .== q]) for q in unique(s))
    push!(control_sd, std(a .- [clim[q] for q in s]))
end
println("control (", round((c.t[end] - c.t[1]) / YEAR; digits = 1), " years): σ about its seasonal cycle by window = ", round.(control_sd; digits = 2))

# ---------- figure ----------
Ewide = ensemble_matrix(series)
yrs = 1958 .+ Ewide.dates ./ YEAR
fig = Figure(size = (1500, 1500), fontsize = 15)
ax1 = Axis(fig[1, 1:2]; title = "AMOC at 26.5° N: members (grey), ensemble mean (black) ± 1σ spread (shading, ≥ 4 members)", ylabel = "Sv")
for j in axes(Ewide.X, 2)
    good = isfinite.(Ewide.X[:, j])
    lines!(ax1, yrs[good], Ewide.X[good, j]; color = (:gray50, 0.35), linewidth = 0.6)
end
n = [count(isfinite, Ewide.X[i, :]) for i in axes(Ewide.X, 1)]
μ = [n[i] >= 4 ? mean(filter(isfinite, Ewide.X[i, :])) : NaN for i in eachindex(n)]
σ = [n[i] >= 4 ? std(filter(isfinite, Ewide.X[i, :])) : NaN for i in eachindex(n)]
band!(ax1, yrs, μ .- σ, μ .+ σ; color = (:black, 0.2)); lines!(ax1, yrs, μ; color = :black, linewidth = 1.2)
vlines!(ax1, [START]; color = :firebrick, linestyle = :dash)
ax2 = Axis(fig[2, 1:2]; title = "Intrinsic spread σ(t) of 5-day AMOC (left) and number of members (right)", ylabel = "σ (Sv)", xlabel = "year")
linkxaxes!(ax1, ax2)
lines!(ax2, yrs, σ; color = :black)
ax2b = Axis(fig[2, 1:2]; yaxisposition = :right, ylabel = "members"); hidespines!(ax2b); hidexdecorations!(ax2b)
lines!(ax2b, yrs, n; color = :steelblue); linkxaxes!(ax2, ax2b)

labels = last.(windows); xs = 1:length(windows)
for (col, name, title) in ((1, "wide", "all members with data (≥ $MIN_WIDE)"), (2, "long", "m01, m02, m11, m12"))
    # the wide set covers only ~2.5 years: windows of a year or more leave too few independent values
    keep = name == "wide" ? (1:3) : (1:length(windows))
    r = results[name][keep]; xs = collect(keep)
    a = Axis(fig[3, col]; title = "σ by averaging window L: $title", ylabel = "Sv", xticks = (xs, labels[xs]), yscale = log10)
    scatterlines!(a, xs, sqrt.(max.([q.intrinsic for q in r], 1e-6)); color = :firebrick, label = "intrinsic (spread)")
    scatterlines!(a, xs, sqrt.(max.([q.forced for q in r], 1e-6)); color = :black, label = "forced (ensemble mean)")
    scatterlines!(a, xs, sqrt.(max.([q.forced_noseason for q in r], 1e-6)); color = :black, linestyle = :dash, label = "forced, seasonal cycle removed")
    good = isfinite.(control_sd)
    col == 1 && axislegend(a; position = :lb, framevisible = false, labelsize = 12)
    b = Axis(fig[4, col]; title = "intrinsic share σ²_I / (σ²_I + σ²_F)", ylabel = "%", xticks = (xs, labels[xs]), limits = (nothing, (0, 100)))
    share(f) = [100 * q.intrinsic / (q.intrinsic + max(f(q), 0)) for q in r]
    scatterlines!(b, xs, share(q -> q.forced); color = :black, label = "with seasonal cycle")
    scatterlines!(b, xs, share(q -> q.forced_noseason); color = :black, linestyle = :dash, label = "seasonal cycle removed")
    hlines!(b, [50]; color = :gray, linestyle = :dot)
    col == 1 && axislegend(b; position = :lt, framevisible = false, labelsize = 12)
end
Label(fig[0, :], "AMOC at 26.5° N: atmosphere-forced signal versus intrinsic ocean variability", fontsize = 18)
Label(fig[5, :], "Each member is first averaged over a centred sliding window L. Intrinsic = time mean of the spread σ² across members; forced = variance in time of the ensemble mean minus σ²/n. " *
      "Dates after the red line (Mar 1960) only. The wide set spans only ~2.5 years, so it stops at L = 90 days.", fontsize = 11, color = :gray30, tellwidth = false)
out = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/figures/ensemble/amoc_forced_vs_intrinsic.png"
save(out, fig; px_per_unit = 1.3); println("saved ", out)

# ---------- second figure: σ_I and σ_F on their own ----------
# (a) σ_I and σ_F against the averaging window, both member sets
# (b) how they change in time for the long set: each member averaged over 90 days; σ_I(t) = spread across members,
#     σ_F(t) = standard deviation of the ensemble mean (seasonal cycle removed) over a sliding 1-year span,
#     minus the member noise σ_I²/n; both smoothed over the same 1-year span
fig2 = Figure(size = (1400, 1000), fontsize = 16)
a = Axis(fig2[1, 1]; title = "σ_I (intrinsic) and σ_F (forced) of AMOC at 26.5° N by averaging window", xlabel = "averaging window L",
         ylabel = "Sv", xticks = (1:length(windows), last.(windows)), yscale = log10)
for (name, style, lab) in (("long", :solid, "m01, m02, m11, m12, 1960–68"), ("wide", :dash, "≈15 members, 1960–62"))
    r = results[name]; keep = name == "wide" ? (1:3) : (1:length(windows))
    scatterlines!(a, collect(keep), sqrt.(max.([q.intrinsic for q in r[keep]], 1e-6)); color = :firebrick, linestyle = style, markersize = 10, label = "σ_I, $lab")
    scatterlines!(a, collect(keep), sqrt.(max.([q.forced for q in r[keep]], 1e-6)); color = :black, linestyle = style, markersize = 10, label = "σ_F, $lab")
end
axislegend(a; position = :rt, framevisible = false)

X90 = sliding(long_X, 18)
t90 = 1958 .+ E.dates ./ YEAR
ok = [all(isfinite, X90[i, :]) for i in axes(X90, 1)]
μ90 = [ok[i] ? mean(X90[i, :]) : NaN for i in axes(X90, 1)]
s2 = [ok[i] ? var(X90[i, :]) : NaN for i in axes(X90, 1)]
slot = mod.(round.(Int, E.dates ./ DT), 73)
clim = Dict(q => mean(filter(isfinite, μ90[slot .== q])) for q in unique(slot))
anom = μ90 .- [clim[q] for q in slot]
span = 73; h = span ÷ 2
σI_t = fill(NaN, length(t90)); σF_t = fill(NaN, length(t90))
for i in 1 + h:length(t90) - h
    w = i - h:i + h
    all(ok[w]) || continue
    σI_t[i] = sqrt(mean(s2[w]))
    σF_t[i] = sqrt(max(var(anom[w]) - mean(s2[w]) / 4, 0))
end
b = Axis(fig2[2, 1]; title = "σ_I(t) and σ_F(t) for 90-day means (m01, m02, m11, m12; 1-year sliding span; seasonal cycle removed from σ_F)",
         xlabel = "year", ylabel = "Sv")
lines!(b, t90, σI_t; color = :firebrick, linewidth = 2, label = "σ_I (spread across members)")
lines!(b, t90, σF_t; color = :black, linewidth = 2, label = "σ_F (variability of the ensemble mean)")
Legend(fig2[3, 1], b; orientation = :horizontal, framevisible = false)
out2 = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/figures/ensemble/amoc_sigmaI_sigmaF.png"
save(out2, fig2; px_per_unit = 1.3); println("saved ", out2)

# ---------- third figure: variability WITHIN back-to-back windows (user's definition, 2026-12-14) ----------
# Cut the record into back-to-back blocks of length L. In each block where every member has every value:
#   σ_F block = standard deviation in time of the ensemble mean EM within the block
#   σ_I block = standard deviation in time of (member − EM) within the block, averaged over members
#               (times √(n/(n−1)), because EM itself contains each member)
# then average the block values: σ(L) = mean over blocks. Like numpy's np.std, no n−1 in time.
# This is the variability on timescales SHORTER than L, so it grows with L.
within_windows = [(6, "30 d"), (18, "90 d"), (73, "1 yr"), (146, "2 yr")]
function within(X, k)
    n = size(X, 2); F = Float64[]; I = Float64[]
    for i0 in 1:k:size(X, 1) - k + 1
        B = X[i0:i0 + k - 1, :]
        all(isfinite, B) || continue
        em = vec(mean(B; dims = 2))
        push!(F, std(em; corrected = false))
        push!(I, sqrt(n / (n - 1)) * mean(std(B[:, j] .- em; corrected = false) for j in 1:n))
    end
    return (forced = isempty(F) ? NaN : mean(F), intrinsic = isempty(I) ? NaN : mean(I), blocks = length(F))
end
# the wide set needs a fixed group of members for whole blocks: use the members present on every date of 1960.2-1962.5
wide_rows = [i for i in axes(E.X, 1) if 1960.18 <= 1958 + E.dates[i] / YEAR <= 1962.5]
wide_cols = [j for j in axes(E.X, 2) if all(isfinite, E.X[wide_rows, j])]
println("within-window wide set: ", length(wide_cols), " members (", join(E.members[wide_cols], " "), ")")
fig3 = Figure(size = (1100, 700), fontsize = 16)
a3 = Axis(fig3[1, 1]; title = "AMOC at 26.5° N: variability within back-to-back windows of length L", xlabel = "window L",
          ylabel = "mean over windows of σ within the window (Sv)", xticks = (1:length(within_windows), last.(within_windows)))
for (X, style, lab, keep) in ((long_X, :solid, "m01, m02, m11, m12, 1960–68", 1:4),
                              (E.X[wide_rows, wide_cols], :dash, "$(length(wide_cols)) members, 1960–62", 1:3))
    r = [within(X, k) for (k, _) in within_windows[keep]]
    xs = collect(keep)
    scatterlines!(a3, xs, [q.intrinsic for q in r]; color = :firebrick, linestyle = style, markersize = 11, label = "σ_I, $lab")
    scatterlines!(a3, xs, [q.forced for q in r]; color = :black, linestyle = style, markersize = 11, label = "σ_F, $lab")
    for ((k, label), q) in zip(within_windows[keep], r)
        @printf("within %-5s %-28s σ_F %.2f Sv  σ_I %.2f Sv  (%d windows)\n", label, lab, q.forced, q.intrinsic, q.blocks)
    end
end
axislegend(a3; position = :lt, framevisible = false)
Label(fig3[2, 1], "σ_F: std in time of the ensemble mean inside each window; σ_I: std in time of each member's departure from the ensemble mean inside each window " *
      "(× √(n/(n−1))), averaged over members; both then averaged over all windows. From Mar 1960. The ensemble mean of n members still carries member noise of about σ_I/√n.",
      fontsize = 11, color = :gray30, tellwidth = false, word_wrap = true)
out3 = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/figures/ensemble/amoc_sigma_within_windows.png"
save(out3, fig3; px_per_unit = 1.3); println("saved ", out3)

# ---------- fourth figure: SLIDING version of the within-window σ (user, 2026-12-14) ----------
# For each window length L, slide a centred window along the 5-day means one step at a time. At each position:
#   σ_F(t; L) = std in time of the ensemble mean within the window (np.std, no n−1)
#   σ_I(t; L) = std in time of (member − ensemble mean) within the window, averaged over members, × √(n/(n−1))
# Each curve is the high-pass (shorter than L) variability around date t. Members: m01, m02, m11, m12.
function sliding_within(X, k)
    n = size(X, 2); h = k ÷ 2
    F = fill(NaN, size(X, 1)); I = fill(NaN, size(X, 1))
    for i in 1 + h:size(X, 1) - (k - 1 - h)
        B = X[i - h:i + (k - 1 - h), :]
        all(isfinite, B) || continue
        em = vec(mean(B; dims = 2))
        F[i] = std(em; corrected = false)
        I[i] = sqrt(n / (n - 1)) * mean(std(B[:, j] .- em; corrected = false) for j in 1:n)
    end
    return F, I
end
tl = 1958 .+ E.dates ./ YEAR
colors4 = [:steelblue, :seagreen, :darkorange, :firebrick]
fig4 = Figure(size = (1400, 1150), fontsize = 16)
aF = Axis(fig4[1, 1]; title = "σ_F(t): variability of the ensemble mean within a sliding window of length L", ylabel = "Sv")
aI = Axis(fig4[2, 1]; title = "σ_I(t): intrinsic variability (members about the ensemble mean) within the same windows", ylabel = "Sv")
aR = Axis(fig4[3, 1]; title = "R = σ_I² / σ_F²  (above 1: intrinsic variance larger than forced)", ylabel = "R", xlabel = "year", yscale = log10)
linkxaxes!(aF, aI, aR)
for ((k, label), c) in zip(within_windows, colors4)
    Fs, Is = sliding_within(long_X, k)
    lines!(aF, tl, Fs; color = c, linewidth = 1.8, label = "L = $label")
    lines!(aI, tl, Is; color = c, linewidth = 1.8)
    lines!(aR, tl, max.(Is .^ 2 ./ Fs .^ 2, 1e-3); color = c, linewidth = 1.8)
end
hlines!(aR, [1]; color = :black, linestyle = :dash)
Legend(fig4[4, 1], aF; orientation = :horizontal, framevisible = false)
Label(fig4[5, 1], "AMOC = maximum Atlantic overturning in depth at 26.5° N, 5-day means, m01, m02, m11, m12, from Mar 1960. Centred windows move one 5-day step at a time; " *
      "a curve starts and ends half a window in. The ensemble mean of 4 members still carries member noise of about σ_I/2.",
      fontsize = 11, color = :gray30, tellwidth = false, word_wrap = true)
out4 = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/figures/ensemble/amoc_sigma_sliding_windows.png"
save(out4, fig4; px_per_unit = 1.3); println("saved ", out4)
