# Ensemble diagnostics of the IAF ensemble, in tiers (see EnsembleToolkit.jl for the framework and data flow).
#   Tier 0  health of each member: progress, global heat and salt content and volume minus the control,
#           and members more than 3 standard deviations from the rest of the ensemble.
#   Tier 1  ensemble mean and spread through time: SST, SSS, mixed layer, heat content in depth bands, sea-ice
#           extent, the Atlantic overturning at 26.5° N, and the surface eddy kinetic energy of the spread.
#   Tier 2  maps for one year: ensemble mean and intrinsic spread σ_I (from the 5-day ensemble statistics), and
#           the ratio R = σ_I² / σ_F² of annual means once several complete years exist.
#   Tier 3  growth of the spread after the seeds (global and by latitude), and March versus September seeds.
#   Tier 4  is the ensemble large enough: how the estimated spread settles as members are added.
# Figures go to gadi-ensembles/figures/ensemble/; a short text report is printed and saved there.
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/ensemble/ensemble_diagnostics.jl [tiers...]
# e.g. "... ensemble_diagnostics.jl 0 1" for the daily tiers only; no arguments runs every tier.
# Optional settings (environment variables), e.g. to look at the members that are furthest along:
#   ENSEMBLE_MEMBERS="IAF_m01 IAF_m02 IAF_m11 IAF_m12"   only these members; tiers 2 and 3 then use their 5-day
#                                                       statistics before they are final (EnsembleToolkit.preview!)
#   ENSEMBLE_START=1960-01-01                           only model dates from this day on
#   ENSEMBLE_FIGURES=from1960_4members                  a subfolder of figures/ensemble for the figures and report
include(joinpath(@__DIR__, "EnsembleToolkit.jl"))
using .EnsembleToolkit
using .EnsembleToolkit: WINDOW, LAT_EDGES
using CairoMakie, Dates, Printf, Statistics, Random, JLD2

const FIGURES = joinpath(ROOT, "figures", "ensemble", get(ENV, "ENSEMBLE_FIGURES", ""))
const CHOSEN = split(get(ENV, "ENSEMBLE_MEMBERS", ""))
const START = haskey(ENV, "ENSEMBLE_START") ? model_time(DateTime(ENV["ENSEMBLE_START"])) : -Inf
const START_YEAR = haskey(ENV, "ENSEMBLE_START") ? year(DateTime(ENV["ENSEMBLE_START"])) : 1958
# With a chosen set of members, tiers 2 and 3 read a preview of their statistics (made below) instead of the finalized ones
const STATS_ROOT = isempty(CHOSEN) ? ENSEMBLE_DIR : joinpath(ENSEMBLE_DIR, "preview", get(ENV, "ENSEMBLE_FIGURES", "chosen"))
mkpath(FIGURES)
const TIERS = isempty(ARGS) ? [0, 1, 2, 3, 4] : parse.(Int, ARGS)
const CONTROL = "RYF_control"
const CONTROL_OFFSET = 89 * 365 * 86400.0      # member time t ↔ control time t + 89 model years (seed year 89)
const ρc = 1026.0 * 3991.87                    # the model's reference density × heat capacity (J m⁻³ K⁻¹)
const MONTH = 365.2425 / 12 * 86400
const COHORT_COLOR = Dict(:march => :steelblue, :september => :darkorange)
const REPORT = IOBuffer()
report(args...) = (s = string(args...); println(s); println(REPORT, s))

active_members = filter(m -> isfile(joinpath(OUTPUTS, m, "model_date.txt")) || isdir(joinpath(POSTPROCESSED, m)), members())
isempty(CHOSEN) || (active_members = filter(in(CHOSEN), active_members))
report("# IAF ensemble diagnostics, ", Dates.format(now(), "yyyy-mm-dd HH:MM"))
report("Members with output: ", join(active_members, " "))
isfinite(START) && report("Model dates from ", Date(model_date(START)), " on")

# Members' time series from START on, aligned records only. Members started out writing averages counted from
# their own seed day and were later switched to the common windows of every member (5 days, or 365/12 days for
# sea ice, counted from 1 Jan 1958). Only records that end a common window and come exactly one window after the
# member's previous record are kept, so every value averages the same days in every member (the short window
# written when a member switched is dropped too).
const ICE_STEP = 365 / 12 * 86400
ends_common_window(t, step) = abs(t - round(t / step) * step) < 60
function aligned(s; step = WINDOW)
    keep = [s.t[i] >= START && ends_common_window(s.t[i], step) && i > 1 && abs(s.t[i] - s.t[i-1] - step) < 60 for i in eachindex(s.t)]
    return (t = s.t[keep], values = s.values[keep])
end
member_series(m, names; step = WINDOW) = Dict(k => aligned(v; step) for (k, v) in run_series(m, names))

if !isempty(CHOSEN) && any(in((2, 3)), TIERS)
    used = preview!(STATS_ROOT; members = active_members, start = START)
    report(isempty(used) ? "No 5-day dates with statistics of exactly these members." :
           "5-day statistics of exactly these members: $(length(used)) dates, $(Date(model_date(first(used)))) to $(Date(model_date(last(used))))")
end

x_axis(t) = datetime2unix.(model_date.(t)) ./ 86400 ./ 365.2425 .+ 1970   # decimal years
function decimal_year_ticks!(ax)
    ax.xtickformat = xs -> [@sprintf("%.1f", x) for x in xs]
end
wet_area(depth) = (c = grid_coords(); sum(c["area"][c["bottom"] .< -max(depth, 0.5)]))

# Gaps where a series has no value, so lines are not drawn across them
function with_gaps(dates, values)
    isempty(dates) && return (Float64[], Float64[])
    step = minimum(diff(dates); init = Inf)
    x = Float64[]; y = Float64[]
    for i in eachindex(dates)
        i > 1 && dates[i] - dates[i-1] > 1.5step && (push!(x, NaN); push!(y, NaN))
        push!(x, dates[i]); push!(y, values[i])
    end
    return x, y
end
gap_lines!(ax, dates, values; kw...) = ((x, y) = with_gaps(dates, values); lines!(ax, [isnan(τ) ? NaN : x_axis(τ) for τ in x], y; kw...))

# Ensemble statistics at each date: mean and standard deviation of all members and of each seed group
function ensemble_statistics(E; scale = 1.0, offset = 0.0)
    X = (E.X .- offset) .* scale
    groups = Dict(:all => collect(eachindex(E.members)),
                  :march => findall(m -> cohort_of(m) == :march, E.members),
                  :september => findall(m -> cohort_of(m) == :september, E.members))
    stats = Dict{Symbol, Any}()
    for (g, cols) in groups
        values = [filter(isfinite, X[i, cols]) for i in eachindex(E.dates)]
        stats[g] = (n = length.(values), μ = [isempty(v) ? NaN : mean(v) for v in values], σ = [length(v) > 1 ? std(v) : NaN for v in values])
    end
    return X, stats
end

# Left: members (thin, coloured by seed group), seed-group means (dashed) and the ensemble mean ± 1σ (≥ 3 members).
# Right: the spread σ through time, for all members and each seed group (≥ 2 members).
function ensemble_panel!(ax, E; scale = 1.0, offset = 0.0, spread_ax = nothing)
    X, stats = ensemble_statistics(E; scale, offset)
    for (k, m) in enumerate(E.members)
        good = isfinite.(X[:, k])
        count(good) > 1 && gap_lines!(ax, E.dates[good], X[good, k]; color = (COHORT_COLOR[cohort_of(m)], 0.5), linewidth = 1)
    end
    for c in (:march, :september)
        good = isfinite.(stats[c].μ)
        count(good) > 1 && gap_lines!(ax, E.dates[good], stats[c].μ[good]; color = COHORT_COLOR[c], linewidth = 2, linestyle = :dash)
    end
    a = stats[:all]; ok = a.n .>= 3
    if count(ok) > 1
        x, lo = with_gaps(E.dates[ok], a.μ[ok] .- a.σ[ok]); _, hi = with_gaps(E.dates[ok], a.μ[ok] .+ a.σ[ok])
        band!(ax, [isnan(τ) ? NaN : x_axis(τ) for τ in x], lo, hi; color = (:black, 0.15))
        gap_lines!(ax, E.dates[ok], a.μ[ok]; color = :black, linewidth = 2.5)
    end
    decimal_year_ticks!(ax)
    if !isnothing(spread_ax)
        for (g, color) in ((:all, :black), (:march, COHORT_COLOR[:march]), (:september, COHORT_COLOR[:september]))
            ok = stats[g].n .>= 2
            count(ok) > 1 && gap_lines!(spread_ax, E.dates[ok], stats[g].σ[ok]; color, linewidth = g == :all ? 2.5 : 1.5, label = string(g))
        end
        decimal_year_ticks!(spread_ax)
    end
    return a
end

#####
##### Tier 0: health
#####

if 0 in TIERS
    report("\n## Tier 0: member health")
    names = ["T_integral", "S_integral", "volume", "T_0000m"]
    series = Dict(m => member_series(m, names) for m in active_members)
    control = run_series(CONTROL, names)
    function minus_control(s, c)
        isempty(c.t) && return (t = s.t, values = fill(NaN, length(s.t)))
        values = map(s.t) do τ
            τc = τ + CONTROL_OFFSET
            n = searchsortedlast(c.t, τc)
            (n < 1 || n >= length(c.t)) && return NaN
            w = (τc - c.t[n]) / (c.t[n+1] - c.t[n])
            (1 - w) * c.values[n] + w * c.values[n+1]
        end
        return (t = s.t, values = s.values .- values)
    end
    report(@sprintf("%-8s %-9s %-12s %-12s %8s %14s", "member", "cohort", "model date", "last record", "records", "ΔOHC (ZJ)"))
    for m in active_members
        s = series[m]["T_integral"]
        date = isfile(joinpath(OUTPUTS, m, "model_date.txt")) ? strip(read(joinpath(OUTPUTS, m, "model_date.txt"), String))[1:10] : "-"
        Δ = minus_control(s, control["T_integral"])
        last_Δ = isempty(Δ.values) ? NaN : ρc * Δ.values[end] / 1e21
        report(@sprintf("%-8s %-9s %-12s %-12s %8d %14.1f", m, cohort_of(m), date, isempty(s.t) ? "-" : string(Date(model_date(s.t[end]))), length(s.t), last_Δ))
    end

    # Outliers: members more than 3 standard deviations from the others at the latest date with ≥ 4 members
    for name in names
        E = ensemble_matrix(Dict(m => series[m][name] for m in active_members))
        isempty(E.dates) && continue
        n = vec(sum(isfinite.(E.X), dims = 2))
        i = findlast(>=(4), n); isnothing(i) && continue
        for (k, m) in enumerate(E.members)
            isfinite(E.X[i, k]) || continue
            others = filter(isfinite, E.X[i, setdiff(1:length(E.members), k)])
            z = (E.X[i, k] - mean(others)) / std(others)
            abs(z) > 3 && report(@sprintf("OUTLIER %s in %s on %s: %.1f standard deviations from the other members", m, name, Date(model_date(E.dates[i])), z))
        end
    end

    fig = Figure(size = (1500, 1000), fontsize = 16)
    panels = (("T_integral", "heat content − control (ZJ)", ρc / 1e21), ("S_integral", "salt content − control (Tg)", 1026 / 1e3 / 1e9),
              ("volume", "volume − control (km³)", 1e-9), ("T_0000m", "global SST − control (°C)", 1.0))
    for (k, (name, label, scale)) in enumerate(panels)
        ax = Axis(fig[fld1(k, 2), mod1(k, 2)]; ylabel = label, xlabel = "year")
        E = ensemble_matrix(Dict(m => minus_control(series[m][name], control[name]) for m in active_members))
        isempty(E.dates) || ensemble_panel!(ax, E; scale)
        hlines!(ax, 0; color = :gray, linewidth = 1)
    end
    Label(fig[0, :], "Tier 0: each member minus the RYF control at the same time after the seeds (blue March, orange September seeds; black ensemble mean ± 1σ)", fontsize = 17)
    save(joinpath(FIGURES, "tier0_health.png"), fig, px_per_unit = 2)
end

#####
##### Tier 1: ensemble mean and spread through time
#####

if 1 in TIERS
    report("\n## Tier 1: ensemble mean and spread")
    bands = [("T_integral_0_0100m", 100, "0–100 m"), ("T_integral_0_0500m", 500, "0–500 m"),
             ("T_integral_0_1000m", 1000, "0–1000 m"), ("T_integral_1000m_bottom", 1000, "1000 m–bottom")]
    names = vcat(["T_0000m", "S_0000m", "mld"], first.(bands))
    series = Dict(m => member_series(m, names) for m in active_members)
    ice = Dict(m => member_series(m, ["extent_north", "extent_south"]; step = ICE_STEP) for m in active_members)

    fig = Figure(size = (1700, 3600), fontsize = 15)
    k = 0
    function nextax(label)
        global k += 1
        return Axis(fig[k, 1]; ylabel = label, xlabel = "year")
    end
    spreadax(label) = Axis(fig[k, 2]; ylabel = "σ across members", xlabel = "year", title = label)
    for (name, label) in (("T_0000m", "global SST (°C)"), ("S_0000m", "global SSS (g/kg)"), ("mld", "mixed-layer depth (m)"))
        st = ensemble_panel!(nextax(label), ensemble_matrix(Dict(m => series[m][name] for m in active_members)); spread_ax = spreadax(label))
        i = findlast(>=(3), st.n)
        isnothing(i) || report(@sprintf("%-22s ensemble mean %.4f, spread (σ) %.2e, %d members", name, st.μ[i], st.σ[i], st.n[i]))
    end
    for (name, depth, band) in bands
        E = ensemble_matrix(Dict(m => series[m][name] for m in active_members))
        isempty(E.dates) && continue
        scale = ρc * wet_area(depth) / 1e21
        first_mean = mean(filter(isfinite, E.X[findfirst(i -> any(isfinite, E.X[i, :]), 1:size(E.X, 1)), :]))
        st = ensemble_panel!(nextax("heat content $band (ZJ, change)"), E; scale, offset = first_mean, spread_ax = spreadax("heat content $band (ZJ)"))
        i = findlast(>=(3), st.n)
        isnothing(i) || report(@sprintf("OHC %-14s spread (σ) %.2f ZJ, %d members", band, st.σ[i], st.n[i]))
    end
    for (name, label) in (("extent_north", "Arctic sea-ice extent (10⁶ km²)"), ("extent_south", "Antarctic sea-ice extent (10⁶ km²)"))
        E = ensemble_matrix(Dict(m => ice[m][name] for m in active_members); step = ICE_STEP)
        isempty(E.dates) || ensemble_panel!(nextax(label), E; scale = 1e-12, spread_ax = spreadax(label))
    end
    amoc = Dict(m => (s = overturning_series(m); good = (s.seconds .> 4.5 * 86400) .& (s.t .>= START); (t = s.t[good], values = s.ψ[good])) for m in active_members)
    E = ensemble_matrix(amoc)
    st = ensemble_panel!(nextax("Atlantic overturning at 26.5° N (Sv)"), E; spread_ax = spreadax("Atlantic overturning at 26.5° N (Sv)"))
    i = findlast(>=(1), st.n)
    isnothing(i) || report(@sprintf("AMOC 26.5N: latest ensemble mean %.1f Sv (%d members), spread %.1f Sv", st.μ[i], st.n[i], st.σ[i]))
    ax = nextax("surface EKE of the spread (cm² s⁻²)")
    has_eke = false
    for (c, color) in ((:all, :black), (:march, COHORT_COLOR[:march]), (:september, COHORT_COLOR[:september]))
        u = spread_series(c, "u_0000m"; root = STATS_ROOT); v = spread_series(c, "v_0000m"; root = STATS_ROOT)
        (isnothing(u) || isempty(u.t)) && continue
        good = u.n .>= 2
        count(good) > 0 || continue
        scatterlines!(ax, x_axis(u.t[good]), 0.5e4 .* (u.variance[good] .+ v.variance[good]); color, label = string(c), markersize = 5)
        global has_eke = true
    end
    has_eke ? (decimal_year_ticks!(ax); axislegend(ax)) : text!(ax, 0.5, 0.5; text = "no finalized ensemble dates yet", space = :relative, align = (:center, :center))
    Label(fig[0, :], "Tier 1. Left: members (thin; blue March, orange September seeds), seed-group means (dashed), ensemble mean ± 1σ (black, ≥ 3 members). Right: spread σ (black all, blue March, orange September)", fontsize = 17)
    save(joinpath(FIGURES, "tier1_timeseries.png"), fig, px_per_unit = 2)
end

#####
##### Tier 2: maps
#####

function map_panel!(fig, position, A, title; log = false, colormap = :thermal, colorrange = nothing, label = "")
    ax = Axis(fig[position...]; title, aspect = DataAspect())
    hidedecorations!(ax)
    # On a log scale, cells with (almost) no spread, e.g. shallower than a depth band, are left out: they would
    # stretch the colour range over many decades
    B = log ? [x > 1e-8 * maximum(filter(isfinite, A)) ? log10(x) : NaN for x in A] : A
    lims = something(colorrange, (quantile(filter(isfinite, vec(B)), 0.02), quantile(filter(isfinite, vec(B)), 0.98)))
    hm = heatmap!(ax, B; colormap, colorrange = lims, nan_color = :gray80)
    Colorbar(fig[position[1], position[2] + 1], hm; label = log ? "log₁₀ " * label : label)
end

# Interannual R = σ_I² / σ_F² from the members' annual-mean maps (post-processed annual/year_NNNN.jld2;
# year index 0 = 1958). Uses years that at least `min_members` members have complete (≥ 70 five-day records).
function interannual_ratio(var; min_members = 3)
    years = Dict{Int, Vector{Matrix{Float32}}}()
    for m in active_members
        dir = joinpath(POSTPROCESSED, m, "annual"); isdir(dir) || continue
        for f in readdir(dir)
            y = parse(Int, match(r"year_(\d+)", f).captures[1])
            y + 1958 >= START_YEAR || continue
            jldopen(joinpath(dir, f)) do fh
                haskey(fh, var) && length(fh[var * "_times"]) >= 70 && push!(get!(years, y, Matrix{Float32}[]), fh[var])
            end
        end
    end
    usable = sort([y for (y, maps) in years if length(maps) >= min_members])
    length(usable) < 3 && return nothing
    intrinsic = mean(var_map(years[y]) for y in usable)
    forced = var_map([mean(years[y]) for y in usable])
    return (; R = intrinsic ./ forced, intrinsic, forced, years = usable .+ 1958, members = minimum(length(years[y]) for y in usable))
end
var_map(maps) = (μ = mean(maps); sum((A .- μ) .^ 2 for A in maps) ./ (length(maps) - 1))

if 2 in TIERS
    report("\n## Tier 2: maps")
    # Time means of the ensemble mean and variance: over every preview date with chosen members, otherwise over
    # the last finalized year
    dir = joinpath(STATS_ROOT, "yearly", "all")
    years = isdir(dir) ? sort([parse(Int, match(r"year_(\d+)", f).captures[1]) for f in readdir(dir) if endswith(f, ".jld2")]) : Int[]
    isempty(CHOSEN) || (years = filter(>=(START_YEAR), years))
    isempty(CHOSEN) && !isempty(years) && (years = [last(years)])
    function period_statistics(var)
        parts = filter(!isnothing, [yearly_statistics(:all, y, var; root = STATS_ROOT) for y in years])
        isempty(parts) && return nothing
        n = sum(p.n_dates for p in parts)
        return (mean = sum(p.mean .* p.n_dates for p in parts) ./ n, variance = sum(p.variance .* p.n_dates for p in parts) ./ n,
                n_dates = n, members = sort(unique(vcat((p.members for p in parts)...))))
    end
    if isempty(years)
        report("No ensemble dates for the maps yet (every member must pass a date before it is final).")
    else
        period = length(years) == 1 ? string(only(years)) : "$(first(years))–$(last(years))"
        fig = Figure(size = (1700, 2300), fontsize = 15)
        rows = (("T_0000m", "SST", "°C", false), ("ssh", "SSH (global mean removed)", "m", false), ("mld", "mixed-layer depth", "m", true),
                ("T_integral_0_0500m", "∫T dz, 0–500 m", "°C m", false), ("T_integral_1000m_bottom", "∫T dz, 1000 m–bottom", "°C m", false))
        for (r, (var, title, unit, logscale)) in enumerate(rows)
            s = period_statistics(var); isnothing(s) && continue
            map_panel!(fig, (r, 1), s.mean, "$title: ensemble mean, $period ($(s.n_dates) dates)"; log = logscale, label = unit)
            map_panel!(fig, (r, 3), sqrt.(s.variance), "$title: intrinsic spread σ_I (5-day, time mean of σ²)"; log = true, label = unit, colormap = :viridis)
        end
        u = period_statistics("u_0000m"); v = period_statistics("v_0000m")
        if !isnothing(u)
            map_panel!(fig, (6, 1), 1e4 .* 0.5 .* (u.variance .+ v.variance), "EKE of the spread (cm² s⁻²), $period"; log = true, label = "cm² s⁻²", colorrange = (-1, 3))
        end
        s = period_statistics("T_0000m")
        Label(fig[0, :], "Tier 2: $(length(s.members)) members ($(join(s.members, " "))), $(s.n_dates) five-day dates, $period", fontsize = 17)
        save(joinpath(FIGURES, "tier2_maps_$(replace(period, "–" => "-")).png"), fig, px_per_unit = 1.5)
        report("Maps for $period from $(s.n_dates) five-day dates, members ", join(s.members, " "))
    end

    # Spread of the members' annual means for each complete year from START_YEAR (annual/year_NNNN.jld2)
    for y in START_YEAR:year(now())
        maps = Dict{String, Vector{Matrix{Float32}}}()
        for m in active_members
            path = joinpath(POSTPROCESSED, m, "annual", @sprintf("year_%04d.jld2", y - 1958)); isfile(path) || continue
            jldopen(path) do fh
                length(fh["T_0000m_times"]) >= 70 || return
                for var in ("T_0000m", "ssh", "T_integral_0_0500m", "T_integral_1000m_bottom")
                    push!(get!(maps, var, Matrix{Float32}[]), fh[var])
                end
            end
        end
        n = length(get(maps, "T_0000m", []))
        n >= 3 || continue
        fig = Figure(size = (1700, 1900), fontsize = 15)
        for (r, (var, title, unit)) in enumerate((("T_0000m", "SST", "°C"), ("ssh", "SSH", "m"), ("T_integral_0_0500m", "∫T dz, 0–500 m", "°C m"), ("T_integral_1000m_bottom", "∫T dz, 1000 m–bottom", "°C m")))
            A = [ifelse.(ocean_mask(), a, NaN32) for a in maps[var]]   # land as gaps
            if var == "ssh"   # remove each member's global mean, as for the 5-day statistics
                w = ifelse.(ocean_mask(), grid_coords()["area"], 0.0)
                A = [a .- sum(ifelse.(isfinite.(a), a .* w, 0)) / sum(ifelse.(isfinite.(a), w, 0)) for a in A]
            end
            map_panel!(fig, (r, 1), mean(A), "$title: ensemble mean of the $y annual means"; label = unit)
            map_panel!(fig, (r, 3), sqrt.(var_map(A)), "$title: spread σ of the annual means"; log = true, label = unit, colormap = :viridis)
        end
        Label(fig[0, :], "Tier 2: $y annual means of $n members", fontsize = 17)
        save(joinpath(FIGURES, "tier2_annual_$y.png"), fig, px_per_unit = 1.5)
        report("Annual-mean spread maps for $y from $n members")
    end

    for var in ("ssh", "T_0000m", "T_integral_0_0500m")
        r = interannual_ratio(var)
        if isnothing(r)
            report("R for $var: needs ≥ 3 complete years in ≥ 3 members")
            continue
        end
        fig = Figure(size = (1500, 700), fontsize = 15)
        map_panel!(fig, (1, 1), r.R, "R = σ_I² / σ_F² of annual-mean $var, $(first(r.years))–$(last(r.years)), ≥ $(r.members) members"; log = true, colormap = :balance, colorrange = (-1, 1))
        save(joinpath(FIGURES, "tier2_ratio_$var.png"), fig, px_per_unit = 1.5)
        report(@sprintf("R for %s: %.0f%% of the ocean has R > 1 (intrinsic exceeds forced)", var, 100 * count(>(1), filter(isfinite, r.R)) / count(isfinite, r.R)))
    end
end

#####
##### Tier 3: growth of the spread, and the two seed groups
#####

if 3 in TIERS
    report("\n## Tier 3: spread growth and seed groups")
    vars = ("T_0000m", "ssh", "T_integral_0_0500m", "T_integral_1000m_bottom")
    fig = Figure(size = (1600, 1500), fontsize = 15)
    any_data = false
    for (k, var) in enumerate(vars)
        ax = Axis(fig[k, 1]; ylabel = "global-mean variance", title = "Spread of $var across members", yscale = log10, xlabel = "year")
        for c in (:march, :september, :all)
            s = spread_series(c, var; root = STATS_ROOT); (isnothing(s) || isempty(s.t)) && continue
            good = (s.n .>= 2) .& (s.variance .> 0)
            count(good) > 0 || continue
            global any_data = true
            scatterlines!(ax, x_axis(s.t[good]), s.variance[good]; color = get(COHORT_COLOR, c, :black), label = string(c), markersize = 4)
        end
        decimal_year_ticks!(ax)
        s = spread_series(:all, var; root = STATS_ROOT)
        if !isnothing(s) && size(s.zonal, 2) > 1
            axz = Axis(fig[k, 2]; title = "log₁₀ variance by latitude", ylabel = "latitude", xlabel = "year")
            Z = permutedims(s.zonal); Z = [z > 1e-8 * maximum(filter(isfinite, Z)) ? log10(z) : NaN for z in Z]
            good = filter(isfinite, vec(Z))
            hm = heatmap!(axz, x_axis(s.t), s.latitudes, Z; colormap = :viridis, colorrange = (quantile(good, 0.02), quantile(good, 0.995)), nan_color = :gray80)
            Colorbar(fig[k, 3], hm)
        end
    end
    any_data ? save(joinpath(FIGURES, "tier3_spread_growth.png"), fig, px_per_unit = 1.5) : report("No finalized ensemble dates yet for the spread growth.")

    # March versus September seeds: Welch's t statistic of global means, date by date (|t| > 2 ≈ distinguishable)
    names = ["T_0000m", "T_integral_0_0500m", "T_integral_1000m_bottom"]
    series = Dict(m => member_series(m, names) for m in active_members)
    fig = Figure(size = (1300, 900), fontsize = 15)
    for (k, name) in enumerate(names)
        E = ensemble_matrix(Dict(m => series[m][name] for m in active_members))
        march = findall(m -> cohort_of(m) == :march, E.members); sept = findall(m -> cohort_of(m) == :september, E.members)
        t = Float64[]; welch = Float64[]
        for i in eachindex(E.dates)
            a = filter(isfinite, E.X[i, march]); b = filter(isfinite, E.X[i, sept])
            (length(a) >= 2 && length(b) >= 2) || continue
            push!(t, E.dates[i]); push!(welch, (mean(a) - mean(b)) / sqrt(var(a) / length(a) + var(b) / length(b)))
        end
        ax = Axis(fig[k, 1]; ylabel = "Welch t", title = "March − September seeds: $name", xlabel = "year")
        isempty(t) || scatterlines!(ax, x_axis(t), welch; markersize = 4)
        hlines!(ax, [-2, 2]; color = :red, linestyle = :dash)
        decimal_year_ticks!(ax)
        isempty(t) ? report("Seed groups, $name: not yet two members of each group on the same dates") :
                     report(@sprintf("Seed groups, %s: latest Welch t = %.1f (%s)", name, welch[end], abs(welch[end]) > 2 ? "still distinguishable" : "indistinguishable"))
    end
    save(joinpath(FIGURES, "tier3_seed_groups.png"), fig, px_per_unit = 1.5)
end

#####
##### Tier 4: is the ensemble large enough?
#####

if 4 in TIERS
    report("\n## Tier 4: ensemble size")
    Random.seed!(1)
    fig = Figure(size = (1200, 600), fontsize = 15)
    ax = Axis(fig[1, 1]; xlabel = "members used", ylabel = "relative error of the spread σ", yscale = log10,
              title = "Spread estimated from subsets of the members, against all members (median over dates)")
    names = ["T_0000m", "T_integral_0_0500m", "T_integral_1000m_bottom"]
    series = Dict(m => member_series(m, names) for m in active_members)
    plotted = false
    for name in names
        E = ensemble_matrix(Dict(m => series[m][name] for m in active_members))
        isempty(E.dates) && continue
        n = vec(sum(isfinite.(E.X), dims = 2)); N = maximum(n); N >= 4 || continue
        rows = findall(==(N), n)
        Ns = 2:N-1; errors = Float64[]
        for k in Ns
            per_date = map(rows) do i
                x = filter(isfinite, E.X[i, :]); σ = std(x)
                median(abs(std(x[randperm(N)[1:k]]) / σ - 1) for _ in 1:200)
            end
            push!(errors, median(per_date))
        end
        scatterlines!(ax, collect(Ns), errors; label = name)
        global plotted = true
        report(@sprintf("%-26s with %d of %d members the spread is within %.0f%% of the full estimate", name, Ns[end], N, 100 * errors[end]))
    end
    lines!(ax, 2:20, 1 ./ sqrt.(2 .* ((2:20) .- 1)); color = :gray, linestyle = :dash, label = "1/√(2(N−1)) (Gaussian)")
    axislegend(ax; position = :rt)
    plotted ? save(joinpath(FIGURES, "tier4_ensemble_size.png"), fig, px_per_unit = 1.5) : report("Needs ≥ 4 members on the same dates.")
end

write(joinpath(FIGURES, "report.md"), String(take!(REPORT)))
println("figures and report in ", FIGURES)
