# Ensemble diagnostics for the 20-member 1/6° IAF ensemble (2026-12-09).
#
# Framework (OCCIPUT, Penduff et al. 2018; SMILEs, Maher et al. 2021): every member feels the same weather and
# differs only in its starting state, so for any quantity X(t, x)
#   forced signal          ⟨X⟩(t, x)  the ensemble mean,
#   intrinsic variability  σ_I(t, x)  the spread across members (the ocean's own chaos),
#   ratio                  R = σ_I² / σ_F²  with σ_F² the variance over time of the ensemble mean.
# The members come in two groups ("cohorts"): March seeds (m01-m10, started 16-25 Mar 1958) and September seeds
# (m11-m20, started 18-27 Sep 1958).
#
# Data flow
#   * Post-processing (postprocess_chunk.jl) already keeps, per member: area-mean and zonal-mean time series and
#     annual and seasonal mean maps. Those give the member time series and the interannual statistics.
#   * The 5-day maps of every member are deleted from Spartan once post-processed, so the ensemble spread at full
#     resolution is gathered on the way: accumulate_file! adds each aligned 5-day record of the fields listed in
#     ENSEMBLE_VARS to a running mean and spread (Welford) for its date and cohort ("pending" files). When every
#     member has passed a date, finalize! folds that date into yearly maps (the time mean of the ensemble mean and
#     of the ensemble variance) and into time series of the spread (global and 1° zonal means), then deletes it.
#   * Running sums kept by different machines (Spartan and Gadi) for the same date combine exactly (Chan et al.):
#     each machine writes its own pending files and ledger, and finalize! merges them.
module EnsembleToolkit

using JLD2
using Dates
using Printf
using Statistics

export ROOT, OUTPUTS, POSTPROCESSED, ENSEMBLE_DIR, ENSEMBLE_VARS, COHORTS
export members, cohort_of, seed_start, model_date, model_time, grid_coords, ocean_mask
export accumulate_file!, finalize!, merge_incoming!, pending_dates, yearly_statistics, spread_series
export run_series, overturning_series, ensemble_matrix, preview!
export with_ensemble_lock

"""
    with_ensemble_lock(f)

Run `f()` while holding the lock on the ensemble's running totals (postprocessed/_ensemble/lock.d). The storage
watcher post-processes several members at once, and two members of the same seed group add to the same files:
without the lock one of the two additions could be lost. The lock is a folder (making a folder is atomic on GPFS,
across nodes); a lock older than two hours is taken to be left over from a crash and removed.
"""
function with_ensemble_lock(f)
    lock = joinpath(ENSEMBLE_DIR, "lock.d")
    mkpath(ENSEMBLE_DIR)
    while true
        try
            mkdir(lock); break
        catch
            isdir(lock) && time() - mtime(lock) > 7200 && rm(lock; recursive = true, force = true)
            sleep(5)
        end
    end
    write(joinpath(lock, "owner"), "$(getpid())@$(gethostname())")
    try
        return f()
    finally
        rm(lock; recursive = true, force = true)
    end
end

const ROOT = get(ENV, "ENSEMBLE_ROOT", "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles")
const OUTPUTS = get(ENV, "ENSEMBLE_OUTPUTS", joinpath(ROOT, "outputs"))
const POSTPROCESSED = get(ENV, "ENSEMBLE_POSTPROCESSED", joinpath(ROOT, "postprocessed"))
const ENSEMBLE_DIR = joinpath(POSTPROCESSED, "_ensemble")
const MACHINE = get(ENV, "ENSEMBLE_MACHINE", "spartan")
const REFERENCE_DATE = DateTime(1958, 1, 1)
const WINDOW = 5 * 86400.0            # the common 5-day averaging windows, counted from 1 Jan 1958
const COHORTS = (:march, :september)
const Nx, Ny = 2160, 1080

# The 5-day fields whose ensemble spread is kept at full resolution
const ENSEMBLE_VARS = ["T_0000m", "S_0000m", "ssh", "mld", "u_0000m", "v_0000m",
                       "T_integral_0_0100m", "T_integral_0_0500m", "T_integral_0_1000m", "T_integral_1000m_bottom"]

#####
##### Members, dates and the grid
#####

"""All members (IAF_m01 ... IAF_m20), from the member folders."""
members() = sort(filter(m -> occursin(r"^IAF_m\d\d$", m), readdir(OUTPUTS)))

"""The seed group of a member: m01-m10 started in March 1958, m11-m20 in September."""
cohort_of(member) = parse(Int, member[end-1:end]) <= 10 ? :march : :september

"""Start of a member, in seconds after 1 Jan 1958 (second line of outputs/<member>/seed.txt, in days)."""
seed_start(member) = parse(Float64, strip(readlines(joinpath(OUTPUTS, member, "seed.txt"))[2])) * 86400

model_date(t) = REFERENCE_DATE + Millisecond(round(Int, 1000t))
model_time(date) = (DateTime(date) - REFERENCE_DATE) / Millisecond(1000)

ends_common_window(t) = abs(t - round(t / WINDOW) * WINDOW) < 60
"""Calendar year of a 5-day record (records are stamped at the end of their window)."""
record_year(t) = year(model_date(t - WINDOW / 2))

const GRID = Ref{Dict{String, Any}}()
"""Cell areas, latitudes, longitudes and sea floor of the 1/6° grid (postprocessed/grid_coords.jld2)."""
function grid_coords()
    isassigned(GRID) || (GRID[] = jldopen(fh -> Dict{String, Any}(k => fh[k] for k in keys(fh)), joinpath(POSTPROCESSED, "grid_coords.jld2")))
    return GRID[]
end
ocean_mask() = grid_coords()["bottom"] .< -0.5

#####
##### Reading one record of a member's 5-day file
#####

# Velocities are moved to cell centers; sea surface height has its global mean removed (OCCIPUT practice: the
# global mean changes with the total volume and is not part of the circulation); land is NaN.
function read_record(fh, key)
    ocean = ocean_mask(); area = grid_coords()["area"]
    fields = Dict{String, Matrix{Float32}}()
    for var in ENSEMBLE_VARS
        A = Float32.(fh["timeseries/$var/$key"][:, :, 1])
        if var == "u_0000m"
            A = (A[1:Nx, 1:Ny] .+ circshift(A[1:Nx, 1:Ny], (-1, 0))) ./ 2
        elseif var == "v_0000m"
            A = (A[:, 1:Ny] .+ A[:, 2:Ny+1]) ./ 2
        else
            A = A[1:Nx, 1:Ny]
        end
        if var == "ssh"
            w = ifelse.(ocean, area, 0.0)
            A .-= Float32(sum(w .* ifelse.(ocean, A, 0f0)) / sum(w))
        end
        A[.!ocean] .= NaN32
        fields[var] = A
    end
    return fields
end

#####
##### Ledgers: which records of a member this machine has seen, and which went into the ensemble
#####

ledger_path(member; machine = MACHINE) = joinpath(ENSEMBLE_DIR, "ledger", machine, member * ".jld2")

function load_ledger(member; machine = MACHINE)
    path = ledger_path(member; machine)
    isfile(path) || return (seen = Float64[], used = Float64[])
    return jldopen(fh -> (seen = fh["seen"], used = fh["used"]), path)
end

function save_ledger(member, ledger)
    path = ledger_path(member); mkpath(dirname(path))
    jldsave(path * ".tmp"; seen = sort(unique(ledger.seen)), used = sort(unique(ledger.used)))
    mv(path * ".tmp", path; force = true)
end

"""Latest record time of a member over all machines' ledgers (-Inf if none), and whether it has finished."""
function member_progress(member)
    latest = -Inf
    dir = joinpath(ENSEMBLE_DIR, "ledger")
    isdir(dir) || return latest
    for machine in readdir(dir)
        isfile(ledger_path(member; machine)) || continue
        seen = load_ledger(member; machine).seen
        isempty(seen) || (latest = max(latest, maximum(seen)))
    end
    isfile(joinpath(OUTPUTS, member, "DONE")) && (latest = Inf)
    return latest
end

#####
##### Pending dates: running mean and spread per date and cohort
#####

pending_path(t, cohort; machine = MACHINE) =
    joinpath(ENSEMBLE_DIR, "pending", machine, string(cohort), @sprintf("t%012d.jld2", round(Int, t)))

function load_pending(path)
    isfile(path) || return nothing
    return jldopen(path) do fh
        (n = fh["n"], members = fh["members"],
         mean = Dict(v => fh["mean/$v"] for v in ENSEMBLE_VARS), M2 = Dict(v => fh["M2/$v"] for v in ENSEMBLE_VARS))
    end
end

function save_pending(path, p)
    mkpath(dirname(path))
    jldopen(path * ".tmp", "w") do fh
        fh["n"] = p.n; fh["members"] = p.members
        for v in ENSEMBLE_VARS
            fh["mean/$v"] = p.mean[v]; fh["M2/$v"] = p.M2[v]
        end
    end
    mv(path * ".tmp", path; force = true)
end

# Welford: add one member's map to a running mean and sum of squared deviations
function add_member(p, member, fields)
    if isnothing(p)
        return (n = 1, members = [member], mean = Dict(v => copy(fields[v]) for v in ENSEMBLE_VARS),
                M2 = Dict(v => zeros(Float32, Nx, Ny) for v in ENSEMBLE_VARS))
    end
    n = p.n + 1
    for v in ENSEMBLE_VARS
        x = fields[v]; m = p.mean[v]; M2 = p.M2[v]
        δ = x .- m
        m .+= δ ./ n
        M2 .+= δ .* (x .- m)
    end
    return (n = n, members = vcat(p.members, member), mean = p.mean, M2 = p.M2)
end

# Chan et al.: combine two running means and spreads (e.g. from two machines)
function combine(a, b)
    isnothing(a) && return b
    isnothing(b) && return a
    n = a.n + b.n
    mean = Dict{String, Matrix{Float32}}(); M2 = Dict{String, Matrix{Float32}}()
    for v in ENSEMBLE_VARS
        δ = b.mean[v] .- a.mean[v]
        mean[v] = a.mean[v] .+ δ .* (b.n / n)
        M2[v] = a.M2[v] .+ b.M2[v] .+ δ .^ 2 .* (a.n * b.n / n)
    end
    return (n = n, members = vcat(a.members, b.members), mean = mean, M2 = M2)
end

"""
    accumulate_file!(member, file)

Add the aligned, full 5-day records of a member's fields_5day file to the running ensemble statistics of their
dates. A record counts if it ends a common 5-day window, its whole window lies after the member's start, and
the member wrote no other record inside that window (which marks the short window written when a member's output
switched to the common windows). Each record is added once, however often the file is processed.
"""
function accumulate_file!(member, file)
    occursin(r"^IAF_m\d\d$", member) || return 0
    startswith(basename(file), "fields_5day") || return 0
    ledger = load_ledger(member)
    start = seed_start(member)
    cohort = cohort_of(member)
    added = 0
    jldopen(file) do fh
        haskey(fh, "timeseries/t") || return
        keys_times = [(k, Float64(fh["timeseries/t/$k"])) for k in keys(fh["timeseries/t"]) if k != "serialized" && k != "0"]
        sort!(keys_times; by = last)
        append!(ledger.seen, last.(keys_times))
        all_seen = sort(unique(ledger.seen))
        for (key, t) in keys_times
            ends_common_window(t) || continue
            t - WINDOW >= start - 60 || continue
            any(s -> t - WINDOW + 60 < s < t - 60, all_seen) && continue     # a shorter, transitional window
            t in ledger.used && continue
            path = pending_path(t, cohort)
            p = load_pending(path)
            !isnothing(p) && member in p.members && (push!(ledger.used, t); continue)
            fields = read_record(fh, key)
            # A record with NaNs over the ocean (written while a run blew up) is never added, and not marked used,
            # so the clean record of a rerun of the same window can take its place
            if any(v -> !all(isfinite, fields[v][ocean_mask()]), ENSEMBLE_VARS)
                @warn "$member: record at $(model_date(t)) has NaNs; not added to the ensemble"
                continue
            end
            save_pending(path, add_member(p, member, fields))
            push!(ledger.used, t); added += 1
        end
    end
    save_ledger(member, ledger)
    return added
end

"""
    merge_incoming!()

Merge running statistics brought from another machine (postprocessed/_ensemble/incoming/<machine>/<cohort>/,
copied there by sync_from_gadi.sh) into this machine's copy of that machine's pending files, then delete them.
A file whose members are already counted is skipped, so a repeated copy is never added twice.
"""
function merge_incoming!()
    dir = joinpath(ENSEMBLE_DIR, "incoming"); isdir(dir) || return 0
    merged = 0
    for machine in readdir(dir), cohort in COHORTS
        cdir = joinpath(dir, machine, string(cohort)); isdir(cdir) || continue
        for f in filter(f -> endswith(f, ".jld2"), readdir(cdir))
            incoming = load_pending(joinpath(cdir, f))
            target = joinpath(ENSEMBLE_DIR, "pending", machine, string(cohort), f)
            existing = load_pending(target)
            if !isnothing(existing) && !isempty(intersect(existing.members, incoming.members))
                @warn "Skipping $f from $machine: members $(intersect(existing.members, incoming.members)) already counted"
            else
                save_pending(target, combine(existing, incoming)); merged += 1
            end
            rm(joinpath(cdir, f))
        end
    end
    return merged
end

"""Dates with pending statistics on any machine, with the files holding them, by cohort."""
function pending_dates()
    found = Dict{Tuple{Float64, Symbol}, Vector{String}}()
    dir = joinpath(ENSEMBLE_DIR, "pending")
    isdir(dir) || return found
    for machine in readdir(dir), cohort in COHORTS
        cdir = joinpath(dir, machine, string(cohort)); isdir(cdir) || continue
        for f in readdir(cdir)
            m = match(r"^t(\d+)\.jld2$", f); isnothing(m) && continue
            push!(get!(found, (parse(Float64, m.captures[1]), cohort), String[]), joinpath(cdir, f))
        end
    end
    return found
end

#####
##### Finalizing a date: yearly maps and spread time series
#####

# `root` is ENSEMBLE_DIR, or a preview folder (see preview!)
yearly_path(cohort, y; root = ENSEMBLE_DIR) = joinpath(root, "yearly", string(cohort), @sprintf("year_%04d.jld2", y))
series_path(y; root = ENSEMBLE_DIR) = joinpath(root, "series", @sprintf("year_%04d.jld2", y))

# Every dataset of a JLD2 file, with nested group names joined by "/"
function load_flat(path)
    flat = Dict{String, Any}()
    function walk(g, prefix)
        for k in keys(g)
            x = g[k]
            x isa JLD2.Group ? walk(x, prefix * k * "/") : (flat[prefix * k] = x)
        end
    end
    jldopen(fh -> walk(fh, ""), path)
    return flat
end

function save_flat(path, d)
    jldopen(fh -> foreach(k -> fh[k] = d[k], sort(collect(keys(d)))), path * ".tmp", "w")
    mv(path * ".tmp", path; force = true)
end

const LAT_EDGES = -80:1.0:90
zonal_bins() = clamp.(searchsortedlast.(Ref(LAT_EDGES), grid_coords()["lat"]), 1, length(LAT_EDGES) - 1)

function area_mean(A, weights)
    good = isfinite.(A)
    return sum(A[good] .* weights[good]) / sum(weights[good])
end

function zonal_mean(A, weights, bins)
    num = zeros(length(LAT_EDGES) - 1); den = zeros(length(LAT_EDGES) - 1)
    @inbounds for I in eachindex(A)
        isfinite(A[I]) || continue
        num[bins[I]] += A[I] * weights[I]; den[bins[I]] += weights[I]
    end
    return [d > 0 ? x / d : NaN for (x, d) in zip(num, den)]
end

function add_to_yearly!(cohort, t, stats)
    path = yearly_path(cohort, record_year(t)); mkpath(dirname(path))
    y = isfile(path) ? load_flat(path) : Dict{String, Any}("dates" => Float64[], "members" => String[])
    t in y["dates"] && return
    for v in ENSEMBLE_VARS
        variance = stats.n >= 2 ? stats.M2[v] ./ (stats.n - 1) : fill(NaN32, Nx, Ny)
        y["mean_sum/$v"] = get(y, "mean_sum/$v", zeros(Float32, Nx, Ny)) .+ stats.mean[v]
        y["variance_sum/$v"] = get(y, "variance_sum/$v", zeros(Float32, Nx, Ny)) .+ variance
    end
    push!(y["dates"], t)
    y["n_members"] = vcat(get(y, "n_members", Int[]), stats.n)
    y["members"] = sort(unique(vcat(y["members"], stats.members)))
    save_flat(path, y)
end

function add_to_series!(t, by_cohort)
    path = series_path(record_year(t)); mkpath(dirname(path))
    weights = ifelse.(ocean_mask(), grid_coords()["area"], 0.0); bins = zonal_bins()
    s = isfile(path) ? load_flat(path) : Dict{String, Any}()
    key = string(round(Int, t))
    for (cohort, stats) in by_cohort
        c = string(cohort)
        s["$key/$c/n"] = stats.n
        s["$key/$c/members"] = stats.members
        for v in ENSEMBLE_VARS
            variance = stats.n >= 2 ? stats.M2[v] ./ (stats.n - 1) : fill(NaN32, Nx, Ny)
            s["$key/$c/mean/$v"] = area_mean(stats.mean[v], weights)
            s["$key/$c/variance/$v"] = area_mean(variance, weights)
            s["$key/$c/variance_zonal/$v"] = Float32.(zonal_mean(variance, weights, bins))
        end
    end
    save_flat(path, s)
end

"""
    finalize!(; exclude = [])

Fold every pending date that all members have passed into the yearly maps and spread time series, for each
cohort and for all members together, then delete its pending files. Members in `exclude` (or in the
ENSEMBLE_EXCLUDE environment variable, e.g. "IAF_m17 IAF_m18") are not waited for.
"""
function finalize!(; exclude = split(get(ENV, "ENSEMBLE_EXCLUDE", "")))
    pending = pending_dates()
    isempty(pending) && return 0
    progress = Dict(m => (m in exclude ? Inf : member_progress(m)) for m in members())
    done = 0
    for t in sort(unique(first.(keys(pending))))
        all(m -> progress[m] >= t, members()) || continue
        by_cohort = Dict{Symbol, Any}()
        for cohort in COHORTS
            files = get(pending, (t, cohort), String[])
            stats = reduce(combine, (load_pending(f) for f in files); init = nothing)
            isnothing(stats) || (by_cohort[cohort] = stats)
        end
        isempty(by_cohort) && continue
        everyone = reduce(combine, values(by_cohort); init = nothing)
        by_cohort[:all] = everyone
        for (cohort, stats) in by_cohort
            add_to_yearly!(cohort, t, stats)
        end
        add_to_series!(t, by_cohort)
        for cohort in COHORTS, f in get(pending, (t, cohort), String[])
            rm(f; force = true)
        end
        done += 1
    end
    return done
end

"""
    preview!(root; members, start = -Inf)

Ensemble statistics of a chosen set of members, before every member has passed the dates: for each pending
date at or after model time `start` whose 5-day statistics hold exactly `members` (all seed groups together),
the yearly maps and spread time series are written to `root` in the same layout as the finalized ones (read
them with `yearly_statistics(...; root)` and `spread_series(...; root)`). The pending files are only read, so
the regular pipeline is not affected. Anything already in `root` is replaced. Returns the dates used.
"""
function preview!(root; members, start = -Inf)
    rm(joinpath(root, "yearly"); recursive = true, force = true); rm(joinpath(root, "series"); recursive = true, force = true)
    wanted = sort(collect(members))
    pending = pending_dates()
    weights = ifelse.(ocean_mask(), grid_coords()["area"], 0.0); bins = zonal_bins()
    yearly = Dict{Tuple{Symbol, Int}, Dict{String, Any}}()   # kept in memory and saved once at the end
    series = Dict{Int, Dict{String, Any}}()
    used = Float64[]
    for t in sort(unique(first.(keys(pending))))
        t >= start || continue
        # Read only the member lists first: a date that holds other members too is skipped without loading its maps
        listed = String[]
        for cohort in COHORTS, f in get(pending, (t, cohort), String[])
            append!(listed, jldopen(fh -> fh["members"], f))
        end
        sort(unique(listed)) == wanted || continue
        by_cohort = Dict{Symbol, Any}()
        for cohort in COHORTS
            files = get(pending, (t, cohort), String[])
            stats = reduce(combine, (load_pending(f) for f in files); init = nothing)
            isnothing(stats) || (by_cohort[cohort] = stats)
        end
        isempty(by_cohort) && continue
        everyone = reduce(combine, values(by_cohort); init = nothing)
        sort(everyone.members) == wanted || continue
        by_cohort[:all] = everyone
        y = record_year(t); key = string(round(Int, t))
        s = get!(series, y, Dict{String, Any}())
        for (cohort, stats) in by_cohort
            Y = get!(yearly, (cohort, y), Dict{String, Any}("dates" => Float64[], "members" => String[], "n_members" => Int[]))
            c = string(cohort)
            s["$key/$c/n"] = stats.n; s["$key/$c/members"] = stats.members
            for v in ENSEMBLE_VARS
                variance = stats.n >= 2 ? stats.M2[v] ./ (stats.n - 1) : fill(NaN32, Nx, Ny)
                Y["mean_sum/$v"] = get(Y, "mean_sum/$v", zeros(Float32, Nx, Ny)) .+ stats.mean[v]
                Y["variance_sum/$v"] = get(Y, "variance_sum/$v", zeros(Float32, Nx, Ny)) .+ variance
                s["$key/$c/mean/$v"] = area_mean(stats.mean[v], weights)
                s["$key/$c/variance/$v"] = area_mean(variance, weights)
                s["$key/$c/variance_zonal/$v"] = Float32.(zonal_mean(variance, weights, bins))
            end
            push!(Y["dates"], t); push!(Y["n_members"], stats.n)
            Y["members"] = sort(unique(vcat(Y["members"], stats.members)))
        end
        push!(used, t)
    end
    for ((cohort, y), Y) in yearly
        path = yearly_path(cohort, y; root); mkpath(dirname(path)); save_flat(path, Y)
    end
    for (y, s) in series
        path = series_path(y; root); mkpath(dirname(path)); save_flat(path, s)
    end
    return used
end

#####
##### Reading the results
#####

"""
    yearly_statistics(cohort, year, var; root = ENSEMBLE_DIR)

Time means over the year's finalized dates of the ensemble mean and of the ensemble variance of `var`
(maps), with the number of dates; `nothing` if the year has none.
"""
function yearly_statistics(cohort, y, var; root = ENSEMBLE_DIR)
    path = yearly_path(cohort, y; root)
    isfile(path) || return nothing
    return jldopen(path) do fh
        n = length(fh["dates"])
        (mean = fh["mean_sum/$var"] ./ n, variance = fh["variance_sum/$var"] ./ n, n_dates = n, members = fh["members"])
    end
end

"""
    spread_series(cohort, var; root = ENSEMBLE_DIR)

Time series of the finalized dates: date, number of members, area means of the ensemble mean and variance,
and the 1° zonal means of the variance (latitude × time).
"""
function spread_series(cohort, var; root = ENSEMBLE_DIR)
    t = Float64[]; n = Int[]; mean = Float64[]; variance = Float64[]; zonal = Vector{Vector{Float32}}()
    dir = joinpath(root, "series"); isdir(dir) || return nothing
    c = string(cohort)
    for f in sort(readdir(dir))
        jldopen(joinpath(dir, f)) do fh
            for key in keys(fh)
                haskey(fh, "$key/$c") || continue
                push!(t, parse(Float64, key)); push!(n, fh["$key/$c/n"])
                push!(mean, fh["$key/$c/mean/$var"]); push!(variance, fh["$key/$c/variance/$var"])
                push!(zonal, fh["$key/$c/variance_zonal/$var"])
            end
        end
    end
    order = sortperm(t)
    latitudes = collect(LAT_EDGES[1:end-1] .+ 0.5)
    return (t = t[order], n = n[order], mean = mean[order], variance = variance[order],
            zonal = isempty(zonal) ? zeros(Float32, length(latitudes), 0) : reduce(hcat, zonal[order]), latitudes)
end

#####
##### Time series of one run (a member or the control)
#####

run_part_key(f) = (something(tryparse(Int, something(match(r"_run(\d+)", f), (captures = ["0"],)).captures[1]), 0),
                   something(tryparse(Int, something(match(r"_part(\d+)", f), (captures = ["0"],)).captures[1]), 0))
output_depth(name) = (m = match(r"_(\d{4})m$", name); isnothing(m) ? 0.0 : parse(Float64, m.captures[1]))

# The first record of a member is the state before the seed was loaded; drop it
first_valid_time(run) = occursin(r"^IAF_m\d\d$", run) ? seed_start(run) + 60 : -Inf

function raw_series!(found, file, names, t_min)
    coords = grid_coords(); area = coords["area"]; bottom = coords["bottom"]
    jldopen(file) do fh
        haskey(fh, "timeseries/t") || return
        present = filter(n -> haskey(fh, "timeseries/$n"), names)
        isempty(present) && return
        for key in filter(k -> k != "serialized", collect(keys(fh["timeseries/t"])))
            t = Float64(fh["timeseries/t/$key"]); t > t_min || continue
            for n in present
                A = fh["timeseries/$n/$key"]
                if length(A) == 1
                    found[n][t] = Float64(only(A))
                else
                    A = A[:, 1:Ny, 1]
                    wet = (bottom .< -max(output_depth(n), 0.5)) .& isfinite.(A)
                    found[n][t] = sum(A[wet] .* area[wet]) / sum(area[wet])
                end
            end
        end
    end
end

"""
    run_series(run, names)

Area-mean (or scalar) time series of the outputs `names` of a run (e.g. "T_0000m", "T_integral", "extent_north"):
the post-processed series, plus raw files that are not post-processed yet (in outputs/<run>/ or
outputs/_restored/<run>/). Returns Dict(name => (t, values)), times in seconds since the run's reference date.
"""
function run_series(run, names)
    found = Dict(n => Dict{Float64, Float64}() for n in names)
    t_min = first_valid_time(run)
    done = Set{String}()
    ppdir = joinpath(POSTPROCESSED, run, "timeseries")
    for f in (isdir(ppdir) ? sort(readdir(ppdir); by = run_part_key) : String[])
        push!(done, f)
        jldopen(joinpath(ppdir, f)) do fh
            t = fh["t"]
            for n in names
                k = haskey(fh, n) ? n : haskey(fh, n * "_areamean") ? n * "_areamean" : nothing
                isnothing(k) && continue
                for (τ, x) in zip(t, fh[k])
                    τ > t_min && (found[n][τ] = x)
                end
            end
        end
    end
    for dir in (joinpath(OUTPUTS, run), joinpath(OUTPUTS, "_restored", run))
        isdir(dir) || continue
        raw = filter(f -> endswith(f, ".jld2") && !occursin("checkpoint", f) && !startswith(f, "latitude") && !(f in done), readdir(dir))
        for f in sort(raw; by = run_part_key)
            try
                raw_series!(found, joinpath(dir, f), names, t_min)
            catch err
                @warn "Could not read $f (being written?)" exception = err
            end
        end
    end
    return Dict(n => (t = sort(collect(keys(d))), values = [d[τ] for τ in sort(collect(keys(d)))]) for (n, d) in found)
end

"""
    overturning_series(run; latitude = 26.5, basin = 2, coordinate = :depth)

Maximum of the overturning streamfunction (Sv) at the latitude nearest `latitude`, for each 5-day record of the
run's latitude_transports files: in depth (the largest northward transport above any level) or in σ₂ (the
largest transport of water lighter than any density). Basins: 1 global, 2 Atlantic + Arctic, 3 Indo-Pacific.
Also returns the seconds each record averaged (5 days for a full window).
"""
function overturning_series(run; latitude = 26.5, basin = 2, coordinate = :depth)
    t = Float64[]; ψ = Float64[]; seconds = Float64[]
    dir = joinpath(OUTPUTS, run); isdir(dir) || return (; t, ψ, seconds)
    for f in sort(filter(f -> startswith(f, "latitude_transports") && endswith(f, ".jld2"), readdir(dir)); by = run_part_key)
        try
            jldopen(joinpath(dir, f)) do fh
                haskey(fh, "records") || return
                n = argmin(abs.(fh["latitudes"] .- latitude))
                for key in keys(fh["records"])
                    r = "records/$key"
                    if coordinate == :depth
                        transport = fh["$r/psi_depth"][n, :, basin]
                        streamfunction = reverse(cumsum(reverse(Float64.(transport))))   # above the bottom of each level
                        value = maximum(streamfunction)
                    else
                        value = maximum(cumsum(Float64.(fh["$r/psi_sigma2"][n, :, basin])))
                    end
                    isfinite(value) || continue                     # a record written while a run blew up
                    push!(t, fh["$r/time"]); push!(ψ, value / 1e6); push!(seconds, fh["$r/depth_seconds"])
                end
            end
        catch err
            @warn "Could not read $f" exception = err
        end
    end
    order = sortperm(t)
    return (t = t[order], ψ = ψ[order], seconds = seconds[order])
end

"""
    ensemble_matrix(series_by_member; step = WINDOW)

Put members' time series on common dates: each value goes to the nearest multiple of `step` (5 days, or a
month for sea ice). Returns the dates and a (date × member) matrix with NaN where a member has no value.
"""
function ensemble_matrix(series_by_member; step = WINDOW)
    names = sort(collect(keys(series_by_member)))
    bins = Dict{Float64, Dict{String, Float64}}()
    for m in names
        s = series_by_member[m]
        for (τ, x) in zip(s.t, s.values)
            b = round(τ / step) * step
            get!(bins, b, Dict{String, Float64}())[m] = x
        end
    end
    dates = sort(collect(keys(bins)))
    X = [get(bins[b], m, NaN) for b in dates, m in names]
    return (; dates, members = names, X)
end

end # module
