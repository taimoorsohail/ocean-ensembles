# One job's worth of one member of the 1/6° interannual (IAF) ensemble.
#
# Design: the RYF control (repeat-year 1990-91 weather) has run for ~90 years. Twenty snapshots of it
# ("seeds", one a day for 10 days around each equinox of model year 89) start twenty members. Each member
# runs the real JRA55-do v1.5.0 weather once, from its seed's calendar date in 1958 to the end of 2019.
# The model itself (grid, physics, sea ice, fluxes) is exactly the control's (RYF_sxtdeg_serial.jl); only
# the forcing and the dates differ. The control keeps running as the 21st run, to measure drift.
#
# Each member lives in outputs/IAF_mNN/, which holds seed.txt (written by setup_members.sh):
#     line 1: the seed checkpoint file;   line 2: the start, in days after 1 Jan 1958 00:00 UTC
# The first job of a member loads only the model state (ocean, ice, coupler) from the seed, sets every
# clock to the member's 1958 start date, and runs. Later jobs restart from the member's own checkpoints.
# A member never starts from scratch: if it has checkpoint files but none can be read, the job stops.
#
# Environment: MEMBER (e.g. IAF_m01), RUN_ID (this job's run number), JOB_END (unix time the job ends).
# Run from experiments/submission_scripts with `julia --project`, as the control is.

member = ENV["MEMBER"]
ENV["RUN_NAME"] = member                      # sets output_path = outputs/<member>/ in the included script
# The CFL spike logs go in the member's own folder, not the shared notes folder the control uses
ENV["NOTES_DIR"] = joinpath(get(ENV, "OUTPUT_ROOT", "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs"), member, "diagnostics")
mkpath(ENV["NOTES_DIR"])
# Overturning and zonal-mean diagnostics (latitude_transports.jl): on when LATITUDE_TRANSPORTS=true, or when the file
# LATITUDE_TRANSPORTS_ON exists in outputs/IAF_logs/ (every member) or in outputs/<member>/ (this member only).
# Each job reads this when it starts, so touching the file switches it on for every job that starts afterwards.
let root = get(ENV, "OUTPUT_ROOT", "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs")
    flags = (joinpath(root, "IAF_logs", "LATITUDE_TRANSPORTS_ON"), joinpath(root, member, "LATITUDE_TRANSPORTS_ON"))
    haskey(ENV, "LATITUDE_TRANSPORTS") || (ENV["LATITUDE_TRANSPORTS"] = string(any(isfile, flags)))
    # The same for the straits, hydrographic lines and heat transport (ocean_sections.jl): OCEAN_SECTIONS_ON
    section_flags = (joinpath(root, "IAF_logs", "OCEAN_SECTIONS_ON"), joinpath(root, member, "OCEAN_SECTIONS_ON"))
    haskey(ENV, "OCEAN_SECTIONS") || (ENV["OCEAN_SECTIONS"] = string(any(isfile, section_flags)))
    # And the deeper 5-day output (T, S, u, v at 1500, 2000, 3000 m and the bottom layer): DEEP_OUTPUT_ON
    deep_flags = (joinpath(root, "IAF_logs", "DEEP_OUTPUT_ON"), joinpath(root, member, "DEEP_OUTPUT_ON"))
    haskey(ENV, "DEEP_OUTPUT") || (ENV["DEEP_OUTPUT"] = string(any(isfile, deep_flags)))
end
include(joinpath(@__DIR__, "RYF_sxtdeg_serial.jl"))

# Member settings that differ from the control (these globals are read when the functions are called)
default_checkpoint_prefix = "IAF_sxtdeg_checkpoint"
checkpoint_interval = TimeInterval(30days)   # ~30 min of computing; every job also checkpoints at its end
checkpoint_archive_stride = 12               # every 12th checkpoint (360 days, ~yearly) goes to Mediaflux

const member_Δt = 45minutes

# Shorter time steps through storms that blow the model up at 45 minutes: (first day, end day, time step).
# Every member uses the same table, so they all step the same way through the same dates.
#   * Hurricane Carla (landfall in Texas on 11 Sep 1961) drove 5-10 m/s surface currents over the 25-70 m
#     deep Texas shelf: a CFL of 1.6-2.0 at 45 minutes. m01, m02, m11 and m12 all blew up there (2026-12-09).
const built_in_storm_time_steps = [(DateTime(1961, 9, 1), DateTime(1961, 9, 20), 15minutes)]

# More windows come from the shared table outputs/IAF_logs/storm_windows.txt, one per line:
#     <first day> <end day> <time step in minutes>   # why
# iaf/add_storm_window.py adds a line when a run blows up, so the next try steps through more carefully.
# The table is read when a run starts; sync_from_gadi.sh keeps Spartan's and Gadi's tables the same.
const storm_windows_file = joinpath(get(ENV, "OUTPUT_ROOT", "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs"),
                                    "IAF_logs", "storm_windows.txt")

function read_storm_windows(file)
    windows = Tuple{DateTime, DateTime, Float64}[]
    isfile(file) || return windows
    for line in eachline(file)
        fields = split(first(split(line, "#")))
        length(fields) == 3 || continue
        push!(windows, (DateTime(fields[1]), DateTime(fields[2]), parse(Float64, fields[3]) * minutes))
    end
    return windows
end

const storm_time_steps = vcat(built_in_storm_time_steps, read_storm_windows(storm_windows_file))
@info "Storm windows with a shorter time step" storm_time_steps
# IAF_STOP_DATE (e.g. "1959-03-17") stops a run early, for tests; members run to the start of 2020
const iaf_end_date = DateTime(get(ENV, "IAF_STOP_DATE", "2020-01-01"))
const iaf_stop_time = Dates.value(Millisecond(iaf_end_date - iaf_reference_date)) / 1000   # seconds
const job_end_margin = 15 * 60               # seconds left at the end of the job to write the last checkpoint

model_date(t) = iaf_reference_date + Millisecond(round(Int, 1000 * t))

# The time step for model time t (seconds): the shortest of the storm windows the date is in, 45 minutes otherwise
function member_time_step(t)
    date = model_date(t)
    Δt = member_Δt
    for (first_day, end_day, window_Δt) in storm_time_steps
        first_day <= date < end_day && (Δt = min(Δt, window_Δt))
    end
    return Δt
end

# A callback that sets the time step from the model date before every step. Oceananigans calls
# `initialize!` before the first step of a run, so a run restarted inside a storm window starts
# with the short step too (restoring a checkpoint does not set the time step).
struct StormTimeStep end

function (::StormTimeStep)(simulation)
    Δt = member_time_step(simulation.model.clock.time)
    if Δt != simulation.Δt
        @info "Time step set to $(prettytime(Δt)) at $(model_date(simulation.model.clock.time))"
        simulation.Δt = Δt
    end
    return nothing
end

Oceananigans.initialize!(storm_time_step::StormTimeStep, simulation) = storm_time_step(simulation)

# The callback keeps no state of its own, so a checkpoint stores nothing for it and restoring does nothing
# (checkpoints written before this rule store the empty callback itself, which is ignored too).
Oceananigans.prognostic_state(::StormTimeStep) = nothing
Oceananigans.restore_prognostic_state!(storm_time_step::StormTimeStep, saved) = storm_time_step
Oceananigans.restore_prognostic_state!(storm_time_step::StormTimeStep, ::Nothing) = storm_time_step

"""
    start_from_seed!(simulation, seed_file, start_time)

Load only the model state (ocean, sea ice, coupler) from `seed_file`, leaving out the control's output
writers, callbacks and schedules, then put every clock at `start_time` (seconds after 1 Jan 1958) with
the iteration count at zero. The forcing is then re-read for the new date and the total-water reference
is reset to the water the seed holds.
"""
function start_from_seed!(simulation, seed_file, start_time)
    @info "Starting $member from seed $seed_file at $(model_date(start_time))"
    state = load_checkpoint_state(seed_file)
    model = simulation.model

    # Restore only the parts that hold the model's state:
    #   * not the radiation, atmosphere and land: they store nothing but their clocks, and restoring those
    #     would set them to the control's date (~90 years in) and make them load JRA55 forcing for a date
    #     that does not exist in 1958-2019;
    #   * for the ocean and sea ice, only the models inside their simulations: the simulations also hold the
    #     control's output writers (file part numbers, yearly file-splitting timers) and callbacks, which
    #     would carry on counting from the control's date.
    Oceananigans.restore_prognostic_state!(model.interfaces, state.model.interfaces)
    Oceananigans.restore_prognostic_state!(model.ocean.model, state.model.ocean.model)
    Oceananigans.restore_prognostic_state!(model.sea_ice.model, state.model.sea_ice.model)

    for clock in (model.clock, model.ocean.model.clock, model.sea_ice.model.clock)
        clock.time = start_time
        clock.iteration = 0
    end

    # The atmosphere, radiation and rivers have their own clocks: move them too and load their data
    synchronize_pickup_component_clocks!(model)
    Oceananigans.TimeSteppers.update_state!(model)

    normalization = simulation.callbacks[:total_water].func
    compute_total_water!(normalization, model)
    normalization.reference_water .= normalization.total_water
    return nothing
end

"""
    add_model_date_file!(simulation)

Write the model date to outputs/<member>/model_date.txt every model day. The forcing manager reads it
to decide which years of forcing to keep on disk.
"""
function add_model_date_file!(simulation)
    file = joinpath(output_path, "model_date.txt")
    function write_model_date(sim)
        write(file * ".tmp", string(model_date(sim.model.clock.time)), "\n")
        mv(file * ".tmp", file; force=true)
        return nothing
    end
    add_callback!(simulation, write_model_date, TimeInterval(1days); name=:model_date)
    return write_model_date
end

"""
    add_output_window_alignment!(simulation, writer_groups...)

Make every time-averaged output (5-day fields and integrals, monthly sea ice) use the same averaging windows in
every member: windows counted from 1 Jan 1958 00:00. Without this, each member's averaging windows start at
its own seed date, and members started on different days never have output at the same moments, so the
ensemble spread (differences between members at the same time) cannot be computed.

Oceananigans sets a schedule's start when the run begins (and restores it from checkpoints), so this is done
by a callback on the first time step of each job. It changes a schedule only if its windows are not already
counted from 1 Jan 1958, so it acts once per member. The averaging window in progress at that moment is restarted:
that one record covers less than the full window; every record after it is a normal, aligned average.
"""
function add_output_window_alignment!(simulation, writer_groups...)
    # The coupled simulation's writers (fields, sea ice) plus any others passed in (the ocean simulation
    # holds the integrals writer)
    groups = (simulation.output_writers, writer_groups...)
    aligned = Ref(false)
    function align_output_windows(sim)
        aligned[] && return nothing
        aligned[] = true
        t = sim.model.clock.time
        for writers in groups, (name, writer) in writers
            hasproperty(writer, :outputs) || continue
            iaf_rerun && name == :sea_ice && continue     # a rerun keeps the original sea-ice windows (see below)
            averages = [o for o in values(writer.outputs) if o isa Oceananigans.OutputWriters.WindowedTimeAverage]
            isempty(averages) && continue
            schedules = vcat(Any[writer.schedule], Any[a.schedule for a in averages])
            all(s -> iszero(s.first_actuation_time), schedules) && continue
            for s in schedules
                # Next window end counted from the member's seed day, and whether it is already a window end
                # counted from 1 Jan 1958 (members whose seed day is a multiple of the interval): then only the
                # bookkeeping changes and the window in progress is kept.
                next_own = s.first_actuation_time + (s.actuations + 1) * s.interval
                n = round(Int, next_own / s.interval)
                if abs(next_own - n * s.interval) < 60    # within a minute
                    s.first_actuation_time = zero(s.first_actuation_time)
                    s.actuations = n - 1
                else
                    s.first_actuation_time = zero(s.first_actuation_time)
                    s.actuations = floor(Int, t / s.interval)     # next output at the next multiple of the interval
                    hasproperty(s, :collecting) && (s.collecting = false)
                end
            end
            @info "Output $name now averages over common $(prettytime(writer.schedule.interval)) windows counted from 1 Jan 1958; next output at $(model_date((writer.schedule.actuations + 1) * writer.schedule.interval))"
        end
        return nothing
    end
    add_callback!(simulation, align_output_windows, IterationInterval(1); name=:align_output_windows)
    return nothing
end

#####
##### Reruns of a member's first years with its original averaging windows (IAF_RERUN=true)
#####
# The first runs of the earliest members averaged their output over windows counted from each member's own seed
# day, not over the common windows of every member (5 days, or 365/12 days for sea ice, counted from 1 Jan 1958),
# so their early records cannot be combined exactly. A rerun from the seed repeats the original ocean exactly
# (same code, same type of GPU, same time steps) and writes output over the common windows on the way:
#   * The 5-day outputs use the common windows from the start. Their windows end at midnight, which is always the
#     end of a 45-minute step, so this changes no time step.
#   * The monthly sea-ice writer keeps the member's own windows. They end at odd hours (every 365/12 days),
#     where Oceananigans shortens a step to land exactly on the window's end; those short steps are part of the
#     original run. Its file (sea_ice_monthly_...) can be compared with the original's to show the rerun is exact.
#   * SharedMonthlySeaIce, called after every step, averages the sea ice over the common monthly windows without
#     changing any time step (a callback called every step is not scheduled in time) into sea_ice_aligned_....
# Run in outputs/_rerun/<member>/ (OUTPUT_ROOT), with IAF_STOP_DATE set to where the original switched to the
# common windows. See claude-notes/scripts/rerun_misaligned.sh.
const iaf_rerun = get(ENV, "IAF_RERUN", "false") == "true"
const sea_ice_month = 365days / 12          # 2,628,000 s exactly, so window ends are exact in Float64

mutable struct SharedMonthlySeaIce{C, E, A}
    concentration :: C          # the sea-ice concentration field
    extents :: E                # (north, south) extent fields (area-integrals), computed when sampled
    sum :: A                    # time integral of the concentration over the month in progress (on the GPU)
    extent_sums :: Vector{Float64}
    seconds :: Float64          # time covered so far in the month in progress
    last_time :: Float64
    filepath :: String
end

# Add `w` seconds of the state at the end of the step to the month in progress. As in Oceananigans' own time
# averages, each step counts with the values at its end.
function add_to_month!(s::SharedMonthlySeaIce, w, north, south)
    s.sum .+= w .* interior(s.concentration)
    s.extent_sums .+= w .* (north, south)
    s.seconds += w
    return nothing
end

function write_month!(s::SharedMonthlySeaIce, t, iteration)
    key = string(iteration)
    jldopen(s.filepath, "a+") do file
        file["timeseries/t/$key"] = t
        file["timeseries/ice_concentration/$key"] = Float32.(Array(s.sum) ./ s.seconds)
        file["timeseries/extent_north/$key"] = fill(Float32(s.extent_sums[1] / s.seconds), 1, 1, 1)
        file["timeseries/extent_south/$key"] = fill(Float32(s.extent_sums[2] / s.seconds), 1, 1, 1)
        file["window_seconds/$key"] = s.seconds     # less than a month for the first window after the seed
    end
    fill!(s.sum, 0); fill!(s.extent_sums, 0); s.seconds = 0
    return nothing
end

function (s::SharedMonthlySeaIce)(simulation)
    t = simulation.model.clock.time
    t0 = s.last_time
    s.last_time = t
    t > t0 || return nothing
    foreach(compute!, s.extents)
    north, south = (Float64(Array(interior(e))[1]) for e in s.extents)
    month_end = (floor(t0 / sea_ice_month) + 1) * sea_ice_month      # the first window end after t0
    if t >= month_end                                                 # this step reaches or crosses it
        add_to_month!(s, month_end - t0, north, south)
        write_month!(s, month_end, simulation.model.clock.iteration)
        t > month_end && add_to_month!(s, t - month_end, north, south)
    else
        add_to_month!(s, t - t0, north, south)
    end
    return nothing
end

Oceananigans.initialize!(s::SharedMonthlySeaIce, simulation) = (s.last_time = simulation.model.clock.time; nothing)

# The month in progress is part of every checkpoint, so a restart carries on with it
Oceananigans.prognostic_state(s::SharedMonthlySeaIce) =
    (; sum = Array(s.sum), extent_sums = copy(s.extent_sums), seconds = s.seconds, last_time = s.last_time)

function Oceananigans.restore_prognostic_state!(s::SharedMonthlySeaIce, from)
    from === nothing && return s
    copyto!(s.sum, on_architecture(architecture(s.concentration), from.sum))
    s.extent_sums .= from.extent_sums; s.seconds = from.seconds; s.last_time = from.last_time
    @info @sprintf("Sea ice over common monthly windows: continuing the month in progress (%.2f days averaged)", s.seconds / 86400)
    return s
end

function add_shared_monthly_sea_ice!(simulation, run_id)
    outputs = simulation.output_writers[:sea_ice].outputs     # time averages; their operands are the fields
    concentration = outputs[:ice_concentration].operand
    extents = (outputs[:extent_north].operand, outputs[:extent_south].operand)
    filepath = joinpath(output_path, @sprintf("sea_ice_aligned_sxtdeg_IAF_run%04d.jld2", run_id))
    s = SharedMonthlySeaIce(concentration, extents, zero(interior(concentration)), zeros(2), 0.0, 0.0, filepath)
    add_callback!(simulation, s, IterationInterval(1); name = :shared_monthly_sea_ice)
    @info "Rerun: sea ice averaged over common monthly windows written to $filepath"
    return s
end

# Disk guard: every 100 steps, check the free space on the disk that holds the outputs. Below DISK_STOP_GB
# (default 100 GB) the run stops cleanly: it ends its run as at the end of a job, writing a checkpoint, so nothing
# is lost; the job scripts then wait until the storage watcher has made room. Without this, a full disk made runs
# crash while writing, three times in a row, and the members stopped (12 Dec 2026).
const disk_stop_bytes = parse(Float64, get(ENV, "DISK_STOP_GB", "100")) * 1e9
function stop_if_disk_full(simulation)
    free = Base.diskstat(output_path).available
    if free < disk_stop_bytes
        @warn "Only $(round(free / 1e9; digits=1)) GB free on the output disk; stopping now (a checkpoint is written)"
        touch(joinpath(output_path, "STOPPED_DISK_FULL"))
        simulation.running = false
    end
    return nothing
end

function run_member_job()
    seed_lines = readlines(joinpath(output_path, "seed.txt"))
    seed_file = strip(seed_lines[1])
    start_time = parse(Float64, strip(seed_lines[2])) * days
    run_id = parse(Int, ENV["RUN_ID"])

    state = build_simulation(GPU(), run_id; add_outputs=true, forcing=:IAF)
    write_model_date = add_model_date_file!(state.simulation)
    add_output_window_alignment!(state.simulation, state.ocean.output_writers)
    state.simulation.callbacks[:storm_time_step] = Callback(StormTimeStep(), IterationInterval(1))
    iaf_rerun && add_shared_monthly_sea_ice!(state.simulation, run_id)
    add_callback!(state.simulation, stop_if_disk_full, IterationInterval(100); name = :disk_guard)
    rm(joinpath(output_path, "STOPPED_DISK_FULL"); force = true)

    candidates = checkpoint_candidates(default_checkpoint_prefix)
    latest = latest_valid_checkpoint(default_checkpoint_prefix)
    wall_time_limit() = parse(Int, ENV["JOB_END"]) - time() - job_end_margin

    if isnothing(latest)
        isempty(candidates) || error("$member has checkpoint files but none can be read; not restarting it from the seed. Check $(output_path).")
        start_from_seed!(state.simulation, seed_file, start_time)
        write_model_date(state.simulation)
        run_segment!(state; pickup=false, Δt=member_Δt, stop_time=iaf_stop_time, wall_time_limit=wall_time_limit())
    else
        run_segment!(state; pickup=true, Δt=member_Δt, stop_time=iaf_stop_time, wall_time_limit=wall_time_limit())
    end

    t = state.simulation.model.clock.time
    @info "$member run $run_id ended at $(model_date(t))"
    if t >= iaf_stop_time - member_Δt && !iaf_rerun
        write(joinpath(output_path, "DONE"), "reached $(model_date(t))\n")
        @info "$member has reached its end date $(iaf_end_date)"
    end
    return nothing
end

run_member_job()
