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

Put every time-averaged output (5-day fields and integrals, monthly sea ice) on one shared time grid counted
from 1 Jan 1958 00:00, the same for every member. Without this, each member's averaging windows start at
its own seed date, and members started on different days never have output at the same moments, so the
ensemble spread (differences between members at the same time) cannot be computed.

Oceananigans sets a schedule's start when the run begins (and restores it from checkpoints), so this is done
by a callback on the first time step of each job. It changes a schedule only if it is not already on the
shared grid, so it acts once per member. The averaging window in progress at that moment is restarted:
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
            averages = [o for o in values(writer.outputs) if o isa Oceananigans.OutputWriters.WindowedTimeAverage]
            isempty(averages) && continue
            schedules = vcat(Any[writer.schedule], Any[a.schedule for a in averages])
            all(s -> iszero(s.first_actuation_time), schedules) && continue
            for s in schedules
                # Next output time on the member's own grid, and whether it already falls on the shared grid
                # (members whose seed day is a multiple of the interval): then only the bookkeeping changes
                # and the window in progress is kept.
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
            @info "Output $name aligned to a shared $(prettytime(writer.schedule.interval)) grid from 1 Jan 1958; next output at $(model_date((writer.schedule.actuations + 1) * writer.schedule.interval))"
        end
        return nothing
    end
    add_callback!(simulation, align_output_windows, IterationInterval(1); name=:align_output_windows)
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
    if t >= iaf_stop_time - member_Δt
        write(joinpath(output_path, "DONE"), "reached $(model_date(t))\n")
        @info "$member has reached its end date $(iaf_end_date)"
    end
    return nothing
end

run_member_job()
