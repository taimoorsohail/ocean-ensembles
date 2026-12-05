# One segment of a distributed RYF run, launched on every MPI rank. Set from the environment:
# CELLS_PER_DEGREE, RUN_NAME, OUTPUT_ROOT (read by RYF_sxtdeg_serial.jl), CHILD_ARCH (CPU or GPU),
# DT_MINUTES, STOP_DAYS and JOB_END (Unix time the job ends; a checkpoint is written 20 min before).
# Optional: PICKUP=true restarts from the latest checkpoint; RUN_ID numbers this segment's output files (default 1).
# Optional: DATA_PATH, NOTES_DIR (see RYF_sxtdeg_serial.jl) and PARTITION_X / PARTITION_Y (default 2 and 2).
# Optional: DT_SWITCH_DAYS and DT_SWITCH_MINUTES change the time step to DT_SWITCH_MINUTES once the model
# reaches DT_SWITCH_DAYS (for example 365 and 20: use a 20 min step from the end of the first model year on).
using MPI
MPI.Init()
include(joinpath(@__DIR__, "..", "RYF_sxtdeg_serial.jl"))

child_arch = get(ENV, "CHILD_ARCH", "GPU") == "GPU" ? GPU() : CPU()
# PARTITION_X and PARTITION_Y set how the globe is split between GPUs (default 2 x 2 = 4 GPUs;
# for example 1 x 2 for 2 GPUs). A checkpoint only fits the split it was written with.
px = parse(Int, get(ENV, "PARTITION_X", "2"))
py = parse(Int, get(ENV, "PARTITION_Y", "2"))
arch = Distributed(child_arch; partition=Partition(px, py))

run_id = parse(Int, get(ENV, "RUN_ID", "1"))
state = build_simulation(arch, run_id; add_outputs=true)
if haskey(ENV, "DT_SWITCH_DAYS")
    switch_time = parse(Float64, ENV["DT_SWITCH_DAYS"]) * days
    switched_Δt = parse(Float64, get(ENV, "DT_SWITCH_MINUTES", "20")) * minutes

    # Checked every step: once the model clock passes switch_time, use the new time step.
    function switch_time_step!(simulation)
        if simulation.model.clock.time >= switch_time && simulation.Δt != switched_Δt
            @info "Switching time step" from=prettytime(simulation.Δt) to=prettytime(switched_Δt) day=simulation.model.clock.time / days
            simulation.Δt = switched_Δt
        end
        return nothing
    end

    add_callback!(state.simulation, switch_time_step!, IterationInterval(1); name=:time_step_switch)
end

# The run starts with DT_MINUTES. If it is already past DT_SWITCH_DAYS, the switch above changes
# the step on the first iteration.
Δt_start = parse(Float64, ENV["DT_MINUTES"]) * minutes

run_segment!(state; pickup=get(ENV, "PICKUP", "false") == "true",
             Δt=Δt_start,
             stop_time=parse(Float64, ENV["STOP_DAYS"]) * days,
             wall_time_limit=parse(Int, ENV["JOB_END"]) - time() - 20 * 60)
