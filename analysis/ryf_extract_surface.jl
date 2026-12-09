# Keep the surface fields of the RYF control's raw 5-day output (which is moved to Mediaflux) in a compact file per
# model year, for the diagnostics that need every 5-day record over many years: eddy and mean kinetic energy,
# sea-level variability, mean surface speed, surface vorticity, and the 10-year animations (ryf_diagnostics.jl,
# ryf_animations.jl).
#
# Usage (from gadi-ensembles/experiments/submission_scripts):
#   julia --project ../../analysis/ryf_extract_surface.jl <year number> <fields_5day file> [more files of that year]
# Writes postprocessed/RYF_control/surface5day/year_NNNN.jld2 with, for every 5-day record (key = iteration):
#   t/<it>                                  model time (s)
#   u/<it>, v/<it>                          surface velocity (m/s) at the cell faces (west and south faces)
#   T/<it>, S/<it>, ssh/<it>, mld/<it>      SST, SSS, sea level, mixed-layer depth (sea ice is only written monthly)
#   zeta/<it>                               surface relative vorticity ∂v/∂x − ∂u/∂y (1/s) at the cell corners
# all Float32 on the model's 2160 × 1080 grid. Records already in the file are skipped, so a year that is split over
# several raw files (one per run) can be added file by file.

using Oceananigans, JLD2, Printf
using Oceananigans.Operators: ζ₃ᶠᶠᶜ
using Oceananigans.BoundaryConditions: fill_halo_regions!

const ROOT = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
year_number = parse(Int, ARGS[1])
files = ARGS[2:end]
outdir = joinpath(ROOT, "postprocessed", "RYF_control", "surface5day"); mkpath(outdir)
outfile = joinpath(outdir, @sprintf("year_%04d.jld2", year_number))

# The run's horizontal grid (as RYF_sxtdeg_serial.jl: 6 cells per degree); one level, as only horizontal sizes matter
grid = TripolarGrid(CPU(); size = (2160, 1080, 1), z = (-1, 0), halo = (7, 7, 7), fold_topology = FaceFolded)
Nx, Ny = 2160, 1080
u = XFaceField(grid); v = YFaceField(grid)
ζ = Field(KernelFunctionOperation{Face, Face, Center}(ζ₃ᶠᶠᶜ, grid, u, v))

done = isfile(outfile) ? jldopen(f -> haskey(f, "t") ? Set(Float64(f["t/$k"]) for k in keys(f["t"])) : Set{Float64}(), outfile) : Set{Float64}()
layer(A) = Float32.(A[1:Nx, 1:Ny, 1])

for file in files
    jldopen(file) do raw
        iterations = sort(parse.(Int, filter(!=("serialized"), collect(keys(raw["timeseries/t"])))))
        added = 0
        for it in iterations
            t = Float64(raw["timeseries/t/$it"])
            t in done && continue
            us = raw["timeseries/u_0000m/$it"]; vs = raw["timeseries/v_0000m/$it"]
            interior(u)[:, :, 1] .= us[1:Nx, 1:Ny, 1]
            interior(v)[:, :, 1] .= vs[1:Nx, 1:size(interior(v), 2), 1]
            fill_halo_regions!(u); fill_halo_regions!(v)
            compute!(ζ)
            jldopen(outfile, "a+") do out
                out["t/$it"] = t
                out["u/$it"] = layer(us); out["v/$it"] = layer(vs)
                for (key, name) in (("T", "T_0000m"), ("S", "S_0000m"), ("ssh", "ssh"), ("mld", "mld"))
                    out["$key/$it"] = layer(raw["timeseries/$name/$it"])
                end
                out["zeta/$it"] = Float32.(interior(ζ, 1:Nx, 1:Ny, 1))
            end
            push!(done, t); added += 1
        end
        @info "$(basename(file)): $added records added to $(basename(outfile)) (day $(round(Int, minimum(done; init=0) / 86400))–$(round(Int, maximum(done; init=0) / 86400)))"
    end
end
