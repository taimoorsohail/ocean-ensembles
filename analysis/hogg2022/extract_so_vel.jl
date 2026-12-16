# Save the Southern Ocean part (80° S, the grid edge, to 28° S) of the 5-day velocities u, v and temperature T at every saved depth (0, 30, 100,
# 200, 500, 1000 m and any deeper levels present) from one raw fields_5day file, moved to the cell centres
# (u averaged across the two east-west faces, v across the two north-south faces) so EKE can be formed directly.
# Records with NaNs are left out. Usage: julia extract_so_vel.jl <fields_5day file> <output file>   (2026-12-14)
using JLD2
const PP = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/postprocessed"
src, dst = ARGS
c = load(joinpath(PP, "grid_coords.jld2"))
rows = findall(l -> l <= -28, c["lat"][1, :])            # everything south of 28° S (grid ends at 80° S)
ocean = c["bottom"] .< -0.5
out = Dict{String, Any}("rows" => rows)
jldopen(src) do fh
    iters = sort(parse.(Int, filter(k -> k != "serialized", collect(keys(fh["timeseries/t"])))))
    names = filter(n -> occursin(r"^[uvT]_(\d{4}m|bottom)$", n), collect(keys(fh["timeseries"])))   # T for eddy heat fluxes v'T'
    keep = [i for i in iters if all(isfinite, Float64.(fh["timeseries/ssh/$i"][:, 1:1080, 1])[ocean])]
    out["times"] = [Float64(fh["timeseries/t/$i"]) for i in keep]
    for n in names
        maps = Array{Float32, 2}[]
        for i in keep
            A = fh["timeseries/$n/$i"]
            if startswith(n, "T")
                push!(maps, Float32.(A[:, rows, 1]))
            elseif startswith(n, "u")
                a = A[:, 1:1080, 1]; push!(maps, Float32.(0.5 .* (a[:, rows] .+ circshift(a, (-1, 0))[:, rows])))
            else
                push!(maps, Float32.(0.5 .* (A[:, rows, 1] .+ A[:, rows .+ 1, 1])))
            end
        end
        out[n] = cat(maps...; dims = 3)
    end
end
jldopen(fh -> foreach(k -> fh[k] = out[k], keys(out)), dst, "w")
println("saved $(length(out["times"])) records of $(length(keys(out)) - 2) velocity fields to $dst")
