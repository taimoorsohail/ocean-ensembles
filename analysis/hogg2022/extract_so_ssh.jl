# Save the Southern Ocean part (south of 25° S) of the 5-day sea surface height from one raw fields_5day file,
# plus each record's global area-mean SSH (removed later, as Hogg et al. 2022 do). Records with NaNs (runs that
# blew up) are left out. Usage: julia extract_so_ssh.jl <fields_5day file> <output file>   (2026-12-14)
using JLD2
const PP = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/postprocessed"
src, dst = ARGS
c = load(joinpath(PP, "grid_coords.jld2"))
rows = findall(<=(-25), c["lat"][1, :])
ocean = c["bottom"] .< -0.5
w = ifelse.(ocean, c["area"], 0.0); W = sum(w)
times = Float64[]; gmean = Float64[]; maps = Array{Float32, 2}[]
jldopen(src) do fh
    iters = sort(parse.(Int, filter(k -> k != "serialized", collect(keys(fh["timeseries/t"])))))
    for i in iters
        η = Float64.(fh["timeseries/ssh/$i"][:, 1:1080, 1])
        all(isfinite, η[ocean]) || continue
        push!(times, fh["timeseries/t/$i"])
        push!(gmean, sum(η[ocean] .* w[ocean]) / W)
        push!(maps, Float32.(η[:, rows]))
    end
end
jldsave(dst; times, gmean, rows, ssh = isempty(maps) ? zeros(Float32, 0, 0, 0) : cat(maps...; dims = 3))
println("saved $(length(times)) records to $dst")
