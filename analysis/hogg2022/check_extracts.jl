# Open every extracted file (SSH and velocity extracts) and delete any that cannot be read, for example
# files cut short when an earlier run was stopped. The fetch script then simply redoes them.
using JLD2
G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs"
bad = String[]
for d in ("_hogg_ssh", "_hogg_vel"), m in readdir(joinpath(G, d)), f in readdir(joinpath(G, d, m); join = true)
    endswith(f, ".jld2") || continue
    ok = try
        jldopen(fh -> all(k -> (fh[k]; true), keys(fh)), f)
    catch
        false
    end
    ok || (push!(bad, f); rm(f))
end
println("checked extracts; removed $(length(bad)) unreadable: ", basename.(bad))
