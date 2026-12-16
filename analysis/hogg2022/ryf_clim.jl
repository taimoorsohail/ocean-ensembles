# Eddy part relative to the RYF control's seasonal climatology (2026-12-15).
# The RYF control is spun up (repeat-year forcing, so no trend), so its last 10 years give a clean "normal year":
# for each of the 73 five-day slots of the 365-day year we average u, v and SSH over model years 78–87 (files
# postprocessed/RYF_control/surface5day/year_0078 … year_0087). The climatology is then "tiled" along the IAF record:
# each IAF 5-day record has the climatology of the same day of the year subtracted,
#     u'(x, y, t) = u_m(x, y, t) − ū_RYF(x, y, slot(t)),   and the same for v and SSH.
# Velocities are moved to the cell centres in the same way as the IAF extracts; SSH has its global area mean removed
# record by record (as for the IAF extracts). Leap days in the IAF calendar fall into the last slot.
# Used by hogg_fig1_surface.jl, hogg_fig2.jl and hogg_fig6.jl when EDDY=ryfclim, or EDDY=ryfclim_trend (climatology
# removed, then each member's own mean and linear trend of the remainder), or EDDY=ryfdrift (the intended one:
# u' = u − ū_RYF(day of year) − b_RYF (t − t̄), the climatology plus the control's own linear drift, so u' = F + I),
# or EDDY=ryfdrift_mean (agreed method, 2026-12-15: u_m = u − ū_RYF(day) − RYF drift, then u' = u_m − time mean of u_m
# over the whole record; EKE = ½(u'² + v'²)).
using JLD2, Dates, Statistics

const RYF_DIR = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/postprocessed/RYF_control/surface5day"
const RYF_CLIM_FILE = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs/_hogg_derived/ryf_clim_surface.jld2"
const RYF_YEARS = 78:87
slot_of_ryf(t) = floor(Int, mod((t - 2.5 * 86400) / 86400, 365) / 5) + 1            # 1…73, from the window centre
function slot_of_iaf(t)                                                              # t: seconds since 1958-01-01
    d = DateTime(1958, 1, 1) + Millisecond(round(Int, (t - 2.5 * 86400) * 1000))
    doy = dayofyear(d) - 1 + (hour(d) + minute(d) / 60) / 24
    return min(floor(Int, doy / 5), 72) + 1
end

function build_ryf_clim()
    cc = load("/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/postprocessed/grid_coords.jld2")
    crows = findall(<=(-25), cc["lat"][1, :]); nx = size(cc["lat"], 1); ny = length(crows)
    ocean = cc["bottom"] .< -0.5; w = ifelse.(ocean, cc["area"], 0.0); W = sum(w)
    U = zeros(Float32, nx, ny, 73); V = zeros(Float32, nx, ny, 73); H = zeros(Float32, nx, ny, 73); n = zeros(Int, 73)
    for y in RYF_YEARS
        jldopen(joinpath(RYF_DIR, "year_" * lpad(y, 4, '0') * ".jld2")) do fh
            for it in keys(fh["t"])
                s = slot_of_ryf(fh["t/$it"]); n[s] += 1
                u = fh["u/$it"]; v = fh["v/$it"]; η = Float64.(fh["ssh/$it"])
                U[:, :, s] .+= 0.5f0 .* (u[:, crows] .+ circshift(u, (-1, 0))[:, crows])
                V[:, :, s] .+= 0.5f0 .* (v[:, crows] .+ v[:, crows .+ 1])
                H[:, :, s] .+= Float32.(η[:, crows] .- sum(η[ocean] .* w[ocean]) / W)
            end
        end
        println("RYF year $y added")
    end
    for s in 1:73; U[:, :, s] ./= n[s]; V[:, :, s] ./= n[s]; H[:, :, s] ./= n[s]; end
    mkpath(dirname(RYF_CLIM_FILE)); jldsave(RYF_CLIM_FILE; U, V, H, crows, n, years = collect(RYF_YEARS))
    println("saved ", RYF_CLIM_FILE, " (records per slot: ", extrema(n), ")")
end
isfile(RYF_CLIM_FILE) || build_ryf_clim()
const RYF_CLIM = load(RYF_CLIM_FILE)

# RYF drift: at each point a straight line fitted to the control's departure from its own climatology over years
# 78–87 (slope per day), centred on the mean time of those records. Used by EDDY=ryfdrift.
const RYF_TREND_FILE = replace(RYF_CLIM_FILE, "ryf_clim_surface" => "ryf_trend_surface")
function build_ryf_trend()
    crows = RYF_CLIM["crows"]; cc = load("/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/postprocessed/grid_coords.jld2")
    ocean = cc["bottom"] .< -0.5; w = ifelse.(ocean, cc["area"], 0.0); W = sum(w)
    files = [joinpath(RYF_DIR, "year_" * lpad(y, 4, '0') * ".jld2") for y in RYF_YEARS]
    ts = Float64[]; for f in files; jldopen(fh -> append!(ts, [fh["t/$it"] for it in keys(fh["t"])]), f); end
    τbar = sum(ts) / length(ts) / 86400; Sxx = sum((ts ./ 86400 .- τbar) .^ 2)
    nx, ny = size(RYF_CLIM["U"], 1), length(crows)
    BU = zeros(Float64, nx, ny); BV = zeros(Float64, nx, ny); BH = zeros(Float64, nx, ny)
    for f in files
        jldopen(f) do fh
            for it in keys(fh["t"])
                t = fh["t/$it"]; s = slot_of_ryf(t); dτ = t / 86400 - τbar
                u = fh["u/$it"]; v = fh["v/$it"]; η = Float64.(fh["ssh/$it"])
                BU .+= dτ .* (0.5 .* (u[:, crows] .+ circshift(u, (-1, 0))[:, crows]) .- RYF_CLIM["U"][:, :, s])
                BV .+= dτ .* (0.5 .* (v[:, crows] .+ v[:, crows .+ 1]) .- RYF_CLIM["V"][:, :, s])
                BH .+= dτ .* (η[:, crows] .- sum(η[ocean] .* w[ocean]) / W .- RYF_CLIM["H"][:, :, s])
            end
        end
        println("RYF trend: ", basename(f))
    end
    jldsave(RYF_TREND_FILE; BU = Float32.(BU ./ Sxx), BV = Float32.(BV ./ Sxx), BH = Float32.(BH ./ Sxx), τbar)
    println("saved ", RYF_TREND_FILE, " (centre day ", τbar, " = model year ", τbar / 365, ")")
end
# where a member's record sits on the control timeline (days): seed day + days since the member's start
function member_ryf_day(m)
    s = basename(strip(read(joinpath("/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs", m, "seed.txt"), String)))
    mt = match(r"_y\d+_(\d\d)(\d\d)_day(\d+)_", s); mo, dd, Dseed = parse.(Int, mt.captures)
    d0 = Dates.value(Date(1958, mo, dd) - Date(1958, 1, 1))
    return t -> Dseed + t / 86400 - d0
end

# subtract the tiled climatology from stacks read by the Hogg scripts (slots = round(t / 5 days), rows = grid rows)
function subtract_ryf_clim!(stacks, slots, rows, names, m = "")
    rsel = [findfirst(==(r), RYF_CLIM["crows"]) for r in rows]
    drift = get(ENV, "EDDY", "trend") in ("ryfdrift", "ryfdrift_mean")
    if drift
        isfile(RYF_TREND_FILE) || build_ryf_trend(); TR = load(RYF_TREND_FILE); dayof = member_ryf_day(m)
    end
    for (A, nm) in zip(stacks, names)
        C = startswith(nm, "u") ? RYF_CLIM["U"] : startswith(nm, "v") ? RYF_CLIM["V"] : RYF_CLIM["H"]
        Threads.@threads for k in eachindex(slots)
            s = slot_of_iaf(slots[k] * 5 * 86400.0)
            @views A[:, :, k] .-= C[:, rsel, s]
            if drift
                B = startswith(nm, "u") ? TR["BU"] : startswith(nm, "v") ? TR["BV"] : TR["BH"]
                @views A[:, :, k] .-= B[:, rsel] .* Float32(dayof(slots[k] * 5 * 86400.0) - TR["τbar"])
            end
        end
        if get(ENV, "EDDY", "trend") == "ryfdrift_mean"            # then minus its own time mean over the whole record
            Threads.@threads for j in axes(A, 2)
                for i in axes(A, 1); x = @view A[i, j, :]; x .-= sum(x) / length(x); end
            end
        end
    end
    return stacks
end
eddy_sfx(p) = (e = get(ENV, "EDDY", "trend"); e == "ryfclim" ? replace(p, r"\.(png|jld2)$" => s"_ryfclim.\1") :
                                         e == "ryfclim_trend" ? replace(p, r"\.(png|jld2)$" => s"_ryfclimtrend.\1") :
                                         e == "ryfdrift" ? replace(p, r"\.(png|jld2)$" => s"_ryfdrift.\1") :
                                         e == "ryfdrift_mean" ? replace(p, r"\.(png|jld2)$" => s"_ryfdriftmean.\1") : p)

# ---- every saved depth (2026-12-15): climatology and drift from the RYF extracts in outputs/_hogg_vel/RYF_control
# (model-year parts 78–87, same cell-centred Southern Ocean extraction as the IAF members), one file per level.
const RYF_VEL_DIR = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs/_hogg_vel/RYF_control"
ryf_level_file(l) = replace(RYF_CLIM_FILE, "ryf_clim_surface" => "ryf_clim_$l")
function build_ryf_level(l)                                  # u, v and T: 73-slot climatology + linear drift
    files = filter(f -> endswith(f, ".jld2"), sort(readdir(RYF_VEL_DIR; join = true)))
    vars = ("u", "v", "T"); C = Dict{String, Array{Float32, 3}}(); n = zeros(Int, 73); rows = Int[]; ts = Float64[]
    for f in files
        jldopen(f) do fh
            rows = fh["rows"]; times = fh["times"]
            for x in vars
                A = fh["$(x)_$l"]
                haskey(C, x) || (C[x] = zeros(Float32, size(A, 1), size(A, 2), 73))
                for (k, t) in enumerate(times); @views C[x][:, :, slot_of_ryf(t)] .+= A[:, :, k]; end
            end
            for t in times; n[slot_of_ryf(t)] += 1; push!(ts, t); end
        end
    end
    for x in vars, s in 1:73; C[x][:, :, s] ./= n[s]; end
    τbar = sum(ts) / length(ts) / 86400; Sxx = sum((ts ./ 86400 .- τbar) .^ 2)
    B = Dict(x => zeros(Float64, size(C[x], 1), size(C[x], 2)) for x in vars)
    for f in files
        jldopen(f) do fh
            for x in vars
                A = fh["$(x)_$l"]
                for (k, t) in enumerate(fh["times"]); @views B[x] .+= (t / 86400 - τbar) .* (A[:, :, k] .- C[x][:, :, slot_of_ryf(t)]); end
            end
        end
    end
    jldsave(ryf_level_file(l); U = C["u"], V = C["v"], T = C["T"], BU = Float32.(B["u"] ./ Sxx), BV = Float32.(B["v"] ./ Sxx),
            BT = Float32.(B["T"] ./ Sxx), τbar, rows, n, nrec = length(ts))
    println("RYF $l: climatology + drift of u, v, T from $(length(ts)) records (per slot $(extrema(n)))")
end
# agreed method at one depth: u_m = u − ū_RYF(day) − b_RYF (τ_m − τ̄), then minus its own time mean
# vars: which variable each stack holds ("u", "v" or "T"); the same treatment for all of them (T' as agreed, 2026-12-15)
function subtract_ryf_level!(stacks, slots, rows, l, m; vars = ("u", "v"))
    isfile(ryf_level_file(l)) || build_ryf_level(l)
    R = load(ryf_level_file(l)); @assert R["rows"] == rows "row mismatch between RYF and member extracts"
    dayof = member_ryf_day(m)
    for (A, x) in zip(stacks, vars)
        C = R[uppercase(x)]; B = R["B" * uppercase(x)]
        Threads.@threads for k in eachindex(slots)
            t = slots[k] * 5 * 86400.0
            @views A[:, :, k] .-= C[:, :, slot_of_iaf(t)] .+ B .* Float32(dayof(t) - R["τbar"])
        end
        Threads.@threads for j in axes(A, 2)
            for i in axes(A, 1); x = @view A[i, j, :]; x .-= sum(x) / length(x); end
        end
    end
    return stacks
end
