# Ten-year animations of the ⅙° RYF control at its native output frequency, from the compact surface files
# (postprocessed/RYF_control/surface5day/, ryf_extract_surface.jl) and the monthly sea-ice files.
#
# Usage (from experiments/submission_scripts):
#   julia --project ../../analysis/ryf_animations.jl [speed eke sst sss mld pv seaice]   (default: all)
# 5-day fields are binned area-weighted onto a 0.25° grid (north of 65° N, where the tripolar cells are larger,
# empty bins are filled from 1° bins). EKE is ½|u − ū|² with ū the ten-year mean. PV is the surface ζ/f.
# Sea ice (monthly) is shown on Arctic and Antarctic polar grids. Videos: figures/RYF_control/animations/.

using JLD2, CairoMakie, Printf, Statistics

const ROOT = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const SURFACE5 = joinpath(ROOT, "postprocessed", "RYF_control", "surface5day")
const OUT = joinpath(ROOT, "figures", "RYF_control", "animations"); mkpath(OUT)
const YR = 365 * 86400.0
const C = load(joinpath(ROOT, "postprocessed", "grid_coords.jld2"))
const LON, LAT, AREA = C["lon"], C["lat"], C["area"]
const WET = C["bottom"] .< -0.5
const FIELDS = isempty(ARGS) ? ["speed", "eke", "sst", "sss", "mld", "pv", "seaice"] : ARGS
wrap180(λ) = mod(λ + 180, 360) - 180

# The last ten complete years (files year_NNNN.jld2 with ≥ 70 records)
files = sort(filter(f -> occursin(r"year_\d+\.jld2$", f), readdir(SURFACE5; join=true)))
files = filter(f -> jldopen(fh -> length(keys(fh["t"])) ≥ 70, f), files)[max(1, end - 9):end]
records = [(f, k) for f in files for k in sort(collect(jldopen(fh -> keys(fh["t"]), f)); by=s -> parse(Int, s))]
@info "$(length(records)) five-day records from $(basename(first(files))) to $(basename(last(files)))"

# Area-weighted binning onto 0.25° with precomputed target bins
const RES = 0.25
const GLON = collect(-180 + RES/2:RES:180); const GLAT = collect(-80 + RES/2:RES:90)
function binner(res, lat0)
    nx = round(Int, 360 / res); ny = round(Int, (90 - lat0) / res)
    idx = zeros(Int, length(AREA))
    for I in eachindex(AREA)
        WET[I] || continue
        i = clamp(floor(Int, (wrap180(LON[I]) + 180) / res) + 1, 1, nx); j = floor(Int, (LAT[I] - lat0) / res) + 1
        1 ≤ j ≤ ny && (idx[I] = i + (j - 1) * nx)
    end
    return idx, nx, ny
end
const FINE = binner(RES, -80.0); const COARSE = binner(1.0, -80.0)
function to_grid(A, (idx, nx, ny))
    num = zeros(nx * ny); den = zeros(nx * ny)
    @inbounds for I in eachindex(idx)
        k = idx[I]; a = A[I]
        (k > 0 && isfinite(a)) || continue
        num[k] += AREA[I] * a; den[k] += AREA[I]
    end
    return reshape([d > 0 ? n / d : NaN for (n, d) in zip(num, den)], nx, ny)
end
function regrid(A)
    M = to_grid(A, FINE); Mc = to_grid(A, COARSE)
    jfold = findfirst(≥(65), GLAT)
    for j in jfold:length(GLAT), i in eachindex(GLON)
        isnan(M[i, j]) && (M[i, j] = Mc[cld(i, 4), cld(j, 4)])
    end
    return M
end

centre_u(u) = 0.5 .* (u .+ circshift(u, (-1, 0)))
centre_v(v) = 0.5 .* (v .+ [v[:, 2:end] v[:, end]])
read_record(f, k, key) = jldopen(fh -> Float64.(fh["$key/$k"]), f)
record_time(f, k) = jldopen(fh -> fh["t/$k"], f)
const FCOR = 2 * 7.292115e-5 .* sind.(LAT)

# Ten-year mean velocity, for the EKE animation
function mean_velocity()
    U = zeros(size(AREA)); V = zeros(size(AREA))
    for (f, k) in records
        U .+= centre_u(read_record(f, k, "u")); V .+= centre_v(read_record(f, k, "v"))
    end
    return U ./ length(records), V ./ length(records)
end

function animate(name, title, label, colormap, colorrange, frame_field; log = false)
    obs = Observable(fill(NaN, length(GLON), length(GLAT))); ttl = Observable("")
    fig = Figure(size=(1600, 820), fontsize=16)
    ax = Axis(fig[1, 1]; title=ttl, aspect=DataAspect()); hidedecorations!(ax)
    hm = heatmap!(ax, GLON, GLAT, obs; colormap, colorrange, nan_color=:gray80)
    Colorbar(fig[1, 2], hm; label=log ? "log₁₀ " * label : label)
    path = joinpath(OUT, "ryf_$(name)_10yr.mp4")
    record(fig, path, eachindex(records); framerate=24) do n
        f, k = records[n]
        A = frame_field(f, k)
        M = regrid(A); log && (M = log10.(max.(M, 1e-6)))
        obs[] = M
        ttl[] = @sprintf("%s, 5-day mean ending model year %.2f", title, record_time(f, k) / YR)
    end
    println("saved ", path)
end

for field in FIELDS
    field == "speed" && animate("speed", "Surface current speed", "m s⁻¹", :speed, (0, 1.2),
                                (f, k) -> sqrt.(centre_u(read_record(f, k, "u")) .^ 2 .+ centre_v(read_record(f, k, "v")) .^ 2))
    if field == "eke"
        U, V = mean_velocity()
        animate("eke", "Surface eddy kinetic energy ½|u − ū|²", "cm² s⁻²", :inferno, (0, 3.5),
                (f, k) -> 1e4 .* 0.5 .* ((centre_u(read_record(f, k, "u")) .- U) .^ 2 .+ (centre_v(read_record(f, k, "v")) .- V) .^ 2); log=true)
    end
    field == "sst" && animate("sst", "SST", "°C", :thermal, (-2, 31), (f, k) -> read_record(f, k, "T"))
    field == "sss" && animate("sss", "SSS", "g kg⁻¹", :haline, (32, 37.5), (f, k) -> read_record(f, k, "S"))
    field == "mld" && animate("mld", "Mixed-layer depth", "m", :deep, (0.8, 3), (f, k) -> read_record(f, k, "mld"); log=true)
    field == "pv" && animate("pv", "Surface ζ/f (PV anomaly)", "ζ/f", :balance, (-0.5, 0.5),
                             (f, k) -> (Z = read_record(f, k, "zeta") ./ FCOR; Z[abs.(LAT) .< 5] .= NaN; Z))
end

# Sea ice: monthly concentration on Arctic and Antarctic polar (azimuthal equidistant) grids
if "seaice" in FIELDS
    icefiles = sort(vcat(filter(f -> startswith(basename(f), "sea_ice_monthly"), readdir(joinpath(ROOT, "outputs", "_restored", "RYF_control_seaice"); join=true)),
                         filter(f -> startswith(basename(f), "sea_ice_monthly"), readdir(joinpath(ROOT, "outputs", "RYF_control"); join=true))))
    t_first = record_time(records[1]...) - 5 * 86400; t_last = record_time(records[end]...)
    months = Tuple{Float64, String, String}[]
    for f in icefiles, k in jldopen(fh -> collect(filter(!=("serialized"), keys(fh["timeseries/t"]))), f)
        t = jldopen(fh -> Float64(fh["timeseries/t/$k"]), f)
        t_first < t ≤ t_last && !any(m -> m[1] == t, months) && push!(months, (t, f, k))
    end
    sort!(months)
    # polar grids: distance from the pole (km) in x and y
    function polar_index(hemisphere; half = 4000.0, res = 25.0)
        n = round(Int, 2half / res); idx = zeros(Int, length(AREA))
        for I in eachindex(AREA)
            WET[I] || continue
            φ = LAT[I]; (hemisphere == :N ? φ > 45 : φ < -45) || continue
            r = 111.2 * (90 - abs(φ)); λ = hemisphere == :N ? LON[I] : -LON[I]
            x = r * sind(λ); y = -r * cosd(λ)
            i = floor(Int, (x + half) / res) + 1; j = floor(Int, (y + half) / res) + 1
            (1 ≤ i ≤ n && 1 ≤ j ≤ n) && (idx[I] = i + (j - 1) * n)
        end
        return idx, n, n
    end
    PN = polar_index(:N); PS = polar_index(:S)
    axis_km = range(-4000, 4000; length=PN[2])
    north = Observable(fill(NaN, PN[2], PN[3])); south = Observable(fill(NaN, PS[2], PS[3])); ttl = Observable("")
    fig = Figure(size=(1500, 800), fontsize=16)
    Label(fig[0, 1:2], ttl; fontsize=18)
    for (c, o, name) in ((1, north, "Arctic"), (2, south, "Antarctic"))
        ax = Axis(fig[1, c]; title=name, aspect=DataAspect()); hidedecorations!(ax)
        hm = heatmap!(ax, axis_km, axis_km, o; colormap=:ice, colorrange=(0, 1), nan_color=:gray70)
        c == 2 && Colorbar(fig[1, 3], hm; label="sea-ice concentration")
    end
    path = joinpath(OUT, "ryf_seaice_10yr.mp4")
    record(fig, path, eachindex(months); framerate=6) do n
        t, f, k = months[n]
        A = jldopen(fh -> Float64.(fh["timeseries/ice_concentration/$k"][:, 1:size(AREA, 2), 1]), f)
        north[] = to_grid(A, PN); south[] = to_grid(A, PS)
        ttl[] = @sprintf("Sea-ice concentration, monthly mean ending model year %.2f", t / YR)
    end
    println("saved ", path)
end
