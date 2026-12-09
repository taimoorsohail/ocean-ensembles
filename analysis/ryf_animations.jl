# Ten-year animations of the ⅙° RYF control at its native output frequency, from the compact surface files
# (postprocessed/RYF_control/surface5day/, ryf_extract_surface.jl) and the monthly sea-ice files.
#
# Usage (from experiments/submission_scripts):
#   julia --project ../../analysis/ryf_animations.jl [speed eke sst sss mld pv seaice]   (default: all)
# 5-day fields are remapped conservatively onto a 1/6° longitude–latitude grid (latlon_regridding.jl). EKE is ½|u − ū|² with ū the ten-year mean. PV is shown as the surface relative vorticity ζ. Coastlines from the land mask.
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

# 5-day fields are remapped conservatively onto 1/6° (latlon_regridding.jl); the polar sea-ice grids below are binned
include(joinpath(@__DIR__, "latlon_regridding.jl"))
const GLON = collect(range(-180 + 1 / 12; step = 1 / 6, length = 2160)); const GLAT = collect(range(-90 + 1 / 12; step = 1 / 6, length = 1080))
function to_grid(A, (idx, nx, ny))
    num = zeros(nx * ny); den = zeros(nx * ny)
    @inbounds for I in eachindex(idx)
        k = idx[I]; a = A[I]
        (k > 0 && isfinite(a)) || continue
        num[k] += AREA[I] * a; den[k] += AREA[I]
    end
    return reshape([d > 0 ? n / d : NaN for (n, d) in zip(num, den)], nx, ny)
end
regrid(A) = to_latlon(A, 1 / 6)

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

# Coastline: where the wet fraction of a 0.25° bin crosses one half
const COAST = replace(wet_fraction(1 / 6), NaN => 0.0)

function animate(name, title, label, colormap, colorrange, frame_field; log = false)
    obs = Observable(fill(NaN, length(GLON), length(GLAT))); ttl = Observable("")
    fig = Figure(size=(1600, 820), fontsize=16)
    ax = Axis(fig[1, 1]; title=ttl, aspect=DataAspect()); hidedecorations!(ax)
    hm = heatmap!(ax, GLON, GLAT, obs; colormap, colorrange, nan_color=:gray80)
    contour!(ax, GLON, GLAT, COAST; levels=[0.5], color=:black, linewidth=0.5)
    ylims!(ax, -80, 90)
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
    field == "pv" && animate("pv", "Surface relative vorticity ζ", "ζ (10⁻⁵ s⁻¹)", :balance, (-3, 3),
                             (f, k) -> 1e5 .* centre_corner(read_record(f, k, "zeta")))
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
    R = 3900.0                                                   # radius of the round frame (km)
    inside = [hypot(x, y) <= R for x in axis_km, y in axis_km]
    function framed(M)                                           # land inside the circle → -1 (grey); outside → NaN (white)
        F = copy(M); F[isnan.(F) .& inside] .= -1; F[.!inside] .= NaN; return F
    end
    north = Observable(fill(NaN, PN[2], PN[3])); south = Observable(fill(NaN, PS[2], PS[3])); ttl = Observable("")
    fig = Figure(size=(1500, 800), fontsize=16)
    Label(fig[0, 1:2], ttl; fontsize=18)
    circle = [Point2f(R * cos(θ), R * sin(θ)) for θ in range(0, 2π; length=361)]
    for (c, o, name) in ((1, north, "Arctic"), (2, south, "Antarctic"))
        ax = Axis(fig[1, c]; title=name, aspect=DataAspect()); hidedecorations!(ax); hidespines!(ax)
        hm = heatmap!(ax, axis_km, axis_km, o; colormap=:ice, colorrange=(0, 1), lowclip=:gray70, nan_color=:white)
        lines!(ax, circle; color=:black, linewidth=1.5)
        c == 2 && Colorbar(fig[1, 3], hm; label="sea-ice concentration")
    end
    path = joinpath(OUT, "ryf_seaice_10yr.mp4")
    record(fig, path, eachindex(months); framerate=6) do n
        t, f, k = months[n]
        A = jldopen(fh -> Float64.(fh["timeseries/ice_concentration/$k"][:, 1:size(AREA, 2), 1]), f)
        north[] = framed(to_grid(A, PN)); south[] = framed(to_grid(A, PS))
        ttl[] = @sprintf("Sea-ice concentration, monthly mean ending model year %.2f", t / YR)
    end
    println("saved ", path)
end
