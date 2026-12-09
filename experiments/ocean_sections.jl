# Online transports through straits and along lines, and transports across latitudes of heat and salt, on the
# tripolar grid. A companion of latitude_transports.jl (which it reuses for the latitude sections and basins).
#
# Why: the grid's rows and columns do not follow longitudes or latitudes anywhere (rows drift by about 3° at the
# equator), so a section along a longitude or latitude, or along any line, is the staircase of cell faces between
# the cells on its two sides (as in Drake's sectionate). Its transport is then the model's own face transport.
#
# What is computed, every time step, on the GPU, and averaged over the common 5-day windows (counted from model
# time zero, as every other 5-day output):
#   * Transport sections (Drake Passage, the Indonesian Throughflow straits, Florida Current, Kuroshio, East
#     Australian Current, SAMBA 34.5° S, OSNAP West and East): for every face of the staircase and every level, the volume flux
#     (m³/s, positive to the left of the line's direction) and the temperature and salinity of the water at the
#     face. Totals, poleward-only transports, heat transports and overturning in density are computed from these.
#   * Hydrographic lines (SR3, P16, A16, I08/I09, the equator, 140° W): the temperature, salinity and both velocity
#     components at the centre of every cell along the line, at every level (full-depth sections).
#   * Heat and salt transport across every latitude of latitude_transports.jl, per basin (meridional heat
#     transport): ∫ T U and ∫ S U over the faces of each latitude section.
# One record per window is written to ocean_sections<suffix>.jld2 (small; kept on disk like latitude_transports).
# The window in progress is saved in every checkpoint, so a restart continues it.
#
# Loaded by RYF_sxtdeg_serial.jl only when OCEAN_SECTIONS=true (it then also adds the "extra_5day" writer:
# depth-integrated transport for the barotropic streamfunction, and the sea-ice thickness).

module OceanSectionDiagnostics

export OceanSections, add_ocean_sections!

using Oceananigans
using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.Grids: φnode, λnode, znodes, peripheral_node, inactive_node
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ
using Oceananigans.Utils: launch!
using Oceananigans.Utils.KernelAbstractions: @kernel, @index, @atomic
using JLD2
using Printf
using ..LatitudeTransportDiagnostics: cell_basin_bits, latitude_crossing_faces

#####
##### The sections and lines (longitude, latitude points; transports are positive to the left of the direction)
#####

# Each transport section runs from land to land, so its staircase closes the passage.
const transport_sections = [
    ("drake_passage",    [(-68.0, -54.0), (-68.0, -71.0)]),          # southward line: positive = eastward
    ("lombok_strait",    [(115.3, -8.6), (116.2, -8.6)]),            # eastward line: positive = northward
    ("ombai_strait",     [(125.0, -7.9), (125.0, -9.2)]),            # positive = eastward
    ("timor_passage",    [(122.9, -10.4), (122.9, -14.5)]),          # positive = eastward
    ("florida_27N",      [(-80.6, 27.0), (-78.5, 27.0)]),            # positive = northward
    ("kuroshio_pcm1",    [(121.3, 24.4), (124.0, 24.4)]),            # Taiwan to the Ryukyus; positive = northward
    ("eac_27S",          [(152.8, -27.5), (156.5, -27.5)]),          # positive = northward (the EAC is negative)
    ("samba_34.5S",      [(-55.0, -34.5), (20.0, -34.5)]),           # Uruguay to South Africa; positive = northward
    ("osnap_west",       [(-56.8, 52.0), (-52.0, 56.0), (-48.0, 59.0), (-44.5, 60.3)]),                # Labrador to Greenland
    ("osnap_east",       [(-43.0, 60.1), (-40.0, 59.5), (-31.0, 58.0), (-21.0, 58.0), (-12.0, 57.5), (-6.0, 56.5)]),  # Greenland to Scotland
]

# Hydrographic lines (cells along them, full depth)
const hydrographic_lines = [
    ("sr3",      [(146.5, -43.8), (140.0, -66.5)]),
    ("p16",      [(-150.0, -72.0), (-150.0, 57.0)]),
    ("a16",      [(-25.0, -60.0), (-25.0, 64.0)]),
    ("i08_i09",  [(95.0, -66.0), (95.0, 18.0)]),
    ("equator",  [(-180.0, 0.0), (180.0, 0.0)]),
    ("w140",     [(-140.0, -12.0), (-140.0, 12.0)]),
]

#####
##### Geometry: which side of a line each cell lies on
#####

wrap(λ, λref) = mod(λ - λref + 180, 360) + λref - 180         # longitude within 180° of λref

"""
    side_of_line(λ, φ, points; width)

For a cell centre (λ, φ): `nothing` if it is farther than `width` degrees from the line or beyond its ends,
otherwise (s, side): the position along the line (0 at the first point, 1 at the last) and +1 to the left of the
line's direction, -1 to the right. Distances use longitudes scaled by the cosine of the latitude.
"""
function side_of_line(λ, φ, points; width)
    best = (Inf, 0.0, 0)
    L = sum(hypot((points[n+1][1] - points[n][1]) * cosd((points[n+1][2] + points[n][2]) / 2), points[n+1][2] - points[n][2]) for n in 1:length(points)-1)
    s0 = 0.0
    for n in 1:length(points)-1
        (λ1, φ1), (λ2, φ2) = points[n], points[n+1]
        c = cosd((φ1 + φ2) / 2)
        x = (wrap(λ, λ1) - λ1) * c; y = φ - φ1
        dx = (λ2 - λ1) * c; dy = φ2 - φ1
        len2 = dx^2 + dy^2
        s = (x * dx + y * dy) / len2
        first_or_last = (n == 1 && s < 0) || (n == length(points) - 1 && s > 1)
        sc = clamp(s, 0, 1)
        d = hypot(x - sc * dx, y - sc * dy)
        if d < best[1] && !first_or_last
            best = (d, (s0 + sc * sqrt(len2)) / L, x * dy - y * dx > 0 ? -1 : 1)
        end
        s0 += sqrt(len2)
    end
    best[1] <= width || return nothing
    return best[2], best[3]
end

"faces of the staircase across a line: (i, j, kind 1 = u face / 2 = v face, sign, position along the line)"
function crossing_faces(grid, points; width = 1.5)
    cpu_grid = on_architecture(CPU(), grid)
    Nx, Ny, Nz = size(cpu_grid)
    λc(i, j) = λnode(i, j, 1, cpu_grid, Center(), Center(), Center())
    φc(i, j) = φnode(i, j, 1, cpu_grid, Center(), Center(), Center())
    info = Dict{Tuple{Int, Int}, Tuple{Float64, Int}}()
    for j in 1:Ny, i in 1:Nx
        r = side_of_line(λc(i, j), φc(i, j), points; width)
        isnothing(r) || (info[(i, j)] = r)
    end
    fi = Int32[]; fj = Int32[]; kind = UInt8[]; sgn = Float64[]; position = Float64[]
    function add!(i, j, k, A, B)                     # flux positive from cell A to cell B
        (haskey(info, A) && haskey(info, B)) || return
        (sA, a), (sB, b) = info[A], info[B]
        a == b && return
        push!(fi, i); push!(fj, j); push!(kind, k); push!(sgn, b > 0 ? 1.0 : -1.0); push!(position, (sA + sB) / 2)
    end
    for j in 1:Ny, i in 1:Nx
        add!(i, j, 0x01, (i == 1 ? Nx : i - 1, j), (i, j))
        j > 1 && add!(i, j, 0x02, (i, j - 1), (i, j))
    end
    order = sortperm(position)
    return (fi = fi[order], fj = fj[order], kind = kind[order], sgn = sgn[order], position = position[order])
end

"cells along a line, in order (nearest cell centre to points every ~2 km)"
function cells_along_line(grid, points)
    cpu_grid = on_architecture(CPU(), grid)
    Nx, Ny, _ = size(cpu_grid)
    λ = [mod(λnode(i, j, 1, cpu_grid, Center(), Center(), Center()) + 180, 360) - 180 for i in 1:Nx, j in 1:Ny]
    φ = [φnode(i, j, 1, cpu_grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny]
    buckets = Dict{Tuple{Int, Int}, Vector{Int}}()
    for I in eachindex(λ)
        push!(get!(buckets, (floor(Int, λ[I]), floor(Int, φ[I])), Int[]), I)
    end
    cells = Int[]
    for n in 1:length(points)-1
        (λ1, φ1), (λ2, φ2) = points[n], points[n+1]
        steps = max(2, ceil(Int, 50 * hypot(λ2 - λ1, φ2 - φ1)))
        for s in range(0, 1; length=steps)
            pλ = λ1 + s * (λ2 - λ1); pφ = φ1 + s * (φ2 - φ1)
            pλ = mod(pλ + 180, 360) - 180
            near = Int[]
            for a in -1:1, b in -1:1
                append!(near, get(buckets, (mod(floor(Int, pλ) + a + 180, 360) - 180, floor(Int, pφ) + b), Int[]))
            end
            isempty(near) && continue
            d(I) = hypot((mod(λ[I] - pλ + 180, 360) - 180) * cosd(pφ), φ[I] - pφ)
            best = near[argmin(d.(near))]
            (isempty(cells) || cells[end] != best) && push!(cells, best)
        end
    end
    ci = Int32[(c - 1) % Nx + 1 for c in cells]; cj = Int32[(c - 1) ÷ Nx + 1 for c in cells]
    return (; ci, cj, lon = λ[cells], lat = φ[cells])
end

#####
##### The diagnostic
#####

mutable struct OceanSections
    grid
    names :: Vector{String}
    section_ranges :: Vector{UnitRange{Int}}       # faces of each transport section in the face arrays
    line_names :: Vector{String}
    line_ranges :: Vector{UnitRange{Int}}          # cells of each line in the cell arrays
    latitudes :: Vector{Float64}
    # transport sections (on the GPU)
    fi; fj; kind; sgn
    flux; flux_T; flux_S                           # (face, level) ∫ U dt, ∫ T_face dt, ∫ S_face dt
    # lines
    ci; cj
    line_T; line_S; line_u; line_v                 # (cell, level) ∫ dt
    # latitude sections (from latitude_transports.jl)
    lfi; lfj; lkind; lfirst; llast; lsgn; lbits
    heat; salt                                      # (latitude, basin) ∫ ∑ U T dt, ∫ ∑ U S dt
    # times
    seconds :: Float64
    last_time :: Float64
    window_start :: Float64
    next_output :: Float64
    window :: Float64
    filepath :: String
end

function OceanSections(ocean_model; filepath, latitudes = -79.5:0.5:89.5, window = 5 * 86400.0)
    grid = ocean_model.grid
    arch = architecture(grid)
    Nz = size(grid, 3)
    dev(a) = on_architecture(arch, a)

    faces = [crossing_faces(grid, points) for (_, points) in transport_sections]
    ranges = UnitRange{Int}[]; n = 0
    for f in faces; push!(ranges, n+1:n+length(f.fi)); n += length(f.fi); end
    cat(key) = reduce(vcat, [getproperty(f, key) for f in faces])
    lines = [cells_along_line(grid, points) for (_, points) in hydrographic_lines]
    lranges = UnitRange{Int}[]; m = 0
    for l in lines; push!(lranges, m+1:m+length(l.ci)); m += length(l.ci); end
    lcat(key) = reduce(vcat, [getproperty(l, key) for l in lines])

    latitudes = collect(Float64, latitudes)
    bits = cell_basin_bits(grid)
    lat_faces = latitude_crossing_faces(grid, latitudes, bits)

    for ((name, _), f) in zip(transport_sections, faces)
        @info @sprintf("Ocean sections: %-14s %4d faces", name, length(f.fi))
        isempty(f.fi) && @warn "Section $name crosses no faces"
    end
    @info "Ocean sections: $(length(hydrographic_lines)) hydrographic lines, $m cells; heat transport across $(length(latitudes)) latitudes"

    zf(a, b) = dev(zeros(Float64, a, b))
    d = OceanSections(grid, first.(transport_sections), ranges, first.(hydrographic_lines), lranges, latitudes,
                      dev(cat(:fi)), dev(cat(:fj)), dev(cat(:kind)), dev(cat(:sgn)),
                      zf(n, Nz), zf(n, Nz), zf(n, Nz),
                      dev(lcat(:ci)), dev(lcat(:cj)), zf(m, Nz), zf(m, Nz), zf(m, Nz), zf(m, Nz),
                      dev(lat_faces.fi), dev(lat_faces.fj), dev(lat_faces.kind), dev(lat_faces.first_line),
                      dev(lat_faces.last_line), dev(Float64.(lat_faces.sgn)), dev(lat_faces.bits),
                      zf(length(latitudes), 3), zf(length(latitudes), 3),
                      0.0, NaN, NaN, NaN, Float64(window), filepath)
    write_metadata!(d, faces, lines)
    return d
end

function write_metadata!(d::OceanSections, faces, lines)
    isfile(d.filepath) && return nothing
    cpu_grid = on_architecture(CPU(), d.grid)
    face_λφ(f, n) = (i = f.fi[n]; j = f.fj[n]; loc = f.kind[n] == 0x01 ? (Face(), Center(), Center()) : (Center(), Face(), Center());
                     (λnode(i, j, 1, cpu_grid, loc...), φnode(i, j, 1, cpu_grid, loc...)))
    jldopen(d.filepath, "w") do file
        for ((name, points), f, r) in zip(transport_sections, faces, d.section_ranges)
            g = "sections/$name"
            file["$g/points"] = collect(points)
            file["$g/faces"] = collect(r)                     # columns of the record arrays
            file["$g/i"] = f.fi; file["$g/j"] = f.fj; file["$g/kind"] = f.kind; file["$g/sign"] = f.sgn
            file["$g/lon"] = [face_λφ(f, n)[1] for n in eachindex(f.fi)]; file["$g/lat"] = [face_λφ(f, n)[2] for n in eachindex(f.fi)]
            file["$g/position"] = f.position
        end
        for ((name, points), l, r) in zip(hydrographic_lines, lines, d.line_ranges)
            g = "lines/$name"
            file["$g/points"] = collect(points); file["$g/cells"] = collect(r)
            file["$g/i"] = l.ci; file["$g/j"] = l.cj; file["$g/lon"] = l.lon; file["$g/lat"] = l.lat
        end
        file["latitudes"] = d.latitudes
        file["z_faces"] = collect(znodes(cpu_grid, Face())); file["z_centers"] = collect(znodes(cpu_grid, Center()))
        file["window_seconds"] = d.window
        file["description"] = """
            sections/<name>: the staircase of faces across a line from land to land (points, lon/lat of each face,
              its position along the line from 0 to 1). records/<it>/flux[face, level]: mean volume flux (m³/s),
              positive to the left of the line's direction; T_face, S_face: mean temperature and salinity of the
              two cells beside the face. Sum flux over a section's faces for its transport.
            lines/<name>: the cells along a line; records/<it>/line_T, line_S, line_u, line_v[cell, level]: mean
              temperature, salinity and velocity at the cell centres. u and v follow the grid's rows and columns
              (rotate them with the grid angle for eastward and northward components). Land cells are zero.
            records/<it>/heat_transport, salt_transport[latitude, basin]: northward ∑ U Θ and ∑ U S across the
              latitude sections of latitude_transports.jl (°C m³/s and g/kg m³/s; multiply by ρ₀ cₚ for watts);
              basins 1 global, 2 Atlantic + Arctic north of 34° S, 3 Indo-Pacific north of 34° S.
            Each record is the mean over a common 5-day window; seconds = how much of it was averaged."""
    end
    return nothing
end

@kernel function _accumulate_sections!(flux, flux_T, flux_S, grid, fi, fj, kind, sgn, u, v, T, S, Δt)
    f, k = @index(Global, NTuple)
    @inbounds begin
        i = fi[f]; j = fj[f]
        is_u = kind[f] == 0x01
        iA = ifelse(is_u, ifelse(i == 1, size(grid, 1), i - 1), i); jA = ifelse(is_u, j, j - 1)
        dry = ifelse(is_u, peripheral_node(i, j, k, grid, Face(), Center(), Center()),
                           peripheral_node(i, j, k, grid, Center(), Face(), Center()))
        U = ifelse(is_u, u[i, j, k] * Axᶠᶜᶜ(i, j, k, grid), v[i, j, k] * Ayᶜᶠᶜ(i, j, k, grid)) * sgn[f]
        flux[f, k] += ifelse(dry, zero(U), U) * Δt
        flux_T[f, k] += ifelse(dry, zero(U), (T[iA, jA, k] + T[i, j, k]) / 2) * Δt
        flux_S[f, k] += ifelse(dry, zero(U), (S[iA, jA, k] + S[i, j, k]) / 2) * Δt
    end
end

@kernel function _accumulate_lines!(line_T, line_S, line_u, line_v, grid, ci, cj, u, v, T, S, Δt)
    c, k = @index(Global, NTuple)
    @inbounds begin
        i = ci[c]; j = cj[c]
        wet = !inactive_node(i, j, k, grid, Center(), Center(), Center())
        ip = ifelse(i == size(grid, 1), 1, i + 1)
        line_T[c, k] += ifelse(wet, T[i, j, k], zero(Δt)) * Δt
        line_S[c, k] += ifelse(wet, S[i, j, k], zero(Δt)) * Δt
        line_u[c, k] += ifelse(wet, (u[i, j, k] + u[ip, j, k]) / 2, zero(Δt)) * Δt
        line_v[c, k] += ifelse(wet, (v[i, j, k] + v[i, j + 1, k]) / 2, zero(Δt)) * Δt
    end
end

@kernel function _accumulate_heat!(heat, salt, grid, fi, fj, kind, first_line, last_line, sgn, face_bits, u, v, T, S, Δt)
    f, k = @index(Global, NTuple)
    @inbounds begin
        i = fi[f]; j = fj[f]
        is_u = kind[f] == 0x01
        iA = ifelse(is_u, ifelse(i == 1, size(grid, 1), i - 1), i); jA = ifelse(is_u, j, j - 1)
        dry = ifelse(is_u, peripheral_node(i, j, k, grid, Face(), Center(), Center()),
                           peripheral_node(i, j, k, grid, Center(), Face(), Center()))
        if !dry
            U = ifelse(is_u, u[i, j, k] * Axᶠᶜᶜ(i, j, k, grid), v[i, j, k] * Ayᶜᶠᶜ(i, j, k, grid)) * sgn[f] * Δt
            UT = U * (T[iA, jA, k] + T[i, j, k]) / 2
            US = U * (S[iA, jA, k] + S[i, j, k]) / 2
            b = face_bits[f]
            for n in first_line[f]:last_line[f], basin in 1:3
                if (b >> (basin - 1)) & 0x01 == 0x01
                    @atomic heat[n, basin] += UT
                    @atomic salt[n, basin] += US
                end
            end
        end
    end
end

const sums = (:flux, :flux_T, :flux_S, :line_T, :line_S, :line_u, :line_v, :heat, :salt)

function reset_window!(d::OceanSections, t)
    for a in sums; fill!(getproperty(d, a), 0); end
    d.seconds = 0.0
    d.window_start = t
    d.next_output = (floor(t / d.window + 1e-6) + 1) * d.window
    return nothing
end

ocean_model_of(model) = hasproperty(model, :ocean) ? model.ocean.model : model

function (d::OceanSections)(simulation)
    ocean = ocean_model_of(simulation.model)
    t = ocean.clock.time
    if isnan(d.last_time)
        d.last_time = t; reset_window!(d, t)
        return nothing
    end
    Δ = t - d.last_time
    Δ <= 0 && return nothing
    d.last_time = t
    grid = d.grid; arch = architecture(grid); Nz = size(grid, 3)
    u, v = ocean.velocities.u, ocean.velocities.v
    T, S = ocean.tracers.T, ocean.tracers.S
    length(d.fi) > 0 && launch!(arch, grid, (length(d.fi), Nz), _accumulate_sections!, d.flux, d.flux_T, d.flux_S, grid,
                                d.fi, d.fj, d.kind, d.sgn, u, v, T, S, Δ)
    length(d.ci) > 0 && launch!(arch, grid, (length(d.ci), Nz), _accumulate_lines!, d.line_T, d.line_S, d.line_u, d.line_v, grid,
                                d.ci, d.cj, u, v, T, S, Δ)
    launch!(arch, grid, (length(d.lfi), Nz), _accumulate_heat!, d.heat, d.salt, grid, d.lfi, d.lfj, d.lkind, d.lfirst, d.llast,
            d.lsgn, d.lbits, u, v, T, S, Δ)
    d.seconds += Δ
    if t >= d.next_output - 1
        write_record!(d, t, ocean.clock.iteration)
        reset_window!(d, t)
    end
    return nothing
end

function write_record!(d::OceanSections, t, iteration)
    mean(a) = Float32.(Array(a) ./ d.seconds)
    key = string(iteration)
    jldopen(d.filepath, "a+") do file
        r = "records/$key"
        file["$r/time"] = t; file["$r/window_start"] = d.window_start; file["$r/seconds"] = d.seconds
        file["$r/flux"] = mean(d.flux); file["$r/T_face"] = mean(d.flux_T); file["$r/S_face"] = mean(d.flux_S)
        file["$r/line_T"] = mean(d.line_T); file["$r/line_S"] = mean(d.line_S)
        file["$r/line_u"] = mean(d.line_u); file["$r/line_v"] = mean(d.line_v)
        file["$r/heat_transport"] = Array(d.heat) ./ d.seconds; file["$r/salt_transport"] = Array(d.salt) ./ d.seconds
    end
    return nothing
end

function Oceananigans.prognostic_state(d::OceanSections)
    return (; Dict(a => Array(getproperty(d, a)) for a in sums)..., times = [d.seconds, d.last_time, d.window_start, d.next_output])
end

function Oceananigans.restore_prognostic_state!(d::OceanSections, from)
    from === nothing && return d
    all(a -> hasproperty(from, a) && size(getproperty(from, a)) == size(getproperty(d, a)), sums) ||
        (@warn "Saved ocean-section sums have a different shape; starting a new window"; return d)
    arch = architecture(d.grid)
    for a in sums; copyto!(getproperty(d, a), on_architecture(arch, getproperty(from, a))); end
    d.seconds, d.last_time, d.window_start, d.next_output = from.times
    @info @sprintf("Ocean sections: continuing the window from %.2f days (%.2f days averaged)", d.window_start / 86400, d.seconds / 86400)
    return d
end

function add_ocean_sections!(simulation, ocean_model; filepath, kw...)
    d = OceanSections(ocean_model; filepath, kw...)
    add_callback!(simulation, d, IterationInterval(1); name = :ocean_sections)
    return d
end

end # module
