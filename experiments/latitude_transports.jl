# Online "true" overturning streamfunctions and zonal means on the tripolar grid.
#
# Why: no row of the tripolar grid follows a latitude circle (rows drift by 2° at the equator and by more than
# 20° near 65° N), so summing the meridional velocity along a row does not give the transport across a latitude.
# Following Drake's sectionate/regionate packages, a latitude "section" here is the staircase of cell faces that
# separates the cells whose centres lie south of a latitude from those that lie north of it. The transport
# across that staircase is the model's own face transport, so it is exact: what crosses the section is exactly
# what enters the region north of it.
#
# What is computed, every time step, on the GPU:
#   * ψ in depth: the northward volume transport across each latitude at each model level, per basin
#     (global, Atlantic + Arctic, Indo-Pacific). Summing it from the bottom up gives the overturning
#     streamfunction ψ(φ, z).
#   * ψ in density (σ₂, potential density referenced to 2000 dbar): the same transport sorted by the density of
#     the water crossing each face, every `density_interval` steps.
#   * Zonal means: the volume-weighted mean temperature and salinity of the band of cells between neighbouring
#     latitudes, at each level, per basin, every `zonal_mean_interval` steps.
# The values are averaged over 5-day windows counted from model time zero (1 Jan 1958 for the IAF members), the
# same windows as the other 5-day outputs, and one record per window is written to a small JLD2 file.
#
# The averages in progress are saved in every checkpoint (the diagnostic is a callback with a saved state), so a
# restart continues the window it was in. A window that only partly ran (for example the first one of a member)
# is written with its coverage, the number of seconds averaged, so it can be left out of the analysis.
#
# Loaded by RYF_sxtdeg_serial.jl only when LATITUDE_TRANSPORTS=true. A NumericalEarth version (LatitudeSections,
# OverturningTransport, ZonalAverage) is on branch ts/latitude-transports, not yet a PR.
# Written to become a NumericalEarth Diagnostics PR; it uses only Oceananigans, SeawaterPolynomials and
# NumericalEarth's basin masks.

module LatitudeTransportDiagnostics

export LatitudeTransports, add_latitude_transports!

using Oceananigans
using Oceananigans: prognostic_state, restore_prognostic_state!
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.Grids: φnode, znodes, peripheral_node, inactive_node
using Oceananigans.Operators: Axᶠᶜᶜ, Ayᶜᶠᶜ, Vᶜᶜᶜ
using Oceananigans.Utils: launch!
using Oceananigans.Utils.KernelAbstractions: @kernel, @index, @atomic
using NumericalEarth.Bathymetry: Basin
using NumericalEarth.DataWrangling: BoundingBox
using SeawaterPolynomials: SeawaterPolynomials
using JLD2
using Printf

const basin_names = ("global", "atlantic_arctic", "indo_pacific")

# Default σ₂ bin edges (kg/m³ - 1000): coarse for light water, fine for the dense deep and bottom water
default_σ₂_edges() = vcat(collect(28.0:0.2:34.8), collect(35.0:0.05:35.95), collect(36.0:0.02:37.6))

#####
##### Basins: a bit per basin for every cell (bit 1 global, bit 2 Atlantic + Arctic, bit 3 Indo-Pacific)
#####

"""
    cell_basin_bits(grid; basin_south = -34)

For every cell column, a number whose bits say which basins the cell belongs to: bit 1 = the global ocean
(every cell), bit 2 = the Atlantic with the Arctic, bit 3 = the Indian and Pacific oceans. The two basins stop
at `basin_south` (34° S, the southern tip of Africa), where they open into the Southern Ocean. The Atlantic is
found by NumericalEarth's basin labelling, with the Bering Strait, Panama and Suez closed.
"""
function cell_basin_bits(grid; basin_south = -34)
    Nx, Ny, _ = size(grid)
    # Close the straits that connect the Atlantic to the other basins (land in the real ocean, but possibly open
    # on a coarse grid): Bering Strait, the Isthmus of Panama and the Suez isthmus. Only the masks change.
    barriers = [BoundingBox(longitude = (185, 200), latitude = (62, 70)),     # Bering Strait
                BoundingBox(longitude = (275, 284), latitude = (6, 11)),      # Panama
                BoundingBox(longitude = (31, 35), latitude = (27, 32))]       # Suez
    atlantic = Basin(grid; south_boundary = basin_south, north_boundary = nothing, barriers,
                     seed_points = [(-30, 0), (-40, 30), (-25, -20)])
    atlantic_mask = Array(interior(on_architecture(CPU(), atlantic.mask), :, :, 1))
    cpu_grid = on_architecture(CPU(), grid)
    Nz = size(grid, 3)
    bits = zeros(UInt8, Nx, Ny)
    for j in 1:Ny, i in 1:Nx
        wet = !inactive_node(i, j, Nz, cpu_grid, Center(), Center(), Center())
        wet || continue
        φ = φnode(i, j, 1, cpu_grid, Center(), Center(), Center())
        b = 0x01
        if φ > basin_south
            b |= atlantic_mask[i, j] ? 0x02 : 0x04
        end
        bits[i, j] = b
    end
    return bits
end

#####
##### The faces that cross latitude circles
#####

"""
    latitude_crossing_faces(grid, latitudes, bits)

List every cell face whose two cells lie on opposite sides of one or more of the `latitudes`. For each face:
its indices (i, j), whether it is a u face (between cells i-1 and i) or a v face (between rows j-1 and j), the
range of latitudes it crosses, the sign that turns the face transport into a northward transport, and the
basins it belongs to (those both of its cells belong to).

A cell is north of a latitude when its centre is. The u faces wrap around in longitude. At the tripolar fold
(the top v faces) the two cells mirror each other and have exactly the same latitude, so no fold face crosses
a latitude and the fold needs no special treatment (this is checked).
"""
function latitude_crossing_faces(grid, latitudes, bits)
    cpu_grid = on_architecture(CPU(), grid)
    Nx, Ny, _ = size(cpu_grid)
    φc(i, j) = φnode(i, j, 1, cpu_grid, Center(), Center(), Center())
    φ = [φc(i, j) for i in 1:Nx, j in 1:Ny]
    band = [searchsortedfirst(latitudes, φ[i, j]) - 1 for i in 1:Nx, j in 1:Ny]   # latitudes south of the cell centre

    # The fold: top-row cell i faces cell Nx + 1 - i, at the same latitude
    fold_mismatch = maximum(abs(φ[i, Ny] - φ[Nx + 1 - i, Ny]) for i in 1:Nx)
    fold_mismatch < 1e-8 || @warn "Fold cells do not mirror each other's latitude" fold_mismatch
    any(band[i, Ny] != band[Nx + 1 - i, Ny] for i in 1:Nx) && error("A fold face crosses a latitude; the fold is not handled")

    fi = Int32[]; fj = Int32[]; kind = UInt8[]; first_line = Int32[]; last_line = Int32[]; sgn = Int8[]; fbits = UInt8[]
    function add!(i, j, k, iA, jA, iB, jB)          # flux is positive from cell A to cell B
        bA, bB = band[iA, jA], band[iB, jB]
        bA == bB && return nothing
        common = bits[iA, jA] & bits[iB, jB]
        common == 0 && return nothing                # a land cell on one side: nothing crosses
        push!(fi, i); push!(fj, j); push!(kind, k)
        push!(first_line, min(bA, bB) + 1); push!(last_line, max(bA, bB))
        push!(sgn, bB > bA ? 1 : -1)                 # northward if B is the northern cell
        push!(fbits, common)
        return nothing
    end
    for j in 1:Ny, i in 1:Nx                         # u faces, cell i-1 (wrapping) to cell i
        add!(i, j, 0x01, i == 1 ? Nx : i - 1, j, i, j)
    end
    for j in 2:Ny, i in 1:Nx                         # v faces, row j-1 to row j (the south wall and fold skipped)
        add!(i, j, 0x02, i, j - 1, i, j)
    end
    return (; fi, fj, kind, first_line, last_line, sgn, bits = fbits, band)
end

#####
##### The diagnostic
#####

mutable struct LatitudeTransports
    grid
    latitudes :: Vector{Float64}
    σ₂_edges :: Vector{Float64}
    # face list (on the GPU)
    fi
    fj
    kind
    first_line
    last_line
    sgn
    face_bits
    # band and basin of every cell column (on the GPU)
    cell_band
    cell_bits
    σ₂_edges_device
    equation_of_state
    # running sums for the window in progress (on the GPU)
    ψ_depth          # (latitude, level, basin)  ∫ transport dt
    ψ_density        # (latitude, σ₂ bin, basin) ∫ transport dt
    zonal_T          # (band, level, basin)      ∫ T volume dt
    zonal_S
    zonal_V          # (band, level, basin)      ∫ volume dt
    # times (seconds)
    depth_time :: Float64
    density_time :: Float64
    zonal_time :: Float64
    last_time :: Float64
    last_density_time :: Float64
    last_zonal_time :: Float64
    window_start :: Float64
    next_output :: Float64
    # settings
    window :: Float64
    density_interval :: Int
    zonal_mean_interval :: Int
    filepath :: String
    records :: Int
end

"""
    LatitudeTransports(ocean_model; filepath, latitudes = -79.5:0.5:89.5, σ₂_edges = default_σ₂_edges(),
                       window = 5days, density_interval = 1, zonal_mean_interval = 32)

Set up the latitude-section diagnostic for an ocean model on a tripolar (or any) grid. Add it to a simulation
with `add_latitude_transports!`. `density_interval` and `zonal_mean_interval` are in time steps (32 steps of
45 minutes = 1 day).
"""
function LatitudeTransports(ocean_model; filepath,
                            latitudes = -79.5:0.5:89.5,
                            σ₂_edges = default_σ₂_edges(),
                            window = 5 * 86400.0,
                            density_interval = 1,
                            zonal_mean_interval = 32)
    grid = ocean_model.grid
    arch = architecture(grid)
    latitudes = collect(Float64, latitudes)
    σ₂_edges = collect(Float64, σ₂_edges)
    Nz = size(grid, 3)
    Nl = length(latitudes)
    Nσ = length(σ₂_edges) + 1          # bin 1 is lighter than the first edge, the last bin denser than the last edge

    bits = cell_basin_bits(grid)
    faces = latitude_crossing_faces(grid, latitudes, bits)
    @info @sprintf("Latitude transports: %d latitudes, %d crossing faces, %d σ₂ bins; Atlantic %d and Indo-Pacific %d columns",
                   Nl, length(faces.fi), Nσ, count(b -> b & 0x02 != 0, bits), count(b -> b & 0x04 != 0, bits))

    dev(a) = on_architecture(arch, a)
    zeros3(n1, n2) = dev(zeros(Float64, n1, n2, 3))
    eos = ocean_model.buoyancy.formulation.equation_of_state

    diagnostic = LatitudeTransports(grid, latitudes, σ₂_edges,
                                    dev(faces.fi), dev(faces.fj), dev(faces.kind), dev(faces.first_line),
                                    dev(faces.last_line), dev(Float64.(faces.sgn)), dev(faces.bits),
                                    dev(Int32.(faces.band)), dev(bits), dev(σ₂_edges), eos,
                                    zeros3(Nl, Nz), zeros3(Nl, Nσ), zeros3(Nl + 1, Nz), zeros3(Nl + 1, Nz), zeros3(Nl + 1, Nz),
                                    0.0, 0.0, 0.0, NaN, NaN, NaN, NaN, NaN,
                                    Float64(window), density_interval, zonal_mean_interval, filepath, 0)
    write_metadata!(diagnostic)
    return diagnostic
end

function write_metadata!(d::LatitudeTransports)
    isfile(d.filepath) && return nothing
    grid = d.grid
    jldopen(d.filepath, "w") do file
        file["latitudes"] = d.latitudes
        file["band_south_edges"] = vcat(-90.0, d.latitudes)          # band n lies between these two latitudes
        file["band_north_edges"] = vcat(d.latitudes, 90.0)
        file["sigma2_edges"] = d.σ₂_edges
        file["basins"] = collect(basin_names)
        file["z_faces"] = collect(znodes(on_architecture(CPU(), grid), Face()))      # reference (resting) depths
        file["z_centers"] = collect(znodes(on_architecture(CPU(), grid), Center()))
        file["window_seconds"] = d.window
        file["description"] = """
            psi_depth[latitude, level, basin]: northward volume transport (m³/s) across the latitude, in each model
              level; the overturning streamfunction is its sum from the bottom up (or minus the sum from the top).
            psi_sigma2[latitude, σ₂ bin, basin]: the same transport sorted by the σ₂ of the water crossing
              (bin 1 lighter than sigma2_edges[1], bin n between edges n-1 and n).
            T_zonal, S_zonal[band, level, basin]: volume-weighted mean temperature and salinity of the cells
              whose centres lie between band_south_edges and band_north_edges; volume_zonal the volume (m³).
            A latitude section is the staircase of cell faces between the cells north and south of it.
            Basins: 1 global, 2 Atlantic + Arctic north of 34°S (Bering Strait closed), 3 Indo-Pacific north of 34°S
              (for the masks only, the Bering Strait, Panama and Suez are closed).
            Each record is the mean over a 5-day window; *_seconds give how much of the window was averaged."""
    end
    return nothing
end

@inline σ₂(Θ, S, eos) = SeawaterPolynomials.ρ(Θ, S, -2000, eos) - 1000

@inline function bin_index(σ, edges, N)
    # Number of edges at or below σ, plus one: a binary search over the sorted edges
    lo = 0; hi = N
    while lo < hi
        mid = (lo + hi + 1) ÷ 2
        @inbounds if edges[mid] <= σ
            lo = mid
        else
            hi = mid - 1
        end
    end
    return lo + 1
end

@kernel function _accumulate_transports!(ψ_depth, ψ_density, grid, fi, fj, kind, first_line, last_line, sgn, face_bits,
                                         u, v, T, S, eos, edges, Nedges, depth_weight, density_weight)
    f, k = @index(Global, NTuple)
    @inbounds begin
        i = fi[f]; j = fj[f]
        is_u = kind[f] == 0x01
        Uu = u[i, j, k] * Axᶠᶜᶜ(i, j, k, grid)
        Uv = v[i, j, k] * Ayᶜᶠᶜ(i, j, k, grid)
        dry = ifelse(is_u, peripheral_node(i, j, k, grid, Face(), Center(), Center()),
                           peripheral_node(i, j, k, grid, Center(), Face(), Center()))
        U = ifelse(dry, zero(Uu), ifelse(is_u, Uu, Uv) * sgn[f])
        b = face_bits[f]

        if !dry
            for n in first_line[f]:last_line[f], basin in 1:3
                if (b >> (basin - 1)) & 0x01 == 0x01
                    @atomic ψ_depth[n, k, basin] += U * depth_weight
                end
            end
            if density_weight > 0
                # Density of the water crossing: the mean of the two cells' σ₂
                iA = ifelse(is_u, i - 1, i); jA = ifelse(is_u, j, j - 1)
                σ = (σ₂(T[iA, jA, k], S[iA, jA, k], eos) + σ₂(T[i, j, k], S[i, j, k], eos)) / 2
                m = bin_index(σ, edges, Nedges)
                for n in first_line[f]:last_line[f], basin in 1:3
                    if (b >> (basin - 1)) & 0x01 == 0x01
                        @atomic ψ_density[n, m, basin] += U * density_weight
                    end
                end
            end
        end
    end
end

@kernel function _accumulate_zonal_means!(zonal_T, zonal_S, zonal_V, grid, cell_band, cell_bits, T, S, weight)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        if !inactive_node(i, j, k, grid, Center(), Center(), Center())
            V = Vᶜᶜᶜ(i, j, k, grid) * weight
            n = cell_band[i, j] + 1
            b = cell_bits[i, j]
            for basin in 1:3
                if (b >> (basin - 1)) & 0x01 == 0x01
                    @atomic zonal_T[n, k, basin] += T[i, j, k] * V
                    @atomic zonal_S[n, k, basin] += S[i, j, k] * V
                    @atomic zonal_V[n, k, basin] += V
                end
            end
        end
    end
end

function reset_window!(d::LatitudeTransports, t)
    for a in (d.ψ_depth, d.ψ_density, d.zonal_T, d.zonal_S, d.zonal_V)
        fill!(a, 0)
    end
    d.depth_time = d.density_time = d.zonal_time = 0.0
    d.window_start = t
    d.last_density_time = d.last_zonal_time = t
    d.next_output = (floor(t / d.window + 1e-6) + 1) * d.window
    return nothing
end

"""The callback: add this time step's transports, and write a record at the end of each 5-day window."""
function (d::LatitudeTransports)(simulation)
    ocean = ocean_model_of(simulation.model)
    t = ocean.clock.time
    iteration = ocean.clock.iteration
    if isnan(d.last_time)                     # first call of a fresh run: start the window here
        d.last_time = t
        reset_window!(d, t)
        return nothing
    end
    Δ = t - d.last_time
    Δ <= 0 && return nothing
    d.last_time = t

    window_ends = t >= d.next_output - 1
    density_step = window_ends || iteration % d.density_interval == 0
    zonal_step = window_ends || iteration % d.zonal_mean_interval == 0
    density_weight = density_step ? t - d.last_density_time : 0.0
    zonal_weight = zonal_step ? t - d.last_zonal_time : 0.0

    grid = d.grid
    arch = architecture(grid)
    u, v = ocean.velocities.u, ocean.velocities.v
    T, S = ocean.tracers.T, ocean.tracers.S
    Nz = size(grid, 3)
    Nf = length(d.fi)
    launch!(arch, grid, (Nf, Nz), _accumulate_transports!, d.ψ_depth, d.ψ_density, grid, d.fi, d.fj, d.kind,
            d.first_line, d.last_line, d.sgn, d.face_bits, u, v, T, S, d.equation_of_state, d.σ₂_edges_device,
            length(d.σ₂_edges), Δ, density_weight)
    d.depth_time += Δ
    if density_step
        d.density_time += density_weight
        d.last_density_time = t
    end
    if zonal_step && zonal_weight > 0
        # An explicit size: every cell, not only the wet cells the grid would otherwise loop over
        launch!(arch, grid, size(grid), _accumulate_zonal_means!, d.zonal_T, d.zonal_S, d.zonal_V, grid, d.cell_band,
                d.cell_bits, T, S, zonal_weight)
        d.zonal_time += zonal_weight
        d.last_zonal_time = t
    end

    if window_ends
        write_record!(d, t, iteration)
        reset_window!(d, t)
    end
    return nothing
end

ocean_model_of(model) = hasproperty(model, :ocean) ? model.ocean.model : model

function write_record!(d::LatitudeTransports, t, iteration)
    host(a) = Array(a)
    safe_divide(a, w) = w > 0 ? Float32.(a ./ w) : fill(NaN32, size(a))
    V = host(d.zonal_V)
    key = string(iteration)
    jldopen(d.filepath, "a+") do file
        file["records/$key/time"] = t
        file["records/$key/window_start"] = d.window_start
        file["records/$key/depth_seconds"] = d.depth_time
        file["records/$key/density_seconds"] = d.density_time
        file["records/$key/zonal_seconds"] = d.zonal_time
        file["records/$key/psi_depth"] = safe_divide(host(d.ψ_depth), d.depth_time)
        file["records/$key/psi_sigma2"] = safe_divide(host(d.ψ_density), d.density_time)
        file["records/$key/T_zonal"] = Float32.(host(d.zonal_T) ./ V)
        file["records/$key/S_zonal"] = Float32.(host(d.zonal_S) ./ V)
        file["records/$key/volume_zonal"] = safe_divide(V, d.zonal_time)
    end
    d.records += 1
    return nothing
end

# The window in progress is part of every checkpoint, so a restart carries on with it
function Oceananigans.prognostic_state(d::LatitudeTransports)
    return (; ψ_depth = Array(d.ψ_depth), ψ_density = Array(d.ψ_density), zonal_T = Array(d.zonal_T),
              zonal_S = Array(d.zonal_S), zonal_V = Array(d.zonal_V),
              times = [d.depth_time, d.density_time, d.zonal_time, d.last_time, d.last_density_time,
                       d.last_zonal_time, d.window_start, d.next_output])
end

function Oceananigans.restore_prognostic_state!(d::LatitudeTransports, from)
    from === nothing && return d
    size(from.ψ_depth) == size(d.ψ_depth) && size(from.ψ_density) == size(d.ψ_density) ||
        (@warn "Saved latitude-transport sums have a different shape; starting a new window"; return d)
    copyto!(d.ψ_depth, on_architecture(architecture(d.grid), from.ψ_depth))
    copyto!(d.ψ_density, on_architecture(architecture(d.grid), from.ψ_density))
    copyto!(d.zonal_T, on_architecture(architecture(d.grid), from.zonal_T))
    copyto!(d.zonal_S, on_architecture(architecture(d.grid), from.zonal_S))
    copyto!(d.zonal_V, on_architecture(architecture(d.grid), from.zonal_V))
    d.depth_time, d.density_time, d.zonal_time, d.last_time, d.last_density_time, d.last_zonal_time,
        d.window_start, d.next_output = from.times
    @info @sprintf("Latitude transports: continuing the window from %.2f days (%.2f days averaged)",
                   d.window_start / 86400, d.depth_time / 86400)
    return d
end

"""
    add_latitude_transports!(simulation, ocean_model; filepath, kw...)

Add the latitude-section diagnostic as the callback `:latitude_transports`, called every time step.
"""
function add_latitude_transports!(simulation, ocean_model; filepath, kw...)
    d = LatitudeTransports(ocean_model; filepath, kw...)
    add_callback!(simulation, d, IterationInterval(1); name = :latitude_transports)
    return d
end

end # module
