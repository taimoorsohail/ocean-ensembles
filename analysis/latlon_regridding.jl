# Conservative remapping of the ⅙° tripolar model fields onto regular longitude–latitude grids, for maps and
# animations (ConservativeRegridding.jl). The sparse matrix of overlap areas between the model's cells and the
# regular grid's cells is computed once per target grid and saved, then every field is one sparse product.
#
# Targets: 1/6° (displaying model maps at the model's own resolution), 1/4° (differences against 0.25°
# observations such as AVISO and the drifters) and 1° (differences against 1° observations such as WOA23 and the
# mixed-layer climatologies). Grids: longitude −180…180, latitude −90…90, cells centred like RegGrid(res) in
# compare_NE_OM2_obs.jl.
#
# Land: a field is remapped together with the model's wet mask, and divided by the remapped wet area, so coastal
# cells are not diluted by land. Target cells less than half wet are land (NaN).
#
# Usage: include("latlon_regridding.jl"); M = to_latlon(A, 1/6)   (A: a 2160 × 1080 model map, NaN or anything on land)
# The first call for a resolution builds its matrix (minutes; run once with several threads, e.g. julia -t 4) and
# saves it in postprocessed/regrid/.

using ConservativeRegridding, Oceananigans, JLD2, SparseArrays, Printf

const REGRID_DIR = joinpath("/data/gpfs/projects/punim2499/taimoor/gadi-ensembles", "postprocessed", "regrid")
const MODEL_WET = load(joinpath("/data/gpfs/projects/punim2499/taimoor/gadi-ensembles", "postprocessed", "grid_coords.jld2"), "bottom") .< -0.5

# The model's horizontal grid (as RYF_sxtdeg_serial.jl's build_grid: default tripolar, FaceFolded, 6 cells per degree)
model_surface_grid() = TripolarGrid(CPU(); size = (2160, 1080, 1), z = (-1, 0), halo = (7, 7, 7), fold_topology = FaceFolded)
regular_grid(res) = LatitudeLongitudeGrid(CPU(); size = (round(Int, 360 / res), round(Int, 180 / res), 1),
                                          longitude = (-180, 180), latitude = (-90, 90), z = (-1, 0))

const REGRIDDERS = Dict{Float64, Any}()

"the overlap matrix (target cells × model cells) and the wet area of each target cell, for resolution `res` (degrees)"
function latlon_regridder(res)
    haskey(REGRIDDERS, res) && return REGRIDDERS[res]
    mkpath(REGRID_DIR)
    file = joinpath(REGRID_DIR, @sprintf("tripolar_sixth_to_latlon_%.4f.jld2", res))
    if isfile(file)
        A, areas = jldopen(f -> (f["intersections"], f["dst_areas"]), file)
    else
        @info "Building the conservative regridder to $(res)° (once)"
        src = CenterField(model_surface_grid()); dst = CenterField(regular_grid(res))
        r = @time ConservativeRegridding.Regridder(dst, src)
        A = sparse(r.intersections); areas = collect(r.dst_areas)
        jldsave(file; intersections = A, dst_areas = areas)
    end
    wet_area = A * vec(Float64.(MODEL_WET))
    REGRIDDERS[res] = (; A, areas, wet_area, nlon = round(Int, 360 / res), nlat = round(Int, 180 / res))
    return REGRIDDERS[res]
end

"""
    to_latlon(M, res)

Conservatively remap the model map `M` (2160 × 1080; land values are ignored) onto the regular `res`° grid
(lon × lat matrix, west to east from −180°, south to north). Target cells less than half covered by the model's
ocean are NaN.
"""
function to_latlon(M, res)
    r = latlon_regridder(res)
    x = vec(Float64.(M[:, 1:size(MODEL_WET, 2)]))
    use = MODEL_WET[:] .& isfinite.(x)
    num = r.A * ifelse.(use, x, 0.0)
    den = r.A * Float64.(use)
    out = [d > 0 && w >= 0.5 * a ? n / d : NaN for (n, d, w, a) in zip(num, den, r.wet_area, r.areas)]
    return reshape(out, r.nlon, r.nlat)
end

"fraction of each target cell covered by the model's ocean (for drawing coastlines at 0.5)"
wet_fraction(res) = (r = latlon_regridder(res); reshape(r.wet_area ./ r.areas, r.nlon, r.nlat))

"surface velocity (face values, grid directions) averaged to the cell centres; the last column wraps"
centre_u(u) = 0.5 .* (u .+ circshift(u, (-1, 0)))
centre_v(v) = 0.5 .* (v .+ [v[:, 2:end] v[:, end]])
"vorticity at the cell corners (south-west corner of each cell) averaged to the cell centres"
centre_corner(ζ) = (n = [ζ[:, 2:end] ζ[:, end]]; 0.25 .* (ζ .+ circshift(ζ, (-1, 0)) .+ n .+ circshift(n, (-1, 0))))
