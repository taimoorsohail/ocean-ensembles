# Finds the storms in the JRA55-do forcing that could blow up the 1/6° IAF members at a 45-minute time step,
# so they can get a shorter time step in advance (storm_time_steps in experiments/IAF_sxtdeg_member.jl).
#
# Hurricane Carla (Texas, Sep 1961) blew the members up: strong winds over a shallow shelf drove 5-10 m/s
# currents in 25-70 m of water. So, for every 3-hourly forcing time, this looks only at shelf water (model
# depth below 200 m) and records two numbers:
#   * wind: the strongest 10 m wind speed over the shelf (m/s)
#   * surge: the largest wind speed squared divided by the water depth (m/s² ... a measure of how hard the
#     wind pushes the water: wind stress grows like speed², and the same push speeds up shallow water more)
#   * exposure: how many shelf cells shallower than 100 m have winds of 25 m/s or more, summed over the day's
#     8 times (a large storm sitting over a wide shallow shelf scores high; a small or fast one does not)
#   * daily surge: the largest day-mean of speed² / depth at any one cell (a storm that stays)
# For each day it writes the largest value of each, and where.
#
# Run on Gadi (the forcing for all years is there):
#   julia --project -t 12 storm_scan.jl <grid_coords.jld2> <output.csv> [first year] [last year]
# The grid file is postprocessed/grid_coords.jld2 (model lon, lat and bottom height, 2160 × 1080).

using NCDatasets, JLD2, Dates, Printf

const JRA = "/g/data/qv56/replicas/input4MIPs/CMIP6/OMIP/MRI/MRI-JRA55-do-1-5-0/atmos/3hrPt"
const SHELF_DEPTH = 200.0     # m: only water shallower than this counts
const MINIMUM_DEPTH = 20.0    # m: the model's shallowest ocean

# JRA_DIR, if set, is a folder holding the files directly (as on Spartan), for testing
jra_folder(var) = haskey(ENV, "JRA_DIR") ? ENV["JRA_DIR"] : joinpath(JRA, var, "gr", "v20200916")
jra_file(var, year) = only(filter(f -> occursin("$(var)_", basename(f)) && occursin("_gr_$(year)01010000", f), readdir(jra_folder(var); join=true)))

# For each JRA55 cell, the shallowest model ocean depth inside it (Inf where there is no shelf)
function shelf_depth_on_jra_grid(grid_file, jra_lon, jra_lat)
    lon, lat, bottom = jldopen(f -> (f["lon"], f["lat"], f["bottom"]), grid_file)
    depth = fill(Inf, length(jra_lon), length(jra_lat))
    dlon = jra_lon[2] - jra_lon[1]
    for n in eachindex(bottom)
        H = -bottom[n]
        (isfinite(H) && 0 < H < SHELF_DEPTH) || continue
        i = mod(round(Int, (mod(lon[n], 360) - jra_lon[1]) / dlon), length(jra_lon)) + 1
        j = argmin(abs.(jra_lat .- lat[n]))
        depth[i, j] = min(depth[i, j], max(H, MINIMUM_DEPTH))
    end
    return depth
end

function scan_year(year, depth, jra_lon, jra_lat)
    shelf = findall(isfinite, depth)
    rows = String[]
    NCDataset(jra_file("uas", year)) do u_file
        NCDataset(jra_file("vas", year)) do v_file
            times = u_file["time"][:]
            days = unique(Date.(times))
            for day in days
                steps = findall(t -> Date(t) == day, times)
                u = u_file["uas"][:, :, steps]
                v = v_file["vas"][:, :, steps]
                wind_max = 0.0; surge_max = 0.0; where = (0.0, 0.0, 0.0, 0.0)
                exposure = 0                    # shelf cells under 100 m with winds of 25 m/s or more, summed over the day's times
                daily_surge = 0.0; daily_where = (0.0, 0.0, 0.0)   # largest day-mean of speed² / depth, and where
                for c in shelf
                    mean_surge = 0.0
                    for s in axes(u, 3)
                        W = sqrt(u[c, s]^2 + v[c, s]^2)
                        wind_max = max(wind_max, W)
                        surge = W^2 / depth[c]
                        mean_surge += surge / size(u, 3)
                        (W >= 25 && depth[c] <= 100) && (exposure += 1)
                        if surge > surge_max
                            surge_max = surge
                            where = (jra_lon[c[1]], jra_lat[c[2]], depth[c], W)
                        end
                    end
                    if mean_surge > daily_surge
                        daily_surge = mean_surge; daily_where = (jra_lon[c[1]], jra_lat[c[2]], depth[c])
                    end
                end
                push!(rows, @sprintf("%s,%.2f,%.3f,%.2f,%.2f,%.1f,%.2f,%d,%.3f,%.2f,%.2f,%.1f", day, wind_max, surge_max, where..., exposure, daily_surge, daily_where...))
            end
        end
    end
    return rows
end

grid_file, output = ARGS[1], ARGS[2]
first_year = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 1958
last_year = length(ARGS) > 3 ? parse(Int, ARGS[4]) : 2019

jra_lon, jra_lat = NCDataset(f -> (f["lon"][:], f["lat"][:]), jra_file("uas", first_year))
depth = shelf_depth_on_jra_grid(grid_file, jra_lon, jra_lat)
@info "shelf cells on the JRA55 grid: $(count(isfinite, depth))"

years = first_year:last_year
results = Vector{Vector{String}}(undef, length(years))
Threads.@threads for n in eachindex(years)
    results[n] = scan_year(years[n], depth, jra_lon, jra_lat)
    @info "year $(years[n]) done"
end

open(output, "w") do io
    println(io, "date,wind_max,surge_max,surge_lon,surge_lat,surge_depth,surge_wind,exposure,daily_surge,daily_lon,daily_lat,daily_depth")
    foreach(rows -> foreach(r -> println(io, r), rows), results)
end
@info "wrote $output"
