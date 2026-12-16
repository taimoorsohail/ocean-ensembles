# Hogg et al. (2022) Fig. 1, new version (2026-12-14): one row per saved depth (0, 30, 100, 200, 500, 1000 m),
# all from the model's own velocities. Left: 5-day snapshot of eddy kinetic energy (EKE) in one member; right: the
# time-mean, ensemble-mean EKE. South polar stereographic maps as in Hogg et al.
# EKE = ½(u'² + v'²) from 5-day means; u', v' = departure from each member's own mean and linear trend at each point.
# Each row has its own colour range (EKE falls off a lot with depth); the surface row uses Hogg et al.'s 0–0.2 m²/s².
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_fig1_levels.jl
using JLD2, Statistics, Dates, Printf, CairoMakie, GeoMakie

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const MEMBERS = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
const FIRST = DateTime(get(ENV, "FIRST", "1960-03-01")); const LAST = DateTime(get(ENV, "LAST", "1968-08-31"))
const SNAP = DateTime(get(ENV, "SNAP", "1965-01-15"))
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
date_of(t) = DateTime(1958, 1, 1) + Second(round(Int, t))

firstfile = first(sort(readdir(joinpath(G, "outputs", "_hogg_vel", MEMBERS[1]); join = true)))
rows, levels = jldopen(fh -> (fh["rows"], sort(replace.(filter(k -> startswith(k, "u_"), collect(keys(fh))), "u_" => ""))), firstfile)
ocean_at(l) = c["bottom"][:, rows] .< (l == "bottom" ? -0.5 : -(parse(Float64, replace(l, "m" => "")) + 20))

snap = Dict{String, Matrix{Float32}}(); meanE = Dict{String, Matrix{Float32}}(); snapdate = Date(SNAP)
for l in levels
    acc = nothing
    for m in MEMBERS
        found = Dict{Int, Tuple{Float64, Matrix{Float32}, Matrix{Float32}}}()
        for f in sort(readdir(joinpath(G, "outputs", "_hogg_vel", m); join = true))
            jldopen(f) do fh
                haskey(fh, "u_$l") || return
                u = fh["u_$l"]; v = fh["v_$l"]
                for (k, t) in enumerate(fh["times"])
                    FIRST <= date_of(t) <= LAST && (found[round(Int, t / (5 * 86400))] = (t, u[:, :, k], v[:, :, k]))
                end
            end
        end
        slots = sort(collect(keys(found))); times = [found[s][1] for s in slots]
        U = cat((found[s][2] for s in slots)...; dims = 3); V = cat((found[s][3] for s in slots)...; dims = 3); empty!(found)
        τ = Float32.(slots .- mean(slots)); τ ./= sqrt(sum(τ .^ 2))
        Threads.@threads for j in axes(U, 2)
            for i in axes(U, 1), A in (U, V)
                x = @view A[i, j, :]; x .-= mean(x); x .-= sum(x .* τ) .* τ
            end
        end
        E = 0.5f0 .* (U .^ 2 .+ V .^ 2); U = V = nothing
        land = .!ocean_at(l)
        Em = dropdims(mean(E; dims = 3); dims = 3); Em[land] .= NaN32
        acc = acc === nothing ? Em : acc .+ Em
        if m == MEMBERS[1]
            k = argmin(abs.(date_of.(times) .- SNAP)); s = E[:, :, k]; s[land] .= NaN32
            snap[l] = s; global snapdate = Date(date_of(times[k]))
        end
        E = nothing; GC.gc()
    end
    meanE[l] = acc ./ length(MEMBERS)
    println("$l: 40–60° S mean EKE ", round(mean(filter(isfinite, meanE[l][:, -60 .<= c["lat"][1, rows] .<= -40])), sigdigits = 3), " m²/s²")
end
jldsave(joinpath(G, "figures", "ensemble", "hogg2022_fig1_levels_data.jld2"); snap, meanE, rows, levels, snapdate)

# ---- south polar stereographic map, drawn by hand: 0° at the top, east clockwise, edge at 30° S ----
r_of(φ) = tand((90 + φ) / 2) / tand((90 - 30) / 2)            # 1 at 30° S, 0 at the pole
xy(λ, φ) = (r_of(φ) * sind(λ), r_of(φ) * cosd(λ))
function polarmap!(ax, F, rows, title; crange = (0, 0.2))
    lon = Float64.(c["lon"][:, rows]); lat = Float64.(c["lat"][:, rows])
    lon = vcat(lon, lon[1:1, :]); lat = vcat(lat, lat[1:1, :]); F = vcat(F, F[1:1, :])   # close the circle
    X = r_of.(lat) .* sind.(lon); Y = r_of.(lat) .* cosd.(lon)
    keep = vec(any(lat .>= -29.0; dims = 1)) .== false        # rows south of 29° S (fills to the 30° S edge)
    poly!(ax, Circle(Point2f(0, 0), 1f0); color = :gray55)    # land colour underneath
    surface!(ax, X[:, keep], Y[:, keep], zeros(size(X[:, keep])); color = F[:, keep], shading = NoShading,
             colormap = :inferno, colorrange = crange, highclip = :lightyellow, nan_color = :transparent)
    for φ in -80:10:-40
        lines!(ax, [Point2f(xy(λ, φ)...) for λ in 0:2:360]; color = (:white, 0.6), linewidth = 0.6)
        text!(ax, Point2f(xy(170, φ)...); text = "$(-φ)°S", color = :orange, fontsize = 10)
    end
    for λ in -180:60:120
        lines!(ax, [Point2f(xy(λ, φ)...) for φ in -90:1:-30]; color = (:white, 0.6), linewidth = 0.6)
        lab = λ == 0 ? "0°" : λ == -180 ? "180°" : λ > 0 ? "$(λ)°E" : "$(-λ)°W"
        p = 1.08 .* xy(λ, -30); text!(ax, Point2f(p...); text = lab, align = (:center, :center), fontsize = 11)
    end
    for ring in GeoMakie.coastlines()                          # coastlines south of 30° S
        pts = [Point2f(xy(p[1], p[2])...) for p in GeoMakie.GeometryBasics.coordinates(ring) if p[2] <= -30]
        length(pts) > 1 && lines!(ax, pts; color = :black, linewidth = 0.5)
    end
    lines!(ax, [Point2f(cosd(a), sind(a)) for a in 0:1:360]; color = :black, linewidth = 1)
    ax.title = title; hidedecorations!(ax); hidespines!(ax)
    limits!(ax, -1.15, 1.15, -1.15, 1.15)
end

nicetop(x) = (p = 10.0^floor(log10(x)); m = x / p; (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p)
nl = length(levels)
fig = Figure(size = (1250, 560 * nl + 120), fontsize = 16)
for (k, l) in enumerate(levels)
    top = k == 1 ? 0.2 : nicetop(quantile(filter(isfinite, vec(meanE[l])), 0.999))
    depth = l == "0000m" ? "surface" : lstrip(l, '0')
    a1 = Axis(fig[k, 1]; aspect = DataAspect()); a2 = Axis(fig[k, 2]; aspect = DataAspect())
    polarmap!(a1, snap[l], rows, "($(Char('a' + 2(k - 1)))) EKE Snapshot, $depth"; crange = (0, top))
    polarmap!(a2, meanE[l], rows, "($(Char('a' + 2(k - 1) + 1))) Ensemble Mean EKE, $depth"; crange = (0, top))
    Colorbar(fig[k, 3]; colormap = :inferno, limits = (0, top), highclip = :lightyellow, height = Relative(0.6), label = "m²/s²")
end
Label(fig[0, :], "Hogg et al. (2022) Fig. 1 at every saved depth, from the model's own velocities", fontsize = 20)
Label(fig[nl + 1, :], "EKE = ½(u'² + v'²) from 5-day means; u', v' = departure from each member's own mean and linear trend at each point. Left: $(MEMBERS[1]), 5 days around $snapdate; " *
      "right: time mean $(Date(FIRST))–$(Date(LAST)) of $(length(MEMBERS)) members ($(join(MEMBERS, ", "))). Colour range differs by row (surface: 0–0.2 m²/s² as in Hogg et al.).",
      fontsize = 12, color = :gray30, tellwidth = false, word_wrap = true)
out = joinpath(G, "figures", "ensemble", "hogg2022_fig1_levels_modelvel.png"); save(out, fig; px_per_unit = 1.0); println("saved ", out)
