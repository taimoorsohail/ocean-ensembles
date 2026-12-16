# Hogg et al. (2022) Fig. 1 with the 1/6° ensemble (2026-12-14): (a) a 5-day snapshot of surface eddy kinetic
# energy (EKE) from one member and (b) the time-mean, ensemble-mean EKE, on a south polar stereographic map.
# Two rows: EKE from SSH (geostrophic velocities, as Hogg et al. did) and EKE from the model's own surface velocities.
# Eddy part = each member's departure from its own mean and linear trend at each point (Hogg et al. used LOWESS).
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_fig1_surface.jl
using JLD2, Statistics, Dates, Printf, CairoMakie, GeoMakie

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const MEMBERS = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
const FIRST = DateTime(get(ENV, "FIRST", "1960-03-01")); const LAST = DateTime(get(ENV, "LAST", "1968-08-31"))
const SNAP = DateTime(get(ENV, "SNAP", "1965-01-15"))          # date of the snapshot (nearest 5-day record)
const g = 9.81; const Ω = 7.292e-5; const Rearth = 6.371e6
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
date_of(t) = DateTime(1958, 1, 1) + Second(round(Int, t))

# read all 5-day records of some fields from one member's extracts; returns times and a stacked array per field
function read_stack(dir, names)
    found = Dict{Int, Any}(); rows = Int[]
    for f in sort(readdir(dir; join = true))
        jldopen(f) do fh
            isempty(fh["times"]) && return
            rows = fh["rows"]; arrays = [fh[n] for n in names]
            gm = haskey(fh, "gmean") ? fh["gmean"] : nothing
            for (k, t) in enumerate(fh["times"])
                FIRST <= date_of(t) <= LAST || continue
                found[round(Int, t / (5 * 86400))] = (t, [gm === nothing ? A[:, :, k] : A[:, :, k] .- Float32(gm[k]) for A in arrays])
            end
        end
    end
    slots = sort(collect(keys(found)))
    times = [found[s][1] for s in slots]
    stacks = [cat((found[s][2][q] for s in slots)...; dims = 3) for q in eachindex(names)]
    return slots, times, stacks, rows
end

include(joinpath(@__DIR__, "ryf_clim.jl"))      # EDDY=ryfclim: eddy part relative to the RYF climatology
const EDDYTXT = get(ENV, "EDDY", "trend") == "ryfdrift_mean" ? "u' = u_m minus its time mean over the whole record, where u_m = u minus the RYF control's 5-day climatology (years 78–87) and its linear drift" : get(ENV, "EDDY", "trend") == "ryfdrift" ? "departure from the RYF control's 5-day climatology (years 78–87) for the same day of the year plus the control's own linear drift" : get(ENV, "EDDY", "trend") == "ryfclim_trend" ? "departure from the RYF control's 5-day climatology (years 78–87) for the same day of the year, then from each member's own mean and linear trend of what is left" : get(ENV, "EDDY", "trend") == "ryfclim" ? "departure from the RYF control's 5-day climatology (years 78–87) for the same day of the year" : "departure from each member's own mean and linear trend"
function remove_slow!(A, slots)                                # each point: minus its mean and linear trend
    τ = Float32.(slots .- mean(slots)); τ ./= sqrt(sum(τ .^ 2))
    Threads.@threads for j in axes(A, 2)
        for i in axes(A, 1)
            x = @view A[i, j, :]; x .-= mean(x); x .-= sum(x .* τ) .* τ
        end
    end
    return A
end

# geostrophic EKE from SSH anomalies (points whose four neighbours are ocean only)
function geostrophic_eke(η, rows)
    nx, ny, nt = size(η)
    φ = deg2rad.(c["lat"][:, rows]); f = 2Ω .* sin.(φ); ocean = c["bottom"][:, rows] .< -0.5
    good = falses(nx, ny)
    for j in 2:ny - 1, i in 1:nx
        good[i, j] = ocean[i, j] && ocean[mod1(i - 1, nx), j] && ocean[mod1(i + 1, nx), j] && ocean[i, j - 1] && ocean[i, j + 1]
    end
    dλ = deg2rad(360 / nx); E = fill(NaN32, nx, ny, nt)
    Threads.@threads for k in 1:nt
        for j in 2:ny - 1, i in 1:nx
            good[i, j] || continue
            ∂x = (η[mod1(i + 1, nx), j, k] - η[mod1(i - 1, nx), j, k]) / (2 * Rearth * cos(φ[i, j]) * dλ)
            ∂y = (η[i, j + 1, k] - η[i, j - 1, k]) / (Rearth * (φ[i, j + 1] - φ[i, j - 1]))
            E[i, j, k] = 0.5f0 * ((g / f[i, j] * ∂y)^2 + (g / f[i, j] * ∂x)^2)
        end
    end
    return E
end

snap = Dict{String, Matrix{Float32}}(); meanE = Dict{String, Matrix{Float32}}(); rowsof = Dict{String, Vector{Int}}()
snapdate = Dict{String, Date}()
for (kind, sub, names) in (("ssh", "_hogg_ssh", ["ssh"]), ("vel", "_hogg_vel", ["u_0000m", "v_0000m"]))
    acc = nothing
    for m in MEMBERS
        slots, times, st, rows = read_stack(joinpath(G, "outputs", sub, m), names)
        (get(ENV, "EDDY", "trend") in ("ryfclim", "ryfclim_trend", "ryfdrift", "ryfdrift_mean") && subtract_ryf_clim!(st, slots, rows, names, m); get(ENV, "EDDY", "trend") in ("trend", "ryfclim_trend") && foreach(A -> remove_slow!(A, slots), st))
        E = kind == "ssh" ? geostrophic_eke(st[1], rows) : 0.5f0 .* (st[1] .^ 2 .+ st[2] .^ 2)
        if kind == "vel"
            E[repeat(c["bottom"][:, rows] .>= -0.5, 1, 1, size(E, 3))] .= NaN32
        end
        Em = dropdims(mean(E; dims = 3); dims = 3)
        acc = acc === nothing ? Em : acc .+ Em
        if m == MEMBERS[1]
            k = argmin(abs.(date_of.(times) .- SNAP))
            snap[kind] = E[:, :, k]; snapdate[kind] = Date(date_of(times[k])); rowsof[kind] = rows
        end
        println("$kind $m: $(length(times)) records"); GC.gc()
    end
    meanE[kind] = acc ./ length(MEMBERS)
end

# ---- south polar stereographic map, drawn by hand: 0° at the top, east clockwise, edge at 30° S ----
r_of(φ) = tand((90 + φ) / 2) / tand((90 - 30) / 2)            # 1 at 30° S, 0 at the pole
xy(λ, φ) = (r_of(φ) * sind(λ), r_of(φ) * cosd(λ))
function polarmap!(ax, F, rows, title)
    lon = Float64.(c["lon"][:, rows]); lat = Float64.(c["lat"][:, rows])
    lon = vcat(lon, lon[1:1, :]); lat = vcat(lat, lat[1:1, :]); F = vcat(F, F[1:1, :])   # close the circle
    X = r_of.(lat) .* sind.(lon); Y = r_of.(lat) .* cosd.(lon)
    keep = vec(any(lat .>= -29.0; dims = 1)) .== false        # rows south of 29° S (fills to the 30° S edge)
    poly!(ax, Circle(Point2f(0, 0), 1f0); color = :gray55)    # land colour underneath
    surface!(ax, X[:, keep], Y[:, keep], zeros(size(X[:, keep])); color = F[:, keep], shading = NoShading,
             colormap = :inferno, colorrange = (0, 0.2), highclip = :lightyellow, nan_color = :transparent)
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

# one two-panel figure per method, laid out like Hogg et al. Fig. 1 (their EKE comes from SSH)
jldsave(eddy_sfx(joinpath(G, "figures", "ensemble", "hogg2022_fig1_data.jld2")); snap, meanE, rowsof, snapdate)
for (kind, lab, file) in (("ssh", "", "hogg2022_fig1_copy.png"), ("vel", " (model surface velocity)", "hogg2022_fig1_copy_modelvel.png"))
    fig = Figure(size = (1300, 720), fontsize = 16)
    ax1 = Axis(fig[1, 1]; aspect = DataAspect()); ax2 = Axis(fig[1, 2]; aspect = DataAspect())
    polarmap!(ax1, snap[kind], rowsof[kind], "(a) EKE Snapshot$lab")
    polarmap!(ax2, meanE[kind], rowsof[kind], "(b) Ensemble Mean EKE$lab")
    Colorbar(fig[2, 2]; colormap = :inferno, limits = (0, 0.2), highclip = :lightyellow, vertical = false, width = Relative(0.5), label = "m²/s²")
    Label(fig[3, :], (kind == "ssh" ? "Surface geostrophic EKE from 5-day SSH (global mean removed; eddy part = " * EDDYTXT * "), as in Hogg et al. (2022). " :
                                      "Surface EKE from the model's own 5-day surface velocities (eddy part = " * EDDYTXT * "). ") *
          "(a) $(MEMBERS[1]), 5 days around $(snapdate[kind]); (b) time mean $(Date(FIRST))–$(Date(LAST)) of $(length(MEMBERS)) members ($(join(MEMBERS, ", "))).",
          fontsize = 11, color = :gray30, tellwidth = false, word_wrap = true)
    out = eddy_sfx(joinpath(G, "figures", "ensemble", file)); save(out, fig; px_per_unit = 1.3); println("saved ", out)
end
for kind in ("ssh", "vel")
    band = [-60 <= l <= -40 for l in c["lat"][1, rowsof[kind]]]
    @printf("%s: mean EKE 40–60° S %.4f m²/s², max %.3f\n", kind, mean(filter(isfinite, meanE[kind][:, band])), maximum(filter(isfinite, meanE[kind])))
end
