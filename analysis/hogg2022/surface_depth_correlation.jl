# Does the intrinsic (chaotic) variability at depth follow the surface? (2026-12-14)
# For each 4° × 4° box and each depth (30–1000 m), the correlation (−1 to 1) between the intrinsic anomaly at the
# surface and the intrinsic anomaly at that depth, for eddy kinetic energy (EKE) and for the meridional eddy heat flux
# ρ₀c_p v'T'. Intrinsic anomaly = member minus ensemble mean, so the shared (forced) part is gone.
#   +1: depth moves with the surface (the surface sees it);  0: independent;  −1: depth moves opposite to the surface.
# Steps: 5-day u, v, T from the model; eddy parts = departure from each member's own mean, linear trend and seasonal
# cycle; E = ½(u'² + v'²), F = ρ₀c_p v'T'; monthly; averaged onto 4° boxes; ensemble-mean seasonal cycle removed;
# 4-month rolling mean; member minus ensemble mean; correlation pooled over members and months.
# Usage (from /data/gpfs/projects/punim2499/taimoor; REPLOT=true redraws from saved maps):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/surface_depth_correlation.jl
using JLD2, Statistics, Dates, Printf, CairoMakie, GeoMakie

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const MEMBERS = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
const FIRST = DateTime(get(ENV, "FIRST", "1960-03-01")); const LAST = DateTime(get(ENV, "LAST", "1968-08-31"))
const ρ₀cₚ = 1026.0 * 3991.87; const N = length(MEMBERS)
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
date_of(t) = DateTime(1958, 1, 1) + Second(round(Int, t))
months = collect(Date(FIRST):Month(1):Date(LAST)); nm = length(months)
monthidx(d) = findfirst(==(Date(year(d), month(d), 1)), months)

firstfile = first(sort(readdir(joinpath(G, "outputs", "_hogg_vel", MEMBERS[1]); join = true)))
rows, levels = jldopen(fh -> (fh["rows"], sort(replace.(filter(k -> startswith(k, "u_"), collect(keys(fh))), "u_" => ""))), firstfile)
lat = c["lat"][:, rows]; lon = c["lon"][:, rows]
ba = floor.(Int, mod.(lon .+ 180, 360) ./ 4) .+ 1; bb = floor.(Int, (lat .+ 90) ./ 4) .+ 1
ocean_at(l) = c["bottom"][:, rows] .< -(parse(Float64, replace(l, "m" => "")) + 20)

# monthly box-mean E and F (90 × 45 × months) for one member at one depth
function member_level(m, l)
    found = Dict{Int, NTuple{4, Any}}()
    for f in sort(readdir(joinpath(G, "outputs", "_hogg_vel", m); join = true))
        jldopen(f) do fh
            haskey(fh, "u_$l") || return
            u = fh["u_$l"]; v = fh["v_$l"]; T = fh["T_$l"]
            for (k, t) in enumerate(fh["times"])
                FIRST <= date_of(t) <= LAST && (found[round(Int, t / (5 * 86400))] = (t, u[:, :, k], v[:, :, k], T[:, :, k]))
            end
        end
    end
    slots = sort(collect(keys(found)))
    U = cat((found[s][2] for s in slots)...; dims = 3); V = cat((found[s][3] for s in slots)...; dims = 3)
    T = cat((found[s][4] for s in slots)...; dims = 3); empty!(found)
    τ = Float32.(slots .- mean(slots)); τ ./= sqrt(sum(τ .^ 2))
    groups = [findall(==(mo), [month(date_of((s + 0.5) * 5 * 86400)) for s in slots]) for mo in 1:12]
    Threads.@threads for j in axes(U, 2)
        for i in axes(U, 1), A in (U, V, T)
            x = @view A[i, j, :]; x .-= mean(x); x .-= sum(x .* τ) .* τ
            for g in groups; isempty(g) || (x[g] .-= mean(x[g])); end
        end
    end
    ocean = ocean_at(l)
    E = zeros(90, 45, nm); F = zeros(90, 45, nm); C = zeros(90, 45, nm)
    for (k, s) in enumerate(slots)
        im = monthidx(Date(date_of((s + 0.5) * 5 * 86400))); isnothing(im) && continue
        for j in axes(U, 2), i in axes(U, 1)
            ocean[i, j] || continue
            a, b = ba[i, j], bb[i, j]
            E[a, b, im] += 0.5 * (U[i, j, k]^2 + V[i, j, k]^2); F[a, b, im] += ρ₀cₚ * V[i, j, k] * T[i, j, k]; C[a, b, im] += 1
        end
    end
    return E ./ C, F ./ C                                         # NaN where a box has no ocean at this depth
end

deseason_all(D) = (em = mean(D[m] for m in MEMBERS);
                   cl = [mean(em[:, :, [month(d) == mo for d in months]]; dims = 3)[:, :, 1] for mo in 1:12];
                   Dict(m => D[m] .- cat((cl[month(d)] for d in months)...; dims = 3) for m in MEMBERS))
roll4(A) = (B = fill(NaN, size(A)); for t in 3:size(A, 3) - 1; B[:, :, t] = mean(A[:, :, t - 2:t + 1]; dims = 3)[:, :, 1]; end; B)
intrinsic(D) = (A = Dict(m => roll4(D[m]) for m in MEMBERS); EM = mean(A[m] for m in MEMBERS); Dict(m => A[m] .- EM for m in MEMBERS))
function boxcorr(S, D)                                            # correlation per box, pooled over members and months
    R = fill(NaN, 90, 45)
    for b in 1:45, a in 1:90
        x = Float64[]; y = Float64[]
        for m in MEMBERS, t in 1:nm
            p = S[m][a, b, t]; q = D[m][a, b, t]
            isfinite(p) && isfinite(q) && (push!(x, p); push!(y, q))
        end
        length(x) > 20 && std(x) > 0 && std(y) > 0 && (R[a, b] = cor(x, y))
    end
    return R
end

datafile = joinpath(G, "figures", "ensemble", "surface_depth_correlation_data.jld2")
if get(ENV, "REPLOT", "false") == "true"
    RE, RF, levels = load(datafile, "RE", "RF", "levels")
else
    IE = Dict{String, Any}(); IF = Dict{String, Any}()
    for l in levels
        E = Dict{String, Array{Float64, 3}}(); F = Dict{String, Array{Float64, 3}}()
        for m in MEMBERS; E[m], F[m] = member_level(m, l); GC.gc(); end
        IE[l] = intrinsic(deseason_all(E)); IF[l] = intrinsic(deseason_all(F))
        println("$l done")
    end
    RE = Dict(l => boxcorr(IE[levels[1]], IE[l]) for l in levels[2:end])
    RF = Dict(l => boxcorr(IF[levels[1]], IF[l]) for l in levels[2:end])
    jldsave(datafile; RE, RF, levels)
end
latc = collect(-90:4:90)[1:45] .+ 2                          # box centres (45 boxes from 90° S)
band = -60 .<= latc .<= -40
for l in levels[2:end]
    e = filter(isfinite, RE[l][:, band]); f = filter(isfinite, RF[l][:, band])
    @printf("%s vs surface, 40–60° S boxes: EKE median r %.2f (%.0f%% negative); eddy heat flux median r %.2f (%.0f%% negative)\n",
            l, median(e), 100 * mean(e .< 0), median(f), 100 * mean(f .< 0))
end

# paint box values back onto the model grid for the polar map
paint(R) = Float32[isfinite(lat[i, j]) && 1 <= bb[i, j] <= 45 ? R[ba[i, j], bb[i, j]] : NaN for i in axes(lat, 1), j in axes(lat, 2)]
# ---- south polar stereographic map, drawn by hand: 0° at the top, east clockwise, edge at 30° S ----
r_of(φ) = tand((90 + φ) / 2) / tand((90 - 30) / 2)            # 1 at 30° S, 0 at the pole
xy(λ, φ) = (r_of(φ) * sind(λ), r_of(φ) * cosd(λ))
function polarmap!(ax, F, rows, title; crange = (0, 0.2), cmap = :inferno, highclip = :lightyellow, lowclip = nothing)
    lon = Float64.(c["lon"][:, rows]); lat = Float64.(c["lat"][:, rows])
    lon = vcat(lon, lon[1:1, :]); lat = vcat(lat, lat[1:1, :]); F = vcat(F, F[1:1, :])   # close the circle
    X = r_of.(lat) .* sind.(lon); Y = r_of.(lat) .* cosd.(lon)
    keep = vec(any(lat .>= -29.0; dims = 1)) .== false        # rows south of 29° S (fills to the 30° S edge)
    poly!(ax, Circle(Point2f(0, 0), 1f0); color = :gray55)    # land colour underneath
    surface!(ax, X[:, keep], Y[:, keep], zeros(size(X[:, keep])); color = F[:, keep], shading = NoShading,
             colormap = cmap, colorrange = crange, highclip = highclip, lowclip = something(lowclip, Makie.automatic), nan_color = :transparent)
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

deep = levels[2:end]; nl = length(deep)
fig = Figure(size = (1250, 560 * nl + 140), fontsize = 16)
for (k, l) in enumerate(deep)
    d = lstrip(l, '0')
    a1 = Axis(fig[k, 1]; aspect = DataAspect()); a2 = Axis(fig[k, 2]; aspect = DataAspect())
    polarmap!(a1, paint(RE[l]), rows, "($(Char('a' + 2(k - 1)))) EKE: surface vs $d"; crange = (-1, 1), cmap = :balance)
    polarmap!(a2, paint(RF[l]), rows, "($(Char('a' + 2(k - 1) + 1))) Eddy heat flux: surface vs $d"; crange = (-1, 1), cmap = :balance)
end
Colorbar(fig[1:nl, 3]; colormap = :balance, limits = (-1, 1), height = Relative(0.4), label = "correlation r")
Label(fig[0, :], "Does intrinsic variability at depth follow the surface? Correlation of intrinsic anomalies, surface vs depth", fontsize = 20)
Label(fig[nl + 1, :], "Intrinsic anomaly = member minus ensemble mean of 4-month means (shared, forced part removed), per 4° × 4° box; correlation pooled over $N members and $(Date(FIRST))–$(Date(LAST)). " *
      "Red: depth moves with the surface; white: independent; blue: depth moves opposite to the surface. EKE = ½(u'²+v'²), eddy heat flux = ρ₀c_p v'T' (model velocity and temperature).",
      fontsize = 12, color = :gray30, tellwidth = false, word_wrap = true)
out = joinpath(G, "figures", "ensemble", "surface_depth_correlation.png"); save(out, fig; px_per_unit = 1.0); println("saved ", out)
