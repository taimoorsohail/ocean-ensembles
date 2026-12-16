# Hogg et al. (2022) Figs. 1 and 6 remade for the meridional eddy heat flux ρ₀ c_p v'T' (W/m²) at every saved depth,
# from the model's own velocity and temperature (2026-12-14).
#  Figure A (like Fig. 1): left, a 5-day snapshot of ρ₀c_p v'T' in one member; right, its time-mean, ensemble-mean.
#  Figure B (like Fig. 6): (b) forced amplitude, (a) fraction of intrinsic variance R_i, (c) intrinsic amplitude, for
#    12-month rolling means of the monthly eddy heat flux, averaged onto 4° × 4°.
# Eddy parts v', T' = each member's departure from its own mean, linear trend and mean seasonal cycle at each point
# (removing the seasonal cycle stops the seasonal swing of wind-driven flow × the seasonal swing of temperature from
# counting as eddy flux). Negative = southward heat flux. Only covariance between 5-day means is seen.
# Forced variance = time variance of the ensemble mean minus ε²/N; ε² = spread across members (n − 1), averaged in time.
# Usage (from /data/gpfs/projects/punim2499/taimoor; REPLOT=true redraws from the saved maps):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_eht_maps.jl
using JLD2, Statistics, Dates, Printf, CairoMakie, GeoMakie
include(joinpath(@__DIR__, "ryf_clim.jl"))      # EDDY=ryfdrift_mean: agreed method for v and T (2026-12-15)
const AGREED = get(ENV, "EDDY", "trend") == "ryfdrift_mean"
# Agreed method: v_m = v − RYF 5-day climatology − RYF linear drift, v' = v_m − its time mean; the same for T. Then
# ρ₀c_p v'T' at each 5-day record; centred 365-day (73-record) rolling means; σ²_F = time variance (n − 1) of the
# ensemble mean, σ²_I = variance across members (n − 1) averaged in time, no ε²/N correction.

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const MEMBERS = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
const FIRST = DateTime(get(ENV, "FIRST", "1960-03-01")); const LAST = DateTime(get(ENV, "LAST", "1968-08-31"))
const SNAP = DateTime(get(ENV, "SNAP", "1965-01-15"))
const ρ₀cₚ = 1026.0 * 3991.87; const N = length(MEMBERS)
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
date_of(t) = DateTime(1958, 1, 1) + Second(round(Int, t))
months = collect(Date(FIRST):Month(1):Date(LAST)); nm = length(months)
monthidx(d) = findfirst(==(Date(year(d), month(d), 1)), months)
nanmean3(A) = (s = isfinite.(A); dropdims(sum(ifelse.(s, A, 0f0); dims = 3) ./ sum(s; dims = 3); dims = 3))
rolling12(A) = (B = fill(NaN32, size(A)); for t in 7:size(A, 3) - 5; B[:, :, t] = mean(@view(A[:, :, t - 6:t + 5]); dims = 3)[:, :, 1]; end; B)

firstfile = first(sort(readdir(joinpath(G, "outputs", "_hogg_vel", MEMBERS[1]); join = true)))
rows, levels = jldopen(fh -> (fh["rows"], sort(replace.(filter(k -> startswith(k, "u_"), collect(keys(fh))), "u_" => ""))), firstfile)
ocean_at(l) = c["bottom"][:, rows] .< (l == "bottom" ? -0.5 : -(parse(Float64, replace(l, "m" => "")) + 20))

# one member, one depth: 5-day heat flux maps reduced to (snapshot, time mean, monthly maps)
function member_level(m, l; want_snap = false)
    found = Dict{Int, Tuple{Float64, Matrix{Float32}, Matrix{Float32}}}()
    for f in sort(readdir(joinpath(G, "outputs", "_hogg_vel", m); join = true))
        jldopen(f) do fh
            haskey(fh, "v_$l") || return
            v = fh["v_$l"]; T = fh["T_$l"]
            for (k, t) in enumerate(fh["times"])
                FIRST <= date_of(t) <= LAST && (found[round(Int, t / (5 * 86400))] = (t, v[:, :, k], T[:, :, k]))
            end
        end
    end
    slots = sort(collect(keys(found))); times = [found[s][1] for s in slots]
    V = cat((found[s][2] for s in slots)...; dims = 3); T = cat((found[s][3] for s in slots)...; dims = 3); empty!(found)
    if AGREED
        subtract_ryf_level!([V, T], slots, rows, l, m; vars = ("v", "T"))
    else
    τ = Float32.(slots .- mean(slots)); τ ./= sqrt(sum(τ .^ 2))
    groups = [findall(==(mo), [month(date_of((s + 0.5) * 5 * 86400)) for s in slots]) for mo in 1:12]
    Threads.@threads for j in axes(V, 2)
        for i in axes(V, 1), A in (V, T)
            x = @view A[i, j, :]; x .-= mean(x); x .-= sum(x .* τ) .* τ
            for g in groups; isempty(g) || (x[g] .-= mean(x[g])); end
        end
    end
    end
    F = Float32(ρ₀cₚ) .* V .* T; V = T = nothing
    land = .!ocean_at(l)
    Fm = dropdims(mean(F; dims = 3); dims = 3); Fm[land] .= NaN32
    snap = nothing; sdate = nothing
    if want_snap
        k = argmin(abs.(date_of.(times) .- SNAP)); snap = F[:, :, k]; snap[land] .= NaN32; sdate = Date(date_of(times[k]))
    end
    if AGREED                                          # keep the 5-day series (land = NaN) for the 365-day rolling mean
        F[repeat(land, 1, 1, size(F, 3))] .= NaN32
        return snap, sdate, Fm, F, slots
    end
    M = zeros(Float32, size(F, 1), size(F, 2), nm); cnt = zeros(Int, nm)
    for (k, s) in enumerate(slots)
        im = monthidx(Date(date_of((s + 0.5) * 5 * 86400))); isnothing(im) && continue
        @views M[:, :, im] .+= F[:, :, k]; cnt[im] += 1
    end
    for im in 1:nm; M[:, :, im] ./= max(cnt[im], 1); cnt[im] == 0 && (M[:, :, im] .= NaN32); end
    M[land, :] .= NaN32
    return snap, sdate, Fm, M, slots
end

lat = c["lat"][:, rows]; lon = c["lon"][:, rows]
a = floor.(Int, mod.(lon .+ 180, 360) ./ 4) .+ 1; b = floor.(Int, (lat .+ 90) ./ 4) .+ 1
function rolling73(A)                                        # centred 365-day means; output length nt − 72
    nx, ny, nt = size(A); B = Array{Float32}(undef, nx, ny, nt - 72)
    Threads.@threads for j in 1:ny
        for i in 1:nx
            s = 0.0; for k in 1:73; s += A[i, j, k]; end; B[i, j, 1] = s / 73
            for k in 2:nt - 72; s += A[i, j, k + 72] - A[i, j, k - 1]; B[i, j, k] = s / 73; end
        end
    end
    return B
end
# box-level direction of the mean flux and how sure we are of it (for the signed R_i)
boxid = (a .- 1) .* 45 .+ b; boxlist = sort(unique(vec(boxid))); boxpos = Dict(q => k for (k, q) in enumerate(boxlist))
function box_direction(X)                                    # X: points × points × windows × members (365-day means)
    nbx = length(boxlist); nt, nm_ = size(X, 3), size(X, 4)
    S = zeros(nbx, nt, nm_); C = zeros(Int, nbx)
    ocean = isfinite.(X[:, :, 1, 1])
    for j in axes(X, 2), i in axes(X, 1); ocean[i, j] && (C[boxpos[boxid[i, j]]] += 1); end
    Threads.@threads for q in 1:nm_
        for t in 1:nt, j in axes(X, 2), i in axes(X, 1)
            ocean[i, j] && (S[boxpos[boxid[i, j]], t, q] += X[i, j, t, q])
        end
    end
    S ./= max.(C, 1)
    ny = max(nt / 73, 1)                                     # independent years in the overlapping 365-day means
    Fbar = dropdims(mean(S; dims = (2, 3)); dims = (2, 3))
    σF2 = vec(var(dropdims(mean(S; dims = 3); dims = 3); dims = 2)); σI2 = vec(mean(var(S; dims = 3); dims = 2))
    se = sqrt.(σF2 ./ ny .+ σI2 ./ (nm_ * ny))
    togrid(v) = Float32[isfinite(X[i, j, 1, 1]) && C[boxpos[boxid[i, j]]] > 0 ? v[boxpos[boxid[i, j]]] : NaN for i in axes(X, 1), j in axes(X, 2)]
    return togrid(Fbar), togrid(se)
end
function boxed(F)
    S = zeros(90, 45); C = zeros(Int, 90, 45)
    for j in axes(F, 2), i in axes(F, 1); isfinite(F[i, j]) && (S[a[i, j], b[i, j]] += F[i, j]; C[a[i, j], b[i, j]] += 1); end
    B = ifelse.(C .> 0, S ./ max.(C, 1), NaN)
    return Float32[isfinite(F[i, j]) ? B[a[i, j], b[i, j]] : NaN for i in axes(F, 1), j in axes(F, 2)]
end

datafile = eddy_sfx(joinpath(G, "figures", "ensemble", "eddy_heat_flux_maps_data.jld2"))
res = Dict{String, Any}(); snapdate = Date(SNAP)
if get(ENV, "REPLOT", "false") == "true"
    res, levels, snapdate = load(datafile, "res", "levels", "snapdate")
else
    for l in levels
        Ms = Dict{String, Array{Float32, 3}}(); Ss = Dict{String, Vector{Int}}(); acc = nothing; snap = nothing
        for m in MEMBERS
            s, sd, Fm, M, sl = member_level(m, l; want_snap = m == MEMBERS[1])
            m == MEMBERS[1] && (snap = s; global snapdate = sd)
            acc = acc === nothing ? Fm : acc .+ Fm; Ms[m] = M; Ss[m] = sl; GC.gc()
        end
        if AGREED
            common = sort(intersect(values(Ss)...))
            all(diff(common) .== 1) || @warn "$l: the members' common 5-day records have gaps"
            X = cat((rolling73(Ms[m][:, :, [findfirst(==(q), Ss[m]) for q in common]]) for m in MEMBERS)...; dims = 4); empty!(Ms); GC.gc()
        else
        em = mean(Ms[m] for m in MEMBERS)
        clim = [nanmean3(em[:, :, [month(d) == mo for d in months]]) for mo in 1:12]
        for m in MEMBERS, (t, d) in enumerate(months); Ms[m][:, :, t] .-= clim[month(d)]; end
        X = cat((rolling12(Ms[m]) for m in MEMBERS)...; dims = 4); empty!(Ms); GC.gc()
        ts = [t for t in 1:nm if all(q -> any(isfinite, @view X[:, :, t, q]), 1:N)]
        X = X[:, :, ts, :]
        end
        Fb4, se4 = box_direction(X)
        ε2 = dropdims(mean(var(X; dims = 4); dims = 3); dims = (3, 4))
        σ2 = dropdims(var(dropdims(mean(X; dims = 4); dims = 4); dims = 3); dims = 3)       # ddof = 1
        AGREED || (σ2 = max.(σ2 .- ε2 ./ N, 0))
        X = nothing; GC.gc()
        res[l] = (snap = snap, mean = acc ./ N, Ri4 = boxed(ε2 ./ (ε2 .+ σ2)), σF4 = boxed(sqrt.(σ2)), σI4 = boxed(sqrt.(ε2)), Fb4 = Fb4, se4 = se4)
        band = -60 .<= lat .<= -40
        @printf("%s: 40–60° S mean ρ₀c_p v'T' %.1f W/m²; median R_i %.2f; mean forced σ %.2f, intrinsic √ε² %.2f W/m²\n", l,
                mean(filter(isfinite, res[l].mean[band])), median(filter(isfinite, res[l].Ri4[band])),
                mean(filter(isfinite, res[l].σF4[band])), mean(filter(isfinite, res[l].σI4[band])))
    end
    jldsave(datafile; res, levels, snapdate)
end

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

# signed R_i colours: blues for southward (−1 to −0.5), light grey for |x| < 0.5 (uncertain direction sits at 0), reds for northward
SIGNMAP = [abs(x) < 0.5 ? RGBf(0.85, 0.85, 0.85) : x < 0 ? Makie.get(cgrad(:Blues), 0.25 + 0.75 * (-x - 0.5) / 0.5) : Makie.get(cgrad(:Reds), 0.25 + 0.75 * (x - 0.5) / 0.5) for x in range(-1, 1; length = 256)]
band = -60 .<= lat .<= -40
nicetop(x) = (p = 10.0^floor(log10(x)); m = x / p; (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p)
depthname(l) = l == "0000m" ? "surface" : lstrip(l, '0')
# Make each figure twice: surface only, then every depth
for (levs, suffix) in vcat([(levels[1:1], "_surface"), (levels, "_levels")], [([l], "_level_$l") for l in levels])
nl = length(levs)

# ---- Figure A: snapshot and mean (like Fig. 1) ----
global fig = Figure(size = (1250, 560 * nl + 120), fontsize = 16)
for (k, l) in enumerate(levs)
    r = res[l]
    top = nicetop(quantile(filter(isfinite, vec(abs.(r.mean))), 0.995))      # mean panel range
    stop = 5 * top                                                          # snapshots are much larger
    a1 = Axis(fig[k, 1]; aspect = DataAspect()); a2 = Axis(fig[k, 3]; aspect = DataAspect())
    polarmap!(a1, r.snap, rows, "($(Char('a' + 2(k - 1)))) Eddy heat flux snapshot, $(depthname(l))"; crange = (-stop, stop), cmap = :balance, highclip = :darkred, lowclip = :navy)
    polarmap!(a2, r.mean, rows, "($(Char('a' + 2(k - 1) + 1))) Ensemble mean eddy heat flux, $(depthname(l))"; crange = (-top, top), cmap = :balance, highclip = :darkred, lowclip = :navy)
    Colorbar(fig[k, 2]; colormap = :balance, limits = (-stop, stop), height = Relative(0.6), label = "W/m²")
    Colorbar(fig[k, 4]; colormap = :balance, limits = (-top, top), height = Relative(0.6), label = "W/m²")
end
Label(fig[0, :], "Meridional eddy heat flux ρ₀c_p v'T' at every saved depth (layout of Hogg et al. 2022 Fig. 1)", fontsize = 20)
Label(fig[nl + 1, :], (AGREED ? "v', T' = v_m, T_m minus their time means, where v_m, T_m = v, T minus the RYF 5-day climatology and linear drift;" : "v', T' = departure from each member's own mean, linear trend and seasonal cycle;") * " 5-day means, model velocity and temperature; blue = southward. Left: $(MEMBERS[1]), 5 days around $snapdate; " *
      "right: time mean $(Date(FIRST))–$(Date(LAST)) of $N members ($(join(MEMBERS, ", "))). Colour ranges differ by row; snapshots use 5× the range of the means.",
      fontsize = 12, color = :gray30, tellwidth = false, word_wrap = true)
out = eddy_sfx(joinpath(G, "figures", "ensemble", "eddy_heat_flux_fig1$(suffix).png")); save(out, fig; px_per_unit = 1.0); println("saved ", out)

# ---- Figure B: forced, R_i, intrinsic (like Fig. 6) ----
σmap = :matter; σtop = Makie.to_colormap(:matter)[end]
global fig = Figure(size = (1800, 700 * nl + 150), fontsize = 17)
for (k, l) in enumerate(levs)
    r = res[l]; top = nicetop(quantile(filter(isfinite, vec(r.σI4)), 0.97))
    a1 = Axis(fig[2k - 1, 1]; aspect = DataAspect()); a2 = Axis(fig[2k - 1, 2]; aspect = DataAspect()); a3 = Axis(fig[2k - 1, 3]; aspect = DataAspect())
    polarmap!(a1, r.σF4, rows, "(b) Forced: σ, $(depthname(l))"; crange = (0, top), cmap = σmap, highclip = σtop)
    if haskey(r, :Fb4)                                     # signed by the direction of the mean flux; uncertain direction → 0 (grey)
        sure = abs.(r.Fb4) .>= 2 .* r.se4
        Rs = ifelse.(isfinite.(r.Ri4), ifelse.(sure, sign.(r.Fb4) .* r.Ri4, 0f0), NaN32)
        polarmap!(a2, Rs, rows, "(a) R_i signed by flux direction (− southward), $(depthname(l))"; crange = (-1.0, 1.0), cmap = SIGNMAP)
        @printf("%s: signed R_i — %.0f%% of 40–60° S points southward, %.0f%% northward, %.0f%% direction uncertain\n", l,
                100mean(Rs[band .& isfinite.(Rs)] .< 0), 100mean(Rs[band .& isfinite.(Rs)] .> 0), 100mean(Rs[band .& isfinite.(Rs)] .== 0))
    else
    polarmap!(a2, r.Ri4, rows, "(a) Fraction of intrinsic variance R_i, $(depthname(l))"; crange = (0.6, 1.0), cmap = :dense, highclip = Makie.to_colormap(:dense)[end])
    end
    polarmap!(a3, r.σI4, rows, "(c) Intrinsic: √ε², $(depthname(l))"; crange = (0, top), cmap = σmap, highclip = σtop)
    Colorbar(fig[2k, 1]; colormap = σmap, limits = (0, top), vertical = false, label = "W/m²", width = Relative(0.7))
    haskey(r, :Fb4) ? Colorbar(fig[2k, 2]; colormap = SIGNMAP, limits = (-1.0, 1.0), vertical = false, label = "R_i × sign of mean flux (grey: direction not significant)", width = Relative(0.6), ticks = -1:0.25:1) :
    Colorbar(fig[2k, 2]; colormap = :dense, limits = (0.6, 1.0), vertical = false, label = "R_i", width = Relative(0.45))
    Colorbar(fig[2k, 3]; colormap = σmap, limits = (0, top), vertical = false, label = "W/m²", width = Relative(0.7))
end
colsize!(fig.layout, 1, Relative(0.27)); colsize!(fig.layout, 2, Relative(0.46)); colsize!(fig.layout, 3, Relative(0.27))
Label(fig[0, :], "Meridional eddy heat flux ρ₀c_p v'T': forced vs intrinsic at every saved depth (layout of Hogg et al. 2022 Fig. 6)", fontsize = 22)
Label(fig[2nl + 1, :], (AGREED ? "ρ₀c_p v'T' from 5-day model velocity and temperature (v', T' relative to the RYF climatology and drift, then the time mean); centred 365-day rolling mean; averaged onto 4° × 4°. σ²_F = time variance (n − 1) of the ensemble mean; σ²_I = variance across members (n − 1), averaged in time; no ε²/N correction." :
      "Monthly ρ₀c_p v'T' from 5-day model velocity and temperature (eddy = departure from each member's own mean, trend and seasonal cycle); ensemble-mean seasonal cycle removed, 12-month rolling mean; " *
      "averaged onto 4° × 4°. Forced variance = time variance of the ensemble mean minus ε²/N; ε² = spread across members.") * "  $N members, $(Date(FIRST))–$(Date(LAST)). Amplitude colour range differs by row.",
      fontsize = 13, color = :gray30, tellwidth = false, word_wrap = true)
out = eddy_sfx(joinpath(G, "figures", "ensemble", "eddy_heat_flux_fig6$(suffix).png")); save(out, fig; px_per_unit = 0.9); println("saved ", out)

end
