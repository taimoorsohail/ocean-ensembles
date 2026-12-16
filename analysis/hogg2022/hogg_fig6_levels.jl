# Hogg et al. (2022) Fig. 6 at every saved depth, from the model's own velocities (2026-12-14). One row per depth
# (0, 30, 100, 200, 500, 1000 m); columns as Hogg et al.: (b) forced amplitude σ_⟨E⟩, (a) fraction of intrinsic
# variance R_i, (c) intrinsic amplitude √ε². 12-month rolling means, averaged onto 4° × 4°.
# Method: EKE = ½(u'² + v'²) from 5-day velocities (eddy part = departure from each member's own mean and linear trend),
# monthly, ensemble-mean seasonal cycle removed, 12-month rolling mean; σ²_⟨E⟩ = time variance of the ensemble mean
# minus ε²/N; ε² = spread across members (n − 1), averaged in time; R_i = ε²/(ε² + σ²_⟨E⟩).
# The amplitude colour range differs by row (EKE weakens with depth); R_i uses 0.6–1 everywhere.
# Usage (from /data/gpfs/projects/punim2499/taimoor; REPLOT=true redraws from the saved maps):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_fig6_levels.jl
using JLD2, Statistics, Dates, Printf, CairoMakie, GeoMakie

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const MEMBERS = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
const FIRST = DateTime(get(ENV, "FIRST", "1960-03-01")); const LAST = DateTime(get(ENV, "LAST", "1968-08-31"))
const g = 9.81; const Ω = 7.292e-5; const Rearth = 6.371e6; const N = length(MEMBERS)
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
date_of(t) = DateTime(1958, 1, 1) + Second(round(Int, t))
months = collect(Date(FIRST):Month(1):Date(LAST)); nm = length(months)
monthidx(d) = findfirst(==(Date(year(d), month(d), 1)), months)

function read_stack(dir, names)
    found = Dict{Int, Any}(); rows = Int[]
    for f in sort(readdir(dir; join = true))
        jldopen(f) do fh
            isempty(fh["times"]) && return
            rows = fh["rows"]; arrays = [fh[n] for n in names]; gm = haskey(fh, "gmean") ? fh["gmean"] : nothing
            for (k, t) in enumerate(fh["times"])
                FIRST <= date_of(t) <= LAST || continue
                found[round(Int, t / (5 * 86400))] = [gm === nothing ? A[:, :, k] : A[:, :, k] .- Float32(gm[k]) for A in arrays]
            end
        end
    end
    slots = sort(collect(keys(found)))
    return slots, [cat((found[s][q] for s in slots)...; dims = 3) for q in eachindex(names)], rows
end
include(joinpath(@__DIR__, "ryf_clim.jl"))      # EDDY=ryfdrift_mean: agreed method (RYF climatology + drift, then time mean)
const AGREED = get(ENV, "EDDY", "trend") == "ryfdrift_mean"
function remove_slow!(A, slots)
    τ = Float32.(slots .- mean(slots)); τ ./= sqrt(sum(τ .^ 2))
    Threads.@threads for j in axes(A, 2)
        for i in axes(A, 1); x = @view A[i, j, :]; x .-= mean(x); x .-= sum(x .* τ) .* τ; end
    end
end

# monthly EKE maps for one member
function monthly_eke(kind, m; level = "0000m")
    names = kind == "ssh" ? ["ssh"] : ["u_$level", "v_$level"]
    slots, st, rows = read_stack(joinpath(G, "outputs", kind == "ssh" ? "_hogg_ssh" : "_hogg_vel", m), names)
    AGREED ? subtract_ryf_level!(st, slots, rows, level, m) : foreach(A -> remove_slow!(A, slots), st)
    nx = size(st[1], 1); ny = length(rows)
    φ = deg2rad.(c["lat"][:, rows]); f = 2Ω .* sin.(φ); ocean = c["bottom"][:, rows] .< (kind == "ssh" ? -0.5 : -(parse(Float64, replace(level, "m" => "")) + 20))
    good = falses(nx, ny)
    for j in 2:ny - 1, i in 1:nx
        good[i, j] = ocean[i, j] && (kind == "vel" || (ocean[mod1(i - 1, nx), j] && ocean[mod1(i + 1, nx), j] && ocean[i, j - 1] && ocean[i, j + 1]))
    end
    dλ = deg2rad(360 / nx)
    M = zeros(Float32, nx, ny, nm); cnt = zeros(Int, nm)
    for (k, sl) in enumerate(slots)
        im = monthidx(Date(date_of((sl + 0.5) * 5 * 86400))); isnothing(im) && continue
        cnt[im] += 1
        Threads.@threads for j in 2:ny - 1
            for i in 1:nx
                good[i, j] || continue
                if kind == "ssh"
                    η = st[1]
                    ∂x = (η[mod1(i + 1, nx), j, k] - η[mod1(i - 1, nx), j, k]) / (2 * Rearth * cos(φ[i, j]) * dλ)
                    ∂y = (η[i, j + 1, k] - η[i, j - 1, k]) / (Rearth * (φ[i, j + 1] - φ[i, j - 1]))
                    M[i, j, im] += 0.5f0 * ((g / f[i, j] * ∂y)^2 + (g / f[i, j] * ∂x)^2)
                else
                    M[i, j, im] += 0.5f0 * (st[1][i, j, k]^2 + st[2][i, j, k]^2)
                end
            end
        end
    end
    for im in 1:nm; M[:, :, im] ./= max(cnt[im], 1); cnt[im] == 0 && (M[:, :, im] .= NaN32); end
    M[.!good, :] .= NaN32
    return M, rows
end

# Agreed method: 5-day EKE kept at 5-day resolution, then a centred rolling mean over 73 records (365 days)
function eke5(m, level)
    slots, st, rows = read_stack(joinpath(G, "outputs", "_hogg_vel", m), ["u_$level", "v_$level"])
    subtract_ryf_level!(st, slots, rows, level, m)
    ocean = c["bottom"][:, rows] .< -(parse(Float64, replace(level, "m" => "")) + 20)
    E = 0.5f0 .* (st[1] .^ 2 .+ st[2] .^ 2); st = nothing
    E[repeat(.!ocean, 1, 1, size(E, 3))] .= NaN32
    return E, slots, rows
end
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
nanmean3(A) = (s = isfinite.(A); dropdims(sum(ifelse.(s, A, 0f0); dims = 3) ./ sum(s; dims = 3); dims = 3))
rolling12(A) = (B = fill(NaN32, size(A)); for t in 7:size(A, 3) - 5; B[:, :, t] = mean(@view(A[:, :, t - 6:t + 5]); dims = 3)[:, :, 1]; end; B)

# ---- south polar stereographic map, drawn by hand: 0° at the top, east clockwise, edge at 30° S ----
r_of(φ) = tand((90 + φ) / 2) / tand((90 - 30) / 2)            # 1 at 30° S, 0 at the pole
xy(λ, φ) = (r_of(φ) * sind(λ), r_of(φ) * cosd(λ))
function polarmap!(ax, F, rows, title; crange = (0, 0.2), cmap = :inferno, highclip = :lightyellow)
    lon = Float64.(c["lon"][:, rows]); lat = Float64.(c["lat"][:, rows])
    lon = vcat(lon, lon[1:1, :]); lat = vcat(lat, lat[1:1, :]); F = vcat(F, F[1:1, :])   # close the circle
    X = r_of.(lat) .* sind.(lon); Y = r_of.(lat) .* cosd.(lon)
    keep = vec(any(lat .>= -29.0; dims = 1)) .== false        # rows south of 29° S (fills to the 30° S edge)
    poly!(ax, Circle(Point2f(0, 0), 1f0); color = :gray55)    # land colour underneath
    surface!(ax, X[:, keep], Y[:, keep], zeros(size(X[:, keep])); color = F[:, keep], shading = NoShading,
             colormap = cmap, colorrange = crange, highclip = highclip, nan_color = :transparent)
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


datafile = eddy_sfx(joinpath(G, "figures", "ensemble", "hogg2022_fig6_levels_modelvel_data.jld2"))
firstfile = first(sort(readdir(joinpath(G, "outputs", "_hogg_vel", MEMBERS[1]); join = true)))
levels = jldopen(fh -> sort(replace.(filter(k -> startswith(k, "u_"), collect(keys(fh))), "u_" => "")), firstfile)
maps = Dict{String, Any}(); rows = Int[]
if get(ENV, "REPLOT", "false") == "true"
    maps, rows, levels = load(datafile, "maps", "rows", "levels")
else
    for l in levels
        if AGREED
            E = Dict{String, Array{Float32, 3}}(); S = Dict{String, Vector{Int}}()
            for m in MEMBERS; E[m], S[m], r = eke5(m, l); global rows = r; GC.gc(); end
            common = sort(intersect(values(S)...))
            all(diff(common) .== 1) || @warn "$l: the members' common 5-day records have gaps" extrema(diff(common))
            X = cat((rolling73(E[m][:, :, [findfirst(==(q), S[m]) for q in common]]) for m in MEMBERS)...; dims = 4); empty!(E); GC.gc()
            println("$l: $(length(common)) common 5-day records, $(size(X, 3)) rolling 365-day means")
        else
        E = Dict{String, Array{Float32, 3}}()
        for m in MEMBERS; Em, r = monthly_eke("vel", m; level = l); E[m] = Em; global rows = r; GC.gc(); end
        em = mean(E[m] for m in MEMBERS)
        clim = [nanmean3(em[:, :, [month(d) == mo for d in months]]) for mo in 1:12]
        for m in MEMBERS, (t, d) in enumerate(months); E[m][:, :, t] .-= clim[month(d)]; end
        X = cat((rolling12(E[m]) for m in MEMBERS)...; dims = 4); empty!(E); GC.gc()
        ts = [t for t in 1:nm if all(q -> any(isfinite, @view X[:, :, t, q]), 1:N)]
        X = X[:, :, ts, :]
        end
        ε2 = dropdims(mean(var(X; dims = 4); dims = 3); dims = (3, 4))
        σ2 = dropdims(var(dropdims(mean(X; dims = 4); dims = 4); dims = 3); dims = 3)       # ddof = 1
        AGREED || (σ2 = max.(σ2 .- ε2 ./ N, 0))                                             # no ε²/N correction in the agreed method
        X = nothing; GC.gc()
        lat = c["lat"][:, rows]; lon = c["lon"][:, rows]
        a = floor.(Int, mod.(lon .+ 180, 360) ./ 4) .+ 1; b = floor.(Int, (lat .+ 90) ./ 4) .+ 1
        function boxed(F)
            S = zeros(90, 45); C = zeros(Int, 90, 45)
            for j in axes(F, 2), i in axes(F, 1); isfinite(F[i, j]) && (S[a[i, j], b[i, j]] += F[i, j]; C[a[i, j], b[i, j]] += 1); end
            B = ifelse.(C .> 0, S ./ max.(C, 1), NaN)
            return Float32[isfinite(F[i, j]) ? B[a[i, j], b[i, j]] : NaN for i in axes(F, 1), j in axes(F, 2)]
        end
        maps[l] = (Ri4 = boxed(ε2 ./ (ε2 .+ σ2)), σF4 = boxed(sqrt.(σ2)), σI4 = boxed(sqrt.(ε2)))
        band = -60 .<= lat .<= -40
        @printf("%s: 40–60° S median R_i %.2f; mean σ_forced %.5f, mean √ε² %.5f m²/s²\n", l,
                median(filter(isfinite, maps[l].Ri4[band])), mean(filter(isfinite, maps[l].σF4[band])), mean(filter(isfinite, maps[l].σI4[band])))
    end
    jldsave(datafile; maps, rows, levels)
end

σmap = :matter; σtop = Makie.to_colormap(:matter)[end]
nicetop(x) = (p = 10.0^floor(log10(x)); m = x / p; (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p)
nl = length(levels)
fig = Figure(size = (1800, 700 * nl + 150), fontsize = 17)
function draw_level!(fig, k, l)
    r = maps[l]; depth = l == "0000m" ? "surface" : lstrip(l, '0')
    # colour range: Hogg et al.'s 0.01 m²/s² at the surface, scaled down by how much the 40–60° S mean intrinsic
    # amplitude has fallen at this depth, rounded to the nearest of 0.01, 0.005, 0.002, 0.001
    lat = c["lat"][:, rows]; band = -60 .<= lat .<= -40
    bandmean(l) = mean(filter(isfinite, maps[l].σI4[band]))
    ratio = 0.01 * bandmean(l) / bandmean(levels[1])
    top = [0.01, 0.005, 0.002, 0.001][argmin(abs.(log.([0.01, 0.005, 0.002, 0.001]) .- log(ratio)))]
    a1 = Axis(fig[2k - 1, 1]; aspect = DataAspect()); a2 = Axis(fig[2k - 1, 2]; aspect = DataAspect()); a3 = Axis(fig[2k - 1, 3]; aspect = DataAspect())
    polarmap!(a1, r.σF4, rows, "(b) Forced: σ₍E₎, $depth"; crange = (0, top), cmap = σmap, highclip = σtop)
    polarmap!(a2, r.Ri4, rows, "(a) Fraction of intrinsic variance R_i, $depth"; crange = (0.6, 1.0), cmap = :dense, highclip = Makie.to_colormap(:dense)[end])
    polarmap!(a3, r.σI4, rows, "(c) Intrinsic: √ε², $depth"; crange = (0, top), cmap = σmap, highclip = σtop)
    Colorbar(fig[2k, 1]; colormap = σmap, limits = (0, top), vertical = false, label = "m²/s²", width = Relative(0.7))
    Colorbar(fig[2k, 2]; colormap = :dense, limits = (0.6, 1.0), vertical = false, label = "R_i", width = Relative(0.45))
    Colorbar(fig[2k, 3]; colormap = σmap, limits = (0, top), vertical = false, label = "m²/s²", width = Relative(0.7))
end
for (k, l) in enumerate(levels); draw_level!(fig, k, l); end
colsize!(fig.layout, 1, Relative(0.27)); colsize!(fig.layout, 2, Relative(0.46)); colsize!(fig.layout, 3, Relative(0.27))
Label(fig[0, :], "Hogg et al. (2022) Fig. 6 at every saved depth, from the model's own velocities", fontsize = 22)
Label(fig[2nl + 1, :], "EKE from the model's own 5-day velocities at each depth; " * (AGREED ? "eddy part relative to the RYF climatology and drift, then the time mean; centred 365-day rolling mean of 5-day EKE; no ε²/N correction" : "monthly, ensemble-mean seasonal cycle removed, 12-month rolling mean") * "; averaged onto 4° × 4°. $(N) members ($(join(MEMBERS, ", "))), $(Date(FIRST))–$(Date(LAST)). " *
      (AGREED ? "σ²_F = time variance (n − 1) of the ensemble mean; σ²_I = variance across members (n − 1), averaged in time." : "σ²₍E₎ = time variance of the ensemble mean minus ε²/N; ε² = spread across members, averaged in time.") * " Amplitude colour range differs by row (surface 0–0.01 m²/s² as Hogg et al.).",
      fontsize = 13, color = :gray30, tellwidth = false, word_wrap = true)
out = eddy_sfx(joinpath(G, "figures", "ensemble", "hogg2022_fig6_levels_modelvel.png")); save(out, fig; px_per_unit = 0.9); println("saved ", out)
# one figure per depth (for slides)
method = AGREED ? "eddy part: u_m = u − RYF 5-day climatology − RYF linear drift, then minus its time mean; 5-day EKE, centred 365-day (73-record) rolling mean; σ²_F = time variance (n − 1) of the ensemble mean, σ²_I = variance across members (n − 1) averaged in time, no ε²/N correction" :
                  "eddy part: each member's own mean and linear trend removed; monthly, seasonal cycle removed, 12-month rolling mean"
for l in levels
    f1 = Figure(size = (1800, 950), fontsize = 17)
    draw_level!(f1, 1, l)
    colsize!(f1.layout, 1, Relative(0.27)); colsize!(f1.layout, 2, Relative(0.46)); colsize!(f1.layout, 3, Relative(0.27))
    Label(f1[3, :], "EKE from the model's own 5-day velocities at " * (l == "0000m" ? "the surface" : lstrip(l, '0')) * "; " * method * "; 4° × 4° boxes. $(N) members, $(Date(FIRST))–$(Date(LAST)).",
          fontsize = 13, color = :gray30, tellwidth = false, word_wrap = true, width = 1700)
    o = eddy_sfx(joinpath(G, "figures", "ensemble", "hogg2022_fig6_level_$(l)_modelvel.png")); save(o, f1; px_per_unit = 1.0); println("saved ", o)
end
