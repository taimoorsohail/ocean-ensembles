# Can SSH variability stand in for the eddy heat flux at depth? A test of the observational method of Foppert et al.
# (2017, JGR Oceans), who calibrated a relation between the local standard deviation of SSH and the depth-integrated
# cross-front eddy heat flux using moorings, then applied it to satellite altimetry around the Southern Ocean.
# (2026-12-14)
#   "Truth": cross-front eddy heat flux ρ₀c_p (u'T', v'T')·n̂, n̂ = unit vector across the mean SSH contours (up the
#     time-mean SSH gradient, i.e. roughly northward across the fronts), integrated over 0–1000 m from the six saved
#     levels (trapezoid rule). Units W/m (per metre along the front). Eddy parts = departure from each member's own
#     mean, linear trend and seasonal cycle at each point; 5-day means.
#   "SSH estimate": a·σ_SSH + b, where σ_SSH = standard deviation of 5-day SSH (eddy part, same filtering) and a, b are
#     fitted once across 4° boxes from the time-mean, ensemble-mean fields (the calibration step).
#   Test, per 4° box and per calendar year, for each member: correlation of estimate with truth for
#     (1) the time mean across boxes, (2) year-to-year changes, (3) the intrinsic part (member minus ensemble mean);
#   and the intrinsic fraction R_i of truth vs estimate.
# Only boxes where the ocean is deeper than 1000 m everywhere are used.
# Usage (from /data/gpfs/projects/punim2499/taimoor; REPLOT=true redraws from saved data):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/ssh_ehf_test.jl
using JLD2, Statistics, Dates, Printf, CairoMakie, GeoMakie

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const MEMBERS = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
const FIRST = DateTime(get(ENV, "FIRST", "1960-03-01")); const LAST = DateTime(get(ENV, "LAST", "1968-08-31"))
const ρ₀cₚ = 1026.0 * 3991.87; const N = length(MEMBERS); const Rearth = 6.371e6
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
date_of(t) = DateTime(1958, 1, 1) + Second(round(Int, t))
years = [y for y in year(FIRST):year(LAST) if Date(y, 1, 1) >= Date(FIRST) && Date(y, 12, 31) <= Date(LAST)]   # whole years only
ny_ = length(years)

firstfile = first(sort(readdir(joinpath(G, "outputs", "_hogg_vel", MEMBERS[1]); join = true)))
rows, levels = jldopen(fh -> (fh["rows"], sort(replace.(filter(k -> startswith(k, "u_"), collect(keys(fh))), "u_" => ""))), firstfile)
zs = [parse(Float64, replace(l, "m" => "")) for l in levels]
wz = [k == 1 ? (zs[2] - zs[1]) / 2 : k == length(zs) ? (zs[k] - zs[k - 1]) / 2 : (zs[k + 1] - zs[k - 1]) / 2 for k in eachindex(zs)]   # trapezoid weights (m)
lat = c["lat"][:, rows]; lon = c["lon"][:, rows]; nx, nyr = size(lat)
deep = c["bottom"][:, rows] .< -1020
ba = floor.(Int, mod.(lon .+ 180, 360) ./ 4) .+ 1; bb = floor.(Int, (lat .+ 90) ./ 4) .+ 1
# boxes used: every point in the box is deeper than 1000 m
boxok = trues(90, 45); boxn = zeros(Int, 90, 45)
for j in 1:nyr, i in 1:nx
    boxn[ba[i, j], bb[i, j]] += 1; deep[i, j] || (boxok[ba[i, j], bb[i, j]] = false)
end
boxok .&= boxn .> 0

function stack(dir, names, r)                                 # all 5-day records of some fields, rows r
    found = Dict{Int, Any}()
    for f in sort(readdir(dir; join = true))
        jldopen(f) do fh
            isempty(fh["times"]) && return
            haskey(fh, names[1]) || return
            arrays = [fh[n] for n in names]; gm = haskey(fh, "gmean") ? fh["gmean"] : nothing
            for (k, t) in enumerate(fh["times"])
                FIRST <= date_of(t) <= LAST || continue
                found[round(Int, t / (5 * 86400))] = (t, [gm === nothing ? A[:, r, k] : A[:, r, k] .- Float32(gm[k]) for A in arrays])
            end
        end
    end
    slots = sort(collect(keys(found)))
    return slots, [found[s][1] for s in slots], [cat((found[s][2][q] for s in slots)...; dims = 3) for q in eachindex(names)]
end
function eddy!(A, slots)                                      # minus mean, linear trend and seasonal cycle
    τ = Float32.(slots .- mean(slots)); τ ./= sqrt(sum(τ .^ 2))
    groups = [findall(==(mo), [month(date_of((s + 0.5) * 5 * 86400)) for s in slots]) for mo in 1:12]
    Threads.@threads for j in axes(A, 2)
        for i in axes(A, 1)
            x = @view A[i, j, :]; x .-= mean(x); x .-= sum(x .* τ) .* τ
            for g in groups; isempty(g) || (x[g] .-= mean(x[g])); end
        end
    end
end
yearof(t) = findfirst(==(year(date_of(t))), years)
function toboxes(F)                                           # 90 × 45 box means of a point field (only good boxes)
    S = zeros(90, 45); C = zeros(Int, 90, 45)
    for j in 1:nyr, i in 1:nx
        a, b = ba[i, j], bb[i, j]; (boxok[a, b] && isfinite(F[i, j])) || continue
        S[a, b] += F[i, j]; C[a, b] += 1
    end
    return ifelse.(C .> 0, S ./ max.(C, 1), NaN)
end

datafile = joinpath(G, "figures", "ensemble", "ssh_ehf_test_data.jld2")
if get(ENV, "REPLOT", "false") == "true"
    H, S = load(datafile, "H", "S")
else
    H = Dict{String, Array{Float64, 3}}(); S = Dict{String, Array{Float64, 3}}()   # box × box × year
    sshdir(m) = joinpath(G, "outputs", "_hogg_ssh", m)
    sshrows = load(first(sort(readdir(sshdir(MEMBERS[1]); join = true))), "rows")
    rsel = [findfirst(==(r), sshrows) for r in rows]          # SSH rows matching the velocity rows
    for m in MEMBERS
        # SSH: time-mean (for the front direction) and yearly standard deviation of the eddy part
        slots, times, (η,) = stack(sshdir(m), ["ssh"], rsel)
        ηbar = dropdims(mean(η; dims = 3); dims = 3)
        eddy!(η, slots)
        σy = zeros(nx, nyr, ny_)
        for (iy, y) in enumerate(years)
            ks = findall(t -> year(date_of(t)) == y, times)
            Threads.@threads for j in 1:nyr
                for i in 1:nx; σy[i, j, iy] = std(@view η[i, j, ks]); end
            end
        end
        η = nothing; GC.gc()
        # unit vector up the mean SSH gradient (across the fronts)
        nxv = zeros(nx, nyr); nyv = zeros(nx, nyr); φ = deg2rad.(lat); dλ = 2π / nx
        for j in 2:nyr - 1, i in 1:nx
            gx = (ηbar[mod1(i + 1, nx), j] - ηbar[mod1(i - 1, nx), j]) / (2 * Rearth * cos(φ[i, j]) * dλ)
            gy = (ηbar[i, j + 1] - ηbar[i, j - 1]) / (Rearth * (φ[i, j + 1] - φ[i, j - 1]))
            g = hypot(gx, gy); g > 0 && (nxv[i, j] = gx / g; nyv[i, j] = gy / g)
        end
        # cross-front eddy heat flux, integrated over 0–1000 m, yearly
        Hy = zeros(nx, nyr, ny_)
        for (k, l) in enumerate(levels)
            slots2, times2, (U, V, T) = stack(joinpath(G, "outputs", "_hogg_vel", m), ["u_$l", "v_$l", "T_$l"], 1:length(rows))
            eddy!(U, slots2); eddy!(V, slots2); eddy!(T, slots2)
            iys = yearof.(times2)
            for iy in 1:ny_
                ks = findall(==(iy), iys)
                Threads.@threads for j in 1:nyr
                    for i in 1:nx
                        s = 0.0
                        for q in ks; s += (U[i, j, q] * nxv[i, j] + V[i, j, q] * nyv[i, j]) * T[i, j, q]; end
                        Hy[i, j, iy] += ρ₀cₚ * wz[k] * s / length(ks)
                    end
                end
            end
            U = V = T = nothing; GC.gc()
        end
        H[m] = cat((toboxes(Hy[:, :, iy]) for iy in 1:ny_)...; dims = 3)
        S[m] = cat((toboxes(σy[:, :, iy]) for iy in 1:ny_)...; dims = 3)
        println("$m done")
    end
    jldsave(datafile; H, S, years)
end

# ---- calibration from the time-mean, ensemble-mean fields (as observers do with long mooring records) ----
Hm = dropdims(mean(mean(H[m] for m in MEMBERS); dims = 3); dims = 3); Sm = dropdims(mean(mean(S[m] for m in MEMBERS); dims = 3); dims = 3)
acc = [boxok[a, b] && -65 <= -90 + 4(b - 1) + 2 <= -40 for a in 1:90, b in 1:45]          # Southern Ocean boxes, 65–40° S
x = Sm[acc]; y = Hm[acc]; ok = isfinite.(x) .& isfinite.(y); x = x[ok]; y = y[ok]
slope = cov(x, y) / var(x); icpt = mean(y) - slope * mean(x)
@printf("calibration (time mean, %d boxes, 65–40° S): H ≈ %.3g · σ_SSH + %.3g W/m;  r = %.2f\n", length(x), slope, icpt, cor(x, y))
P = Dict(m => slope .* S[m] .+ icpt for m in MEMBERS)       # SSH-based estimate, per member, box, year

# ---- tests ----
EMH = mean(H[m] for m in MEMBERS); EMP = mean(P[m] for m in MEMBERS)
function pooled_cor(A, B)                                     # correlation per box over members and years
    R = fill(NaN, 90, 45)
    for b in 1:45, a in 1:90
        acc[a, b] || continue
        xs = Float64[]; ys = Float64[]
        for m in MEMBERS, t in 1:ny_
            p = A[m][a, b, t]; q = B[m][a, b, t]; isfinite(p) && isfinite(q) && (push!(xs, p); push!(ys, q))
        end
        length(xs) > 8 && std(xs) > 0 && std(ys) > 0 && (R[a, b] = cor(xs, ys))
    end
    R
end
anom(D) = Dict(m => D[m] .- mean(D[m]; dims = 3) for m in MEMBERS)          # year-to-year (each member's own mean removed)
intr(D, EM) = Dict(m => D[m] .- EM for m in MEMBERS)                         # intrinsic part
Rall = pooled_cor(anom(P), anom(H)); Rint = pooled_cor(intr(P, EMP), intr(H, EMH))
function Ri(D, EM)
    R = fill(NaN, 90, 45)
    for b in 1:45, a in 1:90
        acc[a, b] || continue
        ε2 = mean(var([D[m][a, b, t] for m in MEMBERS]) for t in 1:ny_)
        σ2 = max(var(EM[a, b, :]) - ε2 / N, 0); R[a, b] = ε2 / (ε2 + σ2)
    end
    R
end
RiH = Ri(H, EMH); RiP = Ri(P, EMP)
# variance of the intrinsic part captured: 1 − var(truth − estimate) / var(truth), pooled per box
function captured(A, B)
    R = fill(NaN, 90, 45)
    for b in 1:45, a in 1:90
        acc[a, b] || continue
        d = [B[m][a, b, t] - A[m][a, b, t] for m in MEMBERS for t in 1:ny_]; v = [B[m][a, b, t] for m in MEMBERS for t in 1:ny_]
        all(isfinite, d) && var(v) > 0 && (R[a, b] = 1 - var(d) / var(v))
    end
    R
end
Cint = captured(intr(P, EMP), intr(H, EMH))
fin(A) = filter(isfinite, A[acc])
@printf("time mean, across boxes: r = %.2f\n", cor(x, y))
@printf("year-to-year, per box: median r = %.2f\n", median(fin(Rall)))
@printf("intrinsic part, per box: median r = %.2f; median variance captured %.0f%% (%.0f%% of boxes capture none)\n",
        median(fin(Rint)), 100 * median(fin(Cint)), 100 * mean(fin(Cint) .<= 0))
@printf("intrinsic fraction R_i: truth median %.2f, SSH estimate median %.2f\n", median(fin(RiH)), median(fin(RiP)))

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

paint(R) = Float32[1 <= bb[i, j] <= 45 ? R[ba[i, j], bb[i, j]] : NaN for i in 1:nx, j in 1:nyr]
fig = Figure(size = (1850, 1350), fontsize = 16)
ax = Axis(fig[1, 1]; title = "(a) Calibration: time mean, 4° boxes 65–40° S", xlabel = "σ_SSH (m)", ylabel = "cross-front eddy heat flux, 0–1000 m (W/m)")
scatter!(ax, x, y; color = (:black, 0.5), markersize = 6)
xx = range(extrema(x)...; length = 10); lines!(ax, xx, slope .* xx .+ icpt; color = :red, linewidth = 2)
for (pos, F, t, cr, cm) in (((1, 2), Rall, "(b) Year-to-year: r(SSH estimate, truth)", (-1, 1), :balance),
                            ((1, 3), Rint, "(c) Intrinsic part: r(SSH estimate, truth)", (-1, 1), :balance),
                            ((2, 1), Cint, "(d) Intrinsic variance captured by the SSH estimate", (-1, 1), :balance),
                            ((2, 2), RiH, "(e) R_i of the true eddy heat flux", (0.6, 1), :dense),
                            ((2, 3), RiP, "(f) R_i of the SSH estimate", (0.6, 1), :dense))
    a = Axis(fig[pos...]; aspect = DataAspect())
    polarmap!(a, paint(F), rows, t; crange = cr, cmap = cm, highclip = Makie.to_colormap(cm)[end], lowclip = Makie.to_colormap(cm)[1])
end
Colorbar(fig[3, 2:3]; colormap = :balance, limits = (-1, 1), vertical = false, width = Relative(0.4), label = "r (b, c) or fraction of variance captured (d)")
Colorbar(fig[3, 1]; colormap = :dense, limits = (0.6, 1), vertical = false, width = Relative(0.7), label = "R_i (e, f)")
Label(fig[0, :], "Can SSH variability stand in for the eddy heat flux at depth? (Foppert et al. 2017-style estimate tested in the ensemble)", fontsize = 20)
Label(fig[4, :], "Truth: cross-front ρ₀c_p(u'T', v'T')·n̂ integrated 0–1000 m (6 levels), yearly means, 4° boxes deeper than 1000 m. SSH estimate: a·σ_SSH + b with a, b fitted to the time-mean ensemble-mean fields (a). " *
      "Year-to-year: each member's own mean removed; intrinsic: member minus ensemble mean. $N members ($(join(MEMBERS, ", "))), whole years $(first(years))–$(last(years)).",
      fontsize = 12, color = :gray30, tellwidth = false, word_wrap = true)
out = joinpath(G, "figures", "ensemble", "ssh_ehf_test.png"); save(out, fig; px_per_unit = 1.0); println("saved ", out)
