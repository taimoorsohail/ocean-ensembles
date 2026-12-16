# Streamwise test of the SSH-based eddy heat flux estimate of Foppert et al. (2017, JGR Oceans) in the ensemble
# (2026-12-15). Their abstract: SSH standard deviation H* is "a proxy for depth-integrated, downgradient, time-mean
# EHF", integrated "along circumpolar streamlines, defined by mean SSH contours", and applied in time "using H* from
# overlapping 4 year subsets". Here:
#   Truth: cross-stream eddy heat flux ρ₀c_p (u'T', v'T')·n̂ (n̂ up the ensemble-mean SSH gradient), integrated over
#     0–1000 m (six saved levels), yearly, then integrated along bands of mean-SSH contours — circumpolar contours
#     through Drake Passage — whole and in 30° sectors. Integrating along contours cancels most of the rotational
#     (closed-loop) part of the eddy flux, which swamps it at single points.
#   SSH estimate: local a·H* + b integrated the same way; a, b fitted to the time-mean, ensemble-mean totals.
#   Tests at three scales (band × sector, circumpolar band, ACC mean) for yearly and 4-year running means: year-to-
#   year correlation, intrinsic (member minus ensemble mean) correlation and variance captured, and R_i of each.
# Stage 1 saves point fields to outputs/_hogg_derived/ssh_ehf_pointfields.jld2, so later runs start at stage 2.
# Limits: 0–1000 m (not full depth), 4 members, 1961–1967, exact form of their fit unchecked (full text not accessible).
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/ssh_ehf_streamwise.jl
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


# ---- stage 1: per member, per calendar year, point fields of the true flux and of H* (saved, so the reductions
#      below can be redone quickly). The cross-front direction comes from the ensemble-mean time-mean SSH. ----
pointfile = joinpath(G, "outputs", "_hogg_derived", "ssh_ehf_pointfields.jld2"); mkpath(dirname(pointfile))
sshdir(m) = joinpath(G, "outputs", "_hogg_ssh", m)
sshrows = load(first(sort(readdir(sshdir(MEMBERS[1]); join = true))), "rows")
rsel = [findfirst(==(r), sshrows) for r in rows]
if !isfile(pointfile)
    ηbars = Dict{String, Matrix{Float64}}(); σys = Dict{String, Array{Float32, 3}}(); Hys = Dict{String, Array{Float32, 3}}()
    for m in MEMBERS
        slots, times, (η,) = stack(sshdir(m), ["ssh"], rsel)
        ηbars[m] = dropdims(mean(η; dims = 3); dims = 3)
        eddy!(η, slots)
        σy = zeros(Float32, nx, nyr, ny_)
        for (iy, y) in enumerate(years)
            ks = findall(t -> year(date_of(t)) == y, times)
            Threads.@threads for j in 1:nyr
                for i in 1:nx; σy[i, j, iy] = std(@view η[i, j, ks]); end
            end
        end
        σys[m] = σy; η = nothing; GC.gc()
    end
    ηbar = mean(ηbars[m] for m in MEMBERS)
    nxv = zeros(nx, nyr); nyv = zeros(nx, nyr); gmag = zeros(nx, nyr); φ = deg2rad.(lat); dλ = 2π / nx
    for j in 2:nyr - 1, i in 1:nx
        gx = (ηbar[mod1(i + 1, nx), j] - ηbar[mod1(i - 1, nx), j]) / (2 * Rearth * cos(φ[i, j]) * dλ)
        gy = (ηbar[i, j + 1] - ηbar[i, j - 1]) / (Rearth * (φ[i, j + 1] - φ[i, j - 1]))
        g = hypot(gx, gy); gmag[i, j] = g; g > 0 && (nxv[i, j] = gx / g; nyv[i, j] = gy / g)
    end
    for m in MEMBERS
        Hy = zeros(Float32, nx, nyr, ny_)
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
                        Hy[i, j, iy] += Float32(ρ₀cₚ * wz[k] * s / length(ks))
                    end
                end
            end
            U = V = T = nothing; GC.gc()
        end
        Hys[m] = Hy; println("$m point fields done")
    end
    jldsave(pointfile; ηbar, gmag, σys, Hys, years)
end
ηbar, gmag, σys, Hys = load(pointfile, "ηbar", "gmag", "σys", "Hys")

# ---- stage 2: integrate along mean-SSH contours (streamlines), circumpolar and in 30° sectors ----
# Flux across the band of contours between η and η + Δη:  Σ F_n · A · |∇η̄| / Δη  (W; area × gradient / Δη = length).
# Circumpolar contours = the SSH range that passes through Drake Passage (65° W, 62–55° S).
area = Float64.(c["area"][:, rows])
idp = argmin(abs.(mod.(lon[:, 1] .+ 180, 360) .- 180 .- (-65)))
dp = [ηbar[idp, j] for j in 1:nyr if -62 <= lat[idp, j] <= -55 && deep[idp, j]]
nb = 12; edges = range(minimum(dp), maximum(dp); length = nb + 1); Δη = step(edges)
band = fill(0, nx, nyr)
for j in 1:nyr, i in 1:nx
    (deep[i, j] && -70 <= lat[i, j] <= -30 && isfinite(ηbar[i, j])) || continue
    k = searchsortedlast(edges, ηbar[i, j]); 1 <= k <= nb && (band[i, j] = k)
end
sector = floor.(Int, mod.(lon .+ 180, 360) ./ 30) .+ 1                  # 12 sectors of 30°
wgt = area .* gmag ./ Δη
function integrate(F)                                                    # band × sector totals (W)
    out = zeros(nb, 12)
    for j in 1:nyr, i in 1:nx
        k = band[i, j]; k == 0 && continue
        isfinite(F[i, j]) && (out[k, sector[i, j]] += F[i, j] * wgt[i, j])
    end
    out
end
T = Dict(m => cat((integrate(Hys[m][:, :, iy]) for iy in 1:ny_)...; dims = 3) for m in MEMBERS)   # truth, nb × 12 × years
Q = Dict(m => cat((integrate(σys[m][:, :, iy]) for iy in 1:ny_)...; dims = 3) for m in MEMBERS)   # ∫ H* along the band

# ---- stage 3: calibration and tests ----
W = integrate(ones(nx, nyr))                                             # ∫ 1 along each band × sector (for the intercept)
Tm = mean(dropdims(mean(T[m]; dims = 3); dims = 3) for m in MEMBERS); Qm = mean(dropdims(mean(Q[m]; dims = 3); dims = 3) for m in MEMBERS)
ok = (W .> 0) .& isfinite.(Tm)
Xc = hcat(Qm[ok], W[ok]); coef = Xc \ Tm[ok]; a, b = coef
P = Dict(m => a .* Q[m] .+ b .* W for m in MEMBERS)                      # SSH-based estimate (Foppert-style, local a·H* + b, integrated)
pred = a .* Qm .+ b .* W
@printf("calibration on time-mean, ensemble-mean band × sector totals (%d cells): local EHF ≈ %.3g · H* + %.3g W/m²-per-band; r = %.2f\n",
        count(ok), a, b, cor(pred[ok], Tm[ok]))
bandtot(D) = Dict(m => dropdims(sum(D[m]; dims = 2); dims = 2) for m in MEMBERS)     # circumpolar, per band: nb × years
accmean(D) = Dict(m => reshape(mean(dropdims(sum(D[m]; dims = 2); dims = 2); dims = 1), 1, :) for m in MEMBERS)  # mean over bands: 1 × years
cells(D) = Dict(m => reshape(D[m], :, size(D[m], 3)) for m in MEMBERS)              # band × sector cells: 144 × years
run4(D) = Dict(m => hcat((mean(D[m][:, t:t + 3]; dims = 2) for t in 1:size(D[m], 2) - 3)...) for m in MEMBERS)  # 4-year running means
@printf("circumpolar mean cross-stream eddy heat flux, 0–1000 m: truth %.2f PW, SSH estimate %.2f PW (Foppert et al., full depth: about 1 PW entering the ACC)\n",
        mean(mean(accmean(T)[m]) for m in MEMBERS) / 1e15, mean(mean(accmean(P)[m]) for m in MEMBERS) / 1e15)

function metrics(Td, Pd)                                                 # Td, Pd: member => units × times
    nu, nt = size(Td[MEMBERS[1]])
    EMT = mean(Td[m] for m in MEMBERS); EMP = mean(Pd[m] for m in MEMBERS)
    r_yy = Float64[]; r_in = Float64[]; cap = Float64[]; riT = Float64[]; riP = Float64[]
    for u in 1:nu
        x = [Pd[m][u, t] - mean(Pd[m][u, :]) for m in MEMBERS for t in 1:nt]; y = [Td[m][u, t] - mean(Td[m][u, :]) for m in MEMBERS for t in 1:nt]
        xi = [Pd[m][u, t] - EMP[u, t] for m in MEMBERS for t in 1:nt]; yi = [Td[m][u, t] - EMT[u, t] for m in MEMBERS for t in 1:nt]
        (std(x) > 0 && std(y) > 0 && std(xi) > 0 && std(yi) > 0) || continue
        push!(r_yy, cor(x, y)); push!(r_in, cor(xi, yi)); push!(cap, 1 - var(yi .- xi) / var(yi))
        for (D, EM, out) in ((Td, EMT, riT), (Pd, EMP, riP))
            ε2 = mean(var([D[m][u, t] for m in MEMBERS]) for t in 1:nt); σ2 = max(var(EM[u, :]) - ε2 / N, 0); push!(out, ε2 / (ε2 + σ2))
        end
    end
    (; r_yy = median(r_yy), r_in = median(r_in), cap = median(cap), riT = median(riT), riP = median(riP), n = length(r_yy))
end
results = []
for (scale, f) in (("band × 30° sector", cells), ("circumpolar band", bandtot), ("ACC mean (all bands)", accmean)),
    (win, g) in (("yearly", identity), ("4-year running", run4))
    Td = g(f(T)); Pd = g(f(P)); r = metrics(Td, Pd); push!(results, (scale, win, r))
    @printf("%-22s %-15s n=%3d  year-to-year r %.2f | intrinsic r %.2f, variance captured %4.0f%% | R_i truth %.2f, SSH estimate %.2f\n",
            scale, win, r.n, r.r_yy, r.r_in, 100 * r.cap, r.riT, r.riP)
end
jldsave(joinpath(G, "figures", "ensemble", "ssh_ehf_streamwise_data.jld2"); T, P, a, b, edges, results)

# ---- figure ----
fig = Figure(size = (1700, 1050), fontsize = 16)
ax1 = Axis(fig[1, 1]; title = "(a) Calibration: time-mean, ensemble-mean totals", xlabel = "SSH estimate (PW)", ylabel = "true eddy heat flux, 0–1000 m (PW)")
scatter!(ax1, pred[ok] ./ 1e15, Tm[ok] ./ 1e15; color = (:black, 0.5), markersize = 7, label = "band × 30° sector")
bt = vec(sum(Tm; dims = 2)); bp = vec(sum(pred; dims = 2)); scatter!(ax1, bp ./ 1e15, bt ./ 1e15; color = :red, markersize = 11, label = "circumpolar band")
lines!(ax1, [extrema(vcat(bt, bp) ./ 1e15)...], [extrema(vcat(bt, bp) ./ 1e15)...]; color = :gray60, linestyle = :dash)
axislegend(ax1; position = :rb)
ax2 = Axis(fig[1, 2:3]; title = "(b) ACC-mean cross-stream eddy heat flux, yearly: truth (solid) vs SSH estimate (dashed)", ylabel = "PW", xlabel = "year")
cols = Makie.wong_colors()
for (q, m) in enumerate(MEMBERS)
    lines!(ax2, years, vec(accmean(T)[m]) ./ 1e15; color = cols[q], linewidth = 2, label = m)
    lines!(ax2, years, vec(accmean(P)[m]) ./ 1e15; color = cols[q], linewidth = 2, linestyle = :dash)
end
axislegend(ax2; position = :lb, nbanks = 2)
labels = ["$(r[1])\n$(r[2])" for r in results]; xs = 1:length(results)
ax3 = Axis(fig[2, 1:2]; title = "(c) How well the SSH estimate tracks the truth (median over units)", ylabel = "r or fraction", xticks = (xs, labels), xticklabelrotation = 0)
barplot!(ax3, xs .- 0.27, [r[3].r_yy for r in results]; width = 0.25, color = :gray60, label = "year-to-year r")
barplot!(ax3, xs, [r[3].r_in for r in results]; width = 0.25, color = :steelblue, label = "intrinsic r")
barplot!(ax3, xs .+ 0.27, [max(r[3].cap, -0.5) for r in results]; width = 0.25, color = :orange, label = "intrinsic variance captured")
hlines!(ax3, [0]; color = :black); ylims!(ax3, -0.5, 1); axislegend(ax3; position = :lt)
ax4 = Axis(fig[2, 3]; title = "(d) Intrinsic share R_i", ylabel = "R_i", xticks = (xs, labels), xticklabelsize = 10)
barplot!(ax4, xs .- 0.2, [r[3].riT for r in results]; width = 0.38, color = :purple, label = "truth")
barplot!(ax4, xs .+ 0.2, [r[3].riP for r in results]; width = 0.38, color = :lightblue, label = "SSH estimate")
ylims!(ax4, 0, 1.05); axislegend(ax4; position = :rt)
Label(fig[0, :], "SSH-variance estimate of eddy heat flux (Foppert et al. 2017 style) integrated along mean-SSH contours, tested in the ensemble", fontsize = 20)
Label(fig[3, :], "Truth: cross-stream ρ₀c_p(u'T', v'T')·n̂, 0–1000 m, integrated along $(nb) bands of ensemble-mean SSH contours that pass through Drake Passage (circumpolar), whole and in 30° sectors; points deeper than 1000 m, 70–30° S. " *
      "Estimate: (a·H* + b) integrated the same way, H* = yearly SSH standard deviation (eddy part), a, b fitted to time-mean totals. Intrinsic = member minus ensemble mean. $N members, $(first(years))–$(last(years)).",
      fontsize = 12, color = :gray30, tellwidth = false, word_wrap = true)
out = joinpath(G, "figures", "ensemble", "ssh_ehf_streamwise.png"); save(out, fig; px_per_unit = 1.0); println("saved ", out)
