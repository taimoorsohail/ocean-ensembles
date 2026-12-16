# How closely does eddy heat flux follow eddy kinetic energy (EKE) at each depth? (2026-12-15)
# Agreed eddy method for u, v and T: subtract the RYF control's 5-day climatology and linear drift, then each
# member's own time mean (ryf_clim.jl). Then 5-day EKE E = ½(u'² + v'²) and southward eddy heat flux S = −ρ₀c_p v'T'
# (minus sign so that more southward flux is positive; EKE is always positive).
# Two scales, both from centred 365-day (73-record) rolling means:
#   boxes: 4° × 4° box averages, boxes centred 40–60° S;
#   band:  EKE averaged over 40–60° S, and the southward eddy heat transport ρ₀c_p ∮ −v'T' dx around each latitude
#          circle averaged over 40–60° S (TW per metre of depth). Integrating around the circle cancels most of the
#          eddy flux that just goes round in closed loops and carries no heat across the latitude.
# Intrinsic part = member minus ensemble mean; forced part = ensemble mean minus its time mean.
# For each depth: correlation between EKE and S (intrinsic and forced), regression slope of S on EKE (how much heat
# flux each unit of EKE brings), and the intrinsic share R_i = σ²_I/(σ²_I + σ²_F) of each (n − 1, no ε²/N correction).
# Rolling means overlap, so the record holds only ~7 independent years: treat band correlations as rough.
# Usage (from /data/gpfs/projects/punim2499/taimoor; REPLOT=true redraws from the saved series):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/eke_ehf_depth_correlation.jl
using JLD2, Statistics, Dates, Printf, CairoMakie
include(joinpath(@__DIR__, "ryf_clim.jl"))

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const MEMBERS = split(get(ENV, "MEMBERS", "IAF_m01 IAF_m02 IAF_m11 IAF_m12"))
const FIRST = DateTime(get(ENV, "FIRST", "1960-03-01")); const LAST = DateTime(get(ENV, "LAST", "1968-08-31"))
const ρ₀cₚ = 1026.0 * 3991.87; const Rearth = 6.371e6; const N = length(MEMBERS)
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
date_of(t) = DateTime(1958, 1, 1) + Second(round(Int, t))

firstfile = first(sort(readdir(joinpath(G, "outputs", "_hogg_vel", MEMBERS[1]); join = true)))
rows, levels = jldopen(fh -> (fh["rows"], sort(replace.(filter(k -> startswith(k, "u_"), collect(keys(fh))), "u_" => ""))), firstfile)
lat = c["lat"][:, rows]; lon = c["lon"][:, rows]; nx = size(lat, 1)
dx = Rearth .* cosd.(lat) .* (2π / nx)                         # east–west width of each cell (m)
ba = floor.(Int, mod.(lon .+ 180, 360) ./ 4) .+ 1; bb = floor.(Int, (lat .+ 90) ./ 4) .+ 1
boxids = sort(unique([(ba[i, j], bb[i, j]) for i in axes(lat, 1), j in axes(lat, 2) if -60 <= (bb[i, j] - 1) * 4 - 90 + 2 <= -40]))
boxof = Dict(b => k for (k, b) in enumerate(boxids)); nb = length(boxids)
bandrows = findall(j -> -60 <= lat[1, j] <= -40, axes(lat, 2))

function read_stack(dir, names)
    found = Dict{Int, Any}()
    for f in sort(readdir(dir; join = true))
        jldopen(f) do fh
            isempty(fh["times"]) && return
            arrays = [fh[n] for n in names]
            for (k, t) in enumerate(fh["times"])
                FIRST <= date_of(t) <= LAST && (found[round(Int, t / (5 * 86400))] = [A[:, :, k] for A in arrays])
            end
        end
    end
    slots = sort(collect(keys(found)))
    return slots, [cat((found[s][q] for s in slots)...; dims = 3) for q in eachindex(names)]
end

rolling73(x::AbstractVector) = [mean(@view x[k:k + 72]) for k in 1:length(x) - 72]
rolling73(X::AbstractMatrix) = reduce(hcat, [rolling73(X[b, :]) for b in axes(X, 1)])'   # boxes × windows

# one member, one depth: 5-day box-mean and band series of E and S (rolling means are linear, so box-averaging first is exact)
function member_series(m, l)
    slots, (U, V, T) = read_stack(joinpath(G, "outputs", "_hogg_vel", m), ["u_$l", "v_$l", "T_$l"])
    subtract_ryf_level!([U, V, T], slots, rows, l, m; vars = ("u", "v", "T"))
    ocean = c["bottom"][:, rows] .< -(parse(Float64, replace(l, "m" => "")) + 20)
    nt = length(slots); Eb = zeros(nb, nt); Sb = zeros(nb, nt); nbx = zeros(Int, nb)
    Eband = zeros(nt); Sband = zeros(nt); wsum = 0.0
    pts = Tuple{Int, Int, Int, Bool, Float64, Float64}[]               # (i, j, box, in band, area weight, dx) for ocean points
    for j in axes(lat, 2), i in axes(lat, 1)
        ocean[i, j] || continue
        k = get(boxof, (ba[i, j], bb[i, j]), 0); k > 0 && (nbx[k] += 1)
        inband = j in bandrows; w = cosd(lat[i, j]); inband && (wsum += w)
        (k > 0 || inband) && push!(pts, (i, j, k, inband, w, dx[i, j]))
    end
    Threads.@threads for t in 1:nt                                     # each 5-day record on its own thread
        for (i, j, k, inband, w, d) in pts
            e = 0.5 * (U[i, j, t]^2 + V[i, j, t]^2); s = -ρ₀cₚ * V[i, j, t] * T[i, j, t]
            k > 0 && (Eb[k, t] += e; Sb[k, t] += s)
            inband && (Eband[t] += w * e; Sband[t] += s * d)
        end
    end
    Eb ./= max.(nbx, 1); Sb ./= max.(nbx, 1)
    keep = nbx .> 0
    return slots, Eb, Sb, keep, Eband ./ wsum, Sband ./ length(bandrows) ./ 1e12
end

datafile = joinpath(G, "figures", "ensemble", "eke_ehf_depth_correlation_data.jld2")
res = Dict{String, Any}()
if get(ENV, "REPLOT", "false") == "true"
    res, levels = load(datafile, "res", "levels")
else
    for l in levels
        out = Dict{String, Any}(); for m in MEMBERS; out[m] = member_series(m, l); GC.gc(); println("  $l $m done"); flush(stdout); end
        common = sort(intersect((out[m][1] for m in MEMBERS)...))
        idx(m) = [findfirst(==(q), out[m][1]) for q in common]
        keep = reduce(.&, (out[m][4] for m in MEMBERS))
        Eb = cat((rolling73(out[m][2][keep, idx(m)]) for m in MEMBERS)...; dims = 3)   # boxes × windows × members
        Sb = cat((rolling73(out[m][3][keep, idx(m)]) for m in MEMBERS)...; dims = 3)
        Ed = reduce(hcat, (rolling73(out[m][5][idx(m)]) for m in MEMBERS))              # windows × members
        Sd = reduce(hcat, (rolling73(out[m][6][idx(m)]) for m in MEMBERS))
        res[l] = (Eb = Eb, Sb = Sb, Ed = Ed, Sd = Sd, Smean = mean(Sd))
        println("$l: $(size(Eb, 1)) boxes, $(size(Eb, 2)) rolling 365-day means")
    end
    jldsave(datafile; res, levels)
end

# ---- statistics per depth ----
intr(X; d) = X .- mean(X; dims = d)                                  # member minus ensemble mean
forc(X; d, t) = (em = mean(X; dims = d); em .- mean(em; dims = t))   # ensemble mean minus its time mean
slope(x, y) = sum((x .- mean(x)) .* (y .- mean(y))) / sum((x .- mean(x)) .^ 2)
function Ri(X; d, t)
    σI2 = mean(var(X; dims = d)); σF2 = mean(var(mean(X; dims = d); dims = t))
    return σI2 / (σI2 + σF2)
end
depth(l) = parse(Float64, replace(l, "m" => ""))
stats = Dict{String, Any}()
for l in levels
    r = res[l]
    xI = vec(intr(r.Eb; d = 3)); yI = vec(intr(r.Sb; d = 3))
    xF = vec(forc(r.Eb; d = 3, t = 2)); yF = vec(forc(r.Sb; d = 3, t = 2))
    perbox = [cor(vec(intr(r.Eb; d = 3)[b, :, :]), vec(intr(r.Sb; d = 3)[b, :, :])) for b in axes(r.Eb, 1)]
    bxI = vec(intr(r.Ed; d = 2)); byI = vec(intr(r.Sd; d = 2))
    bxF = vec(forc(r.Ed; d = 2, t = 1)); byF = vec(forc(r.Sd; d = 2, t = 1))
    stats[l] = (rI = cor(xI, yI), rF = cor(xF, yF), rbox = median(filter(isfinite, perbox)), sI = slope(xI, yI), sF = slope(xF, yF),
                brI = cor(bxI, byI), brF = cor(bxF, byF), bsI = slope(bxI, byI), bsF = slope(bxF, byF),
                RiE = median([Ri(r.Eb[b, :, :]; d = 2, t = 1) for b in axes(r.Eb, 1)]), RiS = median([Ri(r.Sb[b, :, :]; d = 2, t = 1) for b in axes(r.Sb, 1)]),
                bRiE = Ri(r.Ed; d = 2, t = 1), bRiS = Ri(r.Sd; d = 2, t = 1), xI = xI, yI = yI)
    s = stats[l]
    @printf("%s: boxes r_I %.2f (median per box %.2f) r_F %.2f slope_I %.0f W/m² per m²/s² | band r_I %.2f r_F %.2f | R_i EKE %.2f S %.2f (band %.2f, %.2f) | mean band EHT %.3f TW/m\n",
            l, s.rI, s.rbox, s.rF, s.sI, s.brI, s.brF, s.RiE, s.RiS, s.bRiE, s.bRiS, res[l].Smean)
end

# ---- figure ----
nl = length(levels); dname(l) = l == "0000m" ? "surface" : lstrip(l, '0')
cols = cgrad(:viridis, nl; categorical = true)
fig = Figure(size = (1700, 1050), fontsize = 15)
Label(fig[0, 1:nl], "Does the eddy heat flux follow eddy kinetic energy at each depth? (365-day means, intrinsic = member minus ensemble mean)", fontsize = 20)
for (k, l) in enumerate(levels)
    s = stats[l]; ax = Axis(fig[1, k]; title = "(a$k) $(dname(l)): r = $(@sprintf("%.2f", s.rI))", xlabel = "intrinsic EKE (m²/s²)",
                            ylabel = k == 1 ? "intrinsic southward\neddy heat flux (W/m²)" : "")
    n = length(s.xI); pick = n > 20000 ? round.(Int, range(1, n; length = 20000)) : 1:n
    scatter!(ax, s.xI[pick], s.yI[pick]; color = (cols[k], 0.15), markersize = 3)
    xs = collect(extrema(s.xI)); lines!(ax, xs, mean(s.yI) .+ s.sI .* (xs .- mean(s.xI)); color = :black, linewidth = 1.5)
end
z = depth.(levels)
ax1 = Axis(fig[2, 1:2]; title = "(b) Correlation of EKE with southward eddy heat flux", xlabel = "correlation", ylabel = "depth (m)", yreversed = true)
lines!(ax1, [stats[l].rI for l in levels], z; color = :black, linewidth = 2.5, label = "4° boxes, intrinsic")
lines!(ax1, [stats[l].rF for l in levels], z; color = :black, linewidth = 2.5, linestyle = :dash, label = "4° boxes, forced")
lines!(ax1, [stats[l].brI for l in levels], z; color = :orangered, linewidth = 2.5, label = "40–60° S band, intrinsic")
lines!(ax1, [stats[l].brF for l in levels], z; color = :orangered, linewidth = 2.5, linestyle = :dash, label = "40–60° S band, forced")
vlines!(ax1, [0]; color = :gray60); xlims!(ax1, -1, 1); axislegend(ax1; position = :lb, framevisible = false, labelsize = 12)
ax2 = Axis(fig[2, 3:4]; title = "(c) Heat flux per unit EKE (regression slope, 4° boxes)", xlabel = "W/m² per m²/s²", ylabel = "depth (m)", yreversed = true)
lines!(ax2, [stats[l].sI for l in levels], z; color = :black, linewidth = 2.5, label = "intrinsic")
lines!(ax2, [stats[l].sF for l in levels], z; color = :black, linewidth = 2.5, linestyle = :dash, label = "forced")
vlines!(ax2, [0]; color = :gray60); axislegend(ax2; position = :rb, framevisible = false)
ax3 = Axis(fig[2, 5:6]; title = "(d) Intrinsic share of variance R_i", xlabel = "R_i", ylabel = "depth (m)", yreversed = true)
lines!(ax3, [stats[l].RiE for l in levels], z; color = :royalblue, linewidth = 2.5, label = "EKE, 4° boxes (median)")
lines!(ax3, [stats[l].RiS for l in levels], z; color = :firebrick, linewidth = 2.5, label = "heat flux, 4° boxes (median)")
lines!(ax3, [stats[l].bRiE for l in levels], z; color = :royalblue, linewidth = 2.5, linestyle = :dash, label = "EKE, 40–60° S band")
lines!(ax3, [stats[l].bRiS for l in levels], z; color = :firebrick, linewidth = 2.5, linestyle = :dash, label = "heat transport, 40–60° S band")
xlims!(ax3, 0, 1); axislegend(ax3; position = :lb, framevisible = false, labelsize = 12)
Label(fig[3, 1:nl], "u', v', T' = departures from each member's time mean after removing the RYF control's 5-day climatology and linear drift. EKE = ½(u'²+v'²); southward eddy heat flux = −ρ₀c_p v'T'. " *
      "Centred 365-day rolling means of 5-day values. Boxes: 4° × 4° box means centred 40–60° S. Band: EKE averaged over 40–60° S and heat transport around each latitude circle averaged over 40–60° S. " *
      "Intrinsic = member minus ensemble mean; forced = ensemble mean minus its time mean. $N members ($(join(MEMBERS, ", "))), $(Date(FIRST))–$(Date(LAST)); rolling means overlap, so only ~7 independent years.",
      fontsize = 12, color = :gray30, tellwidth = false, word_wrap = true)
out = joinpath(G, "figures", "ensemble", "eke_ehf_depth_correlation.png"); save(out, fig; px_per_unit = 1.2); println("saved ", out)
