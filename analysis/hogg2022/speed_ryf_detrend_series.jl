# Time series of area-mean surface speed |u| to check the de-drifting (2026-12-15):
#   RYF control |u| (years 78–87 files = model years ~85–95), its tiled 5-day climatology, a straight line through it
#   (the control's linear drift), each IAF member's |u| on the control timeline, and member |u| minus (climatology +
#   drift). All are area means over ocean south of 28° S (the region the member velocities were extracted for);
#   the control's global mean is computed too, for reference. Velocities at cell centres; ocean area weighted.
# Usage: julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/speed_ryf_detrend_series.jl
using JLD2, CairoMakie, Dates, Statistics, Printf
include(joinpath(@__DIR__, "ryf_clim.jl"))           # slot_of_ryf, slot_of_iaf, member_ryf_day, RYF_DIR, RYF_YEARS
const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const MEMBERS = ["IAF_m01", "IAF_m02", "IAF_m11", "IAF_m12"]
c = load(joinpath(G, "postprocessed", "grid_coords.jld2"))
rows = findall(l -> l <= -28, c["lat"][1, :]); ocean = c["bottom"] .< -0.5
wS = ifelse.(ocean[:, rows], c["area"][:, rows], 0.0); wS ./= sum(wS)
wG = ifelse.(ocean, c["area"], 0.0); wG[:, end] .= 0; wG ./= sum(wG)

# control
tR = Float64[]; sR = Float64[]; gR = Float64[]
for y in vcat(collect(RYF_YEARS), 88)
    jldopen(joinpath(RYF_DIR, "year_" * lpad(y, 4, '0') * ".jld2")) do fh
        for it in keys(fh["t"])
            u = fh["u/$it"]; v = fh["v/$it"]
            uc = 0.5f0 .* (u .+ circshift(u, (-1, 0))); vc = similar(v); vc[:, 1:end-1] .= 0.5f0 .* (v[:, 1:end-1] .+ v[:, 2:end]); vc[:, end] .= 0
            sp = hypot.(uc, vc)
            push!(tR, fh["t/$it"]); push!(sR, sum(sp[:, rows] .* wS)); push!(gR, sum(sp .* wG))
        end
    end
    println("RYF $y")
end
p = sortperm(tR); tR, sR, gR = tR[p], sR[p], gR[p]
clim = zeros(73); n = zeros(Int, 73)
# climatology and trend from the 10 full years only (records before the year-88 file)
cut = jldopen(f -> minimum(f["t/$it"] for it in keys(f["t"])), joinpath(RYF_DIR, "year_0088.jld2"))
use = tR .< cut
for (t, s) in zip(tR[use], sR[use]); k = slot_of_ryf(t); clim[k] += s; n[k] += 1; end; clim ./= n
dR = tR ./ 86400; τbar = mean(dR[use])
resid = [s - clim[slot_of_ryf(t)] for (t, s) in zip(tR, sR)]
b = sum((dR[use] .- τbar) .* resid[use]) / sum((dR[use] .- τbar) .^ 2)
trend(τ) = mean(clim) + b * (τ - τbar)
@printf("control |u| south of 28° S: mean %.4f m/s, drift %+.2e m/s per year (%+.2f%% per decade)\n", mean(sR[use]), b * 365, 100 * b * 3650 / mean(sR[use]))

# members
M = Dict{String, Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}}}()
for m in MEMBERS
    rec = Dict{Float64, Float64}()
    for f in sort(readdir(joinpath(G, "outputs", "_hogg_vel", m); join = true))
        jldopen(f) do fh
            isempty(fh["times"]) && return
            r = fh["rows"]; U = fh["u_0000m"]; V = fh["v_0000m"]; sel = [findfirst(==(q), r) for q in rows]
            for (k, t) in enumerate(fh["times"]); rec[t] = sum(hypot.(U[:, sel, k], V[:, sel, k]) .* wS); end
        end
    end
    t = sort(collect(keys(rec)))[2:end]                  # first record = the start state before the seed is loaded (at rest)
    s = [rec[x] for x in t]; dayof = member_ryf_day(m); τ = dayof.(t)
    anom = [s[k] - clim[slot_of_iaf(t[k])] - b * (τ[k] - τbar) for k in eachindex(t)]
    M[m] = (τ ./ 365, s, anom)
    @printf("%s: %d records, mean |u| %.4f m/s, mean anomaly %+.4f m/s, anomaly trend %+.2e m/s per year\n", m, length(t), mean(s), mean(anom), sum((τ .- mean(τ)) .* (anom .- mean(anom))) / sum((τ .- mean(τ)) .^ 2) * 365)
end

yr(t) = t / 86400 / 365
fig = Figure(size = (1600, 1500), fontsize = 16)
cols = Makie.wong_colors()
ax1 = Axis(fig[1, 1]; title = "(a) Area-mean surface speed south of 28° S", ylabel = "|u| (m/s)")
lines!(ax1, yr.(tR), sR; color = :black, linewidth = 2, label = "RYF control |u|")
τall = range(minimum(dR), maximum(maximum(v[1]) for v in values(M)) * 365; step = 5.0)
lines!(ax1, τall ./ 365, trend.(τall); color = :red, linewidth = 2, linestyle = :dash, label = "RYF linear drift (through the mean)")
for (q, m) in enumerate(MEMBERS); lines!(ax1, M[m][1], M[m][2]; color = (cols[q], 0.8), linewidth = 1.2, label = m); end
Legend(fig[1, 2], ax1; framevisible = false)
ax2 = Axis(fig[2, 1]; title = "(b) RYF tiled climatology of |u| (one normal year, repeated)", ylabel = "|u| (m/s)")
lines!(ax2, τall ./ 365, [clim[slot_of_ryf(τ * 86400)] for τ in τall]; color = :gray30, linewidth = 1.5)
ax3 = Axis(fig[3, 1]; title = "(c) Member |u| minus (RYF climatology + RYF drift)", ylabel = "Δ|u| (m/s)", xlabel = "control model year (members: 1958 start placed on the seed day)")
hlines!(ax3, [0]; color = :gray60)
lines!(ax3, yr.(tR), resid .- b .* (dR .- τbar); color = :black, linewidth = 1.5, label = "RYF control (check: ≈ 0 mean, no trend)")
for (q, m) in enumerate(MEMBERS); lines!(ax3, M[m][1], M[m][3]; color = cols[q], linewidth = 1.2, label = m); end
Legend(fig[3, 2], ax3; framevisible = false)
# (d) 365-day rolling mean of (c): centred mean over 73 five-day records
roll73(x) = [sum(@view x[k - 36:k + 36]) / 73 for k in 37:length(x) - 36]
roll73t(t) = t[37:end - 36]
ax4 = Axis(fig[4, 1]; title = "(d) 365-day rolling mean of (c)", ylabel = "Δ|u| (m/s)", xlabel = "control model year (members: 1958 start placed on the seed day)")
hlines!(ax4, [0]; color = :gray60)
rc = resid .- b .* (dR .- τbar)
lines!(ax4, roll73t(yr.(tR)), roll73(rc); color = :black, linewidth = 2, label = "RYF control")
for (q, m) in enumerate(MEMBERS)
    length(M[m][3]) > 73 || continue
    lines!(ax4, roll73t(M[m][1]), roll73(M[m][3]); color = cols[q], linewidth = 2, label = m)
    @printf("%s: 365-day mean of (c) ranges %.4f to %.4f m/s\n", m, extrema(roll73(M[m][3]))...)
end
Legend(fig[4, 2], ax4; framevisible = false)
linkxaxes!(ax3, ax4)
linkxaxes!(ax1, ax2, ax3)
Label(fig[0, :], "De-drifting the surface speed against the RYF control", fontsize = 20, tellwidth = false)
Label(fig[5, :], @sprintf("5-day records. Climatology: 73 five-day slots averaged over the 10 RYF files year_0078–0087 (model years ~85–95); drift: straight line through the control's departure from that climatology (%+.2e m/s per year). Control global-mean |u| for reference: %.3f m/s (south of 28° S: %.3f m/s). Speed is computed before averaging; this is the scalar check of the method (the EKE uses the vector version u − ū_RYF − drift).", b * 365, mean(gR[use]), mean(sR[use])),
      fontsize = 12, color = :gray30, tellwidth = false, word_wrap = true, width = 1450)
out = joinpath(G, "figures", "ensemble", "speed_ryf_detrend_series.png"); save(out, fig; px_per_unit = 1.2); println("saved ", out)
