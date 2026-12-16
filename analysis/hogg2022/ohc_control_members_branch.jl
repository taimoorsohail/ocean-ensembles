# Global ocean heat content (OHC) of the RYF control over its whole run, with every IAF member drawn branching off
# the control line at the day its seed was taken (2026-12-15).
# OHC = ρ₀ cₚ ∫T dV from the 5-day integrals; shown as the change since the control's first saved record (ZJ).
# Time axis: control model years (365-day years). A member seeded on control day D (seed file name, e.g. day32560 =
# year 89, 17 Mar) and started on the same calendar date in 1958 is placed at  D + (days since its start).
# Sources: Spartan post-processed + raw integrals (control, all members), plus Gadi members (post-processed files
# copied to postprocessed/_gadi_sync and raw files read on Gadi into _gadi_sync/ohc_raw_gadi.jld2).
# Usage: julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/ohc_control_members_branch.jl
using JLD2, CairoMakie, Dates, Printf

const G = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles"
const ρc = 1026.0 * 3991.86795711963; const DAY = 86400.0; const YR = 365DAY

function add_pp!(rec, dir)                       # post-processed integrals files: vectors t, T_integral
    isdir(dir) || return
    for f in filter(f -> startswith(f, "integrals") || startswith(f, "global_integrals"), readdir(dir))
        d = load(joinpath(dir, f)); haskey(d, "T_integral") || continue
        for (τ, x) in zip(d["t"], vec(d["T_integral"])); isfinite(x) && (rec[τ] = x); end
    end
end
function add_raw!(rec, dir)                      # raw integrals_5day files still on disk
    isdir(dir) || return
    for f in filter(f -> startswith(f, "integrals_5day") && endswith(f, ".jld2"), readdir(dir))
        try
            jldopen(joinpath(dir, f)) do fh
                for k in filter(!=("serialized"), keys(fh["timeseries/t"]))
                    x = fh["timeseries/T_integral/$k"][1]; isfinite(x) && (rec[fh["timeseries/t/$k"]] = x)
                end
            end
        catch; @warn "skipped $f (being written?)"; end
    end
end

# control
crec = Dict{Float64, Float64}()
add_pp!(crec, joinpath(G, "postprocessed", "RYF_control", "timeseries")); add_raw!(crec, joinpath(G, "outputs", "RYF_control"))
tc = sort(collect(keys(crec))); Hc = [ρc * crec[τ] for τ in tc]; H0 = Hc[1]
yc = tc ./ YR; Zc = (Hc .- H0) ./ 1e21
@printf("control: %d records, years %.2f–%.2f, ΔOHC %.0f ZJ\n", length(tc), yc[1], yc[end], Zc[end])

# members
graw = load(joinpath(G, "postprocessed", "_gadi_sync", "ohc_raw_gadi.jld2"), "out")
members = Dict{String, Tuple{Vector{Float64}, Vector{Float64}, Int}}()
for n in 1:20
    m = "IAF_m" * lpad(n, 2, '0')
    seedfile = joinpath(G, "outputs", m, "seed.txt"); isfile(seedfile) || continue
    s = basename(strip(read(seedfile, String)))
    mt = match(r"_y\d+_(\d\d)(\d\d)_day(\d+)_", s); mt === nothing && (println("no seed info for $m: $s"); continue)
    mo, dd, D = parse.(Int, mt.captures)
    d0 = Dates.value(Date(1958, mo, dd) - Date(1958, 1, 1))          # member start, days since 1958-01-01
    rec = Dict{Float64, Float64}()
    add_pp!(rec, joinpath(G, "postprocessed", m, "timeseries")); add_raw!(rec, joinpath(G, "outputs", m))
    add_pp!(rec, joinpath(G, "postprocessed", "_gadi_sync", m, "timeseries"))
    haskey(graw, m) && for (τ, x) in zip(graw[m].t, graw[m].T); rec[τ] = x; end
    t = sort(filter(τ -> τ > d0 * DAY + 1, collect(keys(rec))))       # first record (time 0) holds the ECCO start state
    isempty(t) && continue
    x = (D .+ (t ./ DAY .- d0)) ./ 365
    members[m] = (x, [(ρc * rec[τ] - H0) / 1e21 for τ in t], mo)
    @printf("%s: seed day %d (%02d-%02d), %d records to %s\n", m, D, mo, dd, length(t), Date(DateTime(1958) + Second(round(Int, t[end]))))
end

fig = Figure(size = (1500, 1000), fontsize = 17)
spring = Makie.wong_colors()[1]; autumn = Makie.wong_colors()[6]
ax1 = Axis(fig[1, 1]; title = "(a) Whole RYF control run", xlabel = "control model year", ylabel = "OHC change since first record (ZJ)")
ax2 = Axis(fig[2, 1]; title = "(b) Branch points and IAF members", xlabel = "control model year (members: 1958 start mapped onto the seed day)", ylabel = "OHC change (ZJ)")
for ax in (ax1, ax2)
    for (m, (x, z, mo)) in sort(collect(members))
        lines!(ax, x, z; color = (:gray50, 0.7), linewidth = 0.8)
    end
    lines!(ax, yc, Zc; color = :black, linewidth = 2.5, label = "RYF control")
end
lines!(ax2, [NaN], [NaN]; color = :gray50, linewidth = 0.8, label = "IAF members ($(length(members)))")
xmax = maximum(maximum(v[1]) for v in values(members)); xlims!(ax2, 88.6, max(xmax, yc[end]) + 0.2)
sel = (yc .>= 88.6); zz = vcat(Zc[sel], (v[2] for v in values(members))...); ylims!(ax2, minimum(zz) - 5, maximum(zz) + 5)
vspan!(ax1, 88.6, max(xmax, yc[end]) + 0.2; color = (:gray, 0.15))
axislegend(ax1; position = :lt); axislegend(ax2; position = :rt)
Label(fig[0, :], "Global ocean heat content: RYF control and the $(length(members)) IAF members branching from it", fontsize = 21, tellwidth = false)
Label(fig[3, :], "OHC = ρ₀ c_p ∫T dV (ρ₀ = 1026 kg/m³), 5-day records, relative to the control's first saved record (year $(round(yc[1]; digits = 1)); years 0–1 are only on Mediaflux). " *
      "Members follow real-calendar forcing (JRA55-do from 1958); their 1958 start date is placed on the control day the seed was taken.",
      fontsize = 12, color = :gray30, tellwidth = false, word_wrap = true, width = 1350)
out = joinpath(G, "figures", "ensemble", "ohc_control_members_branch.png"); save(out, fig; px_per_unit = 1.2); println("saved ", out)
