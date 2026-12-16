# Leroux et al. (2018, J. Climate) style analysis of the AMOC in our 1/6° ensemble, at every Atlantic latitude (2026-12-14).
# Leroux et al. used a 50-member 1/4° ensemble (OCCIPUT, 1960–2015) and annual means. Their headline: intrinsic
# interannual AMOC variability never exceeds the forced part; σ_I/σ_F reaches ~100% near 35° S and ~60% in northern
# mid-latitudes. Here:
#   (1) Annual means: σ_I(lat) and σ_F(lat), and σ_I/σ_F, for the four leading members (full years 1961–1967) and
#       σ_I(lat) for the 14 members that cover all of 1961.
#   (2) Seasonality: R = σ_I²/σ_F² for 30-day sliding windows (np.std of the 5-day means inside the window), averaged
#       by calendar month over 1960–1968, at every latitude.
# AMOC(lat) = maximum over depth of the Atlantic + Arctic overturning streamfunction, 5-day means (latitude_transports).
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/amoc_leroux_comparison.jl
using JLD2, Statistics, CairoMakie, Printf, Dates

const OUT = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs"
const YEAR = 365 * 86400.0
const DT = 5 * 86400.0
spartan = ["IAF_m$(lpad(i, 2, '0'))" for i in (1, 2, 11, 12)]
gadi = ["IAF_m$(lpad(i, 2, '0'))" for i in (5, 6, 13, 14, 15, 16, 17, 18, 19, 20)]
# COORD=depth (default): maximum over depth of the streamfunction in depth. COORD=sigma2: maximum over density
# classes of the streamfunction in σ₂ (potential density referenced to 2000 dbar), as Leroux et al. use.
const COORD = get(ENV, "COORD", "depth")
dir(m) = m in gadi ? joinpath(OUT, "_gadi_lt", m) : joinpath(OUT, m)

# every full 5-day record of one member: Dict(5-day slot => AMOC at each latitude)
function member_amoc(m)
    found = Dict{Int, Vector{Float64}}(); lat = Float64[]
    for f in sort(filter(f -> startswith(f, "latitude_transports") && endswith(f, ".jld2"), readdir(dir(m))))
        try
            jldopen(joinpath(dir(m), f)) do fh
                lat = fh["latitudes"]
                for k in keys(fh["records"])
                    r = "records/$k"
                    if COORD == "sigma2"
                        fh["$r/density_seconds"] > 4.5 * 86400 || continue
                        tr = Float64.(fh["$r/psi_sigma2"][:, :, 2])                  # latitude × density class
                        ψ = vec(maximum(cumsum(tr; dims = 2); dims = 2)) ./ 1e6       # transport of water lighter than each class
                    else
                        fh["$r/depth_seconds"] > 4.5 * 86400 || continue
                        tr = Float64.(fh["$r/psi_depth"][:, :, 2])                   # latitude × level, Atlantic + Arctic
                        ψ = vec(maximum(reverse(cumsum(reverse(tr; dims = 2); dims = 2); dims = 2); dims = 2)) ./ 1e6
                    end
                    all(isfinite, ψ) || continue
                    found[round(Int, fh["$r/time"] / DT)] = ψ
                end
            end
        catch err
            @warn "could not read $f" exception = err
        end
    end
    return found, lat
end

data = Dict{String, Any}(); lat = Float64[]
for m in vcat(spartan, gadi)
    d, l = member_amoc(m); data[m] = d; isempty(l) || (global lat = l)
    println(m, ": ", length(d), " records")
end
# Atlantic latitudes where the basin exists (34° S to 65° N)
keep = findall(l -> -34 <= l <= 65, lat); lat_a = lat[keep]
slots_all = sort(unique(vcat([collect(keys(d)) for d in values(data)]...)))
year_of(s) = 1958 + floor(Int, s * DT / YEAR)
month_of(s) = month(DateTime(1958, 1, 1) + Second(round(Int, (s + 0.5) * DT)))   # middle of the 5-day window

# (date × member × latitude) array for a set of members, NaN where missing
function cube(members)
    A = fill(NaN, length(slots_all), length(members), length(keep))
    for (j, m) in enumerate(members), (i, s) in enumerate(slots_all)
        haskey(data[m], s) && (A[i, j, :] = data[m][s][keep])
    end
    return A
end

# ---------- (1) annual means ----------
function annual_means(A, years)
    n = size(A, 2); Y = fill(NaN, length(years), n, length(keep))
    for (iy, y) in enumerate(years)
        rows = findall(s -> year_of(s) == y, slots_all)
        length(rows) >= 72 || continue
        sub = A[rows, :, :]
        for j in 1:n
            all(isfinite, sub[:, j, :]) && (Y[iy, j, :] = vec(mean(sub[:, j, :]; dims = 1)))
        end
    end
    return Y
end
long = cube(spartan)
Yl = annual_means(long, 1961:1967)
n = 4
σI2 = vec(mean(var(Yl; dims = 2); dims = 1))                    # spread across members, averaged over years
em = dropdims(mean(Yl; dims = 2); dims = 2)                       # years × latitude
σF2 = vec(var(em; dims = 1)) .- σI2 ./ n
σI_long = sqrt.(σI2); σF_long = sqrt.(max.(σF2, 0))
wide_members = vcat(spartan, gadi)
Yw = annual_means(cube(wide_members), 1961:1961)
good_w = [j for j in 1:length(wide_members) if all(isfinite, Yw[1, j, :])]
σI_wide = vec(std(Yw[1, good_w, :]; dims = 1))
println("annual means: four members over 1961–1967; ", length(good_w), " members for 1961")
for L in (-30.0, -20.0, 0.0, 26.5, 35.0, 45.0, 55.0)
    i = argmin(abs.(lat_a .- L))
    @printf("  %6.1f°: σ_I %.2f Sv (14 members, 1961: %.2f) | σ_F %.2f Sv | σ_I/σ_F %.2f | R %.2f\n",
            lat_a[i], σI_long[i], σI_wide[i], σF_long[i], σI_long[i] / σF_long[i], σI2[i] / max(σF2[i], 1e-9))
end

# ---------- (2) seasonality of R for 30-day sliding windows ----------
k = 6; h = k ÷ 2
months_R = fill(NaN, 12, length(keep)); months_I = fill(NaN, 12, length(keep)); months_F = fill(NaN, 12, length(keep))
sumI = zeros(12, length(keep)); sumF = zeros(12, length(keep)); cnt = zeros(Int, 12)
for i in 1 + h:length(slots_all) - (k - 1 - h)
    B = long[i - h:i + (k - 1 - h), :, :]
    all(isfinite, B) || continue
    E = dropdims(mean(B; dims = 2); dims = 2)                      # window × latitude
    F2 = vec(var(E; dims = 1, corrected = false))
    I2 = (n / (n - 1)) .* vec(mean([var(B[:, j, l] .- E[:, l]; corrected = false) for j in 1:n, l in 1:length(keep)]; dims = 1))
    mo = month_of(slots_all[i])
    sumI[mo, :] .+= I2; sumF[mo, :] .+= F2; cnt[mo] += 1   # arrays: changed in place, no global needed
end
for mo in 1:12
    cnt[mo] > 0 || continue
    months_I[mo, :] = sqrt.(sumI[mo, :] ./ cnt[mo]); months_F[mo, :] = sqrt.(sumF[mo, :] ./ cnt[mo])
    months_R[mo, :] = sumI[mo, :] ./ sumF[mo, :]                   # ratio of the month's average variances
end
i26 = argmin(abs.(lat_a .- 26.5))
println("30-day R at 26.5° N by month: ", join([@sprintf("%s %.2f", monthabbr(mo), months_R[mo, i26]) for mo in 1:12], ", "))

# ---------- figure ----------
fig = Figure(size = (1500, 1300), fontsize = 16)
a1 = Axis(fig[1, 1]; title = "Interannual (annual-mean) AMOC variability by latitude ($(COORD == "sigma2" ? "σ₂" : "depth") coordinates)", xlabel = "latitude", ylabel = "Sv")
lines!(a1, lat_a, σF_long; color = :black, linewidth = 2, label = "σ_F (4 members, 1961–67)")
lines!(a1, lat_a, σI_long; color = :firebrick, linewidth = 2, label = "σ_I (4 members, 1961–67)")
lines!(a1, lat_a, σI_wide; color = :firebrick, linestyle = :dash, linewidth = 2, label = "σ_I ($(length(good_w)) members, 1961 only)")
axislegend(a1; position = :lt, framevisible = false)
a2 = Axis(fig[1, 2]; title = "σ_I / σ_F of annual means (Leroux et al. 2018 measure)", xlabel = "latitude", ylabel = "σ_I / σ_F", limits = (nothing, (0, 1.5)))
lines!(a2, lat_a, σI_long ./ σF_long; color = :black, linewidth = 2, label = "this ensemble, 1/6°, 4 members, 1961–67")
scatter!(a2, [-35.0], [1.0]; color = :darkorange, marker = :diamond, markersize = 16, label = "OCCIPUT 1/4°: maxima quoted by Leroux et al.")
lines!(a2, [30.0, 50.0], [0.6, 0.6]; color = :darkorange, linewidth = 4)          # "northern mid-latitudes": exact latitudes not in the abstract
hlines!(a2, [1]; color = :gray, linestyle = :dot)
axislegend(a2; position = :lt, framevisible = false)
a3 = Axis(fig[2, 1:2]; title = "R = σ_I² / σ_F² for 30-day sliding windows, by calendar month (four members, 1960–68)",
          xlabel = "month", ylabel = "latitude", xticks = (1:12, [monthabbr(m) for m in 1:12]))
hm = heatmap!(a3, 1:12, lat_a, log10.(months_R); colormap = Reverse(:RdBu), colorrange = (-1.5, 1.5))
contour!(a3, 1:12, lat_a, log10.(months_R); levels = [0], color = :black, linewidth = 1.5)
Colorbar(fig[2, 3], hm; label = "log₁₀ R  (0: intrinsic = forced; black line)")
Label(fig[3, :], (COORD == "sigma2" ? "AMOC = maximum over σ₂ classes of the Atlantic + Arctic overturning in density (σ₂) coordinates, as in Leroux et al., 5-day means." :
      "AMOC = maximum over depth of the Atlantic + Arctic overturning in depth coordinates, 5-day means.") * " Annual means: σ_I = spread across members averaged over years; " *
      "σ_F = std over years of the ensemble mean minus σ_I²/n. Only 7 years and 4 members: treat σ_F and the ratio as rough. OCCIPUT points are the two maxima quoted in the Leroux et al. abstract, not their curve.",
      fontsize = 11, color = :gray30, tellwidth = false, word_wrap = true)
out = "/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/figures/ensemble/amoc_leroux_comparison" * (COORD == "sigma2" ? "_sigma2" : "") * ".png"
save(out, fig; px_per_unit = 1.3); println("saved ", out)
# monthly σ_I and σ_F of 30-day windows at a few latitudes: does R change because σ_I changes or because σ_F does?
for L in (26.5, 36.0, 45.0)
    i = argmin(abs.(lat_a .- L))
    println(@sprintf("%.1f° 30-day σ_I by month: ", lat_a[i]), join([@sprintf("%.2f", months_I[mo, i]) for mo in 1:12], " "))
    println(@sprintf("%.1f° 30-day σ_F by month: ", lat_a[i]), join([@sprintf("%.2f", months_F[mo, i]) for mo in 1:12], " "))
end
