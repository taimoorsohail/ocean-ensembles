# Hogg et al. (2022) Fig. 6 copy, surface (2026-12-14): (a) fraction of intrinsic variance R_i of surface eddy
# kinetic energy (EKE), (b) forced amplitude σ_⟨E⟩ and (c) intrinsic amplitude √ε², all for 12-month rolling means and
# averaged onto a 4° × 4° grid, on south polar stereographic maps.
# Method as Hogg et al.: EKE from 5-day SSH (geostrophic; global mean removed; eddy part = departure from each member's
# own mean and linear trend), monthly; ensemble-mean seasonal cycle removed; 12-month rolling mean; then at each point
#   σ²_⟨E⟩ = variance in time of the ensemble mean (minus ε²/N: with N = 4 the ensemble mean still holds ε²/N of noise)
#   ε²     = spread across members (n − 1), averaged in time;   R_i = ε² / (ε² + σ²_⟨E⟩).
# A second figure repeats it with the model's own surface velocities.
# Usage (from /data/gpfs/projects/punim2499/taimoor):
#   julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/hogg_fig6.jl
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
include(joinpath(@__DIR__, "ryf_clim.jl"))      # EDDY=ryfclim: eddy part relative to the RYF climatology
const EDDYTXT = get(ENV, "EDDY", "trend") == "ryfdrift_mean" ? "u' = u_m minus its time mean over the whole record, where u_m = u minus the RYF control's 5-day climatology (years 78–87) and its linear drift" : get(ENV, "EDDY", "trend") == "ryfdrift" ? "departure from the RYF control's 5-day climatology (years 78–87) for the same day of the year plus the control's own linear drift" : get(ENV, "EDDY", "trend") == "ryfclim_trend" ? "departure from the RYF control's 5-day climatology (years 78–87) for the same day of the year, then from each member's own mean and linear trend of what is left" : get(ENV, "EDDY", "trend") == "ryfclim" ? "departure from the RYF control's 5-day climatology (years 78–87) for the same day of the year" : "departure from each member's own mean and linear trend"
function remove_slow!(A, slots)
    τ = Float32.(slots .- mean(slots)); τ ./= sqrt(sum(τ .^ 2))
    Threads.@threads for j in axes(A, 2)
        for i in axes(A, 1); x = @view A[i, j, :]; x .-= mean(x); x .-= sum(x .* τ) .* τ; end
    end
end

# monthly EKE maps for one member
function monthly_eke(kind, m)
    names = kind == "ssh" ? ["ssh"] : ["u_0000m", "v_0000m"]
    slots, st, rows = read_stack(joinpath(G, "outputs", kind == "ssh" ? "_hogg_ssh" : "_hogg_vel", m), names)
    (get(ENV, "EDDY", "trend") in ("ryfclim", "ryfclim_trend", "ryfdrift", "ryfdrift_mean") && subtract_ryf_clim!(st, slots, rows, names, m); get(ENV, "EDDY", "trend") in ("trend", "ryfclim_trend") && foreach(A -> remove_slow!(A, slots), st))
    nx = size(st[1], 1); ny = length(rows)
    φ = deg2rad.(c["lat"][:, rows]); f = 2Ω .* sin.(φ); ocean = c["bottom"][:, rows] .< -0.5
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

σmap = :matter; σtop = Makie.to_colormap(:matter)[end]          # cream (small) to dark purple (large), as Hogg et al.
for kind in ("ssh", "vel")
    datafile = eddy_sfx(joinpath(G, "figures", "ensemble", kind == "ssh" ? "hogg2022_fig6_copy_data.jld2" : "hogg2022_fig6_copy_modelvel_data.jld2"))
    if get(ENV, "REPLOT", "false") == "true"              # redraw from the saved maps
        Ri4, σF4, σI4, rows = load(datafile, "Ri4", "σF4", "σI4", "rows")
    else
    E = Dict{String, Array{Float32, 3}}(); rows = Int[]
    for m in MEMBERS; E[m], rows = monthly_eke(kind, m); println("$kind $m done"); GC.gc(); end
    em = mean(E[m] for m in MEMBERS)
    clim = [nanmean3(em[:, :, [month(d) == mo for d in months]]) for mo in 1:12]
    # agreed method (EDDY=ryfdrift_mean): no separate seasonal step, the 12-month rolling mean removes the cycle
    get(ENV, "EDDY", "trend") == "ryfdrift_mean" || for m in MEMBERS, (t, d) in enumerate(months); E[m][:, :, t] .-= clim[month(d)]; end
    X = cat((rolling12(E[m]) for m in MEMBERS)...; dims = 4); empty!(E); GC.gc()
    ts = [t for t in 1:nm if all(q -> any(isfinite, @view X[:, :, t, q]), 1:N)]
    X = X[:, :, ts, :]
    ε2 = dropdims(mean(var(X; dims = 4); dims = 3); dims = (3, 4))
    # var uses ddof = 1 (n − 1) both across members and in time. Agreed method: no ε²/N small-ensemble correction.
    σ2 = get(ENV, "EDDY", "trend") == "ryfdrift_mean" ? dropdims(var(dropdims(mean(X; dims = 4); dims = 4); dims = 3); dims = 3) :
         max.(dropdims(var(dropdims(mean(X; dims = 4); dims = 4); dims = 3); dims = 3) .- ε2 ./ N, 0)
    X = nothing; GC.gc()
    # 4° × 4° boxes (as Hogg et al.): average each quantity over the ocean points in a box, then paint it back
    lat = c["lat"][:, rows]; lon = c["lon"][:, rows]
    a = floor.(Int, mod.(lon .+ 180, 360) ./ 4) .+ 1; b = floor.(Int, (lat .+ 90) ./ 4) .+ 1
    function boxed(F)
        S = zeros(90, 45); C = zeros(Int, 90, 45)
        for j in axes(F, 2), i in axes(F, 1); isfinite(F[i, j]) && (S[a[i, j], b[i, j]] += F[i, j]; C[a[i, j], b[i, j]] += 1); end
        B = ifelse.(C .> 0, S ./ max.(C, 1), NaN)
        return Float32[isfinite(F[i, j]) ? B[a[i, j], b[i, j]] : NaN for i in axes(F, 1), j in axes(F, 2)]
    end
    Ri = ε2 ./ (ε2 .+ σ2)
    Ri4 = boxed(Ri); σF4 = boxed(sqrt.(σ2)); σI4 = boxed(sqrt.(ε2))
    band = -60 .<= lat .<= -40
    @printf("%s: 40–60° S median R_i %.2f (box values); mean σ_forced %.4f, mean √ε² %.4f m²/s² (%d months of 12-month means)\n",
            kind, median(filter(isfinite, Ri4[band])), mean(filter(isfinite, σF4[band])), mean(filter(isfinite, σI4[band])), length(ts))
    jldsave(datafile; Ri4, σF4, σI4, rows)
    end

    fig = Figure(size = (1800, 900), fontsize = 16)
    a1 = Axis(fig[1, 1]; aspect = DataAspect()); a2 = Axis(fig[1, 2]; aspect = DataAspect()); a3 = Axis(fig[1, 3]; aspect = DataAspect())
    polarmap!(a1, σF4, rows, "(b) Forced: σ₍E₎ (m²/s²)"; crange = (0, 0.01), cmap = σmap, highclip = σtop)
    polarmap!(a2, Ri4, rows, "(a) Fraction of intrinsic variance, R_i"; crange = (0.6, 1.0), cmap = :dense, highclip = Makie.to_colormap(:dense)[end])
    polarmap!(a3, σI4, rows, "(c) Intrinsic: √ε² (m²/s²)"; crange = (0, 0.01), cmap = σmap, highclip = σtop)
    colsize!(fig.layout, 1, Relative(0.27)); colsize!(fig.layout, 2, Relative(0.46)); colsize!(fig.layout, 3, Relative(0.27))
    Colorbar(fig[2, 1]; colormap = σmap, limits = (0, 0.01), vertical = false, label = "m²/s²", width = Relative(0.8))
    Colorbar(fig[2, 2]; colormap = :dense, limits = (0.6, 1.0), vertical = false, label = "R_i", width = Relative(0.5))
    Colorbar(fig[2, 3]; colormap = σmap, limits = (0, 0.01), vertical = false, label = "m²/s²", width = Relative(0.8))
    Label(fig[3, :], "Surface EKE " * (kind == "ssh" ? "from 5-day SSH (geostrophic), as in Hogg et al." : "from the model's own 5-day surface velocities") *
          "; eddy part = " * EDDYTXT * (get(ENV, "EDDY", "trend") == "ryfdrift_mean" ? "; monthly, 12-month rolling mean" : "; monthly, ensemble-mean seasonal cycle removed, 12-month rolling mean") * "; averaged onto 4° × 4°. $(N) members ($(join(MEMBERS, ", "))), $(Date(FIRST))–$(Date(LAST)). " *
          (get(ENV, "EDDY", "trend") == "ryfdrift_mean" ? "σ²_F = time variance (n − 1) of the ensemble mean; σ²_I = variance across members (n − 1), averaged in time; R_i = σ²_I / (σ²_I + σ²_F)." : "σ²₍E₎ = time variance of the ensemble mean minus ε²/N; ε² = spread across members, averaged in time.") * " Hogg et al.: 1/4° OCCIPUT, 50 members, 1980–2015.",
          fontsize = 12, color = :gray30, tellwidth = false, word_wrap = true)
    out = eddy_sfx(joinpath(G, "figures", "ensemble", kind == "ssh" ? "hogg2022_fig6_copy.png" : "hogg2022_fig6_copy_modelvel.png"))
    save(out, fig; px_per_unit = 1.1); println("saved ", out)
end
