# Diagnostics of the ⅙° RYF control: the list agreed on 2026-12-09 (numbered as there), from what the control writes now.
#
# Usage (from experiments/submission_scripts):
#   julia --project ../../analysis/ryf_diagnostics.jl [sections...]      (default: every section whose data exist)
# Sections:
#   mld        1. winter and summer mixed-layer depth vs de Boyer Montégut (2023)
#   layers     2. layer heat and salt content change, layer-mean Θ and S change (annual maps, all years)
#   global     3. global heat and salt content change, mean Θ and S change (5-day global integrals)
#   zonal      4. zonal-mean Θ and S (global, Atlantic, Indo-Pacific) and their bias against WOA23
#   seaice     5. sea-ice concentration at the annual maximum and minimum vs the NOAA/NSIDC CDR (G02202 v4);
#                 extent time series and seasonal cycle vs NSIDC (compare_NE_OM2_obs.jl)
#   ke         6. eddy, mean and total kinetic energy of the surface flow (5-day records, last ten years)
#   moc        7. time-mean overturning in depth and σ₂: global, Atlantic, Indo-Pacific
#   amoc       8. Atlantic overturning at 26.5° N (RAPID) and 34° S (SAMBA) through time
#   aabw       9. abyssal (Antarctic Bottom Water) overturning through time: −min ψ(σ₂) south of 50° S, σ₂ ≥ 36.0 (Kiss et al. 2020)
#   pv         surface vorticity / f (snapshot)
#   ssh        mean dynamic sea level vs AVISO (compare_NE_OM2_obs.jl), and sea-level variability vs AVISO
#   speed      mean surface speed vs the drifter climatology (Laurindo et al. 2017)
#   bias       SST and SSS bias vs WOA23 (annual; seasonal ones in compare_NE_OM2_obs.jl)
#   hovmoller  layer-mean Θ minus WOA23 through time
#   surface    global-mean SST and SSS through time
# Figures go to figures/RYF_control/diagnostics/ (the sections borrowed from compare_NE_OM2_obs.jl write to
# figures/RYF_control/compare/). Not possible from the present output (they need the new online outputs): OSNAP,
# Drake Passage, Indonesian Throughflow, Florida Current, Kuroshio and East Australian Current transports,
# meridional heat transport, barotropic streamfunction, full-depth hydrographic sections, the Equatorial
# Undercurrent, sea-ice volume and thickness, global kinetic energy, and the Hovmöller at every model level.

# Load the helpers of compare_NE_OM2_obs.jl (regular-grid binning, readers of the post-processed set and of the
# observations) without running its figures
# Climatologies over the last ten complete years unless NE_FIRST_YEAR says otherwise
haskey(ENV, "NE_FIRST_YEAR") || (ENV["NE_FIRST_YEAR"] = "84")
const REQUESTED = copy(ARGS)
empty!(ARGS); push!(ARGS, "none")
include(joinpath(@__DIR__, "compare_NE_OM2_obs.jl"))

const OUT = joinpath(ROOT, "figures", "RYF_control", "diagnostics"); mkpath(OUT)
const ρc = ρ₀ * 3991.87                      # the model's reference density × heat capacity (J m⁻³ K⁻¹)
const NE_H = -NE_BOTTOM                       # depth of each column (m), ≤ 0 on land
const LT_FILES = sort(filter(f -> startswith(f, "latitude_transports") && endswith(f, ".jld2"), readdir(joinpath(ROOT, "outputs", "RYF_control"))))
const SURFACE5 = joinpath(PP, "surface5day")
const ALL = ["mld", "layers", "global", "zonal", "seaice", "ke", "moc", "amoc", "aabw", "pv", "ssh", "speed", "bias", "hovmoller", "surface"]
const SECTIONS_TO_RUN = isempty(REQUESTED) ? ALL : REQUESTED
save_out(name, fig) = (p = joinpath(OUT, name); save(p, fig; px_per_unit=1.5); println("saved ", p))
model_year(t) = t / YR

#####
##### 1. Mixed-layer depth vs de Boyer Montégut (2023)
#####

"de Boyer Montégut (2023) monthly MLD climatology (0.03 kg m⁻³ from 10 m), on G1"
function dbm_mld()
    NCDataset(joinpath(OBS, "mld_dbm2023", "mld_dr003_ref10m_v2023.nc")) do ds
        lon = Float64.(ds["lon"][:]); lat = Float64.(ds["lat"][:])
        M = nan.(ds["mld_dr003"][:, :, :])
        LON = repeat(lon, 1, length(lat)); LAT = repeat(lat', length(lon), 1)
        [bin(G1, LON, LAT, ones(size(LON)), M[:, :, m]) for m in 1:12]
    end
end

function fig_mld_dbm()
    obs = dbm_mld()
    obs_q(q) = [nanmean([obs[m][I] for m in 3q-2:3q]) for I in CartesianIndices(obs[1])]
    fig_seasonal(ne_name="mld", om2_var="mld", obs_q=obs_q, obs_label="de Boyer Montégut (2023)", tag="mld_dbm2023", quantity="MLD", unit="m",
                 crs=((0, 120), (0, 500)), crds=((-60, 60), (-250, 250)), cmap=:deep,
                 note="Observations: de Boyer Montégut (2023) climatology, density threshold 0.03 kg m⁻³ from 10 m, 1°, 1970–2021 profiles. Winter = NH JFM and SH JAS; summer the opposite. Model MLD uses a buoyancy criterion.")
    # copy the NE figure into the diagnostics folder under the list's name
    cp(joinpath(FIGDIR, "mld_dbm2023_seasonal_NE.png"), joinpath(OUT, "01_mld_winter_summer_vs_dBM2023.png"); force=true)
end

#####
##### 2. Layers: heat and salt content change, layer-mean Θ and S change (annual maps)
#####

const LAYERS = [(0, 100, "0–100 m"), (100, 500, "100–500 m"), (500, 1000, "500–1000 m"), (1000, Inf, "1000 m–bottom")]
const FINE_LAYERS = [(0, 10), (10, 30), (30, 100), (100, 200), (200, 500), (500, 1000), (1000, Inf)]
integral_name(v, top, bottom) = isinf(bottom) ? "$(v)_integral_1000m_bottom" : @sprintf("%s_integral_0_%04dm", v, bottom)

"∫ dz over the layer (top, bottom) in each column, from the surface-to-depth integrals of the annual map file"
function layer_integral(fh, v, top, bottom)
    isinf(bottom) && return Float64.(fh[integral_name(v, top, bottom)][:, 1:size(NE_AREA, 2)])
    lower = Float64.(fh[integral_name(v, 0, bottom)][:, 1:size(NE_AREA, 2)])
    top == 0 && return lower
    return lower .- Float64.(fh[integral_name(v, 0, top)][:, 1:size(NE_AREA, 2)])
end
layer_thickness(top, bottom) = clamp.(NE_H .- top, 0, bottom - top)

"annual series per layer: years, Σ area × ∫Θ dz (K m³), Σ area × ∫S dz (g kg⁻¹ m³), layer volume (m³)"
function layer_series(layers)
    years = Int[]; heat = [Float64[] for _ in layers]; salt = [Float64[] for _ in layers]
    vols = [sum(NE_AREA[NE_WET] .* layer_thickness(top, bottom)[NE_WET]) for (top, bottom) in layers]
    for f in sort(readdir(joinpath(PP, "annual")))
        y = parse(Int, match(r"year_(\d+)", f).captures[1])
        ok = jldopen(joinpath(PP, "annual", f)) do fh
            haskey(fh, "T_integral_1000m_bottom") && length(fh["T_integral_1000m_bottom_times"]) ≥ 60 || return false
            for (n, (top, bottom)) in enumerate(layers)
                T = layer_integral(fh, "T", top, bottom); S = layer_integral(fh, "S", top, bottom)
                good = NE_WET .& isfinite.(T) .& isfinite.(S)
                push!(heat[n], sum(NE_AREA[good] .* T[good])); push!(salt[n], sum(NE_AREA[good] .* S[good]))
            end
            true
        end
        ok && push!(years, y)
    end
    return years, heat, salt, vols
end

function fig_layers()
    years, heat, salt, vols = layer_series([(t, b) for (t, b, _) in LAYERS])
    x = years .+ 0.5
    fig = Figure(size=(1500, 1000), fontsize=15)
    axs = [Axis(fig[r, c]; xlabel="model year") for r in 1:2, c in 1:2]
    axs[1, 1].ylabel = "heat content change (ZJ)"; axs[1, 2].ylabel = "salt content change (Gt)"
    axs[2, 1].ylabel = "layer-mean Θ change (°C)"; axs[2, 2].ylabel = "layer-mean S change (g kg⁻¹)"
    colors = Makie.wong_colors()
    for (n, (_, _, label)) in enumerate(LAYERS)
        c = colors[n]
        lines!(axs[1, 1], x, ρc .* (heat[n] .- heat[n][1]) ./ 1e21; color=c, linewidth=2, label=label)
        lines!(axs[1, 2], x, ρ₀ .* (salt[n] .- salt[n][1]) ./ 1e15; color=c, linewidth=2, label=label)   # g → Gt
        lines!(axs[2, 1], x, (heat[n] .- heat[n][1]) ./ vols[n]; color=c, linewidth=2, label=label)
        lines!(axs[2, 2], x, (salt[n] .- salt[n][1]) ./ vols[n]; color=c, linewidth=2, label=label)
    end
    for ax in axs; hlines!(ax, 0; color=:gray70); end
    axislegend(axs[1, 1]; position=:lt, framevisible=false)
    Label(fig[0, :], "RYF control: change of each layer since year $(first(years)) (annual means)", fontsize=17)
    footer!(fig, "Layers from the surface-to-depth integrals of Θ and S in each column (annual-mean maps). Salt content = ρ₀ ∫S dV.")
    save_out("02_layer_heat_salt_change.png", fig)
end

#####
##### 3. Global heat and salt content, mean Θ and S
#####

"a 5-day series from the post-processed files of all the stems given (the run's output was renamed once), in time order"
function series_from(prefixes, key)
    t = Float64[]; v = Float64[]
    for p in prefixes
        tp, vp = ne_series(p, key); append!(t, tp); append!(v, vp)
    end
    o = sortperm(t); t, v = t[o], v[o]
    keep = [true; diff(t) .> 0]
    return t[keep], v[keep]
end

function fig_global()
    t, T = series_from(("global_integrals", "integrals_5day"), "T_integral")
    _, S = series_from(("global_integrals", "integrals_5day"), "S_integral")
    _, V = series_from(("global_integrals", "integrals_5day"), "volume")
    ts, sst = series_from(("fields_5day",), "T_0000m_areamean"); _, sss = series_from(("fields_5day",), "S_0000m_areamean")
    fig = Figure(size=(1500, 1300), fontsize=15)
    annual(tt, y) = (a = floor.(Int, tt ./ YR); ys = sort(unique(a)); (ys .+ 0.5, [mean(y[a .== k]) for k in ys]))
    panels = ((1, 1, t, ρc .* (T .- T[1]) ./ 1e21, "heat content change (ZJ)"), (1, 2, t, ρ₀ .* (S .- S[1]) ./ 1e15, "salt content change (Gt)"),
              (2, 1, t, T ./ V .- T[1] / V[1], "mean Θ change (°C)"), (2, 2, t, S ./ V .- S[1] / V[1], "mean S change (g kg⁻¹)"),
              (3, 1, ts, sst, "global-mean SST (°C)"), (3, 2, ts, sss, "global-mean SSS (g kg⁻¹)"))
    for (r, c, tt, y, label) in panels
        ax = Axis(fig[r, c]; xlabel="model year", ylabel=label)
        lines!(ax, model_year.(tt), y; color=(C_NE, r == 3 ? 0.35 : 1.0), linewidth=r == 3 ? 0.8 : 1.5)
        r == 3 && lines!(ax, annual(tt, y)...; color=C_NE, linewidth=2.5)
        r < 3 && hlines!(ax, 0; color=:gray70)
    end
    Label(fig[0, :], @sprintf("RYF control: global heat and salt content, mean Θ and S (changes since day %d), and global-mean SST and SSS", round(Int, t[1] / 86400)), fontsize=17)
    footer!(fig, "5-day global integrals ∫Θ dV, ∫S dV and the volume, and 5-day area means of the top level (thin; thick = annual means). The post-processed record starts on day $(round(Int, t[1] / 86400)) (earlier runs are not in it).")
    save_out("03_global_heat_salt_sst_sss.png", fig)
end

#####
##### 4. Zonal means of Θ and S, and their bias against WOA23
#####

"time-mean zonal Θ and S (band × level × basin) over every latitude-transport record of the control"
function ne_zonal_TS()
    num_T = nothing; num_S = nothing; vol = nothing; meta = nothing; n = 0; t = Float64[]
    for f in LT_FILES
        jldopen(joinpath(ROOT, "outputs", "RYF_control", f)) do fh
            meta = (south = fh["band_south_edges"], north = fh["band_north_edges"], z = fh["z_centers"], basins = fh["basins"])
            for k in keys(fh["records"])
                r = "records/$k"; V = Float64.(fh["$r/volume_zonal"])
                num_T = something(num_T, zero(V)) .+ ifelse.(V .> 0, Float64.(fh["$r/T_zonal"]) .* V, 0)
                num_S = something(num_S, zero(V)) .+ ifelse.(V .> 0, Float64.(fh["$r/S_zonal"]) .* V, 0)
                vol = something(vol, zero(V)) .+ V; n += 1; push!(t, fh["$r/time"])
            end
        end
    end
    T = num_T ./ vol; S = num_S ./ vol; T[vol .== 0] .= NaN; S[vol .== 0] .= NaN
    return (; T, S, lat = (meta.south .+ meta.north) ./ 2, z = meta.z, basins = meta.basins, n, years = extrema(t) ./ YR)
end

"potential temperature (°C, reference 0 dbar) from in-situ T, practical salinity and pressure (dbar), Bryden (1973)"
function potential_temperature(T, S, p)
    ΔS = S - 35
    Γ(T, S, p) = (3.5803e-5 + 8.5258e-6T - 6.836e-8T^2 + 6.6228e-10T^3 + (1.8932e-6 - 4.2393e-8T)ΔS +
                  (1.8741e-8 - 6.7795e-10T + 8.733e-12T^2 - 5.4481e-14T^3 + (-1.1351e-10 + 2.7759e-12T)ΔS) * p +
                  (-4.6206e-13 + 1.8676e-14T - 2.1687e-16T^2) * p^2)
    return T - (Γ(T, S, p) * p)           # first-order adiabatic correction, good to ~0.02 °C over 5000 m
end

"WOA23 basins on its 1° grid (1 Atlantic + Arctic, 2 Indo-Pacific, 0 neither) north of 34° S: the WOA basin codes of
the open oceans, with every marginal sea joined to the ocean it opens onto (flood fill from the open oceans)"
function woa_basins()
    lines = filter(l -> !startswith(l, "#") && !startswith(l, "Latitude"), readlines(joinpath(OBS, "woa23", "basinmask_01.msk")))
    code = zeros(Int, 360, 180)
    for l in lines
        f = split(l, ","); lat = parse(Float64, f[1]); lon = parse(Float64, f[2])
        isempty(strip(f[3])) && continue
        code[round(Int, lon + 180.5), round(Int, lat + 90.5)] = parse(Int, f[3])
    end
    label = zeros(Int, 360, 180)
    label[(code .== 1) .| (code .== 11)] .= 1          # Atlantic, Arctic
    label[(code .== 2) .| (code .== 3)] .= 2           # Pacific, Indian
    queue = [I for I in CartesianIndices(label) if label[I] > 0]
    while !isempty(queue)
        I = popfirst!(queue)
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1))
            J = CartesianIndex(mod1(I[1] + d[1], 360), I[2] + d[2])
            1 ≤ J[2] ≤ 180 || continue
            (code[J] > 0 && code[J] != 10 && label[J] == 0) || continue
            label[J] = label[I]; push!(queue, J)
        end
    end
    lat = -89.5:1:89.5
    for j in 1:180; lat[j] < -34 && (label[:, j] .= 0); end
    return label
end

"WOA23 annual zonal means (lat × depth) of potential temperature and SA for basin 0 (global), 1, 2"
function woa_zonal()
    T, S, depth, lat = NCDataset(joinpath(OBS, "woa23", "woa23_decav_t00_01.nc")) do ds
        nan.(ds["t_an"][:, :, :, 1]), nothing, Float64.(ds["depth"][:]), Float64.(ds["lat"][:])
    end
    S = NCDataset(ds -> nan.(ds["s_an"][:, :, :, 1]), joinpath(OBS, "woa23", "woa23_decav_s00_01.nc"))
    θ = [isfinite(T[i, j, k]) && isfinite(S[i, j, k]) ? potential_temperature(T[i, j, k], S[i, j, k], depth[k]) : NaN for i in 1:360, j in 1:180, k in eachindex(depth)]
    basin = woa_basins()
    out = Dict{Int, Any}()
    for b in (0, 1, 2)
        Z = fill(NaN, 180, length(depth)); ZS = fill(NaN, 180, length(depth))
        for j in 1:180, k in eachindex(depth)
            cols = [i for i in 1:360 if (b == 0 || basin[i, j] == b) && isfinite(θ[i, j, k])]
            isempty(cols) && continue
            Z[j, k] = mean(θ[cols, j, k]); ZS[j, k] = mean(S[cols, j, k]) * SA_PER_SP
        end
        out[b] = (; T = Z, S = ZS)
    end
    return out, lat, depth
end

"model zonal profile (band × level) onto WOA's 1° latitudes and depths"
function to_woa(Z, lat_m, z_m, lat_w, depth_w)
    out = fill(NaN, length(lat_w), length(depth_w))
    depth_m = -z_m                                   # level depths, increasing downward from the surface
    order = sortperm(depth_m)
    for (j, φ) in enumerate(lat_w)
        rows = findall(x -> abs(x - φ) < 0.5, lat_m); isempty(rows) && continue
        prof = [nanmean(Z[rows, k]) for k in eachindex(z_m)][order]; d = depth_m[order]
        for (k, D) in enumerate(depth_w)
            n = searchsortedlast(d, D)
            if n == 0
                out[j, k] = prof[1]
            elseif n < length(d) && isfinite(prof[n]) && isfinite(prof[n+1])
                w = (D - d[n]) / (d[n+1] - d[n]); out[j, k] = (1 - w) * prof[n] + w * prof[n+1]
            end
        end
    end
    return out
end

function fig_zonal()
    ne = ne_zonal_TS()
    woa_z, lat_w, depth_w = woa_zonal()
    names = ["global", "Atlantic + Arctic", "Indo-Pacific"]
    for (v, label, cr, crd, cmap) in ((:T, "Θ (°C)", (-2, 28), (-3, 3), :thermal), (:S, "S (g kg⁻¹)", (34.0, 36.5), (-0.6, 0.6), :haline))
        fig = Figure(size=(1900, 1000), fontsize=14)
        for b in 1:3
            Z = getproperty(ne, v)[:, :, b]
            ax = Axis(fig[1, b]; title="$(names[b]): model", ylabel="depth (m)", xlabel="latitude")
            hm = heatmap!(ax, ne.lat, -ne.z, Z; colormap=cmap, colorrange=cr, nan_color=:gray80)
            contour!(ax, ne.lat, -ne.z, Z; levels=(v == :T ? (0:2:28) : (34:0.25:36.5)), color=:black, linewidth=0.5)
            ax.yreversed = true; xlims!(ax, -80, 90); ylims!(ax, 5500, 0)
            b == 3 && Colorbar(fig[1, 4], hm; label)
            model_on_woa = to_woa(Z, ne.lat, ne.z, lat_w, depth_w)
            d = model_on_woa .- getproperty(woa_z[b - 1], v)
            axd = Axis(fig[2, b]; title=@sprintf("%s: model − WOA23 (RMS %.2f)", names[b], sqrt(nanmean(d .^ 2))), ylabel="depth (m)", xlabel="latitude")
            hmd = heatmap!(axd, lat_w, depth_w, d; colormap=:balance, colorrange=crd, nan_color=:gray80)
            axd.yreversed = true; xlims!(axd, -80, 90); ylims!(axd, 5500, 0)
            b == 3 && Colorbar(fig[2, 4], hmd; label="model − WOA23")
        end
        Label(fig[0, :], @sprintf("RYF control: zonal-mean %s, model years %.1f–%.1f (%d five-day records)", v == :T ? "Θ" : "S", ne.years..., ne.n), fontsize=17)
        footer!(fig, "Model: volume-weighted means over the cells between latitude circles (latitude_transports.jl). Atlantic + Arctic and Indo-Pacific only north of 34° S. " *
                     "WOA23 1° decadal average; in-situ T converted to potential temperature (Bryden 1973, ≈ Θ), practical salinity × 35.16504/35. WOA basins from its basin mask, marginal seas joined to their ocean.")
        save_out(v == :T ? "04_zonal_mean_theta.png" : "04_zonal_mean_salinity.png", fig)
    end
end

#####
##### 5. Sea-ice concentration at the annual maximum and minimum
#####

"NSIDC polar stereographic x, y (m) of a latitude and longitude (Hughes 1980 ellipsoid; true latitude ±70°)"
function polar_stereo(φ, λ, hemisphere)
    a = 6378273.0; e = 0.081816153; φc = 70.0
    s = hemisphere == :N ? 1 : -1
    λ0 = hemisphere == :N ? -45.0 : 0.0
    φ = s * φ; λ = s * λ; λ0 = s * λ0
    t(ϕ) = tand(45 - ϕ / 2) / ((1 - e * sind(ϕ)) / (1 + e * sind(ϕ)))^(e / 2)
    mc = cosd(φc) / sqrt(1 - e^2 * sind(φc)^2)
    ρ = a * mc * t(φ) / t(φc)
    x = ρ * sind(λ - λ0); y = -ρ * cosd(λ - λ0)
    return s * x, s * y
end

"monthly model concentration climatology (12 maps) from the monthly sea-ice files of the last years"
function ne_ice_monthly()
    files = vcat(filter(f -> startswith(basename(f), "sea_ice_monthly"), readdir(joinpath(ROOT, "outputs", "_restored", "RYF_control_seaice"); join=true)),
                 filter(f -> startswith(basename(f), "sea_ice_monthly"), readdir(joinpath(ROOT, "outputs", "RYF_control"); join=true)))
    acc = [zeros(size(NE_AREA)) for _ in 1:12]; n = zeros(Int, 12); years = Set{Int}()
    seen = Set{Float64}()
    for f in files
        jldopen(f) do fh
            for k in filter(!=("serialized"), keys(fh["timeseries/t"]))
                t = Float64(fh["timeseries/t/$k"]); (t > 0 && !(t in seen)) || continue
                push!(seen, t)
                y, m = year_month(t, YR / 12); push!(years, y)
                acc[m] .+= Float64.(fh["timeseries/ice_concentration/$k"][:, 1:size(NE_AREA, 2), 1]); n[m] += 1
            end
        end
    end
    return [n[m] > 0 ? acc[m] ./ n[m] : fill(NaN, size(NE_AREA)) for m in 1:12], sort(collect(years))
end

"CDR monthly concentration climatology 1981–2010 for one hemisphere: x, y, 12 maps"
function cdr_monthly(hemisphere)
    NCDataset(joinpath(OBS, "seaice_cdr", "g02202v4_$(hemisphere == :N ? "nh" : "sh")_monthly_1981-2010.nc")) do ds
        x = Float64.(ds["xgrid"][:]); y = Float64.(ds["ygrid"][:]); t = ds["time"][:]
        C = nan.(ds["cdr_seaice_conc_monthly"][:, :, :])
        C[(C .> 1) .| (C .< 0)] .= NaN                     # flags (land, coast, pole hole)
        x, y, [nanmean_dims(C[:, :, [month(τ) == m for τ in t]]) for m in 1:12]
    end
end
nanmean_dims(A) = [nanmean(view(A, i, j, :)) for i in axes(A, 1), j in axes(A, 2)]

"model map onto the CDR's 25 km polar grid (area-weighted)"
function to_polar(M, x, y, hemisphere)
    num = zeros(length(x), length(y)); den = zeros(length(x), length(y))
    dx = x[2] - x[1]; dy = y[2] - y[1]
    for I in eachindex(M)
        (NE_WET[I] && isfinite(M[I])) || continue
        φ = NE_LAT[I]; (hemisphere == :N ? φ > 40 : φ < -40) || continue
        px, py = polar_stereo(φ, NE_LON[I], hemisphere)
        i = round(Int, (px - x[1]) / dx) + 1; j = round(Int, (py - y[1]) / dy) + 1
        (1 ≤ i ≤ length(x) && 1 ≤ j ≤ length(y)) || continue
        num[i, j] += NE_AREA[I] * M[I]; den[i, j] += NE_AREA[I]
    end
    return [d > 0 ? n / d : NaN for (n, d) in zip(num, den)]
end

function fig_seaice_maps()
    ne, years = ne_ice_monthly()
    fig = Figure(size=(2000, 1100), fontsize=14)
    local hm, hmd
    for (row, hemisphere, months) in ((1, :N, (3, 9)), (2, :S, (9, 2)))
        x, y, obs = cdr_monthly(hemisphere)
        for (c, m) in enumerate(months)
            model = to_polar(ne[m], x, y, hemisphere)
            name = hemisphere == :N ? "Arctic" : "Antarctic"
            ax = Axis(fig[row, 2c - 1]; title="$name $(monthname(m)): model (years $(first(years))–$(last(years)))", aspect=DataAspect()); hidedecorations!(ax)
            hm = heatmap!(ax, x ./ 1e3, y ./ 1e3, model; colormap=:ice, colorrange=(0, 1), nan_color=:gray70)
            contour!(ax, x ./ 1e3, y ./ 1e3, replace(model, NaN => 0); levels=[0.15], color=:red, linewidth=1.5)
            d = model .- obs[m]
            axd = Axis(fig[row, 2c]; title="$name $(monthname(m)): model − NOAA/NSIDC CDR 1981–2010", aspect=DataAspect()); hidedecorations!(axd)
            hmd = heatmap!(axd, x ./ 1e3, y ./ 1e3, d; colormap=:balance, colorrange=(-0.6, 0.6), nan_color=:gray70)
            contour!(axd, x ./ 1e3, y ./ 1e3, replace(obs[m], NaN => 0); levels=[0.15], color=:black, linewidth=1.2)
            contour!(axd, x ./ 1e3, y ./ 1e3, replace(model, NaN => 0); levels=[0.15], color=:red, linewidth=1.2)
        end
    end
    Colorbar(fig[1:2, 5], hm; label="model concentration"); Colorbar(fig[1:2, 6], hmd; label="model − CDR")
    Label(fig[0, :], "Sea-ice concentration at the annual maximum and minimum (Arctic March and September; Antarctic September and February)", fontsize=17)
    footer!(fig, "15 % contours (ice edge): red = model, black = observed (CDR, passive microwave, 1981–2010). On the CDR's 25 km polar stereographic grid; grey = land, coast and the pole hole. Model: monthly means of its last years (RYF 1990–91 weather).")
    save_out("05_seaice_concentration_max_min.png", fig)
end

#####
##### Surface 5-day records (surface5day/, made by ryf_extract_surface.jl): kinetic energy, sea level, speed, vorticity
#####

surface_files() = isdir(SURFACE5) ? sort(filter(f -> occursin(r"year_\d+\.jld2$", f), readdir(SURFACE5; join=true))) : String[]


"time means over every surface record: ū, v̄, mean(u²+v²), mean η, mean η², mean speed; and the record count"
function surface_moments()
    cache = joinpath(SURFACE5, "moments.jld2")
    files = surface_files()
    if isfile(cache) && jldopen(fh -> fh["files"], cache) == basename.(files)
        return load(cache)
    end
    sz = size(NE_AREA)
    U = zeros(sz); V = zeros(sz); K2 = zeros(sz); H = zeros(sz); H2 = zeros(sz); SP = zeros(sz); n = 0; t = Float64[]
    for f in files
        jldopen(f) do fh
            for k in keys(fh["t"])
                u = centre_u(Float64.(fh["u/$k"])); v = centre_v(Float64.(fh["v/$k"])); η = Float64.(fh["ssh/$k"])
                U .+= u; V .+= v; K2 .+= u .^ 2 .+ v .^ 2; H .+= η; H2 .+= η .^ 2; SP .+= sqrt.(u .^ 2 .+ v .^ 2)
                n += 1; push!(t, fh["t/$k"])
            end
        end
    end
    d = Dict("U" => U ./ n, "V" => V ./ n, "K2" => K2 ./ n, "H" => H ./ n, "H2" => H2 ./ n, "SP" => SP ./ n, "n" => n,
             "years" => collect(extrema(t) ./ YR), "files" => basename.(files))
    jldsave(cache; (Symbol(k) => v for (k, v) in d)...)
    return d
end

function fig_ke()
    m = surface_moments()
    mke = 0.5 .* (m["U"] .^ 2 .+ m["V"] .^ 2); tke = 0.5 .* m["K2"]; eke = tke .- mke
    f = last(surface_files())
    snap = jldopen(f) do fh
        k = last(sort(collect(keys(fh["t"])); by=s -> parse(Int, s)))
        u = centre_u(Float64.(fh["u/$k"])); v = centre_v(Float64.(fh["v/$k"]))
        (0.5 .* ((u .- m["U"]) .^ 2 .+ (v .- m["V"]) .^ 2), fh["t/$k"])
    end
    period = @sprintf("model years %.1f–%.1f (%d five-day means)", m["years"]..., m["n"])
    fig = Figure(size=(1900, 1750), fontsize=15)
    cm = 1e4
    logmap(A) = log10.(max.(ne_on(G6, cm .* A), 1e-3))
    _, hm = mapplot!(fig, (1, 1:2), G6, logmap(snap[1]),
                     @sprintf("EKE snapshot: ½|u − ū|² for the 5-day mean ending model year %.2f; ū = mean over %s", snap[2] / YR, period); colorrange=(0, 3.5), colormap=:inferno)
    mapplot!(fig, (2, 1), G6, logmap(mke), "MKE = ½|ū|², ū averaged over $period"; colorrange=(0, 3.5), colormap=:inferno)
    mapplot!(fig, (2, 2), G6, logmap(tke), "TKE = ½ mean|u|² over $period"; colorrange=(0, 3.5), colormap=:inferno)
    Colorbar(fig[1:2, 3], hm; label="log₁₀ cm² s⁻²")
    rowsize!(fig.layout, 1, Relative(0.6))
    footer!(fig, @sprintf("Top-level velocity, 5-day means (variability shorter than 5 days is not included). Time-mean EKE = TKE − MKE: area mean %.0f cm² s⁻².", cm * weighted_mean(eke, NE_AREA .* NE_WET)))
    save_out("06_eke_mke_tke.png", fig)
end

"sea-level variability: standard deviation of monthly means (linear trend kept small by RYF), model and AVISO"
function fig_ssh_variability()
    # model: monthly means of η from the 5-day records, then their standard deviation
    sums = Dict{Tuple{Int, Int}, Tuple{Matrix{Float64}, Int}}()
    for f in surface_files()
        jldopen(f) do fh
            for k in keys(fh["t"])
                ym = year_month(fh["t/$k"], 5 * 86400.0); η = Float64.(fh["ssh/$k"])
                s, n = get(sums, ym, (zeros(size(NE_AREA)), 0)); sums[ym] = (s .+ η, n + 1)
            end
        end
    end
    months = [s ./ n for (s, n) in values(sums) if n ≥ 4]
    μ = mean(months); σ = sqrt.(mean([(M .- μ) .^ 2 for M in months]))
    ne = ne_on(G25, σ)
    aviso_σ = NCDataset(joinpath(AVISO_DIR, "sla_AVISOMonthly_1993-2012.nc")) do ds
        k = findvar(ds, ["sla"]); A = nan.(ds[k][:, :, :])
        lon = Float64.(ds[findvar(ds, ["lon"])][:]); lat = Float64.(ds[findvar(ds, ["lat"])][:])
        tt = collect(1.0:size(A, 3)); X = [ones(length(tt)) tt]
        S = [(a = A[i, j, :]; all(isfinite, a) ? std(a .- X * (X \ a)) : NaN) for i in axes(A, 1), j in axes(A, 2)]
        bin(G25, repeat(lon, 1, length(lat)), repeat(lat', length(lon), 1), ones(length(lon), length(lat)), S)
    end
    fig = Figure(size=(2100, 1150), fontsize=14)
    top = fig[1, 1] = GridLayout(); bottom = fig[2, 1] = GridLayout()
    cm = 100                                                     # m → cm
    d = cm .* (ne .- aviso_σ)
    _, hm = mapplot!(top, (1, 1), G25, log10.(ne), "model: σ of monthly SSH ($(length(months)) months)"; colorrange=(-2, -0.5), colormap=:viridis)
    mapplot!(top, (1, 2), G25, log10.(aviso_σ), "AVISO: σ of monthly SLA, 1993–2012, trend removed"; colorrange=(-2, -0.5), colormap=:viridis)
    Colorbar(top[1, 3], hm; label="log₁₀ m")
    _, hmd = mapplot!(top, (1, 4), G25, d, @sprintf("model − AVISO (area mean %+.1f cm)", areamean(G25, d)); colorrange=(-8, 8), colormap=:balance)
    Colorbar(top[1, 5], hmd; label="cm")
    regions = (("Agulhas", (5, 45), (-50, -25)), ("East Australian Current", (145, 175), (-45, -20)), ("Kuroshio", (125, 170), (20, 45)),
               ("Gulf Stream", (-85, -35), (25, 50)), ("Brazil–Malvinas", (-70, -30), (-55, -25)))
    local hmr
    for (n, (name, lons, lats)) in enumerate(regions)
        ax = Axis(bottom[1, n]; title="$name: model − AVISO", aspect=DataAspect()); hidedecorations!(ax)
        hmr = heatmap!(ax, G25.lon, G25.lat, d; colorrange=(-15, 15), colormap=:balance, nan_color=:gray80)
        xlims!(ax, lons...); ylims!(ax, lats...)
    end
    Colorbar(bottom[1, length(regions) + 1], hmr; label="σ difference (cm)")
    rowsize!(fig.layout, 1, Relative(0.45))
    save_out("ssh_variability_vs_AVISO.png", fig)
end

function fig_speed_drifters()
    m = surface_moments()
    ne = ne_on(G25, sqrt.(m["U"] .^ 2 .+ m["V"] .^ 2))
    obs = NCDataset(joinpath(OBS, "drifters", "drifter_annualmeans.nc")) do ds
        U = nan.(ds["U"][:, :]); V = nan.(ds["V"][:, :]); lat = Float64.(ds["latitude"][:]); lon = Float64.(ds["longitude"][:])
        sp = sqrt.(U .^ 2 .+ V .^ 2)                            # lat × lon
        LON = repeat(lon', length(lat), 1); LAT = repeat(lat, 1, length(lon))
        bin(G25, LON, LAT, ones(size(LON)), sp)
    end
    fig = Figure(size=(1900, 1000), fontsize=14)
    _, hm = mapplot!(fig, (1, 1), G25, ne, "model: speed of the time-mean surface current"; colorrange=(0, 0.8), colormap=:speed)
    mapplot!(fig, (1, 2), G25, obs, "drifters (Laurindo et al. 2017): speed of the mean 15 m current"; colorrange=(0, 0.8), colormap=:speed)
    Colorbar(fig[1, 3], hm; label="m s⁻¹")
    d = ne .- obs
    _, hmd = mapplot!(fig, (2, 1), G25, d, @sprintf("model − drifters (RMS %.2f m s⁻¹)", sqrt(nanmean(d .^ 2))); colorrange=(-0.3, 0.3), colormap=:balance)
    Colorbar(fig[2, 2], hmd; label="m s⁻¹")
    footer!(fig, @sprintf("Model: top-level velocity averaged over %d five-day records (years %.1f–%.1f). Drifters: GDP annual-mean climatology (Ekman + geostrophic, drogued at 15 m), 0.25°.", m["n"], m["years"]...))
    save_out("surface_speed_vs_drifters.png", fig)
end

function fig_pv()
    f = last(surface_files())
    ζ, t = jldopen(f) do fh
        k = last(sort(collect(keys(fh["t"])); by=s -> parse(Int, s)))
        Float64.(fh["zeta/$k"]), fh["t/$k"]
    end
    M = ne_on(G6, 1e5 .* centre_corner(ζ))                                # 10⁻⁵ s⁻¹, corners averaged to cell centres
    coast = replace(wet_fraction(1 / 6), NaN => 0)                         # 0.5 = coastline
    fig = Figure(size=(1900, 1100), fontsize=14)
    ax, hm = mapplot!(fig, (1, 1:3), G6, M, @sprintf("surface relative vorticity ζ, 5-day mean ending model year %.2f", t / YR); colorrange=(-3, 3), colormap=:balance)
    contour!(ax, G6.lon, G6.lat, coast; levels=[0.5], color=:black, linewidth=0.5)
    Colorbar(fig[1:2, 4], hm; label="ζ (10⁻⁵ s⁻¹)")
    for (c, (name, lons, lats)) in enumerate((("Gulf Stream", (-80, -40), (30, 50)), ("Agulhas", (10, 40), (-45, -30)), ("Kuroshio", (135, 170), (28, 45))))
        a = Axis(fig[2, c]; title=name, aspect=DataAspect()); hidedecorations!(a)
        heatmap!(a, G6.lon, G6.lat, M; colorrange=(-3, 3), colormap=:balance, nan_color=:gray80)
        contour!(a, G6.lon, G6.lat, coast; levels=[0.5], color=:black, linewidth=0.8)
        xlims!(a, lons...); ylims!(a, lats...)
    end
    footer!(fig, "ζ = ∂v/∂x − ∂u/∂y of the top-level flow (5-day mean), averaged from the cell corners to the centres and remapped conservatively to 1/6°. Black: coastline of the model's land mask.")
    save_out("pv_surface_snapshot.png", fig)
end

#####
##### 7–9. Overturning (latitude_transports.jl)
#####

"time-mean transport per latitude, level (or σ₂ bin) and basin over every record, weighted by the seconds averaged"
function ne_transport_mean(key, seconds_key)
    acc = nothing; w = 0.0; meta = nothing
    for f in LT_FILES
        jldopen(joinpath(ROOT, "outputs", "RYF_control", f)) do fh
            meta = (lat = fh["latitudes"], zf = fh["z_faces"], σ = fh["sigma2_edges"])
            for k in keys(fh["records"])
                s = fh["records/$k/$seconds_key"]; s > 0 || continue
                acc = something(acc, zeros(size(fh["records/$k/$key"]))) .+ s .* Float64.(fh["records/$k/$key"]); w += s
            end
        end
    end
    return acc ./ w, meta
end

function fig_moc()
    ψz, meta = ne_transport_mean("psi_depth", "depth_seconds")
    ψσ, _ = ne_transport_mean("psi_sigma2", "density_seconds")
    names = ["global", "Atlantic + Arctic", "Indo-Pacific"]
    fig = Figure(size=(1900, 1100), fontsize=14)
    for b in 1:3
        # depth: streamfunction at the level faces = sum of the transports below (bottom-up), in Sv
        Ψ = zeros(length(meta.lat), length(meta.zf))
        for k in length(meta.zf)-1:-1:1; Ψ[:, k] .= Ψ[:, k+1] .+ ψz[:, k, b]; end
        Ψ ./= 1e6
        b > 1 && (Ψ[meta.lat .< -34, :] .= NaN)
        ax = Axis(fig[1, b]; title="$(names[b]): overturning in depth", xlabel="latitude", ylabel="depth (m)")
        hm = heatmap!(ax, meta.lat, -meta.zf, Ψ; colormap=:balance, colorrange=(-25, 25), nan_color=:gray85)
        contour!(ax, meta.lat, -meta.zf, replace(Ψ, NaN => 0); levels=-40:4:40, color=:black, linewidth=0.5)
        ax.yreversed = true; ylims!(ax, 5500, 0)
        # σ₂: transport of the water lighter than each bin edge (cumulative from the light end), in Sv
        Σ = cumsum(ψσ[:, :, b]; dims=2)[:, 1:end-1] ./ 1e6
        b > 1 && (Σ[meta.lat .< -34, :] .= NaN)
        axσ = Axis(fig[2, b]; title="$(names[b]): overturning in σ₂", xlabel="latitude", ylabel="σ₂ (kg m⁻³)",
                   yticks=(1:10:length(meta.σ), [@sprintf("%.2f", s) for s in meta.σ[1:10:end]]))
        hmσ = heatmap!(axσ, meta.lat, 1:length(meta.σ), Σ; colormap=:balance, colorrange=(-25, 25), nan_color=:gray85)
        contour!(axσ, meta.lat, 1:length(meta.σ), replace(Σ, NaN => 0); levels=-40:4:40, color=:black, linewidth=0.5)
        axσ.yreversed = true
        b == 3 && (Colorbar(fig[1, 4], hm; label="Sv"); Colorbar(fig[2, 4], hmσ; label="Sv"))
    end
    t = ne_zonal_TS()
    Label(fig[0, :], @sprintf("RYF control: time-mean meridional overturning, model years %.1f–%.1f", t.years...), fontsize=17)
    footer!(fig, "Transports across true latitude circles (latitude_transports.jl), every time step. Depth: northward transport above each depth, summed from the bottom (positive = clockwise). σ₂: northward transport of water lighter than each σ₂ (σ₂ axis by bin, not linear). Basins north of 34° S.")
    save_out("07_moc_depth_sigma2.png", fig)
end

function overturning_records(f_value)
    t = Float64[]; y = Float64[]
    for f in LT_FILES
        jldopen(joinpath(ROOT, "outputs", "RYF_control", f)) do fh
            lat = fh["latitudes"]
            for k in keys(fh["records"])
                r = "records/$k"
                fh["$r/depth_seconds"] > 4.5 * 86400 || continue
                push!(t, fh["$r/time"]); push!(y, f_value(fh, r, lat))
            end
        end
    end
    p = sortperm(t); return t[p], y[p]
end
max_depth_overturning(fh, r, lat, latitude, basin) = (n = argmin(abs.(lat .- latitude)); tr = Float64.(fh["$r/psi_depth"][n, :, basin]);
                                                   maximum(reverse(cumsum(reverse(tr)))) / 1e6)
max_sigma_overturning(fh, r, lat, latitude, basin) = (n = argmin(abs.(lat .- latitude)); maximum(cumsum(Float64.(fh["$r/psi_sigma2"][n, :, basin]))) / 1e6)

function fig_amoc()
    fig = Figure(size=(1500, 950), fontsize=15)
    obs = (("RAPID 26.5° N", 26.5, 16.9, 4.6, "RAPID 2004–2020 mean ± σ of 10-day values (Moat et al. 2023)"),
           ("SAMBA 34.5° S (shown at 33.5° S: the Atlantic basin mask starts at 34° S)", -33.5, 14.7, 8.3, "SAMBA 2009–2017 mean ± σ of daily values (Kersalé et al. 2020)"))
    for (r, (name, latitude, μ, σ, ref)) in enumerate(obs)
        ax = Axis(fig[r, 1]; title="Atlantic overturning: $name", xlabel="model year", ylabel="Sv")
        t, ψ = overturning_records((fh, rr, lat) -> max_depth_overturning(fh, rr, lat, latitude, 2))
        _, ψσ = overturning_records((fh, rr, lat) -> max_sigma_overturning(fh, rr, lat, latitude, 2))
        hspan!(ax, μ - σ, μ + σ; color=(:gray, 0.25))
        hlines!(ax, μ; color=C_OBS, linestyle=:dash, label=ref)
        lines!(ax, t ./ YR, ψ; color=C_NE, linewidth=2, label=@sprintf("model, depth space: max over depth (mean %.1f Sv)", mean(ψ)))
        lines!(ax, t ./ YR, ψσ; color=:steelblue, linewidth=1.5, label=@sprintf("model, σ₂ space: max over σ₂ (mean %.1f Sv)", mean(ψσ)))
        axislegend(ax; position=:lb, framevisible=false, labelsize=11)
    end
    footer!(fig, "5-day means across true latitude sections (staircases of faces on the tripolar grid, latitude_transports.jl), Atlantic + Arctic basin. Depth space: northward transport above each depth, maximum over depth. " *
                 "σ₂ space: northward transport of water lighter than each σ₂, maximum over σ₂. An exact 34.5° S section (and OSNAP) comes from ocean_sections.jl once it is switched on.")
    save_out("08_amoc_rapid_samba.png", fig)
end

"""
Abyssal (Antarctic Bottom Water) overturning as in Kiss et al. (2020): the global overturning streamfunction in σ₂,
ψ(φ, σ₂) = northward transport of the water lighter than σ₂ (summed from the light end), and AABW = −min ψ over the
latitudes south of 50° S and the densities at or above 1036 kg m⁻³ (σ₂ ≥ 36.0): positive for a northward flow of
dense water at depth (and its southward return above).
"""
function aabw_kiss(fh, r, lat)
    edges = fh["sigma2_edges"]
    south = findall(<=(-50.0), lat)
    ψ = cumsum(Float64.(fh["$r/psi_sigma2"][south, :, 1]); dims=2)     # column k: water lighter than edges[k]
    dense = findall(>=(36.0), edges)
    return -minimum(ψ[:, dense]) / 1e6
end

"σ₂ transport (latitude × bin, global) south of 50° S averaged over each model year and over the whole record"
function ne_sigma_south_means()
    years = Dict{Int, Tuple{Matrix{Float64}, Float64}}(); total = nothing; w = 0.0; lat = nothing; edges = nothing
    for f in LT_FILES
        jldopen(joinpath(ROOT, "outputs", "RYF_control", f)) do fh
            lat = fh["latitudes"]; edges = fh["sigma2_edges"]
            south = lat .<= -50
            for k in keys(fh["records"])
                r = "records/$k"; s = fh["$r/density_seconds"]; s > 0 || continue
                A = s .* Float64.(fh["$r/psi_sigma2"][south, :, 1])
                y = floor(Int, (fh["$r/time"] - s / 2) / YR)
                acc, sec = get(years, y, (zeros(size(A)), 0.0)); years[y] = (acc .+ A, sec + s)
                total = something(total, zeros(size(A))) .+ A; w += s
            end
        end
    end
    return years, total ./ w, w, edges
end
aabw_of(T, edges) = (ψ = cumsum(T; dims=2)[:, 1:length(edges)]; -minimum(ψ[:, edges .>= 36.0]) / 1e6)

function fig_aabw()
    years, mean_T, seconds, edges = ne_sigma_south_means()
    t, a = overturning_records(aabw_kiss)
    fig = Figure(size=(1400, 650), fontsize=15)
    ax = Axis(fig[1, 1]; title="Abyssal overturning: −min ψ(σ₂) south of 50° S, σ₂ ≥ 36.0 (1036 kg m⁻³), Kiss et al. (2020)",
              xlabel="model year (NumericalEarth); ACCESS-OM2-01 years 2170–2179 drawn over the same span", ylabel="Sv")
    lines!(ax, t ./ YR, a; color=(C_NE, 0.25), linewidth=1, label="NumericalEarth, each 5-day ψ (inflated by eddy noise)")
    for (y, (T, sec)) in sort(collect(years); by = first)
        v = aabw_of(T ./ sec, edges)
        lines!(ax, [y, y + 1], [v, v]; color=C_NE, linewidth=4)
        text!(ax, y + 0.5, v; text=@sprintf("%.1f (%.0f%% of the year)", v, 100 * sec / YR), align=(:center, :bottom), fontsize=12, color=C_NE)
    end
    whole = aabw_of(mean_T, edges)
    hlines!(ax, whole; color=C_NE, linestyle=:dash, linewidth=2, label=@sprintf("NumericalEarth, ψ averaged over %.1f years: %.1f Sv", seconds / YR, whole))
    om2 = joinpath(OBS, "cache", "om2_aabw_kiss.csv")
    if isfile(om2)
        rows = [split(l, ",") for l in readlines(om2)[2:end]]
        yearly = [(parse(Int, r[1]), parse(Float64, r[2])) for r in rows if r[1] != "0"]
        mean10 = only(parse(Float64, r[2]) for r in rows if r[1] == "0")
        x0 = floor(t[1] / YR)
        scatter!(ax, x0 .+ range(0, (t[end] - t[1]) / YR; length=length(yearly)), last.(yearly); color=C_OM2, markersize=10,
                 label=@sprintf("ACCESS-OM2-01 RYF9091, annual means 2170–2179 (%.1f–%.1f Sv)", extrema(last.(yearly))...))
        hlines!(ax, mean10; color=C_OM2, linestyle=:dash, linewidth=2, label=@sprintf("ACCESS-OM2-01, ψ averaged over 2170–2179: %.1f Sv", mean10))
    end
    axislegend(ax; position=:lt, framevisible=false, labelsize=11)
    footer!(fig, "Thick bars: ψ averaged over each NumericalEarth model year (coverage in brackets). ψ: the transport across true latitude circles sorted by σ₂ every step (latitude_transports.jl); " *
                 "ACCESS-OM2-01: ty_trans_rho (pot. density ref. 2000 dbar), monthly means. Observational estimates of the abyssal cell: 20–50 Sv, poorly constrained.")
    save_out("09_aabw.png", fig)
end

#####
##### Biases and drift
#####

function fig_bias()
    fig = Figure(size=(1900, 1000), fontsize=14)
    for (row, v, name, cr, crd, cmap, unit) in ((1, :T, "SST", (-2, 30), (-4, 4), :thermal, "°C"), (2, :S, "SSS", (32, 38), (-1.5, 1.5), :haline, "g kg⁻¹"))
        ne = ne_on(G1, ne_annual(v == :T ? "T_0000m" : "S_0000m"))
        obs = woa(v, 0)
        _, hm = mapplot!(fig, (row, 1), G1, ne, "$(ne_label()): annual $name"; colorrange=cr, colormap=cmap)
        mapplot!(fig, (row, 2), G1, obs, "WOA23: annual $name"; colorrange=cr, colormap=cmap)
        Colorbar(fig[row, 3], hm; label=unit)
        d = ne .- obs
        _, hmd = mapplot!(fig, (row, 4), G1, d, @sprintf("model − WOA23 (mean %+.2f, RMS %.2f)", areamean(G1, d), sqrt(nanmean(d .^ 2))); colorrange=crd, colormap=:balance)
        Colorbar(fig[row, 5], hmd; label="Δ$unit")
    end
    footer!(fig, "Annual means at 1°. WOA23 decadal average; surface in-situ T ≈ Θ; practical salinity × 35.16504/35. Seasonal versions: figures/RYF_control/compare/sst_seasonal_NE.png and sss_seasonal_NE.png.")
    save_out("sst_sss_bias_vs_WOA23.png", fig)
end

"WOA23 global layer-mean potential temperature for the model's layers"
function woa_layer_means(layers)
    T, depth, bnds, lat = NCDataset(joinpath(OBS, "woa23", "woa23_decav_t00_01.nc")) do ds
        nan.(ds["t_an"][:, :, :, 1]), Float64.(ds["depth"][:]), Float64.(ds["depth_bnds"][:, :]), Float64.(ds["lat"][:])
    end
    S = NCDataset(ds -> nan.(ds["s_an"][:, :, :, 1]), joinpath(OBS, "woa23", "woa23_decav_s00_01.nc"))
    w = cosd.(lat)
    out = Float64[]
    for (top, bottom) in layers
        num = 0.0; den = 0.0
        for k in eachindex(depth)
            dz = max(0, min(bnds[2, k], bottom) - max(bnds[1, k], top)); dz > 0 || continue
            for j in eachindex(lat), i in 1:size(T, 1)
                (isfinite(T[i, j, k]) && isfinite(S[i, j, k])) || continue
                num += w[j] * dz * potential_temperature(T[i, j, k], S[i, j, k], depth[k]); den += w[j] * dz
            end
        end
        push!(out, num / den)
    end
    return out
end

function fig_hovmoller()
    years, heat, _, vols = layer_series(FINE_LAYERS)
    model = reduce(hcat, [heat[n] ./ vols[n] for n in eachindex(FINE_LAYERS)])     # year × layer
    obs = woa_layer_means(FINE_LAYERS)
    D = model .- obs'
    labels = [isinf(b) ? "1000 m–bottom" : "$(t)–$(b) m" for (t, b) in FINE_LAYERS]
    fig = Figure(size=(1500, 650), fontsize=15)
    ax = Axis(fig[1, 1]; title="Layer-mean Θ, model − WOA23", xlabel="model year", yticks=(1:length(labels), labels))
    hm = heatmap!(ax, years .+ 0.5, 1:length(labels), D; colormap=:balance, colorrange=(-1.5, 1.5))
    ax.yreversed = true
    Colorbar(fig[1, 2], hm; label="°C")
    footer!(fig, "Global volume means of each layer (annual-mean maps) minus WOA23 (decadal average, potential temperature from Bryden 1973). Layers are uneven; the full-depth version needs the horizontal-mean profile output.")
    save_out("hovmoller_layer_theta_minus_WOA23.png", fig)
end

fig_surface_series() = fig_global()          # combined into 03_global_heat_salt_sst_sss.png

#####
##### Run
#####

const NEEDS_SURFACE = Set(["ke", "pv", "speed"])
for s in SECTIONS_TO_RUN
    if s in NEEDS_SURFACE && isempty(surface_files())
        @warn "Section $s skipped: no surface 5-day files yet (ryf_extract_years.sh)"; continue
    end
    try
        s == "mld" && fig_mld_dbm()
        s == "layers" && fig_layers()
        s == "global" && fig_global()
        s == "zonal" && fig_zonal()
        s == "seaice" && (fig_seaice_maps(); fig_seaice())
        s == "ke" && fig_ke()
        s == "moc" && fig_moc()
        s == "amoc" && fig_amoc()
        s == "aabw" && fig_aabw()
        s == "pv" && fig_pv()
        s == "ssh" && (fig_ssh(); isempty(surface_files()) || fig_ssh_variability())
        s == "speed" && fig_speed_drifters()
        s == "bias" && fig_bias()
        s == "hovmoller" && fig_hovmoller()
        s == "surface" && fig_surface_series()
    catch err
        @error "Section $s failed" exception=(err, catch_backtrace())
    end
end
