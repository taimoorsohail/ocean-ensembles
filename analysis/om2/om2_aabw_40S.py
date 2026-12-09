"""ACCESS-OM2-01 RYF9091 (COSIMA run, /g/data/cj50 behind /g/data/ik11) abyssal overturning for ryf_diagnostics.jl
(item 9), as in Kiss et al. (2020): the global overturning streamfunction in potential density (σ₂ + 1000),
ψ(φ, ρ) = northward transport of the water lighter than ρ (ty_trans_rho summed over longitude and from the light
end), and AABW = −min ψ over the latitudes south of 50° S and the densities at or above 1036 kg/m³.
Computed for each annual-mean ψ of the last ten years (2170–2179, outputs 1076–1115) and for their ten-year mean.
Writes a CSV: year, AABW (Sv); the year 0 row is the ten-year mean ψ.
Run on Gadi:  qsub om2_aabw_40S.pbs   (or python3 om2_aabw_40S.py <output.csv>)"""
import sys
import numpy as np
import netCDF4 as nc

run = "/g/data/cj50/access-om2/raw-output/access-om2-01/01deg_jra55v13_ryf9091"
out = sys.argv[1] if len(sys.argv) > 1 else "om2_aabw_kiss.csv"
RHO0 = 1035.0                                     # MOM5's reference density: kg/s → m³/s
annual = {}                                       # year → [sum of monthly zonal transports (row, ρ), months]
rho = None
for o in range(1076, 1116):
    with nc.Dataset(f"{run}/output{o}/ocean/ocean.nc") as ds:
        v = ds.variables["ty_trans_rho"]
        y = ds.variables["grid_yu_ocean"][:]
        rows = np.where(y <= -50.0)[0]
        rho = ds.variables["potrho"][:]
        t = ds.variables["time"]
        dates = nc.num2date(t[:], t.units, getattr(t, "calendar", "noleap"))
        T = np.ma.filled(v[:, :, rows[0]:rows[-1] + 1, :], 0.0).sum(axis=3)    # time × ρ × row
        for n, d in enumerate(dates):
            s = annual.setdefault(d.year, [0.0, 0])
            s[0] = s[0] + T[n].T / RHO0 / 1e6                                    # row × ρ, Sv
            s[1] += 1
    print(f"output{o} done", flush=True)

dense = rho >= 1036.0
def aabw(Z):
    psi = np.cumsum(Z, axis=1)                    # transport of the water in this class and all lighter ones
    return float(-psi[:, dense].min())

lines = ["year,aabw_Sv"]
means = []
for year in sorted(annual):
    total, months = annual[year]
    if months < 12:
        continue
    means.append(total / months)
    lines.append(f"{year},{aabw(total / months):.3f}")
lines.append(f"0,{aabw(sum(means) / len(means)):.3f}")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
