"""ACCESS-OM2-01 RYF9091 (COSIMA, /g/data/ik11) abyssal overturning at 40° S through the whole run, for the
comparison in ryf_diagnostics.jl (item 9). Kiss et al. (2020) definition: minus the minimum, over potential-density
(σ₂ + 1000) classes at or above 1036 kg/m³, of the global overturning in density space summed from the light end.
Writes a CSV: model days since 1900-01-01, AABW (Sv), one row per month.
Run on Gadi:  qsub om2_aabw_40S.pbs   (or python3 om2_aabw_40S.py <output.csv>)"""
import glob, os, sys
import numpy as np
import netCDF4 as nc

run = "/g/data/ik11/outputs/access-om2-01/01deg_jra55v13_ryf9091"
out = sys.argv[1] if len(sys.argv) > 1 else "om2_aabw_40S.csv"
dirs = sorted(glob.glob(f"{run}/output[0-9]*"), key=lambda d: int(d.rsplit("output", 1)[1]))
print(len(dirs), "output folders", flush=True)
rows = []
for d in dirs:
    f = f"{d}/ocean/ocean.nc"
    if not os.path.exists(f):
        continue
    with nc.Dataset(f) as ds:
        if "ty_trans_rho" not in ds.variables:
            continue
        v = ds.variables["ty_trans_rho"]
        ydim = v.dimensions[2]
        y = ds.variables[ydim][:]
        j = int(np.argmin(np.abs(y - (-40.0))))
        rho = ds.variables[v.dimensions[1]][:]
        scale = 1.0 if "Sv" in getattr(v, "units", "") else 1.0 / 1035e6       # kg/s -> Sv if needed
        t = ds.variables["time"][:]
        T = np.ma.filled(v[:, :, j, :], 0.0).sum(axis=2) * scale            # time x rho
        psi = np.cumsum(T, axis=1)                                          # light to dense
        dense = rho >= 1036.0
        for n in range(T.shape[0]):
            rows.append((float(t[n]), float(-psi[n, dense].min())))
    print(os.path.basename(d), len(rows), flush=True)
np.savetxt(out, np.array(rows), delimiter=",", header="days_since_1900,aabw_40S_Sv", comments="")
print("wrote", out)
