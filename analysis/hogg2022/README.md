# Hogg et al. (2022) replication and eddy heat flux analysis

Scripts for comparing forced and intrinsic Southern Ocean eddy kinetic energy (EKE) and eddy heat flux in the 1/6° IAF
ensemble with Hogg et al. (2022, JGR Oceans, doi:10.1029/2022JC018440). Run from `/data/gpfs/projects/punim2499/taimoor` with
`julia -t 8 --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/<script>.jl`.
Most scripts take `EDDY=ryfdrift_mean` (the agreed method) and `REPLOT=true` (redraw from saved maps).

## Agreed eddy method (2026-12-15)
- u_m = u − (RYF control's 5-day climatology for that day of the year) − (RYF control's linear drift), using RYF model
  years ~85–95; then u' = u_m − its time mean over the whole record. The same for v and T (`ryf_clim.jl`).
- EKE = ½(u'² + v'²); eddy heat flux = ρ₀c_p v'T'.
- Forced and intrinsic split (Fig 6): centred 365-day rolling means of the 5-day values; σ²_F = time variance (n − 1) of
  the ensemble mean; σ²_I = variance across members (n − 1), averaged in time; R_i = σ²_I/(σ²_I + σ²_F); no ε²/N
  correction; statistics at each grid point, then averaged into 4° × 4° boxes.

## Main scripts
- `extract_so_vel.jl`, `extract_so_ssh.jl`, `run_hogg_extraction.sh`, `fetch_so_ssh.sh`, `ryf_vel_extract.sh`: cut the
  Southern Ocean fields out of the 5-day output (members and RYF control, all saved depths).
- `ryf_clim.jl`: RYF climatology and drift (surface and every depth) and the subtraction used by all scripts below.
- `hogg_fig1_surface.jl`, `hogg_fig2.jl`, `hogg_fig6.jl`, `hogg_fig6_levels.jl`: Hogg Figs 1, 2 and 6 (surface and depth).
- `hogg_fig1_matched.jl`, `hogg_fig6_matched.jl`: the same drawn on Hogg's exact canvases, for flicking between slides.
- `hogg_eht_maps.jl`: eddy heat flux Fig 1 and Fig 6 at every depth, with R_i signed by the flux direction.
- `eht_fig1_matched.jl`, `eht_fig6_matched.jl`: those on fixed canvases (circles do not move between depths).
- `eht_latitude_levels.jl`: eddy heat transport around latitude circles at each depth.
- `eke_ehf_depth_correlation.jl`: does the eddy heat flux follow EKE at each depth (correlations, slopes, R_i).
- `speed_ryf_detrend_series.jl`: check of the de-drifting on area-mean surface speed.
- `ohc_control_members_branch.jl`: ocean heat content of the control and members.
- `ssh_ehf_test.jl`, `ssh_ehf_streamwise.jl`: test of the Foppert et al. (2017) SSH proxy for eddy heat flux.
- `deck/`: the script that built the slide deck (paths point to a temporary folder; kept as a record).
