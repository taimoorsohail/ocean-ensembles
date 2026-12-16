using CairoMakie
const FileIO = CairoMakie.FileIO
D = "/tmp/claude-17351/s/859822262002/scratchpad/deck"
page = FileIO.load("/tmp/claude-17351/s/859822262002/scratchpad/hogg_pdf/p5hi-05.png")
FileIO.save(joinpath(D, "hogg_fig1.png"), page[230:1030, 80:1590])
eqs = Dict(
 "eq_ubar" => L"\overline{u}_m(x,y,t) = a_m(x,y) + b_m(x,y)\,t",
 "eq_vbar" => L"\overline{v}_m(x,y,t) = c_m(x,y) + d_m(x,y)\,t",
 "eq_uprime" => L"u'_m = u_m - \overline{u}_m",
 "eq_vprime" => L"v'_m = v_m - \overline{v}_m",
 "eq_eke" => L"E_m = \frac{1}{2}\left((u'_m)^2 + (v'_m)^2\right)",
 "eq_ug" => L"u_m = -\frac{g}{f}\,\frac{\partial \eta_m}{\partial y}",
 "eq_vg" => L"v_m = \frac{g}{f}\,\frac{\partial \eta_m}{\partial x}",
 "eq_etap" => L"\eta'_m = \eta_m - (\alpha_m + \beta_m\,t)",
 "eq_ugp" => L"u'_m = -\frac{g}{f}\,\frac{\partial \eta'_m}{\partial y},\quad v'_m = \frac{g}{f}\,\frac{\partial \eta'_m}{\partial x}",
)
for (k, s) in eqs
    fig = Figure(size = (10, 10), backgroundcolor = :transparent)
    l = Label(fig[1, 1], s; fontsize = 60, color = RGBf(0.13, 0.16, 0.22), padding = (4, 4, 4, 4))
    resize_to_layout!(fig)
    save(joinpath(D, "$k.png"), fig; px_per_unit = 2)
end
println("done")
