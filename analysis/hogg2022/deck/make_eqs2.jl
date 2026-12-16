using CairoMakie
D = "/tmp/claude-17351/s/859822262002/scratchpad/deck"
eqs = Dict(
 "eq_um" => L"u_m(t) = u(t) - \overline{u}^{RYF}(d(t)) - b_u^{RYF}\,(\tau_m(t) - \bar{\tau})",
 "eq_vm" => L"v_m(t) = v(t) - \overline{v}^{RYF}(d(t)) - b_v^{RYF}\,(\tau_m(t) - \bar{\tau})",
 "eq_up2" => L"u'_m(t) = u_m(t) - \langle u_m \rangle_t",
 "eq_vp2" => L"v'_m(t) = v_m(t) - \langle v_m \rangle_t",
 "eq_roll" => L"\tilde{E}_m(t) = \frac{1}{73}\sum_{k=-36}^{36} E_m(t+k\,\Delta t),\quad \Delta t = 5\,\mathrm{days}",
 "eq_Tm" => L"T_m(t) = T(t) - \overline{T}^{RYF}(d(t)) - b_T^{RYF}\,(\tau_m(t) - \bar{\tau}),\quad T'_m = T_m - \langle T_m \rangle_t",
 "eq_ehf" => L"F_m(t) = \rho_0 c_p\, v'_m(t)\, T'_m(t)",
 "eq_sF" => L"\sigma_F^2 = \mathrm{var}_t\left(\frac{1}{N}\sum_{m=1}^{N} \tilde{E}_m(t)\right)",
 "eq_sI" => L"\sigma_I^2 = \left\langle \mathrm{var}_m\left(\tilde{E}_m(t)\right) \right\rangle_t",
 "eq_Ri" => L"R_i = \frac{\sigma_I^2}{\sigma_I^2 + \sigma_F^2}",
)
for (k, s) in eqs
    (isempty(ARGS) || k in ARGS) || continue
    fig = Figure(size = (10, 10), backgroundcolor = :transparent)
    Label(fig[1, 1], s; fontsize = 60, color = RGBf(0.13, 0.16, 0.22), padding = (4, 4, 4, 4))
    resize_to_layout!(fig); save(joinpath(D, "$k.png"), fig; px_per_unit = 2)
end
println("done")
