"""Production functions."""

import symengine as sme

import ceptr.constants as cc
import ceptr.utilities as cu
import ceptr.writer as cw


def declare_shared(fstream, mechanism, species_info, reactions):
    """Declare what several of the reactions share, and return the names.

    The enhancements and their logarithms (see
    cu.declare_shared_enhancements) and ln(Fcent) (see
    cu.declare_shared_fcents), counted over the reactions written.
    """
    reactions = list(reactions)
    tb_names, log_names = cu.declare_shared_enhancements(
        fstream,
        reactions,
        lambda r: enhancement_d_with_qss(mechanism, species_info, r),
    )
    return tb_names, log_names, cu.declare_shared_fcents(fstream, reactions)


def written_reactions(mechanism, species_info, reaction_info):
    """Return the reactions productionRate writes: not those of QSS species only."""
    return (
        r
        for r in map(mechanism.reaction, reaction_info.idxmap)
        if not cu.only_qss_species(species_info, r)
    )


def production_rate(
    fstream,
    mechanism,
    species_info,
    reaction_info,
    syms=None,
):
    """Write production rate."""
    n_species = species_info.n_species
    n_qss_species = species_info.n_qssa_species
    n_reactions = mechanism.n_reactions

    assert len(reaction_info.index) == 7

    # qdot
    cw.writer(fstream)
    cw.writer(
        fstream,
        cw.comment(
            "GPU version of productionRate: no more use of thermo namespace vectors "
        ),
    )
    if n_reactions > 0:
        if n_qss_species > 0:
            cw.writer(
                fstream,
                "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void"
                " comp_qfqr(amrex::Real *  qf, amrex::Real * qr, const"
                " amrex::Real * sc, const amrex::Real * sc_qss, const"
                " amrex::Real T, const amrex::Real invT,"
                " [[maybe_unused]] const amrex::Real logT)",
            )
        else:
            cw.writer(
                fstream,
                "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void"
                " comp_qfqr(amrex::Real *  qf, amrex::Real * qr, const"
                " amrex::Real * sc, const amrex::Real * /*sc_qss*/,const"
                " amrex::Real T, const amrex::Real invT,"
                " [[maybe_unused]] const amrex::Real logT)",
            )
    else:
        cw.writer(
            fstream,
            "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void comp_qfqr(amrex::Real *"
            " /*qf*/, amrex::Real * /*qr*/, const amrex::Real * /*sc*/, const"
            " amrex::Real * /*sc_qss*/, const amrex::Real /*T*/, const amrex::Real"
            " /*invT*/, const amrex::Real /*logT*/)",
        )
    cw.writer(fstream, "{")

    if n_reactions > 0:
        # nclassd = n_reactions - nspecial
        # nCorr   = n3body + ntroe + nsri + nlindemann

        # reacs are sorted here
        for orig_idx, idx in reaction_info.idxmap.items():
            cw.writer(fstream)
            reaction = mechanism.reaction(orig_idx)
            cw.writer(
                fstream,
                cw.comment(f"reaction {orig_idx}: {reaction.equation}"),
            )
            if bool(reaction.orders):
                string = cu.qss_sorted_phase_space(
                    mechanism, species_info, reaction, reaction.orders
                )
                cw.writer(
                    fstream,
                    f"qf[{idx}] = {string};",
                )
            else:
                string = cu.qss_sorted_phase_space(
                    mechanism,
                    species_info,
                    reaction,
                    reaction.reactants,
                )
                cw.writer(
                    fstream,
                    f"qf[{idx}] = {string};",
                )

            if reaction.reversible:
                string = cu.qss_sorted_phase_space(
                    mechanism,
                    species_info,
                    reaction,
                    reaction.products,
                )
                cw.writer(
                    fstream,
                    f"qr[{idx}] = {string};",
                )
            else:
                cw.writer(fstream, f"qr[{idx}] = 0.0;")

        cw.writer(fstream)

        # Mixt concentration for PD & TB
        cw.writer(fstream, cw.comment("compute the mixture concentration"))
        cw.writer(fstream, "[[maybe_unused]] amrex::Real mixture = 0.0;")
        cw.writer(fstream, f"for (int i = 0; i < {n_species}; ++i) {{")
        cw.writer(fstream, "mixture += sc[i];")
        cw.writer(fstream, "}")
        cw.writer(fstream)
        if species_info.n_qssa_species > 0:
            cw.writer(
                fstream,
                f"for (int i = 0; i < {species_info.n_qssa_species}; ++i)",
            )
            cw.writer(fstream, "{")
            cw.writer(fstream, "mixture += sc_qss[i];")
            cw.writer(fstream, "}")
            cw.writer(fstream)
        tb_names, log_names, fcent_names = declare_shared(
            fstream,
            mechanism,
            species_info,
            map(mechanism.reaction, reaction_info.idxmap),
        )

        # Kc stuff
        cw.writer(fstream, cw.comment("compute the Gibbs free energy"))
        cw.writer(fstream, f"amrex::Real g_RT[{species_info.n_species}];")
        cw.writer(fstream, "gibbs(g_RT, T);")
        if species_info.n_qssa_species > 0:
            cw.writer(
                fstream,
                f"amrex::Real g_RT_qss[{species_info.n_qssa_species}];",
            )
            cw.writer(fstream, "gibbs_qss(g_RT_qss, T);")
        cu.write_gibbs_exp(fstream, mechanism, species_info)

        cw.writer(fstream)

        cw.writer(
            fstream,
            cw.comment("reference concentration: P_atm / (RT) in inverse mol/m^3"),
        )
        cw.writer(
            fstream,
            f"amrex::Real refC = {cc.Patm_pa:g} / {cc.R_si:.15g} * invT;",
        )
        cw.writer(fstream, "[[maybe_unused]] amrex::Real refCinv = 1 / refC;")

        cw.writer(fstream)

        # kfs
        cw.writer(fstream, cw.comment("Evaluate the kfs"))
        cw.writer(fstream, "[[maybe_unused]] amrex::Real k_f, Corr;")
        cw.writer(fstream)

        # Loop like you're going through them in the mech.Linp order
        for orig_idx, idx in sorted(reaction_info.idxmap.items()):
            reaction = mechanism.reaction(orig_idx)

            kc_e = cu.kc_exp(mechanism, species_info, reaction, -1)
            kc_conv_inv = cu.fkc_conv_inv(reaction)

            rp = cu.rate_params(mechanism, reaction)
            third_body = rp.third_body
            falloff = rp.falloff
            is_troe = rp.is_troe
            pef, beta, ae = rp.pef, rp.beta, rp.ae
            low_pef, low_beta, low_ae = rp.low_pef, rp.low_beta, rp.low_ae
            plog_sums = rp.plog_sums
            if rp.is_troe:
                troe = rp.falloff_coeffs

            cw.writer(
                fstream,
                cw.comment(f"reaction {orig_idx}:  {reaction.equation}"),
            )
            k_f, _, _ = cu.forward_rate_code(pef, beta, ae, plog_sums)
            cw.writer(fstream, f"k_f = {k_f};")

            alpha = None
            if not third_body and not falloff:
                cw.writer(fstream, f"qf[{idx}] *= k_f;")
            elif cu.is_explicit_collider(reaction):
                # TB of A + B + C = AB + C
                cw.writer(fstream, f"qf[{idx}] *= k_f;")
            elif not falloff:
                alpha = enhancement_d_with_qss(mechanism, species_info, reaction)
                alpha = tb_names.get(alpha, alpha)
                cw.writer(fstream, f"Corr  = {alpha};")
                cw.writer(fstream, f"qf[{idx}] *= Corr * k_f;")
            else:
                # Falloff, TB
                alpha = enhancement_d_with_qss(mechanism, species_info, reaction)
                alpha = tb_names.get(alpha, alpha)
                cu.write_falloff(
                    fstream, False, alpha, reaction, rp, "k_f", log_names, fcent_names
                )
                cw.writer(fstream, f"qf[{idx}] *= Corr * k_f;")

            # An irreversible reaction keeps qr = 0: 0 times an exponential
            # that overflows would be NaN
            if not reaction.reversible:
                pass
            elif kc_conv_inv:
                if alpha is None:
                    cw.writer(
                        fstream,
                        f"qr[{idx}] *= k_f * {kc_e} * ({kc_conv_inv});",
                    )
                else:
                    cw.writer(
                        fstream,
                        f"qr[{idx}] *= Corr * k_f * {kc_e} * ({kc_conv_inv});",
                    )
            else:
                if alpha is None:
                    cw.writer(
                        fstream,
                        f"qr[{idx}] *= k_f * {kc_e};",
                    )
                else:
                    cw.writer(
                        fstream,
                        f"qr[{idx}] *= Corr * k_f * {kc_e};",
                    )

        cw.writer(fstream)

    cw.writer(fstream)
    cw.writer(fstream, "}")

    cw.writer(fstream)

    # main function
    if n_reactions > 0:
        cw.writer(
            fstream,
            "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void "
            " productionRate(amrex::Real * AMREX_RESTRICT wdot,"
            " const amrex::Real * AMREX_RESTRICT sc, const amrex::Real T)",
        )
    else:
        cw.writer(
            fstream,
            "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void "
            " productionRate(amrex::Real * wdot, const amrex::Real *"
            " /*sc*/, const amrex::Real /*T*/)",
        )
    cw.writer(fstream, "{")

    if n_reactions == 0:
        cw.writer(fstream)
    else:
        cw.writer(fstream, "const amrex::Real invT = 1.0 / T;")
        cw.writer(fstream, "[[maybe_unused]] const amrex::Real logT = log(T);")
        cw.writer(fstream)
        cw.writer(
            fstream,
            cw.comment("reference concentration: P_atm / (RT) in inverse mol/m^3"),
        )
        cw.writer(
            fstream,
            f"const amrex::Real refC = {cc.Patm_pa:g} / {cc.R_si:.15g} * invT;",
        )
        cw.writer(fstream, "[[maybe_unused]] const amrex::Real refCinv = 1 / refC;")

    cw.writer(fstream)
    cw.writer(fstream, f"for (int i = 0; i < {n_species}; ++i) {{")
    cw.writer(fstream, "wdot[i] = 0.0;")
    cw.writer(fstream, "}")
    cw.writer(fstream)

    # initialize the symbolic wdot array
    for i in range(n_species):
        syms.wdot_smp[i] = 0.0

    # initialize the symbolic jacobian array
    for i in range(n_species * (n_species + 1)):
        syms.jac_smp[i] = 0.0

    if n_reactions > 0:
        # nclassd = n_reactions - nspecial
        # nCorr   = n3body + ntroe + nsri + nlindemann

        # Mixt concentration for PD & TB
        cw.writer(fstream, cw.comment("compute the mixture concentration"))
        cw.writer(fstream, "[[maybe_unused]] amrex::Real mixture = 0.0;")
        cw.writer(fstream, f"for (int i = 0; i < {n_species}; ++i) {{")
        cw.writer(fstream, "mixture += sc[i];")
        cw.writer(fstream, "}")
        cw.writer(fstream)

        # Kc stuff
        cw.writer(fstream, cw.comment("compute the Gibbs free energy"))
        cw.writer(fstream, f"amrex::Real g_RT[{species_info.n_species}];")
        cw.writer(fstream, "gibbs(g_RT, T);")
        if species_info.n_qssa_species > 0:
            cw.writer(
                fstream,
                f"amrex::Real g_RT_qss[{species_info.n_qssa_species}];",
            )
            cw.writer(fstream, "gibbs_qss(g_RT_qss, T);")
        cu.write_gibbs_exp(fstream, mechanism, species_info)
        cw.writer(fstream)

        if species_info.n_qssa_species > 0:
            cw.writer(
                fstream,
                f"amrex::Real sc_qss[{max(1, species_info.n_qssa_species)}];",
            )
            cw.writer(
                fstream,
                f"amrex::Real kf_qss[{reaction_info.n_qssa_reactions}],"
                f" qf_qss[{reaction_info.n_qssa_reactions}],"
                f" qr_qss[{reaction_info.n_qssa_reactions}];",
            )
            cw.writer(fstream, cw.comment("Fill sc_qss here"))
            cw.writer(fstream, "comp_k_f_qss(T, invT, logT, kf_qss);")
            # cw.writer(fstream,"comp_Kc_qss(invT, g_RT, g_RT_qss, Kc_qss);")
            cw.writer(
                fstream,
                "comp_qss_coeff(kf_qss, qf_qss, qr_qss, sc, T, g_RT, g_RT_qss);",
            )
            cw.writer(fstream, "comp_sc_qss(sc_qss, qf_qss, qr_qss);")
            cw.writer(fstream)

        tb_names, log_names, fcent_names = declare_shared(
            fstream,
            mechanism,
            species_info,
            written_reactions(mechanism, species_info, reaction_info),
        )

        # Loop like you're going through them in the mech.Linp order
        for orig_idx, _ in reaction_info.idxmap.items():
            reaction = mechanism.reaction(orig_idx)
            if cu.only_qss_species(species_info, reaction):
                # no wdot to update
                continue
            # Without its forward reaction, qf is not written
            remove_forward = cu.is_remove_forward(reaction_info, orig_idx)
            cw.writer(fstream, "{")
            if bool(reaction.orders):
                forward_sc, forward_sc_smp = cu.qss_sorted_phase_space(
                    mechanism, species_info, reaction, reaction.orders, syms
                )
            else:
                forward_sc, forward_sc_smp = cu.qss_sorted_phase_space(
                    mechanism, species_info, reaction, reaction.reactants, syms
                )
            if reaction.reversible:
                reverse_sc, reverse_sc_smp = cu.qss_sorted_phase_space(
                    mechanism, species_info, reaction, reaction.products, syms
                )
            else:
                reverse_sc = "0.0"
                reverse_sc_smp = 0.0

            kc_exp_arg, kc_exp_arg_smp = cu.sorted_kc_exp_arg(
                mechanism, species_info, reaction, syms
            )

            kc_e = cu.kc_exp(mechanism, species_info, reaction, -1)
            kc_conv_inv, kc_conv_inv_smp = cu.fkc_conv_inv(reaction, syms)

            rp = cu.rate_params(mechanism, reaction)
            third_body = rp.third_body
            falloff = rp.falloff
            is_troe = rp.is_troe
            pef, beta, ae = rp.pef, rp.beta, rp.ae
            low_pef, low_beta, low_ae = rp.low_pef, rp.low_beta, rp.low_ae
            plog_sums = rp.plog_sums
            if rp.is_troe:
                troe = rp.falloff_coeffs
            if falloff:
                low_beta = syms.convert_number_to_int(low_beta)

            beta = syms.convert_number_to_int(beta)

            cw.writer(
                fstream,
                cw.comment(f"reaction {orig_idx}:  {reaction.equation}"),
            )
            k_f, _, k_f_smp = cu.forward_rate_code(pef, beta, ae, plog_sums, syms)
            cw.writer(fstream, f"const amrex::Real k_f = {k_f};")

            alpha = None
            if not third_body and not falloff:
                qf_smp = k_f_smp * forward_sc_smp
            elif cu.is_explicit_collider(reaction):
                qf_smp = k_f_smp * forward_sc_smp
            elif not falloff:
                alpha, alpha_smp = enhancement_d_with_qss(
                    mechanism, species_info, reaction, syms
                )
                alpha = tb_names.get(alpha, alpha)
                cw.writer(fstream, f"const amrex::Real Corr = {alpha};")
                corr_smp = alpha_smp
                qf_smp = corr_smp * k_f_smp * forward_sc_smp
            else:
                alpha, alpha_smp = enhancement_d_with_qss(
                    mechanism, species_info, reaction, syms
                )
                alpha = tb_names.get(alpha, alpha)
                cu.write_falloff(
                    fstream, True, alpha, reaction, rp, "k_f", log_names, fcent_names
                )
                redp_smp = alpha_smp / k_f_smp * low_pef.m
                coeff = (1.0 / cc.Rc / cc.ureg.kelvin * low_ae).magnitude
                redp_smp *= sme.exp(low_beta * syms.logT_smp - coeff * syms.invT_smp)
                if is_troe:
                    f_smp = redp_smp / (1.0 + redp_smp)
                    corr_smp = f_smp * cu.troe_smp(troe, redp_smp, syms)
                else:
                    corr_smp = redp_smp / (1.0 + redp_smp)
                qf_smp = corr_smp * k_f_smp * forward_sc_smp
            if not remove_forward:
                factor = "" if alpha is None else "Corr * "
                cw.writer(
                    fstream, f"const amrex::Real qf = {factor}k_f * ({forward_sc});"
                )
            if kc_conv_inv:
                if alpha is None:
                    if reverse_sc_smp == 0:
                        cw.writer(
                            fstream,
                            "const amrex::Real qr = 0.0;",
                        )
                    else:
                        cw.writer(
                            fstream,
                            "const amrex::Real qr = k_f *"
                            f" {kc_e} * ({kc_conv_inv}) *"
                            f" ({reverse_sc});",
                        )
                    qr_smp = (
                        k_f_smp
                        * sme.exp(-(kc_exp_arg_smp))
                        * (kc_conv_inv_smp)
                        * (reverse_sc_smp)
                    )
                elif reverse_sc_smp == 0:
                    cw.writer(fstream, "const amrex::Real qr = 0.0;")
                    qr_smp = 0.0
                else:
                    cw.writer(
                        fstream,
                        "const amrex::Real qr = Corr * k_f *"
                        f" {kc_e} * ({kc_conv_inv}) *"
                        f" ({reverse_sc});",
                    )
                    qr_smp = (
                        corr_smp
                        * k_f_smp
                        * sme.exp(-kc_exp_arg_smp)
                        * (kc_conv_inv_smp)
                        * (reverse_sc_smp)
                    )
            else:
                if alpha is None:
                    if reverse_sc_smp == 0.0:
                        cw.writer(
                            fstream,
                            "const amrex::Real qr = 0.0;",
                        )
                    else:
                        cw.writer(
                            fstream,
                            f"const amrex::Real qr = k_f * {kc_e} * ({reverse_sc});",
                        )
                    qr_smp = k_f_smp * sme.exp(-(kc_exp_arg_smp)) * reverse_sc_smp
                elif reverse_sc_smp == 0.0:
                    cw.writer(fstream, "const amrex::Real qr = 0.0;")
                    qr_smp = 0.0
                else:
                    cw.writer(
                        fstream,
                        f"const amrex::Real qr = Corr * k_f * {kc_e} * ({reverse_sc});",
                    )
                    qr_smp = (
                        corr_smp * k_f_smp * sme.exp(-(kc_exp_arg_smp)) * reverse_sc_smp
                    )

            if remove_forward:
                cw.writer(fstream, cw.comment("Remove forward reaction"))
                cw.writer(fstream, "const amrex::Real qdot = - qr;")
                qdot_smp = -qr_smp
            else:
                cw.writer(fstream, "const amrex::Real qdot = qf - qr;")
                qdot_smp = qf_smp - qr_smp

            reaction = mechanism.reaction(orig_idx)
            lst_reactants = [(k, v) for k, v in reaction.reactants.items()]
            lst_products = [(k, v) for k, v in reaction.products.items()]
            # Each (species, coefficient) once, in a fixed order: the sort
            # below keeps it for a species on both sides of the reaction
            all_agents = list(dict.fromkeys(lst_reactants + lst_products))
            agents = []
            # remove QSS species from agents
            for symbol, coefficient in all_agents:
                if symbol not in species_info.qssa_species_list:
                    agents.append((symbol, coefficient))
            dict_species = {v: i for i, v in enumerate(species_info.all_species_list)}
            agents = sorted(
                agents,
                key=lambda v, dict_species=dict_species: dict_species[v[0]],
            )
            # Check for duplicates
            assert len(agents) == len(set(agents)), (
                f"Reaction {reaction} contains duplicate agents"
            )
            # note that a species might appear as both reactant and product
            # a species might also appear twice or more on on each side
            # agents is a set that contains unique (symbol, coefficient)
            for a in agents:
                symbol, coefficient = a
                for b in reaction.reactants:
                    if b == a[0] and reaction.reactants[b] == a[1]:
                        if coefficient == 1.0:
                            cw.writer(
                                fstream,
                                f"wdot[{species_info.ordered_idx_map[symbol]}]"
                                " -= qdot;",
                            )
                            syms.wdot_smp[species_info.ordered_idx_map[symbol]] -= (
                                qdot_smp
                            )
                        else:
                            cw.writer(
                                fstream,
                                f"wdot[{species_info.ordered_idx_map[symbol]}]"
                                f" -= {cu.format_number(coefficient)} * qdot;",
                            )
                            coefficient = syms.convert_number_to_int(coefficient)
                            syms.wdot_smp[species_info.ordered_idx_map[symbol]] -= (
                                coefficient * qdot_smp
                            )
                for b in reaction.products:
                    if b == a[0] and reaction.products[b] == a[1]:
                        if coefficient == 1.0:
                            cw.writer(
                                fstream,
                                f"wdot[{species_info.ordered_idx_map[symbol]}]"
                                " += qdot;",
                            )
                            syms.wdot_smp[species_info.ordered_idx_map[symbol]] += (
                                qdot_smp
                            )
                        else:
                            cw.writer(
                                fstream,
                                f"wdot[{species_info.ordered_idx_map[symbol]}]"
                                f" += {cu.format_number(coefficient)} * qdot;",
                            )
                            coefficient = syms.convert_number_to_int(coefficient)
                            syms.wdot_smp[species_info.ordered_idx_map[symbol]] += (
                                coefficient * qdot_smp
                            )

            cw.writer(fstream, "}")
            cw.writer(fstream)

    cw.writer(fstream)

    cw.writer(fstream, "}")

    cw.writer(fstream)


def production_rate_light(fstream, mechanism, species_info, reaction_info):
    """Write low memory production rate."""
    n_species = species_info.n_species
    n_reactions = mechanism.n_reactions

    assert len(reaction_info.index) == 7

    # i3body = reaction_info.index[3:5]
    # isimple = reaction_info.index[4:6]
    # ispecial = reaction_info.index[5:7]

    # n3body = i3body[1] - i3body[0]
    # nsimple = isimple[1] - isimple[0]
    # nspecial = ispecial[1] - ispecial[0]

    # qdot
    cw.writer(fstream)
    cw.writer(
        fstream,
        cw.comment(
            "GPU version of productionRate: no more use of thermo namespace vectors "
        ),
    )
    # main function
    cw.writer(
        fstream,
        "AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void "
        "productionRate_light("
        "amrex::Real * wdot,"
        "amrex::Real * sc,"
        "amrex::Real * g_RT,"
        "amrex::Real * g_RT_qss,"
        "amrex::Real * sc_qss,"
        "amrex::Real * kf_qss,"
        "amrex::Real * qf_qss,"
        "amrex::Real * qr_qss,"
        "const amrex::Real T,"
        "const amrex::Real invT,"
        "[[maybe_unused]] const amrex::Real logT)",
    )
    cw.writer(fstream, "{")

    if n_reactions == 0:
        cw.writer(fstream)
    else:
        cw.writer(
            fstream,
            cw.comment("reference concentration: P_atm / (RT) in inverse mol/m^3"),
        )
        cw.writer(
            fstream,
            f"const amrex::Real refC = {cc.Patm_pa:g} / {cc.R_si:.15g} * invT;",
        )
        cw.writer(fstream, "[[maybe_unused]] const amrex::Real refCinv = 1 / refC;")

    cw.writer(fstream)
    cw.writer(fstream, f"for (int i = 0; i < {n_species}; ++i) {{")
    cw.writer(fstream, "wdot[i] = 0.0;")
    cw.writer(fstream, "}")
    cw.writer(fstream)

    if n_reactions > 0:
        # nclassd = n_reactions - nspecial
        # nCorr   = n3body + ntroe + nsri + nlindemann

        # Mixt concentration for PD & TB
        cw.writer(fstream, cw.comment("compute the mixture concentration"))
        cw.writer(fstream, "[[maybe_unused]] amrex::Real mixture = 0.0;")
        cw.writer(fstream, f"for (int i = 0; i < {n_species}; ++i) {{")
        cw.writer(fstream, "mixture += sc[i];")
        cw.writer(fstream, "}")
        cw.writer(fstream)

        # Kc stuff
        cw.writer(fstream, cw.comment("compute the Gibbs free energy"))
        cw.writer(fstream, "gibbs(g_RT, T);")
        if species_info.n_qssa_species > 0:
            cw.writer(fstream, "gibbs_qss(g_RT_qss, T);")
        cu.write_gibbs_exp(fstream, mechanism, species_info)
        cw.writer(fstream)

        if species_info.n_qssa_species > 0:
            cw.writer(fstream, cw.comment("Fill sc_qss here"))
            cw.writer(fstream, "comp_k_f_qss(T, invT, logT, kf_qss);")
            # cw.writer(fstream,"comp_Kc_qss(invT, g_RT, g_RT_qss, Kc_qss);")
            cw.writer(
                fstream,
                "comp_qss_coeff(kf_qss, qf_qss, qr_qss, sc, T, g_RT, g_RT_qss);",
            )
            cw.writer(fstream, "comp_sc_qss(sc_qss, qf_qss, qr_qss);")
            cw.writer(fstream)

        tb_names, log_names, fcent_names = declare_shared(
            fstream,
            mechanism,
            species_info,
            written_reactions(mechanism, species_info, reaction_info),
        )

        # Loop like you're going through them in the mech.Linp order
        for orig_idx, _ in reaction_info.idxmap.items():
            reaction = mechanism.reaction(orig_idx)
            if cu.only_qss_species(species_info, reaction):
                # no wdot to update
                continue
            # Without its forward reaction, qf is not written
            remove_forward = cu.is_remove_forward(reaction_info, orig_idx)
            cw.writer(fstream, "{")
            if bool(reaction.orders):
                forward_sc = cu.qss_sorted_phase_space(
                    mechanism, species_info, reaction, reaction.orders
                )
            else:
                forward_sc = cu.qss_sorted_phase_space(
                    mechanism, species_info, reaction, reaction.reactants
                )
            if reaction.reversible:
                reverse_sc = cu.qss_sorted_phase_space(
                    mechanism, species_info, reaction, reaction.products
                )
            else:
                reverse_sc = "0.0"

            kc_e = cu.kc_exp(mechanism, species_info, reaction, -1)
            kc_conv_inv = cu.fkc_conv_inv(reaction)

            rp = cu.rate_params(mechanism, reaction, allow_plog=False)
            third_body = rp.third_body
            falloff = rp.falloff
            pef, beta, ae = rp.pef, rp.beta, rp.ae

            cw.writer(
                fstream,
                cw.comment(f"reaction {orig_idx}:  {reaction.equation}"),
            )
            k_f, _, _ = cu.forward_rate_code(pef, beta, ae)
            cw.writer(fstream, f"const amrex::Real k_f = {k_f};")

            alpha = None
            if (not third_body and not falloff) or cu.is_explicit_collider(reaction):
                pass
            elif not falloff:
                alpha = enhancement_d_with_qss(mechanism, species_info, reaction)
                alpha = tb_names.get(alpha, alpha)
                cw.writer(fstream, f"const amrex::Real Corr = {alpha};")
            else:
                alpha = enhancement_d_with_qss(mechanism, species_info, reaction)
                alpha = tb_names.get(alpha, alpha)
                cu.write_falloff(
                    fstream, True, alpha, reaction, rp, "k_f", log_names, fcent_names
                )
            if not remove_forward:
                factor = "" if alpha is None else "Corr * "
                cw.writer(
                    fstream, f"const amrex::Real qf = {factor}k_f * ({forward_sc});"
                )
            if kc_conv_inv:
                if alpha is None:
                    if reverse_sc == "0.0":
                        cw.writer(
                            fstream,
                            "const amrex::Real qr = 0.0;",
                        )
                    else:
                        cw.writer(
                            fstream,
                            "const amrex::Real qr = k_f *"
                            f" {kc_e} * ({kc_conv_inv}) *"
                            f" ({reverse_sc});",
                        )
                elif reverse_sc == "0.0":
                    cw.writer(fstream, "const amrex::Real qr = 0.0;")
                else:
                    cw.writer(
                        fstream,
                        "const amrex::Real qr = Corr * k_f *"
                        f" {kc_e} * ({kc_conv_inv}) *"
                        f" ({reverse_sc});",
                    )
            else:
                if alpha is None:
                    if reverse_sc == "0.0":
                        cw.writer(
                            fstream,
                            "const amrex::Real qr = 0.0;",
                        )
                    else:
                        cw.writer(
                            fstream,
                            f"const amrex::Real qr = k_f * {kc_e} * ({reverse_sc});",
                        )
                elif reverse_sc == "0.0":
                    cw.writer(fstream, "const amrex::Real qr = 0.0;")
                else:
                    cw.writer(
                        fstream,
                        f"const amrex::Real qr = Corr * k_f * {kc_e} * ({reverse_sc});",
                    )
            if remove_forward:
                cw.writer(fstream, cw.comment("Remove forward reaction"))
                cw.writer(fstream, "const amrex::Real qdot = - qr;")
            else:
                cw.writer(fstream, "const amrex::Real qdot = qf - qr;")

            reaction = mechanism.reaction(orig_idx)
            lst_reactants = [(k, v) for k, v in reaction.reactants.items()]
            lst_products = [(k, v) for k, v in reaction.products.items()]
            # Each (species, coefficient) once, in a fixed order: the sort
            # below keeps it for a species on both sides of the reaction
            all_agents = list(dict.fromkeys(lst_reactants + lst_products))
            agents = []
            # remove QSS species from agents
            for symbol, coefficient in all_agents:
                if symbol not in species_info.qssa_species_list:
                    agents.append((symbol, coefficient))
            dict_species = {v: i for i, v in enumerate(species_info.all_species_list)}
            agents = sorted(
                agents,
                key=lambda v, dict_species=dict_species: dict_species[v[0]],
            )
            # Check for duplicates
            assert len(agents) == len(set(agents)), (
                f"Reaction {reaction} contains duplicate agents"
            )
            # note that a species might appear as both reactant and product
            # a species might also appear twice or more on on each side
            # agents is a set that contains unique (symbol, coefficient)
            for a in agents:
                symbol, coefficient = a
                for b in reaction.reactants:
                    if b == a[0] and reaction.reactants[b] == a[1]:
                        if coefficient == 1.0:
                            cw.writer(
                                fstream,
                                f"wdot[{species_info.ordered_idx_map[symbol]}]"
                                " -= qdot;",
                            )
                        else:
                            cw.writer(
                                fstream,
                                f"wdot[{species_info.ordered_idx_map[symbol]}]"
                                f" -= {cu.format_number(coefficient)} * qdot;",
                            )
                for b in reaction.products:
                    if b == a[0] and reaction.products[b] == a[1]:
                        if coefficient == 1.0:
                            cw.writer(
                                fstream,
                                f"wdot[{species_info.ordered_idx_map[symbol]}]"
                                " += qdot;",
                            )
                        else:
                            cw.writer(
                                fstream,
                                f"wdot[{species_info.ordered_idx_map[symbol]}]"
                                f" += {cu.format_number(coefficient)} * qdot;",
                            )
            cw.writer(fstream, "}")
            cw.writer(fstream)

    cw.writer(fstream, "}")

    cw.writer(fstream)


def progress_rate_fr(fstream, mechanism, species_info, reaction_info):
    """Write progress rates."""
    n_reactions = mechanism.n_reactions

    assert len(reaction_info.index) == 7

    cw.writer(fstream)
    cw.writer(fstream, cw.comment("compute the progress rate for each reaction"))
    cw.writer(fstream, cw.comment("USES progressRate : todo switch to GPU"))
    if n_reactions > 0:
        cw.writer(
            fstream,
            "void progressRateFR"
            + "(amrex::Real *  q_f, amrex::Real *  q_r, amrex::Real *  sc,"
            " amrex::Real T)",
        )
    else:
        cw.writer(
            fstream,
            "void progressRateFR"
            + "(amrex::Real *  /*q_f*/, amrex::Real *  /*q_r*/, amrex::Real *  /*sc*/,"
            " amrex::Real /*T*/)",
        )

    cw.writer(fstream, "{")

    if n_reactions > 0:
        cw.writer(fstream, "const amrex::Real invT = 1.0 / T;")
        cw.writer(fstream, "[[maybe_unused]] const amrex::Real logT = log(T);")

        cw.writer(fstream, cw.comment("compute the Gibbs free energy"))
        cw.writer(fstream, f"amrex::Real g_RT[{species_info.n_species}];")
        cw.writer(fstream, "gibbs(g_RT, T);")
        if species_info.n_qssa_species > 0:
            cw.writer(
                fstream,
                f"amrex::Real g_RT_qss[{species_info.n_qssa_species}];",
            )
            cw.writer(fstream, "gibbs_qss(g_RT_qss, T);")

        cw.writer(fstream)
        cw.writer(
            fstream,
            f"amrex::Real sc_qss[{max(1, species_info.n_qssa_species)}];",
        )
        if species_info.n_qssa_species > 0:
            cw.writer(fstream, cw.comment("Fill sc_qss here"))
            cw.writer(
                fstream,
                f"amrex::Real kf_qss[{reaction_info.n_qssa_reactions}],"
                f" qf_qss[{reaction_info.n_qssa_reactions}],"
                f" qr_qss[{reaction_info.n_qssa_reactions}];",
            )
            cw.writer(fstream, "comp_k_f_qss(T, invT, logT, kf_qss);")
            cw.writer(
                fstream,
                "comp_qss_coeff(kf_qss, qf_qss, qr_qss, sc, T, g_RT, g_RT_qss);",
            )
            cw.writer(fstream, "comp_sc_qss(sc_qss, qf_qss, qr_qss);")

        cw.writer(fstream, "comp_qfqr(q_f, q_r, sc, sc_qss, T, invT, logT);")
        cw.writer(fstream)

    cw.writer(fstream, "}")


def enhancement_d_with_qss(mechanism, species_info, reaction, syms=None):
    """Write the collider concentration with QSS species."""
    return cu.collider_concentration(species_info, reaction, syms, qss_species=True)
