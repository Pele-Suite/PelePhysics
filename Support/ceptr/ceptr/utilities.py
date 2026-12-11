"""Utility functions used across ceptr."""

import dataclasses
from collections import Counter
from itertools import pairwise
from math import exp, isclose, log

import numpy as np
import symengine as sme

import ceptr.constants as cc
import ceptr.writer as cw

# Largest |exponent| allowed for an exp(-g/RT) factor or a partial product of
# such factors in the Kc product form (double overflows at about 709), and
# temperature range on which it is checked (see kc_product_plan). Below
# KC_T_LOW, which is under the validity range of the thermo polynomials, the
# exp of the summed exponent is always used.
KC_PRODUCT_LIMIT = 600.0
KC_T_LOW = 200.0
KC_T_HIGH = 10000.0


def intersection(lst1, lst2):
    """Return the items of lst1 that are in lst2, once each, in lst1's order."""
    in_lst2 = set(lst2)
    return list(dict.fromkeys(x for x in lst1 if x in in_lst2))


def format_number(value):
    """Format a stoichiometric coefficient, order or exponent for C++.

    Integral values keep the fixed format ("2.000000"); others get full
    precision instead of six decimals.
    """
    value = float(value)
    return f"{value:f}" if value.is_integer() else f"{value:.15g}"


def sc_cutoff(exponent):
    """Return cutoff for sc when using a fractional exponent."""
    if exponent < 0:
        return "1e-16"
    else:
        return "0.0"


def qss_sorted_phase_space(mechanism, species_info, reaction, reagents, syms=None):
    """Get string of phase space."""
    record_symbolic_operations = True
    if syms is None:
        record_symbolic_operations = False

    if bool(reaction.orders):
        list_ord = list(reaction.orders.keys())
        for spec in list_ord:
            if spec not in reagents:
                reagents[spec] = 0.0

    reagents = with_explicit_collider(reaction, reagents)
    phi = []
    if record_symbolic_operations:
        phi_smp = []
    dict_species = {v: i for i, v in enumerate(species_info.all_species_list)}
    sorted_reagents = sorted(reagents.keys(), key=lambda v: dict_species[v])
    n_species = species_info.n_species

    for symbol in sorted_reagents:
        coefficient = reagents[symbol]
        if bool(reaction.orders):
            order = reaction.orders[symbol]
        else:
            order = coefficient
        if symbol in species_info.qssa_species_list:
            if float(order) == 1.0:
                conc = f"sc_qss[{species_info.ordered_idx_map[symbol] - n_species}]"
                if record_symbolic_operations:
                    conc_smp = syms.sc_qss_smp[
                        species_info.ordered_idx_map[symbol] - n_species
                    ]
            else:
                if order.is_integer():
                    conc = "*".join(
                        [f"sc_qss[{species_info.ordered_idx_map[symbol] - n_species}]"]
                        * int(order)
                    )
                elif float(order) == 0.5:
                    conc = (
                        "std::sqrt(std::max(sc_qss"
                        f"[{species_info.ordered_idx_map[symbol] - n_species}],"
                        f" {sc_cutoff(0.5)}))"
                    )
                else:
                    conc = (
                        "pow(std::max(sc_qss"
                        f"[{species_info.ordered_idx_map[symbol] - n_species}],"
                        f" {sc_cutoff(order)}), {format_number(order)})"
                    )
                if record_symbolic_operations:
                    conc_smp = pow(
                        syms.sc_qss_smp[
                            species_info.ordered_idx_map[symbol] - n_species
                        ],
                        float(order),
                    )
            phi += [conc]
            if record_symbolic_operations:
                phi_smp += [conc_smp]
        else:
            if float(order) == 1.0:
                conc = f"sc[{species_info.ordered_idx_map[symbol]}]"
                if record_symbolic_operations:
                    conc_smp = syms.sc_smp[species_info.ordered_idx_map[symbol]]
            else:
                if float(order) == 2.0:
                    conc = (
                        f"(sc[{species_info.ordered_idx_map[symbol]}] *"
                        f" sc[{species_info.ordered_idx_map[symbol]}])"
                    )
                    if record_symbolic_operations:
                        conc_smp = (
                            syms.sc_smp[species_info.ordered_idx_map[symbol]]
                            * syms.sc_smp[species_info.ordered_idx_map[symbol]]
                        )
                elif order.is_integer():
                    conc = "*".join(
                        [f"sc[{species_info.ordered_idx_map[symbol]}]"] * int(order)
                    )
                    if record_symbolic_operations:
                        conc_smp = syms.sc_smp[
                            species_info.ordered_idx_map[symbol]
                        ] ** int(order)
                elif float(order) == 0.5:
                    conc = (
                        f"std::sqrt(std::max(sc[{species_info.ordered_idx_map[symbol]}],"
                        f" {sc_cutoff(0.5)}))"
                    )
                    if record_symbolic_operations:
                        conc_smp = pow(
                            syms.sc_smp[species_info.ordered_idx_map[symbol]],
                            float(order),
                        )
                else:
                    conc = (
                        f"pow(std::max(sc[{species_info.ordered_idx_map[symbol]}],"
                        f" {sc_cutoff(order)}), {format_number(order)})"
                    )
                    if record_symbolic_operations:
                        conc_smp = pow(
                            syms.sc_smp[species_info.ordered_idx_map[symbol]],
                            float(order),
                        )
            phi += [conc]
            if record_symbolic_operations:
                phi_smp += [conc_smp]
    if not record_symbolic_operations:
        return "*".join(phi)
    else:
        if syms.remove_1:
            out_smp = 1
        else:
            out_smp = 1.0
        for phi_val_smp in phi_smp:
            out_smp *= phi_val_smp
        out_smp = syms.convert_symb_to_int(out_smp)
        return "*".join(phi), out_smp


def phase_space_units(reagents):
    """Return dimension for phase space."""
    dim = 0.0
    for _, coefficient in reagents.items():
        dim += float(coefficient)
    return dim


def prefactor_units(units, exponent):
    """Return prefactor units."""
    return units**exponent / cc.ureg.second


def activation_energy_units():
    """Return activation energy units."""
    return cc.ureg.cal / cc.ureg.mole


def is_remove_forward(reaction_info, idx):
    """Return if the reaction is in the removed list."""
    return idx in reaction_info.remove_id_list


def mole_change(reaction):
    """Return the moles of products minus the moles of reactants."""
    dim = 0
    for coefficient in reaction.reactants.values():
        dim -= coefficient
    for coefficient in reaction.products.values():
        dim += coefficient
    return dim


def refc_power(power, syms=None):
    """Return refC**power as a C++ expression, and as a symbol with syms.

    Negative powers are written with refCinv, and power 0 gives "".
    """
    base = "refC" if power > 0 else "refCinv"
    n = abs(power)
    is_int = float(n).is_integer()
    if n == 0:
        conversion = ""
    elif n == 1:
        conversion = base
    elif is_int:
        conversion = "(" + " * ".join([base] * int(n)) + ")"
    else:
        conversion = f"pow(std::max({base}, {sc_cutoff(n)}), {format_number(n)})"
    if syms is None:
        return conversion

    conversion_smp = 1 if syms.remove_1 else 1.0
    if n != 0:
        base_smp = syms.refC_smp if power > 0 else syms.refCinv_smp
        conversion_smp *= base_smp ** (int(n) if is_int else n)
    return conversion, syms.convert_symb_to_int(conversion_smp)


def fkc_conv_inv(reaction, syms=None):
    """Return the conversion of Kp to 1/Kc, refC**(-mole change)."""
    return refc_power(-mole_change(reaction), syms)


def kc_conv(reaction):
    """Return the conversion of Kp to Kc, refC**(mole change)."""
    return refc_power(mole_change(reaction))


def sorted_kc(mechanism, species_info, reaction):
    """Return sorted kc."""
    conv = kc_conv(reaction)
    expterm = kc_exp(mechanism, species_info, reaction, 1)
    if conv:
        return conv + " * " + expterm
    else:
        return expterm


def kc_net_coefficients(reaction):
    """Return the net stoichiometric coefficient (reactants - products)."""
    net = {}
    for symbol, coefficient in reaction.reactants.items():
        net[symbol] = net.get(symbol, 0.0) + coefficient
    for symbol, coefficient in reaction.products.items():
        net[symbol] = net.get(symbol, 0.0) - coefficient
    return {s: nu for s, nu in net.items() if nu != 0.0}


def gibbs_rt(mechanism, symbol, temperatures):
    """Return g/(RT) of a species at the given temperatures.

    Uses the species thermo polynomials, extrapolated outside their range
    exactly as the generated gibbs() does.
    """
    import cantera as ct

    thermo = mechanism.species(symbol).thermo
    return np.array(
        [
            thermo.h(t) / (ct.gas_constant * t) - thermo.s(t) / ct.gas_constant
            for t in temperatures
        ]
    )


def kc_product_plan(mechanism, species_info):
    """Decide where Kc can be written as a product of exp(-g/RT) factors.

    A product of per-species factors equals exp of the summed exponent, but
    the factors and the partial products can overflow where the sum does
    not (|g/RT| grows like 1/T at low temperature, with either sign). The
    product form is therefore used only on a temperature interval
    [t_low, t_high] on which every factor, and every partial product in the
    chosen factor order, stays below exp(KC_PRODUCT_LIMIT). The interval and
    the orders are checked on a temperature grid here, when the code is
    generated. Outside the interval, and in single precision, the generated
    code falls back to the exp of the summed exponent.

    Returns (t_low, t_high, orders), where orders maps a reaction's net
    coefficients to its ordered factors [(symbol, +-1), ...] for sign = -1
    (+1: inv_ge, -1: ge), or to None if no safe order was found.
    """
    if getattr(species_info, "kc_plan", None) is not None:
        return species_info.kc_plan

    grid = np.concatenate(
        [np.arange(KC_T_LOW, 1000.0, 1.0), np.arange(1000.0, KC_T_HIGH + 1.0, 10.0)]
    )
    species = species_info.nonqssa_species_list + species_info.qssa_species_list
    g = {s: gibbs_rt(mechanism, s, grid) for s in species}

    # Contiguous temperature interval around 1000 K where all |g/RT| are small
    ok = np.max(np.abs(np.array(list(g.values()))), axis=0) <= KC_PRODUCT_LIMIT
    mid = int(np.searchsorted(grid, 1000.0))
    lo = mid
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = mid
    while hi < len(grid) - 1 and ok[hi + 1]:
        hi += 1
    if not ok[mid]:
        species_info.kc_plan = (None, None, {})
        return species_info.kc_plan
    window = slice(lo, hi + 1)

    orders = {}
    for reaction in mechanism.reactions():
        net = kc_net_coefficients(reaction)
        key = tuple(sorted(net.items()))
        if key in orders or not all(float(nu).is_integer() for nu in net.values()):
            continue
        # exp(-sum(nu * g)): nu > 0 -> ge (exponent -g), nu < 0 -> inv_ge (+g)
        factors = []
        for symbol in sorted(net, key=lambda s: species_info.ordered_idx_map[s]):
            nu = int(net[symbol])
            factors += [(symbol, -1 if nu > 0 else 1)] * abs(nu)
        partial = np.zeros(hi + 1 - lo)
        order, worst = [], 0.0
        while factors:
            # greedy: next factor keeping the partial exponent smallest
            best = min(
                range(len(factors)),
                key=lambda k: np.max(
                    np.abs(partial + factors[k][1] * g[factors[k][0]][window])
                ),
            )
            symbol, direction = factors.pop(best)
            partial = partial + direction * g[symbol][window]
            worst = max(worst, float(np.max(np.abs(partial))))
            order.append((symbol, direction))
        orders[key] = order if worst <= KC_PRODUCT_LIMIT else None

    species_info.kc_plan = (float(grid[lo]), float(grid[hi]), orders)
    return species_info.kc_plan


def kc_exp_parts(mechanism, species_info, reaction, sign):
    """Return (product form or None, exp form) of exp(sign * kc exponent).

    The exponent is sorted_kc_exp_arg: sum(nu * g_RT) over reactants minus
    the same over products. The product form uses ge[i] = exp(-g_RT[i]) and
    inv_ge[i] = 1 / ge[i] (ge_qss / inv_ge_qss for QSS species); it is None
    for reactions with non-integer net coefficients or without a safe factor
    order (see kc_product_plan).
    """
    exparg = sorted_kc_exp_arg(mechanism, species_info, reaction)
    exp_form = f"exp({exparg})" if sign > 0 else f"exp(-({exparg}))"
    _, _, orders = kc_product_plan(mechanism, species_info)
    order = orders.get(tuple(sorted(kc_net_coefficients(reaction).items())))
    if not order:
        return None, exp_form

    def ref(symbol, direction):
        array = "inv_ge" if direction * -sign > 0 else "ge"
        if symbol in species_info.qssa_species_list:
            i = species_info.ordered_idx_map[symbol] - species_info.n_species
            return f"{array}_qss[{i}]"
        return f"{array}[{species_info.ordered_idx_map[symbol]}]"

    return " * ".join(ref(s, d) for s, d in order), exp_form


def kc_exp(mechanism, species_info, reaction, sign):
    """Return exp(sign * kc exponent) as C++ code.

    Uses the product of shared exp(-g/RT) factors when kc_fast (see
    write_gibbs_exp) holds, and the exp of the summed exponent otherwise.
    """
    product, exp_form = kc_exp_parts(mechanism, species_info, reaction, sign)
    if product is None:
        return exp_form
    return f"(kc_fast ? ({product}) : {exp_form})"


def write_gibbs_exp(fstream, mechanism, species_info, g_rt="g_RT", g_rt_qss="g_RT_qss"):
    """Write kc_fast and the per-species exp(-g/RT) factors used by kc_exp."""
    t_low, t_high, _ = kc_product_plan(mechanism, species_info)
    if t_low is None:
        cw.writer(fstream, "constexpr bool kc_fast = false;")
    else:
        cw.writer(
            fstream,
            cw.comment(
                "Kc from shared exp(-g/RT) factors where no factor or partial"
                " product can overflow (checked by CEPTR on this T range);"
                " exp of the sum otherwise and in single precision"
            ),
        )
        cw.writer(
            fstream,
            "const bool kc_fast = sizeof(amrex::Real) == sizeof(double) &&"
            f" T >= {t_low:.1f} && T <= {t_high:.1f};",
        )
    for n, src, sfx in (
        (species_info.n_species, g_rt, ""),
        (species_info.n_qssa_species, g_rt_qss, "_qss"),
    ):
        if n == 0:
            continue
        cw.writer(fstream, f"amrex::Real ge{sfx}[{n}] = {{}}, inv_ge{sfx}[{n}] = {{}};")
        cw.writer(fstream, "if (kc_fast) {")
        cw.writer(fstream, f"for (int i = 0; i < {n}; ++i) {{")
        cw.writer(fstream, f"ge{sfx}[i] = exp(-{src}[i]);")
        cw.writer(fstream, f"inv_ge{sfx}[i] = 1.0 / ge{sfx}[i];")
        cw.writer(fstream, "}")
        cw.writer(fstream, "}")


def sorted_kc_exp_arg(mechanism, species_info, reaction, syms=None):
    """Return the kc exponent argument, sum(nu * g_RT) over the species.

    nu is the net coefficient (reactants minus products, kc_net_coefficients),
    so a species on both sides, such as a catalyst, appears once or not at
    all. The terms are in species order, the non-QSS species first. With syms,
    also return the sympy expression.
    """
    net = kc_net_coefficients(reaction)
    n_species = species_info.n_species
    terms = []
    for symbol, nu in net.items():
        i = species_info.ordered_idx_map[symbol]
        if symbol in species_info.qssa_species_list:
            ref = f"g_RT_qss[{i - n_species}]"
            ref_smp = syms.g_RT_qss_smp[i - n_species] if syms else None
        else:
            ref = f"g_RT[{i}]"
            ref_smp = syms.g_RT_smp[i] if syms else None
        terms.append((i, nu, ref, ref_smp))
    terms.sort(key=lambda t: t[0])

    dg = ""
    dg_smp = 0
    for _, nu, ref, ref_smp in terms:
        sign = " + " if nu > 0 else " - "
        coefficient = "" if abs(nu) == 1.0 else f"{format_number(abs(nu))}*"
        dg += f"{sign}{coefficient}{ref}"
        if syms:
            dg_smp += syms.convert_symb_to_int(nu) * ref_smp

    # A reaction whose terms all cancel has Kc = 1
    exparg = "0.0" if not dg else (dg[3:] if dg[1] == "+" else "-" + dg[3:])
    if syms:
        return exparg, syms.convert_symb_to_int(dg_smp)
    return exparg


# Floor of a falloff collider concentration that can be zero (see
# has_collider_floor), so that log10 of the reduced pressure stays finite
COLLIDER_FLOOR = 1e-20

# Temperature range (K) in which a summed PLOG expression must be positive
PLOG_CHECK_TEMPERATURES = (200.0, 10000.0)


def collider_coefficients(reaction):
    """Return the collider concentration of a reaction as coefficients.

    Cantera gives every species the default efficiency d unless the species is
    listed in the efficiencies, so the collider concentration is

        [M] = d * mixture + sum_k (eff_k - d) * [k].

    A falloff reaction with one specific collider, such as
    H + O2 (+N2) <=> HO2 (+N2), is stored as efficiencies {N2: 1} with d = 0,
    which gives [M] = [N2]. Return d and the nonzero eff_k - d by species.
    """
    third_body = reaction.third_body
    default = third_body.default_efficiency
    coefficients = {
        symbol: efficiency - default
        for symbol, efficiency in third_body.efficiencies.items()
        if efficiency != default
    }
    return default, coefficients


def is_explicit_collider(reaction):
    """Return whether a three-body reaction without falloff names its collider.

    A + B + H2O <=> AB + H2O is stored as efficiencies {H2O: 1} with default
    efficiency 0. CEPTR then treats H2O like a reactant in the rates of
    progress instead of computing a collider concentration. This does not
    apply to falloff reactions: there the collider enters the reduced
    pressure, see collider_coefficients.
    """
    third_body = reaction.third_body
    if third_body is None or reaction.rate.type == "falloff":
        return False
    efficiencies = third_body.efficiencies
    return (
        isclose(third_body.default_efficiency, 0.0)
        and len(efficiencies) == 1
        and isclose(next(iter(efficiencies.values())), 1.0)
    )


def with_explicit_collider(reaction, reagents):
    """Return the reagents, with the explicit collider added if there is one.

    For an explicit collider (see is_explicit_collider), the collider enters
    the rate of progress like a reagent.
    """
    if not is_explicit_collider(reaction):
        return reagents
    return dict(Counter(reagents) + Counter(reaction.third_body.efficiencies))


def has_collider_floor(reaction):
    """Return whether the collider concentration of a falloff can be zero.

    With default efficiency 0, as in H + O2 (+N2) <=> HO2 (+N2), the collider
    concentration is zero where the colliders are absent, and log10 of the
    reduced pressure would be -inf. The generated code floors it at
    COLLIDER_FLOOR.
    """
    return reaction.rate.type == "falloff" and isclose(
        reaction.third_body.default_efficiency, 0.0
    )


def write_collider(fstream, lhs, var, alpha, reaction):
    """Write `lhs = alpha;`, the collider concentration alpha into var.

    lhs declares or names var. A falloff whose collider concentration can be
    zero (see has_collider_floor) floors var at COLLIDER_FLOOR.
    """
    cw.writer(fstream, f"{lhs} = {alpha};")
    if has_collider_floor(reaction):
        cw.writer(fstream, f"{var} = std::max({var}, {COLLIDER_FLOOR:g});")


def collider_concentration(
    species_info, reaction, syms=None, qss_species=False, int_coefficients=False
):
    """Write the collider concentration of a reaction, see collider_coefficients.

    With qss_species, QSS species enter through sc_qss. Without it, they are
    left out, because their concentrations are not known where this is used
    (QSS coefficients, Jacobian): with the default efficiency 1 their
    efficiency is then ignored, and with any other default efficiency this
    raises an error, since they could be the whole collider. With syms, the
    symbolic expression is returned too, with int_coefficients converting
    integral coefficients to int.
    """
    if reaction.third_body is None:
        raise ValueError(
            f"No collider concentration for reaction without a third body:"
            f" {reaction.equation}"
        )
    default, coefficients = collider_coefficients(reaction)

    def number(value):
        return syms.convert_symb_to_int(value) if int_coefficients else value

    alpha = []
    alpha_smp = []
    if default != 0:
        alpha.append("mixture" if default == 1 else f"({default:.15g})*mixture")
        if syms is not None:
            alpha_smp.append(
                syms.mixture_smp if default == 1 else number(default) * syms.mixture_smp
            )
    dict_species = {v: i for i, v in enumerate(species_info.all_species_list)}
    n_species = species_info.n_species
    for symbol in sorted(coefficients, key=dict_species.get):
        coefficient = coefficients[symbol]
        idx = species_info.ordered_idx_map[symbol]
        if symbol not in species_info.qssa_species_list:
            conc = f"sc[{idx}]"
            conc_smp = syms.sc_smp[idx] if syms is not None else None
        elif qss_species:
            conc = f"sc_qss[{idx - n_species}]"
            conc_smp = syms.sc_qss_smp[idx - n_species] if syms is not None else None
        elif default == 1:
            continue
        else:
            raise NotImplementedError(
                f"Reaction {reaction.equation}: the collider {symbol} is a QSS"
                f" species, which is not supported with default efficiency"
                f" {default:g}"
            )
        alpha.append(conc if coefficient == 1 else f"({coefficient:.15g})*{conc}")
        if syms is not None:
            alpha_smp.append(
                conc_smp if coefficient == 1 else number(coefficient) * conc_smp
            )
    if not alpha:
        alpha = ["0.0"]
    alpha = " + ".join(alpha).replace("+ -", "- ")
    if syms is None:
        return alpha
    enhancement_smp = sum(alpha_smp, 0.0)
    if int_coefficients:
        enhancement_smp = syms.convert_symb_to_int(enhancement_smp)
    return alpha, enhancement_smp


def enhancement_d(mechanism, species_info, reaction, syms=None):
    """Write the collider concentration without QSS species."""
    return collider_concentration(
        species_info, reaction, syms, qss_species=False, int_coefficients=True
    )


def has_enhancement(reaction):
    """Return whether the rate of a reaction has a third-body enhancement."""
    if reaction.rate.type == "falloff":
        return True
    if reaction.third_body is None:
        return False
    # A single collider with no default efficiency is in the phase space
    return not (
        len(reaction.third_body.efficiencies) == 1
        and isclose(reaction.third_body.default_efficiency, 0.0)
    )


def shared_enhancements(mechanism, reaction_info, enhancement):
    """Name the enhancements that more than one reaction uses.

    enhancement(reaction) gives the C++ expression of a reaction's
    enhancement. Returns a dict from each expression used by several
    reactions to the name of the variable that holds it (write it with
    write_shared_enhancements).
    """
    counts = Counter(
        enhancement(mechanism.reaction(orig_idx))
        for orig_idx in reaction_info.idxmap
        if has_enhancement(mechanism.reaction(orig_idx))
    )
    shared = [expr for expr, count in counts.items() if count > 1]
    return {expr: f"tb{i}" for i, expr in enumerate(shared)}


def troe_fcent(troe):
    """Return the C++ expression of Fcent for Troe coefficients (a, T3, T1[, T2])."""
    terms = []
    if abs(troe[1]) > 1.0e-100 and 1.0 - troe[0] != 0:
        terms.append(f"{1.0 - troe[0]:.15g} * exp(-T * {1 / troe[1]:.15g})")
    if abs(troe[2]) > 1.0e-100 and troe[0] != 0:
        terms.append(f"{troe[0]:.15g} * exp(-T * {1 / troe[2]:.15g})")
    if len(troe) == 4:
        terms.append(f"exp({-troe[3]:.15g} * invT)")
    return " + ".join(terms) if terms else "0.0"


def write_troe(fstream, troe):
    """Declare F_troe, the Troe broadening factor, from lnPred = ln(redP).

    The blending is written in natural logarithms: with c = -0.4 - 0.67
    log10(Fcent) and n = 0.75 - 1.27 log10(Fcent), multiplying c, n and
    log10(Pr) by ln(10) leaves troe = (c + log10(Pr)) / (n - 0.14 (c +
    log10(Pr))) unchanged and turns 10^(log10(Fcent) / (1 + troe^2)) into
    exp(ln(Fcent) / (1 + troe^2)).
    """
    cw.writer(fstream, f"const amrex::Real lnFcent = log({troe_fcent(troe)});")
    cw.writer(
        fstream,
        f"const amrex::Real troe_cp = {-0.4 * cc.LN10!r} - 0.67 * lnFcent + lnPred;",
    )
    cw.writer(
        fstream,
        f"const amrex::Real troe = troe_cp / ({0.75 * cc.LN10!r} - 1.27 * lnFcent"
        " - 0.14 * troe_cp);",
    )
    cw.writer(fstream, "const amrex::Real F_troe = exp(lnFcent / (1.0 + troe * troe));")


def uses_log_reduced_pressure(reaction):
    """Return whether the falloff of a reaction is written from ln(Pr).

    Troe blending needs ln(Pr), so its Pr is computed as exp(ln(Pr)), with
    ln(Pr) from the log of the collider concentration and the Arrhenius
    parameters (see ln_reduced_pressure).
    """
    return (
        reaction.rate.type == "falloff"
        and reaction.rate.sub_type == "Troe"
        and not is_explicit_collider(reaction)
    )


def log_enhancements(mechanism, reaction_info, enhancement, names):
    """Return the shared enhancements whose logarithm reactions use.

    names is the result of shared_enhancements. These are the shared
    enhancements of the reactions written from ln(Pr) whose collider
    concentration is not floored (see has_collider_floor).
    """
    used = set()
    for orig_idx in reaction_info.idxmap:
        reaction = mechanism.reaction(orig_idx)
        if uses_log_reduced_pressure(reaction) and not has_collider_floor(reaction):
            name = names.get(enhancement(reaction))
            if name is not None:
                used.add(name)
    return used


def write_shared_enhancements(fstream, names, log_names=()):
    """Declare the enhancements that more than one reaction uses.

    For the names in log_names, ln<name>, their logarithm, too.
    """
    if not names:
        return
    cw.writer(fstream, cw.comment("third-body enhancements used by several reactions"))
    for expr, name in names.items():
        cw.writer(fstream, f"const amrex::Real {name} = {expr};")
        if name in log_names:
            cw.writer(fstream, f"const amrex::Real ln{name} = log({name});")
    cw.writer(fstream)


def has_log_collider(alpha, reaction, log_names):
    """Return whether the logarithm of a collider concentration is declared.

    alpha is the collider concentration of the reaction: its logarithm is
    declared when it is a name in log_names (see write_shared_enhancements)
    and the reaction does not floor it.
    """
    return alpha in log_names and not has_collider_floor(reaction)


def ln_collider(alpha, reaction, log_names, var="Corr"):
    """Return the C++ logarithm of the collider concentration var.

    alpha is what write_collider set var to (see has_log_collider).
    """
    if has_log_collider(alpha, reaction, log_names):
        return f"ln{alpha}"
    return f"log({var})"


def ln_reduced_pressure(ln_corr, pef, beta, ae, low_pef, low_beta, low_ae):
    """Return the C++ ln(Pr) of a falloff, Pr = Corr * k_0 / k_inf.

    ln_corr is the logarithm of the collider concentration (see
    ln_collider). pef, beta and ae are the Arrhenius parameters of k_inf,
    and low_pef, low_beta and low_ae of k_0, low_pef as a number scaled to
    the units of pef times a concentration, the others as for
    forward_rate_code. Writing ln(Pr) as a sum saves the division and the
    logarithm of Pr.
    """
    ae_r = (1.0 / cc.Rc / cc.ureg.kelvin * ae).m
    low_ae_r = (1.0 / cc.Rc / cc.ureg.kelvin * low_ae).m
    expr = f"{ln_corr} + ({log(low_pef / pef.m)!r})"
    d_beta = float(low_beta) - float(beta)
    if d_beta != 0:
        expr += f" + ({d_beta!r}) * logT"
    if low_ae_r != ae_r:
        expr += f" - ({low_ae_r - ae_r!r}) * invT"
    return expr


def reduced_pressure_code(corr, k_f, rp):
    """Return the C++ reduced pressure Pr = Corr * k_0 / k_inf of a falloff.

    corr and k_f name the collider concentration and k_inf, and rp holds the
    reaction's rate parameters (see rate_params). The Troe form takes ln(Pr)
    instead (see ln_reduced_pressure).
    """
    low_pef = 10 ** (-rp.dim * 6) * rp.low_pef.m * 10**3**rp.dim
    k_0, _, _ = forward_rate_code(
        cc.ureg.Quantity(low_pef), rp.low_beta, rp.low_ae, beta_parens=False
    )
    return f"{corr} / {k_f} * {k_0}"


def evaluate_plog(rates, plog_pressure):
    """Evaluate rate constants for a PLOG reaction."""
    if plog_pressure <= rates[0][0]:
        # Case 1: plog_pressure <= lower bound -> take lower bound:
        plog_reaction = rates[0][1]
        pef = plog_reaction.pre_exponential_factor
        beta = plog_reaction.temperature_exponent
        ae = plog_reaction.activation_energy
        return pef, beta, ae
    elif plog_pressure >= rates[-1][0]:
        # Case 2: plog_pressure >= upper bound -> take upper bound:
        plog_reaction = rates[-1][1]
        pef = plog_reaction.pre_exponential_factor
        beta = plog_reaction.temperature_exponent
        ae = plog_reaction.activation_energy
        return pef, beta, ae
    else:
        # Case 3: lower bound < plog_pressure < upper bound -> logarithmic interpolation:
        for plog_p_i in range(len(rates) - 1):
            if rates[plog_p_i][0] <= plog_pressure < rates[plog_p_i + 1][0]:
                rate_low = rates[plog_p_i][1]
                rate_high = rates[plog_p_i + 1][1]
                interp_fac = (log(plog_pressure) - log(rates[plog_p_i][0])) / (
                    log(rates[plog_p_i + 1][0]) - log(rates[plog_p_i][0])
                )
                pef = exp(
                    log(rate_low.pre_exponential_factor) * (1 - interp_fac)
                    + log(rate_high.pre_exponential_factor) * interp_fac
                )
                beta = (
                    rate_low.temperature_exponent * (1 - interp_fac)
                    + rate_high.temperature_exponent * interp_fac
                )
                ae = (
                    rate_low.activation_energy * (1 - interp_fac)
                    + rate_high.activation_energy * interp_fac
                )
                return pef, beta, ae


def plog_pressure_groups(rates):
    """Group the PLOG rate expressions by pressure, keeping their order.

    Cantera sums the expressions given for the same pressure.
    """
    groups = []
    for pressure, rate in rates:
        if groups and pressure == groups[-1][0]:
            groups[-1][1].append(rate)
        else:
            groups.append((pressure, [rate]))
    return groups


def plog_weighted_sums(rates, plog_pressure):
    """Return a PLOG rate at a pressure as weighted sums of Arrhenius rates.

    The rate is k = prod_i (sum_j k_ij)^w_i, with the sums over the expressions
    at one pressure. At or beyond the ends of the pressure range, and at a
    listed pressure, this is one sum with weight 1. In between, log(k) is
    interpolated linearly in log(P), which gives the weights 1 - f and f.
    """
    groups = plog_pressure_groups(rates)
    if plog_pressure <= groups[0][0]:
        return [(1.0, groups[0][1])]
    if plog_pressure >= groups[-1][0]:
        return [(1.0, groups[-1][1])]
    for (p_low, low), (p_high, high) in pairwise(groups):
        if plog_pressure == p_low:
            return [(1.0, low)]
        if p_low < plog_pressure < p_high:
            f = (log(plog_pressure) - log(p_low)) / (log(p_high) - log(p_low))
            return [(1.0 - f, low), (f, high)]
    raise ValueError(f"No PLOG interval for the pressure {plog_pressure}")


def plog_sum_terms(rates, plog_pressure, ctuc, aeuc):
    """Return a PLOG rate with summed expressions as weighted Arrhenius sums.

    Each sum is (weight, [(A, beta, Ea/R)]) in the units of ctuc and aeuc, see
    plog_weighted_sums. Return None if every pressure used has a single
    expression: such a rate is one Arrhenius expression, see evaluate_plog.
    """
    sums = plog_weighted_sums(rates, plog_pressure)
    if all(len(group) == 1 for _, group in sums):
        return None
    terms = []
    for weight, group in sums:
        arrhenius = []
        for rate in group:
            pef = (rate.pre_exponential_factor * ctuc).to_base_units().m
            ae = (rate.activation_energy * cc.ureg.joule / cc.ureg.kmol).to(aeuc)
            ae_r = (1.0 / cc.Rc / cc.ureg.kelvin * ae).m
            arrhenius.append((pef, rate.temperature_exponent, ae_r))
        if any(pef <= 0 for pef, _, _ in arrhenius):
            # pow(sum, weight) and dsum / sum need a positive sum
            temp = np.geomspace(PLOG_CHECK_TEMPERATURES[0], PLOG_CHECK_TEMPERATURES[1])
            k_sum = sum(
                pef * np.exp(beta * np.log(temp) - ae_r / temp)
                for pef, beta, ae_r in arrhenius
            )
            if np.any(k_sum <= 0):
                raise ValueError(
                    "PLOG rate with several expressions at one pressure: the sum"
                    f" {arrhenius} is not positive for all temperatures from"
                    f" {PLOG_CHECK_TEMPERATURES[0]:g} to"
                    f" {PLOG_CHECK_TEMPERATURES[1]:g} K"
                )
        terms.append((weight, arrhenius))
    return terms


def plog_sum_code(rates, plog_pressure, ctuc, aeuc):
    """Return C++ for k_f and dln(k_f)/dT of a PLOG rate with summed expressions.

    Return None if every pressure used has a single expression, see
    plog_sum_terms.
    """
    sums = plog_sum_terms(rates, plog_pressure, ctuc, aeuc)
    return None if sums is None else plog_terms_code(sums)


def plog_terms_code(sums):
    """Return C++ for k_f and dln(k_f)/dT of the sums of plog_sum_terms."""
    k_parts = []
    dlnk_parts = []
    for weight, arrhenius in sums:
        terms = []
        dterms = []
        for pef, beta, ae_r in arrhenius:
            term = f"{pef:.15g} * exp(({beta:.15g}) * logT - ({ae_r:.15g}) * invT)"
            terms.append(term)
            dterms.append(f"{term} * (({beta:.15g}) * invT + ({ae_r:.15g}) * invT2)")
        k_sum = "(" + " + ".join(terms) + ")"
        dk_sum = "(" + " + ".join(dterms) + ")"
        if weight == 1.0:
            k_parts.append(k_sum)
            dlnk_parts.append(f"{dk_sum} / {k_sum}")
        else:
            k_parts.append(f"pow({k_sum}, {weight:.15g})")
            dlnk_parts.append(f"{weight:.15g} * {dk_sum} / {k_sum}")
    return " * ".join(k_parts), " + ".join(dlnk_parts)


def plog_terms_smp(sums, syms):
    """Return the symbolic k_f of the sums of plog_sum_terms."""
    k_smp = 1.0
    for weight, arrhenius in sums:
        k_sum = 0.0
        for pef, beta, ae_r in arrhenius:
            k_sum += pef * sme.exp(beta * syms.logT_smp - ae_r * syms.invT_smp)
        k_smp *= k_sum if weight == 1.0 else k_sum**weight
    return k_smp


def plog_rate(rates, plog_pressure, ctuc, aeuc):
    """Return a PLOG rate at a pressure as (pef, beta, ae, sums).

    pef, beta and ae are the Arrhenius parameters from evaluate_plog, pef and
    ae as pint quantities in the units of ctuc and aeuc. sums is None, or, if
    a pressure used has several expressions, their sums (see plog_sum_terms),
    which replace the Arrhenius expression in forward_rate_code.
    """
    plog_pef, beta, plog_ae = evaluate_plog(rates, plog_pressure)
    pef = (plog_pef * ctuc).to_base_units()
    ae = (plog_ae * cc.ureg.joule / cc.ureg.kmol).to(aeuc)
    return pef, beta, ae, plog_sum_terms(rates, plog_pressure, ctuc, aeuc)


@dataclasses.dataclass
class RateParams:
    """A reaction's rate parameters in CEPTR's units (see rate_params)."""

    dim: float
    third_body: bool
    falloff: bool
    plog: bool
    # "Troe", "Sri" or "Lindemann" for a falloff, else None
    falloff_type: str | None
    pef: object
    beta: float
    ae: object
    plog_sums: list | None = None
    low_pef: object = None
    low_beta: float | None = None
    low_ae: object = None
    falloff_coeffs: object = None

    @property
    def is_troe(self):
        """Return if the reaction is a Troe falloff."""
        return self.falloff_type == "Troe"

    @property
    def is_sri(self):
        """Return if the reaction is an SRI falloff."""
        return self.falloff_type == "Sri"

    @property
    def is_lindemann(self):
        """Return if the reaction is a Lindemann falloff."""
        return self.falloff_type == "Lindemann"


def rate_params(mechanism, reaction, allow_plog=True):
    """Return a reaction's rate parameters, as a RateParams.

    The pre-exponential factors (pef, and low_pef of a falloff's low-pressure
    limit) are pint quantities in the units of the reaction's phase space,
    with the third body's concentration for a third-body reaction; the
    activation energies (ae, low_ae) are in activation_energy_units. A PLOG
    rate is evaluated at the mechanism's pressure (plog_rate), which the
    emitters that don't support PLOG refuse (allow_plog).
    """
    dim = phase_space_units(reaction.orders or reaction.reactants)
    third_body = reaction.third_body is not None
    plog = reaction.reaction_type in (
        "pressure-dependent-Arrhenius",
        "three-body-pressure-dependent-Arrhenius",
    )
    if reaction.reaction_type == "three-body-pressure-dependent-Arrhenius" and (
        not third_body
    ):
        raise ValueError(f"Inconsistent reaction type in reaction {reaction.equation}")
    if plog and not allow_plog:
        raise NotImplementedError(f"PLOG reaction not supported: {reaction.equation}")
    falloff = reaction.rate.type == "falloff"
    aeuc = activation_energy_units()

    def energy(rate):
        return (rate.activation_energy * cc.ureg.joule / cc.ureg.kmol).to(aeuc)

    if falloff:
        if reaction.rate.sub_type not in ("Troe", "Sri", "Lindemann"):
            raise ValueError(
                f"Unrecognized reaction rate type {reaction.rate.type},"
                f" {reaction.rate.sub_type} for reaction: {reaction.equation}"
            )
        ctuc = prefactor_units(cc.ureg("kmol/m**3"), 1 - dim)
        high, low = reaction.rate.high_rate, reaction.rate.low_rate
        return RateParams(
            dim,
            third_body,
            falloff,
            plog,
            reaction.rate.sub_type,
            (high.pre_exponential_factor * ctuc).to_base_units(),
            high.temperature_exponent,
            energy(high),
            low_pef=(low.pre_exponential_factor * ctuc).to_base_units(),
            low_beta=low.temperature_exponent,
            low_ae=energy(low),
            falloff_coeffs=reaction.rate.falloff_coeffs,
        )
    ctuc = prefactor_units(cc.ureg("kmol/m**3"), -dim if third_body else 1 - dim)
    if plog:
        pef, beta, ae, plog_sums = plog_rate(
            reaction.rate.rates, mechanism.P, ctuc, aeuc
        )
        return RateParams(
            dim, third_body, falloff, plog, None, pef, beta, ae, plog_sums
        )
    rate = reaction.rate
    return RateParams(
        dim,
        third_body,
        falloff,
        plog,
        None,
        (rate.pre_exponential_factor * ctuc).to_base_units(),
        rate.temperature_exponent,
        energy(rate),
    )


def integer_power_of_t(beta, max_power=3):
    """Return T^beta as a C++ product of T or invT, or None.

    For a nonzero integral beta up to max_power in magnitude, T^beta is a
    product, which needs no exp(beta * logT).
    """
    if beta == 0 or beta != int(beta) or abs(beta) > max_power:
        return None
    factor = "T" if beta > 0 else "invT"
    return "(" + " * ".join([factor] * abs(int(beta))) + ")"


def forward_rate_code(pef, beta, ae, plog_sums=None, syms=None, beta_parens=True):
    """Return k_f and dln(k_f)/dT as C++, and k_f as symengine if syms is given.

    pef, beta and ae are the Arrhenius parameters, pef and ae as pint
    quantities. plog_sums, the summed expressions of a PLOG rate (see
    plog_rate), replace the Arrhenius expression. beta_parens writes beta in
    parentheses in k_f.
    """
    if plog_sums is not None:
        k_f, dlnkfdt = plog_terms_code(plog_sums)
        k_smp = None if syms is None else plog_terms_smp(plog_sums, syms)
        return k_f, dlnkfdt, k_smp
    pef = pef.m
    ae_r = (1.0 / cc.Rc / cc.ureg.kelvin * ae).m
    beta_s = f"({beta:.15g})" if beta_parens else f"{beta:.15g}"
    k_f = f"{pef:.15g}"
    k_smp = pef
    t_power = integer_power_of_t(beta)
    if beta == 0 and ae_r == 0:
        dlnkfdt = "0.0"
    elif ae_r == 0:
        k_f += f" * {t_power}" if t_power else f" * exp({beta_s} * logT)"
        dlnkfdt = f"{beta:.15g} * invT"
        if syms is not None:
            k_smp *= sme.exp(beta * syms.logT_smp)
    elif beta == 0:
        k_f += f" * exp(-({ae_r:.15g}) * invT)"
        dlnkfdt = f"({ae_r:.15g}) * invT2"
        if syms is not None:
            k_smp *= sme.exp(-ae_r * syms.invT_smp)
    elif t_power:
        k_f += f" * {t_power} * exp(-({ae_r:.15g}) * invT)"
        dlnkfdt = f"{beta:.15g} * invT + ({ae_r:.15g}) * invT2"
        if syms is not None:
            k_smp *= sme.exp(beta * syms.logT_smp - ae_r * syms.invT_smp)
    else:
        k_f += f" * exp({beta_s} * logT - ({ae_r:.15g}) * invT)"
        dlnkfdt = f"{beta:.15g} * invT + ({ae_r:.15g}) * invT2"
        if syms is not None:
            k_smp *= sme.exp(beta * syms.logT_smp - ae_r * syms.invT_smp)
    return k_f, dlnkfdt, (k_smp if syms is not None else None)
