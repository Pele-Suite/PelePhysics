"""Utility functions used across ceptr."""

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
    """Return sorted kc exponent argument."""
    record_symbolic_operations = True
    if syms is None:
        record_symbolic_operations = False
    terms = []
    if record_symbolic_operations:
        terms_smp = []
    for _ in range(species_info.n_species):
        terms.append("")
        if record_symbolic_operations:
            terms_smp.append(0.0)
    terms_qss = []
    if record_symbolic_operations:
        terms_qss_smp = []
    for _ in range(species_info.n_qssa_species):
        terms_qss.append("")
        if record_symbolic_operations:
            terms_qss_smp.append(0.0)

    for symbol, coefficient in reaction.reactants.items():
        if coefficient == 1.0:
            factor = " + "
            if record_symbolic_operations:
                factor_smp = 1.0
        else:
            factor = f" + {format_number(coefficient)}*"
            if record_symbolic_operations:
                factor_smp = coefficient

        if symbol in species_info.qssa_species_list:
            i = species_info.ordered_idx_map[symbol] - species_info.n_species
            terms_qss[i] += f"{factor}g_RT_qss[{i}]"
            if record_symbolic_operations:
                factor_smp = syms.convert_symb_to_int(factor_smp)
                terms_qss_smp[i] += factor_smp * syms.g_RT_qss_smp[i]
        else:
            i = species_info.ordered_idx_map[symbol]
            terms[i] += f"{factor}g_RT[{i}]"
            if record_symbolic_operations:
                factor_smp = syms.convert_symb_to_int(factor_smp)
                terms_smp[i] += factor_smp * syms.g_RT_smp[i]

    for symbol, coefficient in reaction.products.items():
        if coefficient == 1.0:
            factor = " - "  # flip the signs
            if record_symbolic_operations:
                factor_smp = -1.0
        else:
            factor = f" - {format_number(coefficient)}*"
            if record_symbolic_operations:
                factor_smp = -coefficient

        if symbol in species_info.qssa_species_list:
            i = species_info.ordered_idx_map[symbol] - species_info.n_species
            terms_qss[i] += f"{factor}g_RT_qss[{i}]"
            if record_symbolic_operations:
                factor_smp = syms.convert_symb_to_int(factor_smp)
                terms_qss_smp[i] += factor_smp * syms.g_RT_qss_smp[i]
        else:
            i = species_info.ordered_idx_map[symbol]
            terms[i] += f"{factor}g_RT[{i}]"
            if record_symbolic_operations:
                factor_smp = syms.convert_symb_to_int(factor_smp)
                terms_smp[i] += factor_smp * syms.g_RT_smp[i]

    dg = ""
    if record_symbolic_operations:
        dg_smp = 0
    for i in range(species_info.n_species):
        if terms[i]:
            dg += terms[i]
            if record_symbolic_operations:
                dg_smp += terms_smp[i]
    for i in range(species_info.n_qssa_species):
        if terms_qss[i]:
            dg += terms_qss[i]
            if record_symbolic_operations:
                dg_smp += terms_qss_smp[i]

    if dg[0:3] == " + ":
        # print("p dg = ", dg)
        # print("p dg_smp = ", dg_smp)
        if record_symbolic_operations:
            dg_smp = syms.convert_symb_to_int(dg_smp)
            return dg[3:], dg_smp
        else:
            return dg[3:]
    else:
        # print("m dg = ", dg)
        # print("m dg_smp = ", dg_smp)
        if record_symbolic_operations:
            dg_smp = syms.convert_symb_to_int(dg_smp)
            return "-" + dg[3:], dg_smp
        else:
            return "-" + dg[3:]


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
    if beta == 0 and ae_r == 0:
        dlnkfdt = "0.0"
    elif ae_r == 0:
        k_f += f" * exp({beta_s} * logT)"
        dlnkfdt = f"{beta:.15g} * invT"
        if syms is not None:
            k_smp *= sme.exp(beta * syms.logT_smp)
    elif beta == 0:
        k_f += f" * exp(-({ae_r:.15g}) * invT)"
        dlnkfdt = f"({ae_r:.15g}) * invT2"
        if syms is not None:
            k_smp *= sme.exp(-ae_r * syms.invT_smp)
    else:
        k_f += f" * exp({beta_s} * logT - ({ae_r:.15g}) * invT)"
        dlnkfdt = f"{beta:.15g} * invT + ({ae_r:.15g}) * invT2"
        if syms is not None:
            k_smp *= sme.exp(beta * syms.logT_smp - ae_r * syms.invT_smp)
    return k_f, dlnkfdt, (k_smp if syms is not None else None)
