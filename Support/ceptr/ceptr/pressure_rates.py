"""Rates written as function calls at a pressure: PressureRate.

A reaction whose RateParams.rate is a PressureRate has its k_f written by
the rate (write_reaction_rate), not as an Arrhenius expression, and its
Jacobian terms through the pressure too (write_jacobian_terms). Each kind
of rate is a subclass: PLOG tables at the runtime pressure (cu.PlogTables),
LMR-R (lmrr.Lmrr), whose colliders' rates are PressureRates too.
A kind names the generated device functions it calls (device_functions),
which production.py writes once, before the rates.

The pressure is the ideal-gas pressure of the state, logP (see
cu.write_log_pressure), whose dependence on the concentrations is the same
for every species (dlnPdC): the Jacobian adds dwdotdC to every
concentration column.
"""

import ceptr.writer as cw


def accumulate(fstream, target, nu, expr):
    """Write target += nu * expr, without a factor of 1 or -1."""
    line = f"{target} += {nu:.15g} * {expr};"
    cw.writer(fstream, line.replace("+= 1 *", "+=").replace("+= -1 *", "-="))


class PressureRate:
    """A rate written as a call, at a pressure (see the module).

    Subclasses define write, and device_functions. One whose rate does not
    depend on the pressure (pressure_dependent False) is written at none.
    """

    pressure_dependent = True

    def device_functions(self):
        """Return the names of the generated device functions the rate calls."""
        return ()

    def write(self, fstream, log_pressure, target, derivatives):
        """Write target = the rate at log_pressure, the C++ of ln P (Pa).

        derivatives: the variables (declared by the caller) for d ln k/dT at
        fixed P and d ln k/d ln P, or None to drop them.
        """
        raise NotImplementedError

    def write_reaction_rate(self, fstream, species_info, orig_idx, derivatives=False):
        """Write k_f, a reaction's rate, into the declared k_f.

        At the runtime pressure, logP. With derivatives (the Jacobian), also
        dlnkfdT, d ln k/dT at fixed concentrations, and dlnkfdlnP, which
        write_jacobian_terms uses.
        """
        at_p = self.pressure_dependent
        derivs = None
        if derivatives:
            derivs = ("dlnkfdT", "dlnkfdlnP" if at_p else None)
        self.write(fstream, "logP" if at_p else "0.0", "k_f", derivs)
        if derivatives and at_p:
            cw.writer(
                fstream,
                cw.comment("the ideal-gas pressure is proportional to T at fixed sc"),
            )
            cw.writer(fstream, "dlnkfdT += dlnkfdlnP * invT;")

    def write_jacobian_terms(self, fstream, species_info, orig_idx, all_dict):
        """Write the rate's Jacobian terms through the pressure, after q.

        d wdot/d C_k = d wdot/d ln P * d ln P/d C_k, the same for every
        species k, into dwdotdC.
        """
        if not self.pressure_dependent:
            return
        for m in sorted(all_dict):
            nu = all_dict[m][1]
            if nu != 0:
                accumulate(fstream, f"dwdotdC[{m}]", nu, "dlnkfdlnP * q * dlnPdC")
