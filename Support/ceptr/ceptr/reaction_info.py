"""Reaction information."""

from collections import OrderedDict

import ceptr.constants as cc
import ceptr.writer as cw


def is_plog(reaction):
    """Return whether the reaction has a PLOG rate, with or without M."""
    return reaction.rate.type == "pressure-dependent-Arrhenius"


def has_plog_reactions(reactions):
    """Return whether any of the reactions has a PLOG rate."""
    return any(map(is_plog, reactions))


def is_chebyshev(reaction):
    """Return whether the reaction has a Chebyshev rate, with or without M."""
    return reaction.rate.type == "Chebyshev"


def is_pdep(reaction):
    """Return whether the rate is a function of the pressure: PLOG, Chebyshev.

    These rates are evaluated at the runtime (ideal-gas) pressure, or at a
    given pressure (plog_pressure) only.
    """
    return is_plog(reaction) or is_chebyshev(reaction)


def is_lmrr(reaction):
    """Return whether the reaction has an LMR-R rate (Cantera's linear-Burke).

    The reduced-pressure linear mixture rule of Burke and coworkers. Cantera
    gives these reactions a third body M without efficiencies: the
    colliders' efficiencies and rates are in the rate (see cu.lmrr_params).
    """
    return reaction.rate.type == "linear-Burke"


class ReactionInfo:
    """Information on reactions."""

    def __init__(self, mechanism, interface):
        """Initialize the reaction information."""
        self.n_reactions = mechanism.n_reactions
        self.rs = []
        self.rs_unsorted = mechanism.reactions()
        self.is_sorted = False
        self.index = [0]
        self.idxmap = OrderedDict()
        self.remove_id_list = []
        try:
            self.remove_id_list = mechanism.input_data["forward_to_remove_idx"]
        except KeyError:
            pass

        self.qssa_reactions = []
        self.n_qssa_reactions = 0
        self.qfqr_co_idx_map = []

        if interface is not None:
            self.rs_unsorted += interface.reactions()

        self.has_plog_reactions = has_plog_reactions(self.rs_unsorted)
        self.has_chebyshev_reactions = any(map(is_chebyshev, self.rs_unsorted))
        # The kinds of the LMR-R rates' PLOG or Troe evaluations (Cantera's
        # collider types), whose evaluators the generated code needs
        self.lmrr_rate_types = {
            collider["type"]
            for r in self.rs_unsorted
            if is_lmrr(r)
            for collider in r.input_data["colliders"]
            if "type" in collider
        }
        self.has_lmrr_reactions = any(map(is_lmrr, self.rs_unsorted))
        # The pressure (Pa) of the PLOG and Chebyshev rates, or None for the
        # runtime pressure
        self.plog_pressure = None

        self.has_reactions = len(self.rs_unsorted) > 0

    @property
    def has_pdep_reactions(self):
        """Whether any reaction has a PLOG or Chebyshev rate (see is_pdep)."""
        return self.has_plog_reactions or self.has_chebyshev_reactions

    @property
    def runtime_plog(self):
        """Whether the PLOG rates are evaluated at the runtime pressure."""
        return self.has_plog_reactions and self.plog_pressure is None

    @property
    def runtime_pdep(self):
        """Whether the PLOG and Chebyshev rates are at the runtime pressure.

        Then the generated code computes ln P (cu.write_log_pressure).
        """
        return self.has_pdep_reactions and self.plog_pressure is None

    @property
    def runtime_pressure_rates(self):
        """Whether rates are evaluated at a pressure of the state.

        The PLOG and Chebyshev rates at the runtime pressure, and the LMR-R
        rates at their effective pressure: the rates depend on every
        concentration.
        """
        return self.runtime_pdep or self.has_lmrr_reactions

    @property
    def uses_plog_rate(self):
        """Whether the generated code evaluates PLOG tables (plog_rate)."""
        return (
            self.runtime_plog or "pressure-dependent-Arrhenius" in self.lmrr_rate_types
        )

    @property
    def uses_troe_rate(self):
        """Whether the generated code evaluates LMR-R Troe rates (troe_rate)."""
        return "falloff" in self.lmrr_rate_types

    @property
    def uses_chebyshev_rate(self):
        """Whether the generated code evaluates Chebyshev rates."""
        return self.has_chebyshev_reactions or "Chebyshev" in self.lmrr_rate_types


def sort_reactions(mechanism, interface):
    """Sort reactions."""
    reaction_info = ReactionInfo(mechanism, interface)
    i = 0

    # troe
    for k, r in enumerate(reaction_info.rs_unsorted):
        if r not in reaction_info.rs:
            if r.reaction_type == "falloff-Troe":
                reaction_info.idxmap[k] = i
                reaction_info.rs.append(r)
                i += 1
    reaction_info.index.append(i)

    # sri
    for k, r in enumerate(reaction_info.rs_unsorted):
        if r not in reaction_info.rs:
            if r.reaction_type == "falloff-Sri":
                reaction_info.idxmap[k] = i
                reaction_info.rs.append(r)
                i += 1
    reaction_info.index.append(i)

    # lindemann
    for k, r in enumerate(reaction_info.rs_unsorted):
        if r not in reaction_info.rs:
            if r.reaction_type == "falloff-Lindemann":
                reaction_info.idxmap[k] = i
                reaction_info.rs.append(r)
                i += 1
    reaction_info.index.append(i)

    # three-body
    for k, r in enumerate(reaction_info.rs_unsorted):
        if r not in reaction_info.rs:
            if r.third_body is not None and not is_lmrr(r):
                reaction_info.idxmap[k] = i
                reaction_info.rs.append(r)
                i += 1
    reaction_info.index.append(i)

    # simplest case (Arrhenius reactions)
    for k, r in enumerate(reaction_info.rs_unsorted):
        if r not in reaction_info.rs:
            # skip all interface-Arrhenius and sticking-Arrhenius heterogeneous reactions
            # heterogeneous reactions are added after all the homogeneous reactions
            if (
                r.reaction_type == "interface-Arrhenius"
                or r.reaction_type == "sticking-Arrhenius"
            ):
                continue

            if r.third_body is None:
                reaction_info.idxmap[k] = i
                reaction_info.rs.append(r)
                i += 1
    reaction_info.index.append(i)

    # everything else
    for k, r in enumerate(reaction_info.rs_unsorted):
        if r not in reaction_info.rs:
            # skip all interface-Arrhenius and sticking-Arrhenius heterogeneous reactions
            # heterogeneous reactions are added after all the homogeneous reactions
            if (
                r.reaction_type == "interface-Arrhenius"
                or r.reaction_type == "sticking-Arrhenius"
            ):
                continue

            reaction_info.idxmap[k] = i
            reaction_info.rs.append(r)
            i += 1
    reaction_info.index.append(i)

    # surface reactions
    if interface is not None:
        for k, r in enumerate(reaction_info.rs_unsorted):
            if r not in reaction_info.rs and r.reaction_type == "interface-Arrhenius":
                reaction_info.idxmap[k] = i
                reaction_info.rs.append(r)
                i += 1
        reaction_info.index.append(i)

        for k, r in enumerate(reaction_info.rs_unsorted):
            if r not in reaction_info.rs and r.reaction_type == "sticking-Arrhenius":
                reaction_info.idxmap[k] = i
                reaction_info.rs.append(r)
                i += 1
        reaction_info.index.append(i)

    reaction_info.is_sorted = True

    return reaction_info


def rmap(fstream, reaction_info):
    """Write reverse reaction map."""
    rmap = reaction_info.idxmap.keys()
    str_rmap = ",".join(str(x) for x in rmap)
    if reaction_info.has_reactions:
        cw.writer(fstream, f"const int rmap[NUM_REACTIONS] = {{{str_rmap}}};")


def get_rmap(fstream, reaction_info):
    """Write function for reverse reaction map."""
    cw.writer(fstream)
    cw.writer(fstream, cw.comment("Returns 0-based map of reaction order"))
    cw.writer(fstream, "void GET_RMAP" + cc.sym)

    if reaction_info.has_reactions:
        cw.writer(fstream, "(int * _rmap)")
    else:
        cw.writer(fstream, "(int * /*_rmap*/)")

    cw.writer(fstream, "{")

    if reaction_info.has_reactions:
        cw.writer(fstream, "for (int j=0; j<NUM_REACTIONS; ++j)")
        cw.writer(fstream, "{")
        cw.writer(fstream, "_rmap[j] = rmap[j];")
        cw.writer(fstream, "}")

    cw.writer(fstream, "}")
