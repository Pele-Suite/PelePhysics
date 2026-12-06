#ifndef DIAGSUMMARY_H
#define DIAGSUMMARY_H

#include "DiagBase.H"

#include <array>

// One row per call of a CSV file (<file>.csv): volume integrals, extrema and
// error norms of the requested fields over the cells not covered by a finer
// level or the EB (and passing the filters). For verification and regression
// tests (Support/testing): conservation from the integrals of the conserved
// fields, bounds from the extrema, order of accuracy from the norms of an
// error field. Options, after the usual int, file and filters:
//
//   integrals = <field>...  sum of field * fluid volume
//   extrema   = <field>...  min and max
//   norms     = <field>...  L1 and L2 (volume-weighted, divided by the total
//                           fluid volume) and Linf
//
// A '*' in a field name stands for each species name of the mechanism:
// Y(*) for every mass fraction. The columns are iter, time, then
// int_<field>, min_<field>, max_<field>, L1_<field>, L2_<field> and
// Linf_<field>. A field that is not finite in some cell gives NaN in all of
// its columns, and no cells (all filtered out) NaN extrema and norms, so that
// a check on them fails. The file is appended to, with a header line at the
// start of each run (and restart): a reader keeps the rows after the last
// header.
class DiagSummary : public DiagBase::Register<DiagSummary>
{
public:
  static std::string identifier() { return "DiagSummary"; }

  void init(const std::string& a_prefix, std::string_view a_diagName) override;

  void processDiag(
    int a_nstep,
    const amrex::Real& a_time,
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const amrex::Vector<std::string>& a_stateVar) override;

  void addVars(amrex::Vector<std::string>& a_varList) override;

  void close() override {}

  // The fields, with the '*' names expanded
  const amrex::Vector<std::string>& integralFields() const
  {
    return m_integrals;
  }
  const amrex::Vector<std::string>& extremaFields() const { return m_extrema; }
  const amrex::Vector<std::string>& normFields() const { return m_norms; }

  struct Summary
  {
    amrex::Vector<amrex::Real> integrals;
    amrex::Vector<std::pair<amrex::Real, amrex::Real>> extrema;
    amrex::Vector<std::array<amrex::Real, 3>> norms; // L1, L2, Linf
  };

  // The values of one row (needs DiagBase::prepare)
  Summary compute(
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const amrex::Vector<std::string>& a_stateVar) const;

  // a_names with each '*' name replaced by one name per species
  static amrex::Vector<std::string>
  expandSpecies(const amrex::Vector<std::string>& a_names);

private:
  void write(int a_nstep, amrex::Real a_time, const Summary& a_summary);

  amrex::Vector<std::string> m_integrals;
  amrex::Vector<std::string> m_extrema;
  amrex::Vector<std::string> m_norms;
  bool m_headerWritten{false};
};

#endif
