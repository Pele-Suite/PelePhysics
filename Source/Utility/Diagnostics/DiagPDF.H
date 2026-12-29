#ifndef DIAGPDF_H
#define DIAGPDF_H

#include "DiagBase.H"

// PDF, joint over any number of variables, written to <file>.dat. Options,
// after the usual int, file and filters:
//
//   field_names = <f>...     the variables (field_name = <f> for one)
//   nBins, range, log_scale  their bins (see DiagBinsND)
//   normalized = 0|1         [OPT, DEF=1] integral of the PDF is 1
//   volume_weighted = 0|1    [OPT, DEF=1] cells count by their fluid volume
//
// One row per bin, in DiagBinsND's order: the bin centre of each variable, then
// the PDF (the weight in the bin over the bin's volume in the variables' space,
// and over the total weight when normalized).
class DiagPDF : public DiagBase::Register<DiagPDF>
{
public:
  static std::string identifier() { return "DiagPDF"; }

  void init(const std::string& a_prefix, std::string_view a_diagName) override;

  void processDiag(
    int a_nstep,
    const amrex::Real& a_time,
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const amrex::Vector<std::string>& a_stateVar) override;

  void addVars(amrex::Vector<std::string>& a_varList) override;

  void close() override {}

  // The weight in each bin (needs DiagBase::prepare); sets the ranges taken
  // from the data
  amrex::Vector<amrex::Real> binWeights(
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const amrex::Vector<std::string>& a_stateVar);

  const DiagBinsND& bins() const { return m_bins; }

private:
  void writePDFToFile(
    int a_nstep,
    const amrex::Real& a_time,
    const amrex::Vector<amrex::Real>& a_pdf,
    const amrex::Real& a_sum);

  DiagBinsND m_bins;    // The variables and their bins
  int m_normalized{1};  // Normalized ?
  int m_volWeighted{1}; // Volume weighted ?
};

#endif
