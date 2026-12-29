#ifndef DIAGCOND_H
#define DIAGCOND_H

#include "DiagBase.H"

// Statistics of fields conditioned on any number of variables, written to
// <file>.dat. Options, after the usual int, file and filters:
//
//   condition_field_names = <c>...  the conditioning variables
//                                   (condition_field_name = <c> for one)
//   nBins, range, log_scale         their bins (see DiagBinsND)
//   field_names = <f>...            the fields
//   conditional_type = Average | Integral | Sum
//
// One row per bin. With several conditioning variables the first one's bin
// is the fastest, a blank line ends each block of its bins (for gnuplot's
// splot), and each row starts with the bin centre of each variable
// (BinCenter_<c>). Average: then the mean of each conditioning variable in
// the bin, its volume and each field's mean and standard deviation.
// Integral (Sum): then the integral (sum) of each conditioning variable and
// of each field over the bin. With one conditioning variable the columns
// are those of before (BinCenter, <c>, Volume, ... for Average; <c>, ...
// for Integral and Sum).
class DiagConditional : public DiagBase::Register<DiagConditional>
{
public:
  static std::string identifier() { return "DiagConditional"; }

  enum conditionalType { Average, Integral, Sum };

  void init(const std::string& a_prefix, std::string_view a_diagName) override;

  void processDiag(
    int a_nstep,
    const amrex::Real& a_time,
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const amrex::Vector<std::string>& a_stateVar) override;

  void addVars(amrex::Vector<std::string>& a_varList) override;

  void close() override {}

  // Per bin, in one buffer (see the offsets): the weighted sums of the
  // fields (cond) and of their squares (condSq, Average only), of each
  // conditioning variable (condAbs) and of the weights (condVol). The weight
  // is the fluid volume, or 1 for Sum. Averages per bin for Average.
  struct Data
  {
    amrex::Vector<amrex::Real> buffer;
    int nBins{0};
    int nFields{0};
    int nCond{0};
    const amrex::Real* cond() const { return buffer.data(); }
    const amrex::Real* condSq() const { return cond() + nFields * nBins; }
    const amrex::Real* condAbs() const { return condSq() + nFields * nBins; }
    const amrex::Real* condVol() const { return condAbs() + nCond * nBins; }
  };

  // The statistics (needs DiagBase::prepare); sets the ranges taken from the
  // data
  Data compute(
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const amrex::Vector<std::string>& a_stateVar);

  const DiagBinsND& bins() const { return m_bins; }

private:
  // Bin-centre columns of an N-D file: header, then a bin's values
  void writeCenters(std::ostream& a_os, int a_width) const;
  void writeCenters(std::ostream& a_os, int a_width, int a_bin) const;
  void writeAverageDataToFile(const std::string& a_file, const Data& a_data);
  // Integral or Sum: the per-bin totals, field columns suffixed a_suffix
  void writeTotalDataToFile(
    const std::string& a_file, const Data& a_data, const std::string& a_suffix);

  conditionalType m_condType;               // Type of conditional calculation
  amrex::Vector<std::string> m_cFieldNames; // Conditioning variables
  amrex::Vector<std::string> m_fieldNames;  // Processed Field names
  DiagBinsND m_bins; // Bins of the conditioning variables
};

#endif
