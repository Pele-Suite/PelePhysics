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
// One row per bin, in DiagBinsND's order. Average: the bin centre of each
// conditioning variable (BinCenter_<c>, or BinCenter for one variable), its
// mean in the bin (<c>), the bin's volume, and each field's mean and standard
// deviation. Integral (Sum): the bin centres (with several variables only),
// then the integral (sum) of each conditioning variable and field in the bin.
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

  // Per bin, in one buffer: the weighted sums of the fields (cond), of the
  // conditioning variables (condAbs) and, for Average only, of the fields'
  // squares (condSq) and of the weights (condVol). The weight is the fluid
  // volume, or 1 for Sum. Average divides all but condVol by it.
  struct Data
  {
    amrex::Vector<amrex::Real> buffer;
    int nBins{0};
    int nFields{0};
    int nCond{0};
    bool average{false};

    // Offsets in the buffer, and its size
    int condAbsOff() const { return nFields * nBins; }
    int condSqOff() const { return condAbsOff() + nCond * nBins; }
    int condVolOff() const { return condSqOff() + nFields * nBins; }
    amrex::Long size() const
    {
      return static_cast<amrex::Long>(nBins) *
             (nFields + nCond + (average ? nFields + 1 : 0));
    }

    const amrex::Real* cond() const { return buffer.data(); }
    const amrex::Real* condAbs() const { return cond() + condAbsOff(); }
    const amrex::Real* condSq() const { return cond() + condSqOff(); }
    const amrex::Real* condVol() const { return cond() + condVolOff(); }
  };

  // The statistics (needs DiagBase::prepare); sets the ranges taken from the
  // data
  Data compute(
    const amrex::Vector<const amrex::MultiFab*>& a_state,
    const amrex::Vector<std::string>& a_stateVar);

private:
  // The sizes of the statistics, without their buffer
  Data dataSizes() const;
  void writeToFile(const std::string& a_file, const Data& a_data) const;

  conditionalType m_condType;              // Type of conditional calculation
  DiagBinsND m_bins;                       // Conditioning variables and bins
  amrex::Vector<std::string> m_fieldNames; // Processed Field names
};

#endif
