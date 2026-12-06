#include "ReactorCvodeUtils.H"

namespace pele::physics::reactions::cvode {

// Error function for CVODE
void
cvodeErrHandler(
  int error_code,
  const char* /*module*/,
  const char* /*function*/,
  char* msg,
  void* /*eh_data*/)
{
  if (error_code != CV_WARNING) {
    std::cout << "From CVODE: " << msg << "\n" << std::flush;
    amrex::Abort("Aborting from CVODE");
  }
}

} // namespace pele::physics::reactions::cvode
