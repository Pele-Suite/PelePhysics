#include "ReactorUtils.H"

namespace pele::physics::reactions::utils {

// Check function return value...
//     opt == 0 means SUNDIALS function allocates memory so check if
//              returned NULL pointer
//     opt == 1 means SUNDIALS function returns a flag so check if
//              flag >= 0
//     opt == 2 means function allocates memory so check if returned
//              NULL pointer
int
check_flag(void* flagvalue, const char* funcname, int opt)
{
  if (opt == 0 && flagvalue == nullptr) {
    fprintf(
      stderr, "\nSUNDIALS_ERROR: %s() failed - returned NULL pointer\n\n",
      funcname);
    amrex::Abort("abort");
    return (1);
  }
  if (opt == 1) {
    int* errflag = static_cast<int*>(flagvalue);
    if (*errflag < 0) {
      fprintf(
        stderr, "\nSUNDIALS_ERROR: %s() failed with flag = %d\n\n", funcname,
        *errflag);
      amrex::Abort("abort");
      return (1);
    }
  } else if (opt == 2 && flagvalue == nullptr) {
    fprintf(
      stderr, "\nMEMORY_ERROR: %s() failed - returned NULL pointer\n\n",
      funcname);
    amrex::Abort("abort");
    return (1);
  }

  return (0);
}

#ifdef AMREX_USE_GPU
N_Vector
setNVectorGPU(int nvsize, int atomic_reductions, amrex::gpuStream_t stream)
{
#if defined(AMREX_USE_CUDA)
  N_Vector y = N_VNewWithMemHelp_Cuda(
    nvsize, false, *amrex::sundials::The_SUNMemory_Helper(),
    *amrex::sundials::The_Sundials_Context());
  if (check_flag((void*)y, "N_VNewWithMemHelp_Cuda", 0)) {
    amrex::Abort("Unable to create NVector Cuda");
  }
  // The vector keeps clones of the execution policies
  SUNCudaThreadDirectExecPolicy stream_exec_policy(256, stream);
  SUNCudaBlockReduceAtomicExecPolicy reduce_atomic_policy(256, 0, stream);
  SUNCudaBlockReduceExecPolicy reduce_policy(256, 0, stream);
  N_VSetKernelExecPolicy_Cuda(
    y, &stream_exec_policy,
    (atomic_reductions != 0)
      ? static_cast<SUNCudaExecPolicy*>(&reduce_atomic_policy)
      : static_cast<SUNCudaExecPolicy*>(&reduce_policy));
#elif defined(AMREX_USE_HIP)
  N_Vector y = N_VNewWithMemHelp_Hip(
    nvsize, false, *amrex::sundials::The_SUNMemory_Helper(),
    *amrex::sundials::The_Sundials_Context());
  if (check_flag((void*)y, "N_VNewWithMemHelp_Hip", 0)) {
    amrex::Abort("Unable to create NVector Hip");
  }
  // The vector keeps clones of the execution policies
  SUNHipThreadDirectExecPolicy stream_exec_policy(256, stream);
  SUNHipBlockReduceAtomicExecPolicy reduce_atomic_policy(256, 0, stream);
  SUNHipBlockReduceExecPolicy reduce_policy(256, 0, stream);
  N_VSetKernelExecPolicy_Hip(
    y, &stream_exec_policy,
    (atomic_reductions != 0)
      ? static_cast<SUNHipExecPolicy*>(&reduce_atomic_policy)
      : static_cast<SUNHipExecPolicy*>(&reduce_policy));
#elif defined(AMREX_USE_SYCL)
  N_Vector y = N_VNewWithMemHelp_Sycl(
    nvsize, false, *amrex::sundials::The_SUNMemory_Helper(),
    &amrex::Gpu::Device::streamQueue(),
    *amrex::sundials::The_Sundials_Context());
  if (check_flag((void*)y, "N_VNewWithMemHelp_Sycl", 0)) {
    amrex::Abort("Unable to create NVector Sycl");
  }
  // The vector keeps clones of the execution policies
  SUNSyclThreadDirectExecPolicy stream_exec_policy(256);
  SUNSyclBlockReduceExecPolicy reduce_exec_policy(256, 0);
  N_VSetKernelExecPolicy_Sycl(y, &stream_exec_policy, &reduce_exec_policy);
#endif
  return y;
}

void
syncReactStreams(amrex::gpuStream_t a_stream)
{
  amrex::Gpu::streamSynchronize();
  if (a_stream != amrex::Gpu::gpuStream()) {
    amrex::Gpu::Device::synchronize();
  }
}
#endif
} // namespace pele::physics::reactions::utils
