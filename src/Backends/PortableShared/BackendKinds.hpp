

#ifndef SIMLIB_BACKEND_KINDS_H
#define SIMLIB_BACKEND_KINDS_H

namespace simlib
{

enum class BackendKind
{
  CPU,
  OPENMP_OFFLOAD,
  CUDA,
  PORTABLE_STANDARD
};

}
#endif
