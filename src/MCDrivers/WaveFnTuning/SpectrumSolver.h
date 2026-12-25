

#ifndef SIMLIB_SPECTRUMSOLVER_H
#define SIMLIB_SPECTRUMSOLVER_H

#include <ConfigDefs.h>
#include <CoreContainers/CoreMatrix.h>

namespace simlib
{

class SpectrumSolver
{
  using WorkFloat = MCTraits::WorkFloatType;

public:
  static void solveGeneralizedSpectrum(Table2D<WorkFloat>& A,
                                          Table2D<WorkFloat>& B,
                                          std::vector<WorkFloat>& spectrum_values,
                                          Table2D<WorkFloat>& spectrum_vectors);

  static void solveGeneralizedSpectrum_Inv(Table2D<WorkFloat>& A,
                                              Table2D<WorkFloat>& B,
                                              std::vector<WorkFloat>& spectrum_values,
                                              Table2D<WorkFloat>& spectrum_vectors);
};
}
#endif
