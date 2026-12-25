

#include "LinearStepSolver.h"
#include "SpectrumSolver.h"
#include <vector>
#include "ParamObjective.h"
#include <CPU/BLAS.hpp>
#include "MathKernels/DenseMatOps.h"
#include "MathKernels/InvDetKernels.h"


namespace simlib
{

LinearStepSolver::WorkFloat LinearStepSolver::getLowestSpectrumMode_Inv(Table2D<WorkFloat>& A, Table2D<WorkFloat>& B, std::vector<WorkFloat>& ev)
{
  int Nl(ev.size());
  std::vector<WorkFloat> real_eig(Nl);
  Table2D<WorkFloat> spectrumVecs(Nl, Nl);
  WorkFloat ref_diag = A(0, 0);
  SpectrumSolver::solveGeneralizedSpectrum_Inv(A, B, real_eig, spectrumVecs);
  return selectSpectrumValue(real_eig, spectrumVecs, ref_diag, ev);
}

LinearStepSolver::WorkFloat LinearStepSolver::getLowestSpectrumMode_Gen(Table2D<WorkFloat>& A, Table2D<WorkFloat>& B, std::vector<WorkFloat>& ev)
{
  int Nl(ev.size());
  std::vector<WorkFloat> real_eig(Nl);
  Table2D<WorkFloat> spectrumVecs(Nl, Nl);
  WorkFloat ref_diag = A(0, 0);
  SpectrumSolver::solveGeneralizedSpectrum(A, B, real_eig, spectrumVecs);
  return selectSpectrumValue(real_eig, spectrumVecs, ref_diag, ev);
}


LinearStepSolver::WorkFloat LinearStepSolver::selectSpectrumValue(std::vector<WorkFloat>& spectrum_values,
                                                  Table2D<WorkFloat>& spectrum_vectors,
                                                  WorkFloat ref_diag,
                                                  std::vector<WorkFloat>& ev)
{
  int Nl = spectrum_values.size();

  auto any_passed_filter = false;
  std::vector<std::pair<WorkFloat, int>> scoredCandidates(Nl);
  for (int i = 0; i < Nl; i++)
  {
    WorkFloat evi(spectrum_values[i]);
    if ((evi < ref_diag) && (evi > (ref_diag - 1e2)))
    {
      scoredCandidates[i].first  = (evi - ref_diag + 2.0) * (evi - ref_diag + 2.0);
      scoredCandidates[i].second = i;
      any_passed_filter        = true;
    }
    else
    {
      scoredCandidates[i].first  = std::numeric_limits<WorkFloat>::max();
      scoredCandidates[i].second = i;
    }
  }

  if (!any_passed_filter)
  {
    run_log() << "No eigenvalues passed initial filter. Trying broader 100 a.u. filter" << std::endl;

    bool passed_wide_filter;
    for (int i = 0; i < Nl; i++)
    {
      WorkFloat evi(spectrum_values[i]);
      if (!((evi < ref_diag + 1e2) && (evi > (ref_diag - 1e2)))) {
        scoredCandidates[i].first  = std::numeric_limits<WorkFloat>::max();
        scoredCandidates[i].second = i;
      } else {
        scoredCandidates[i].first  = (evi - ref_diag + 2.0) * (evi - ref_diag + 2.0);
        scoredCandidates[i].second = i;
        passed_wide_filter     = true;
      }
    }
    if (!passed_wide_filter)
    {
      run_log() << "No eigenvalues passed second filter. Tuning is likely to fail." << std::endl;
    }
  }
  std::sort(scoredCandidates.begin(), scoredCandidates.end());
  for (int i = 0; i < Nl; i++)
    ev[i] = spectrum_vectors(scoredCandidates[0].second, i) / spectrum_vectors(scoredCandidates[0].second, 0);
  return spectrum_values[scoredCandidates[0].second];
}


LinearStepSolver::WorkFloat LinearStepSolver::getLowestSpectrumMode(Table2D<WorkFloat>& A, std::vector<WorkFloat>& ev)
{
  int Nl(ev.size());
  WorkFloat ref_diag = A(0, 0);
  char jl('N');
  char jr('V');
  std::vector<WorkFloat> real_eig(Nl), imag_eig(Nl), beta(Nl);
  Table2D<WorkFloat> spectrumVecs(Nl, Nl);
  Table2D<WorkFloat> leftVecScratch(Nl, Nl);
  int info;
  int scratch_size(-1);
  std::vector<WorkFloat> work(1);
  LAPACK::eig_general(&jl, &jr, &Nl, A.data(), &Nl, &real_eig[0], &imag_eig[0], leftVecScratch.data(), &Nl, spectrumVecs.data(), &Nl, &work[0],
               &scratch_size, &info);
  scratch_size = int(work[0]);
  work.resize(scratch_size);

  LAPACK::eig_general(&jl, &jr, &Nl, A.data(), &Nl, &real_eig[0], &imag_eig[0], leftVecScratch.data(), &Nl, spectrumVecs.data(), &Nl, &work[0],
               &scratch_size, &info);
  if (info != 0)
  {
    RUN_ABORT("Invalid Table2D Diagonalization Function!");
  }


  bool any_passed_filter = false;
  std::vector<std::pair<WorkFloat, int>> scoredCandidates(Nl);
  for (int i = 0; i < Nl; i++)
  {
    WorkFloat evi(real_eig[i]);
    if (!((evi < ref_diag) && (evi > (ref_diag - 1e2)))) {
      scoredCandidates[i].first  = std::numeric_limits<WorkFloat>::max();
      scoredCandidates[i].second = i;
    } else {
      scoredCandidates[i].first  = (evi - ref_diag + 2.0) * (evi - ref_diag + 2.0);
      scoredCandidates[i].second = i;
      any_passed_filter        = true;
    }
  }

  if (!any_passed_filter)
  {
    run_log() << "No eigenvalues passed initial filter. Trying broader 100 a.u. filter" << std::endl;

    bool passed_wide_filter;
    for (int i = 0; i < Nl; i++)
    {
      WorkFloat evi(real_eig[i]);
      if (!((evi < ref_diag + 1e2) && (evi > (ref_diag - 1e2)))) {
        scoredCandidates[i].first  = std::numeric_limits<WorkFloat>::max();
        scoredCandidates[i].second = i;
      } else {
        scoredCandidates[i].first  = (evi - ref_diag + 2.0) * (evi - ref_diag + 2.0);
        scoredCandidates[i].second = i;
        passed_wide_filter     = true;
      }
    }
    if (!passed_wide_filter)
    {
      run_log() << "No eigenvalues passed second filter. Tuning is likely to fail." << std::endl;
    }
  }
  std::sort(scoredCandidates.begin(), scoredCandidates.end());
  for (int i = 0; i < Nl; i++)
    ev[i] = spectrumVecs(scoredCandidates[0].second, i) / spectrumVecs(scoredCandidates[0].second, 0);
  return real_eig[scoredCandidates[0].second];
}

void LinearStepSolver::queryNonlinearBounds(int& first, int& last, const ParamObjective& objectiveFn)
{
  std::vector<int> types;
  objectiveFn.queryParamKinds(types);
  first = 0;
  last  = types.size();
  if (!(types[0] == optimize::LINEAR_COEFF)) {
    int i(types.size() - 1);
    while (i >= 0)
    {
      if (types[i] == optimize::LINEAR_COEFF)
        last = i;
      i--;
    }
  } else {
    int i(0);
    while (i < types.size())
    {
      if (types[i] == optimize::LINEAR_COEFF)
        first = i;
      i++;
    }
    first++;
  }
}

LinearStepSolver::WorkFloat LinearStepSolver::queryNonlinearScale(std::vector<WorkFloat>& dP,
                                                     Table2D<WorkFloat>& S,
                                                     const ParamObjective& objectiveFn)
{
  int first(0), last(0);
  queryNonlinearBounds(first, last, objectiveFn);
  if (first == last)
    return 1.0;
  WorkFloat scale_multiplier(1.0);
  WorkFloat xi(0.5);
  WorkFloat D(0.0);
  for (int i = first; i < last; i++)
    for (int j = first; j < last; j++)
      D += S(i + 1, j + 1) * dP[i + 1] * dP[j + 1];
  scale_multiplier = (1 - xi) * D / ((1 - xi) + xi * std::sqrt(1 + D));
  scale_multiplier = 1.0 / (1.0 - scale_multiplier);
  return scale_multiplier;
}



}
