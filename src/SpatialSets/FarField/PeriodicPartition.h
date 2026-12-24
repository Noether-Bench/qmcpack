

#ifndef SIMLIB_PERIODICPARTITION_H
#define SIMLIB_PERIODICPARTITION_H

#include "ConfigDefs.h"
#include "SpatialSets/ParticleSystem.h"
#include "FarField/KSpaceGrid.h"
#include "CPU/BLAS.hpp"
#include <cassert>

namespace simlib
{
template<class BasisType>
struct PeriodicPartition
{
  DECLARE_PRECISION_TYPES

  using LatticeType = PeriodicCell;

  void AppendKPoint(fullPrecisionReal k, fullPrecisionReal level_multiplicity = 1.0);

  BasisType& BreakupRef;
  std::vector<FixedVector<fullPrecisionReal, 2>> KGrid;
  int PrepareKVectors(fullPrecisionReal kc, fullPrecisionReal k_continuum, fullPrecisionReal max_cutoff);


  fullPrecisionReal FitPartition(fullPrecisionReal* Fk, fullPrecisionReal* t, fullPrecisionReal* param_delta);
  fullPrecisionReal FitGradPartition(fullPrecisionReal* Fk, fullPrecisionReal* t, fullPrecisionReal* param_delta);
  fullPrecisionReal FitStrainPartition(fullPrecisionReal* Fk, fullPrecisionReal* dFk, fullPrecisionReal* t, fullPrecisionReal* param_delta);
  void FitAllPartitions(fullPrecisionReal* fit_residual,
                    fullPrecisionReal* Fk,
                    fullPrecisionReal* dFk,
                    fullPrecisionReal* t,
                    fullPrecisionReal* gt,
                    fullPrecisionReal* dt,
                    fullPrecisionReal* param_delta);
  fullPrecisionReal FitPartition(fullPrecisionReal* Fk, fullPrecisionReal* t)
  {
    const fullPrecisionReal tolerance = std::numeric_limits<fullPrecisionReal>::epsilon();
    Table2D<fullPrecisionReal> A;
    std::vector<fullPrecisionReal> b;
    Table2D<fullPrecisionReal> cnk;
    int basisCount = BreakupRef.BasisDimension();
    A.resize(basisCount, basisCount);
    b.resize(basisCount, 0.0);
    cnk.resize(basisCount, KGrid.size());
#pragma omp parallel for shared(cnk)
    for (int n = 0; n < basisCount; n++)
    {
      for (int ki = 0; ki < KGrid.size(); ki++)
      {
        fullPrecisionReal k = KGrid[ki][0];
        cnk(n, ki)  = BreakupRef.c(n, k);
      }
    }
    A = 0.0;
    for (int l = 0; l < basisCount; l++)
    {
      for (int ki = 0; ki < KGrid.size(); ki++)
      {
        b[l] += KGrid[ki][1] * Fk[ki] * cnk(l, ki);
        for (int n = 0; n < basisCount; n++)
          A(l, n) += KGrid[ki][1] * cnk(l, ki) * cnk(n, ki);
      }
    }
    int M = A.rows();
    int N = A.cols();
    Table2D<fullPrecisionReal> TransposeA(N, M);
    Table2D<fullPrecisionReal> U, V;
    U.resize(std::min(M, N), M);
    V.resize(N, std::min(M, N));
    std::vector<fullPrecisionReal> S, BasisInv;
    S.resize(std::min(N, M));
    for (int i = 0; i < M; i++)
    {
      for (int j = 0; j < N; j++)
        TransposeA(j, i) = A(i, j);
    }
    char LEFT_MODE  = 'S';
    char RIGHT_MODE = 'S';
    int LDA    = M;
    int LDU    = M;
    int RIGHT_LEAD_DIM   = std::min(M, N);
    int WORK_SIZE  = 10 * std::max(3 * std::min(N, M) + std::max(M, N), 5 * std::min(M, N));
    std::vector<fullPrecisionReal> SCRATCH(WORK_SIZE);
    int SVD_STATUS;
    LAPACK::svd_decompose(LEFT_MODE, RIGHT_MODE, M, N, TransposeA.data(), LDA, &S[0], U.data(), LDU, V.data(), RIGHT_LEAD_DIM, &SCRATCH[0], WORK_SIZE, SVD_STATUS);
    assert(SVD_STATUS == 0);
    int ur = U.rows();
    int uc = U.cols();
    Table2D<fullPrecisionReal> LeftTransposed(uc, ur);
    for (int i = 0; i < ur; i++)
    {
      for (int j = 0; j < uc; j++)
        LeftTransposed(j, i) = U(i, j);
    }
    U.resize(uc, ur);
    U = LeftTransposed;
    fullPrecisionReal SigmaMax = S[0];
    for (int i = 1; i < S.size(); i++)
      SigmaMax = std::max(S[i], SigmaMax);
    BasisInv.resize(S.size());
    for (int i = 0; i < S.size(); i++)
      BasisInv[i] = (S[i] < (tolerance * SigmaMax)) ? 0.0 : (1.0 / S[i]);
    int droppedModes = 0;
    for (int i = 0; i < BasisInv.size(); i++)
      if (BasisInv[i] == 0.0)
        droppedModes++;
    if (droppedModes > 0)
      std::cout << "There were " << droppedModes << " singular values in breakup.\n";
    for (int i = 0; i < basisCount; i++)
      t[i] = 0.0;
    for (int i = 0; i < basisCount; i++)
    {
      fullPrecisionReal mode_weight = 0.0;
      for (int j = 0; j < basisCount; j++)
        mode_weight += U(j, i) * b[j];
      mode_weight *= BasisInv[i];
      for (int k = 0; k < basisCount; k++)
        t[k] += mode_weight * V(k, i);
    }
    fullPrecisionReal Yk, fitResidual;
    fitResidual = 0.0;
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      Yk = Fk[ki];
      for (int n = 0; n < basisCount; n++)
      {
        Yk -= cnk(n, ki) * t[n];
      }
      fitResidual += KGrid[ki][1] * Yk * Yk;
    }
    return (fitResidual);
  }


  PeriodicPartition(BasisType& breakup_basis_in) : BreakupRef(breakup_basis_in)
  {
  }


  fullPrecisionReal FitGradPartition(fullPrecisionReal* Fk, fullPrecisionReal* t)
  {
    const fullPrecisionReal tolerance = std::numeric_limits<fullPrecisionReal>::epsilon();
    Table2D<fullPrecisionReal> A;
    std::vector<fullPrecisionReal> b;
    Table2D<fullPrecisionReal> cnk;
    int basisCount = BreakupRef.BasisDimension();
    A.resize(basisCount, basisCount);
    b.resize(basisCount, 0.0);
    cnk.resize(basisCount, KGrid.size());
    for (int n = 0; n < basisCount; n++)
    {
      for (int ki = 0; ki < KGrid.size(); ki++)
      {
        fullPrecisionReal k = KGrid[ki][0];
        cnk(n, ki)  = BreakupRef.c(n, k);
      }
    }

    A = 0.0;
    for (int l = 0; l < basisCount; l++)
    {
      for (int ki = 0; ki < KGrid.size(); ki++)
      {
        fullPrecisionReal k2 = KGrid[ki][0] * KGrid[ki][0];
        b[l] += k2 * KGrid[ki][1] * Fk[ki] * cnk(l, ki);
        for (int n = 0; n < basisCount; n++)
          A(l, n) += k2 * KGrid[ki][1] * cnk(l, ki) * cnk(n, ki);
      }
    }
    int M = A.rows();
    int N = A.cols();
    Table2D<fullPrecisionReal> TransposeA(N, M);
    Table2D<fullPrecisionReal> U, V;
    U.resize(std::min(M, N), M);
    V.resize(N, std::min(M, N));
    std::vector<fullPrecisionReal> S, BasisInv;
    S.resize(std::min(N, M));
    for (int i = 0; i < M; i++)
    {
      for (int j = 0; j < N; j++)
        TransposeA(j, i) = A(i, j);
    }
    char LEFT_MODE  = 'S';
    char RIGHT_MODE = 'S';
    int LDA    = M;
    int LDU    = M;
    int RIGHT_LEAD_DIM   = std::min(M, N);
    int WORK_SIZE  = 10 * std::max(3 * std::min(N, M) + std::max(M, N), 5 * std::min(M, N));
    std::vector<fullPrecisionReal> SCRATCH(WORK_SIZE);
    int SVD_STATUS;
    LAPACK::svd_decompose(LEFT_MODE, RIGHT_MODE, M, N, TransposeA.data(), LDA, &S[0], U.data(), LDU, V.data(), RIGHT_LEAD_DIM, &SCRATCH[0], WORK_SIZE, SVD_STATUS);
    assert(SVD_STATUS == 0);
    int ur = U.rows();
    int uc = U.cols();
    Table2D<fullPrecisionReal> LeftTransposed(uc, ur);
    for (int i = 0; i < ur; i++)
    {
      for (int j = 0; j < uc; j++)
        LeftTransposed(j, i) = U(i, j);
    }
    U.resize(uc, ur);
    U = LeftTransposed;
    fullPrecisionReal SigmaMax = S[0];
    for (int i = 1; i < S.size(); i++)
      SigmaMax = std::max(S[i], SigmaMax);
    BasisInv.resize(S.size());
    for (int i = 0; i < S.size(); i++)
      BasisInv[i] = (S[i] < (tolerance * SigmaMax)) ? 0.0 : (1.0 / S[i]);
    int droppedModes = 0;
    for (int i = 0; i < BasisInv.size(); i++)
      if (BasisInv[i] == 0.0)
        droppedModes++;
    if (droppedModes > 0)
      std::cout << "There were " << droppedModes << " singular values in breakup.\n";
    for (int i = 0; i < basisCount; i++)
      t[i] = 0.0;
    for (int i = 0; i < basisCount; i++)
    {
      fullPrecisionReal mode_weight = 0.0;
      for (int j = 0; j < basisCount; j++)
        mode_weight += U(j, i) * b[j];
      mode_weight *= BasisInv[i];
      for (int k = 0; k < basisCount; k++)
        t[k] += mode_weight * V(k, i);
    }
    fullPrecisionReal Yk, fitResidual;
    fitResidual = 0.0;
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      fullPrecisionReal k2 = KGrid[ki][0] * KGrid[ki][0];
      Yk           = Fk[ki];
      for (int n = 0; n < basisCount; n++)
      {
        Yk -= cnk(n, ki) * t[n];
      }
      fitResidual += k2 * KGrid[ki][1] * Yk * Yk;
    }
    return (fitResidual);
  }
};

template<class BasisType>
typename PeriodicPartition<BasisType>::fullPrecisionReal PeriodicPartition<BasisType>::FitGradPartition(fullPrecisionReal* Fk,
                                                                                   fullPrecisionReal* t,
                                                                                   fullPrecisionReal* param_delta)
{
  const fullPrecisionReal tolerance = std::numeric_limits<fullPrecisionReal>::epsilon();
  Table2D<fullPrecisionReal> A;
  std::vector<fullPrecisionReal> b;
  Table2D<fullPrecisionReal> cnk;
  int N = BreakupRef.BasisDimension();
  A.resize(N, N);
  b.resize(N, 0.0);
  cnk.resize(N, KGrid.size());
  for (int n = 0; n < N; n++)
  {
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      fullPrecisionReal k = KGrid[ki][0];
      cnk(n, ki)  = BreakupRef.c(n, k);
    }
  }
  A = 0.0;
  for (int l = 0; l < N; l++)
  {
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      fullPrecisionReal k2 = KGrid[ki][0] * KGrid[ki][0];
      b[l] += k2 * KGrid[ki][1] * Fk[ki] * cnk(l, ki);
      for (int n = 0; n < N; n++)
        A(l, n) += k2 * KGrid[ki][1] * cnk(l, ki) * cnk(n, ki);
    }
  }
  int M = N;
  for (int i = 0; i < N; i++)
    if (!param_delta[i])
      M--;
  Table2D<fullPrecisionReal> Ac;
  Ac.resize(M, M);
  std::vector<fullPrecisionReal> bc(M, 0.0), tc(M, 0.0);
  int j = 0;
  for (int col = 0; col < N; col++)
  {
    if (param_delta[col])
    {
      int i = 0;
      for (int row = 0; row < N; row++)
        if (param_delta[row])
        {
          Ac(i, j) = A(row, col);
          i++;
        }
      j++;
    }
    else
    {
      for (int row = 0; row < N; row++)
        b[row] -= A(row, col) * t[col];
    }
  }
  j = 0;
  for (int row = 0; row < N; row++)
    if (param_delta[row])
    {
      bc[j] = b[row];
      j++;
    }
  int m = Ac.rows();
  int n = Ac.cols();
  Table2D<fullPrecisionReal> TransposeA(n, m);
  Table2D<fullPrecisionReal> U, V;
  U.resize(std::min(m, n), m);
  V.resize(n, std::min(m, n));
  std::vector<fullPrecisionReal> S, BasisInv;
  S.resize(std::min(n, m));
  for (int i = 0; i < m; i++)
  {
    for (int j = 0; j < n; j++)
      TransposeA(j, i) = Ac(i, j);
  }
  char LEFT_MODE  = 'S';
  char RIGHT_MODE = 'S';
  int LDA    = m;
  int LDU    = m;
  int RIGHT_LEAD_DIM   = std::min(m, n);
  int WORK_SIZE  = 10 * std::max(3 * std::min(n, m) + std::max(m, n), 5 * std::min(m, n));
  std::vector<fullPrecisionReal> SCRATCH(WORK_SIZE);
  int SVD_STATUS;
  LAPACK::svd_decompose(LEFT_MODE, RIGHT_MODE, m, n, TransposeA.data(), LDA, &S[0], U.data(), LDU, V.data(), RIGHT_LEAD_DIM, &SCRATCH[0], WORK_SIZE, SVD_STATUS);
  assert(SVD_STATUS == 0);
  int ur = U.rows();
  int uc = U.cols();
  Table2D<fullPrecisionReal> LeftTransposed(uc, ur);
  for (int i = 0; i < ur; i++)
  {
    for (int j = 0; j < uc; j++)
      LeftTransposed(j, i) = U(i, j);
  }
  U.resize(uc, ur);
  U = LeftTransposed;
  fullPrecisionReal SigmaMax = S[0];
  for (int i = 1; i < M; i++)
    SigmaMax = std::max(S[i], SigmaMax);
  for (int i = 0; i < M; i++)
    if (S[i] < 0.0)
      std::cout << "negative singlar value.\n";
  BasisInv.resize(S.size());
  for (int i = 0; i < M; i++)
    BasisInv[i] = (S[i] < (tolerance * SigmaMax)) ? 0.0 : (1.0 / S[i]);
  int droppedModes = 0;
  for (int i = 0; i < BasisInv.size(); i++)
    if (BasisInv[i] == 0.0)
      droppedModes++;
  if (droppedModes > 0)
    std::cout << "There were " << droppedModes << " singular values in breakup.\n";
  for (int i = 0; i < M; i++)
  {
    fullPrecisionReal mode_weight = 0.0;
    for (int j = 0; j < M; j++)
      mode_weight += U(j, i) * bc[j];
    mode_weight *= BasisInv[i];
    for (int k = 0; k < M; k++)
      tc[k] += mode_weight * V(k, i);
  }
  j = 0;
  for (int i = 0; i < N; i++)
    if (param_delta[i])
    {
      t[i] = tc[j];
      j++;
    }
  fullPrecisionReal Yk, fitResidual;
  fitResidual = 0.0;
  for (int ki = 0; ki < KGrid.size(); ki++)
  {
    Yk = Fk[ki];
    for (int n = 0; n < N; n++)
    {
      Yk -= cnk(n, ki) * t[n];
    }
    fitResidual += KGrid[ki][0] * KGrid[ki][0] * KGrid[ki][1] * Yk * Yk;
  }
  return (fitResidual);
}


template<class BasisType>
void PeriodicPartition<BasisType>::AppendKPoint(fullPrecisionReal k, fullPrecisionReal level_multiplicity  )
{
  int ki = 0;
  while ((ki < KGrid.size()) && (std::abs(k - KGrid[ki][0]) > 1.0e-12))
    ki++;
  if (ki == KGrid.size())
  {
    FixedVector<fullPrecisionReal, 2> workspace_buf(k, level_multiplicity);
    KGrid.push_back(workspace_buf);
  }
  else
    KGrid[ki][1] += level_multiplicity;
}


template<class BasisType>
int PeriodicPartition<BasisType>::PrepareKVectors(fullPrecisionReal kc, fullPrecisionReal k_continuum, fullPrecisionReal max_cutoff)
{
  KSpaceGrid kshell_container;
  const auto& lattice_ref = BreakupRef.get_cell_lattice();
  kshell_container.updateKGrid(lattice_ref, k_continuum, lattice_ref.ndim);
  bool within_cutoff    = true;
  fullPrecisionReal kc2 = kc * kc;
  size_t ks = 0;
  kc2       = std::max(kc2, static_cast<fullPrecisionReal>(kshell_container.getKMagSquared()[kshell_container.getShellOffsets()[ks]]));
  while (within_cutoff)
  {
    if (kshell_container.getKMagSquared()[kshell_container.getShellOffsets()[ks]] > kc2)
      within_cutoff = false;
    else
      ks++;
  }
  size_t usable_shells = ks;
  size_t num_pts      = kshell_container.getKPointCount() - kshell_container.getShellOffsets()[ks];
  for (; ks < kshell_container.getShellOffsets().size() - 1; ks++)
    AppendKPoint(std::sqrt(kshell_container.getKMagSquared()[kshell_container.getShellOffsets()[ks]]), kshell_container.getShellOffsets()[ks + 1] - kshell_container.getShellOffsets()[ks]);
  fullPrecisionReal k_element_volume = 8 * M_PI * M_PI * M_PI / BreakupRef.get_cell_volume();
  const int N      = 4000;
  fullPrecisionReal k_step = (max_cutoff - k_continuum) / N;
  for (int i = 0; i < N; i++)
  {
    fullPrecisionReal k1         = k_continuum + k_step * i;
    fullPrecisionReal k2         = k1 + k_step;
    fullPrecisionReal k_midpoint       = 0.5 * (k1 + k2);
    fullPrecisionReal spherical_k_volume   = 4.0 * M_PI * (k2 * k2 * k2 - k1 * k1 * k1) / 3.0;
    fullPrecisionReal level_multiplicity = spherical_k_volume / k_element_volume;
    AppendKPoint(k_midpoint, level_multiplicity);
    num_pts += static_cast<int>(level_multiplicity);
  }
  run_log() << "  NUMBER OF OPT_BREAK KVECS = " << num_pts << std::endl;

  return usable_shells;
}


template<class BasisType>
typename PeriodicPartition<BasisType>::fullPrecisionReal PeriodicPartition<BasisType>::FitPartition(fullPrecisionReal* Fk,
                                                                               fullPrecisionReal* t,
                                                                               fullPrecisionReal* param_delta)
{
  const fullPrecisionReal tolerance = std::numeric_limits<fullPrecisionReal>::epsilon();
  Table2D<fullPrecisionReal> A;
  std::vector<fullPrecisionReal> b;
  Table2D<fullPrecisionReal> cnk;
  int N = BreakupRef.BasisDimension();
  A.resize(N, N);
  b.resize(N, 0.0);
  cnk.resize(N, KGrid.size());
  for (int n = 0; n < N; n++)
  {
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      fullPrecisionReal k = KGrid[ki][0];
      cnk(n, ki)  = BreakupRef.c(n, k);
    }
  }
  A = 0.0;
  for (int l = 0; l < N; l++)
  {
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      b[l] += KGrid[ki][1] * Fk[ki] * cnk(l, ki);
      for (int n = 0; n < N; n++)
        A(l, n) += KGrid[ki][1] * cnk(l, ki) * cnk(n, ki);
    }
  }
  int M = N;
  for (int i = 0; i < N; i++)
    if (!param_delta[i])
      M--;
  Table2D<fullPrecisionReal> Ac;
  Ac.resize(M, M);
  std::vector<fullPrecisionReal> bc(M, 0.0), tc(M, 0.0);
  int j = 0;
  for (int col = 0; col < N; col++)
  {
    if (param_delta[col])
    {
      int i = 0;
      for (int row = 0; row < N; row++)
        if (param_delta[row])
        {
          Ac(i, j) = A(row, col);
          i++;
        }
      j++;
    }
    else
    {
      for (int row = 0; row < N; row++)
        b[row] -= A(row, col) * t[col];
    }
  }
  j = 0;
  for (int row = 0; row < N; row++)
    if (param_delta[row])
    {
      bc[j] = b[row];
      j++;
    }
  int m = Ac.rows();
  int n = Ac.cols();
  Table2D<fullPrecisionReal> TransposeA(n, m);
  Table2D<fullPrecisionReal> U, V;
  U.resize(std::min(m, n), m);
  V.resize(n, std::min(m, n));
  std::vector<fullPrecisionReal> S, BasisInv;
  S.resize(std::min(n, m));
  for (int i = 0; i < m; i++)
  {
    for (int j = 0; j < n; j++)
      TransposeA(j, i) = Ac(i, j);
  }
  char LEFT_MODE  = 'S';
  char RIGHT_MODE = 'S';
  int LDA    = m;
  int LDU    = m;
  int RIGHT_LEAD_DIM   = std::min(m, n);
  int WORK_SIZE  = 10 * std::max(3 * std::min(n, m) + std::max(m, n), 5 * std::min(m, n));
  std::vector<fullPrecisionReal> SCRATCH(WORK_SIZE);
  int SVD_STATUS;
  LAPACK::svd_decompose(LEFT_MODE, RIGHT_MODE, m, n, TransposeA.data(), LDA, &S[0], U.data(), LDU, V.data(), RIGHT_LEAD_DIM, &SCRATCH[0], WORK_SIZE, SVD_STATUS);
  assert(SVD_STATUS == 0);
  int ur = U.rows();
  int uc = U.cols();
  Table2D<fullPrecisionReal> LeftTransposed(uc, ur);
  for (int i = 0; i < ur; i++)
  {
    for (int j = 0; j < uc; j++)
      LeftTransposed(j, i) = U(i, j);
  }
  U.resize(uc, ur);
  U = LeftTransposed;
  fullPrecisionReal SigmaMax = S[0];
  for (int i = 1; i < M; i++)
    SigmaMax = std::max(S[i], SigmaMax);
  for (int i = 0; i < M; i++)
    if (S[i] < 0.0)
      std::cout << "negative singlar value.\n";
  BasisInv.resize(S.size());
  for (int i = 0; i < M; i++)
    BasisInv[i] = (S[i] < (tolerance * SigmaMax)) ? 0.0 : (1.0 / S[i]);
  int droppedModes = 0;
  for (int i = 0; i < BasisInv.size(); i++)
    if (BasisInv[i] == 0.0)
      droppedModes++;
  if (droppedModes > 0)
    std::cout << "There were " << droppedModes << " singular values in breakup.\n";
  for (int i = 0; i < M; i++)
  {
    fullPrecisionReal mode_weight = 0.0;
    for (int j = 0; j < M; j++)
      mode_weight += U(j, i) * bc[j];
    mode_weight *= BasisInv[i];
    for (int k = 0; k < M; k++)
      tc[k] += mode_weight * V(k, i);
  }
  j = 0;
  for (int i = 0; i < N; i++)
    if (param_delta[i])
    {
      t[i] = tc[j];
      j++;
    }
  fullPrecisionReal Yk, fitResidual;
  fitResidual = 0.0;
  for (int ki = 0; ki < KGrid.size(); ki++)
  {
    Yk = Fk[ki];
    for (int n = 0; n < N; n++)
    {
      Yk -= cnk(n, ki) * t[n];
    }
    fitResidual += KGrid[ki][1] * Yk * Yk;
  }
  return (fitResidual);
}


template<class BasisType>
typename PeriodicPartition<BasisType>::fullPrecisionReal PeriodicPartition<BasisType>::FitStrainPartition(fullPrecisionReal* Fk,
                                                                                     fullPrecisionReal* dFk,
                                                                                     fullPrecisionReal* t,
                                                                                     fullPrecisionReal* param_delta)
{
  const fullPrecisionReal tolerance = std::numeric_limits<fullPrecisionReal>::epsilon();
  Table2D<fullPrecisionReal> A;
  std::vector<fullPrecisionReal> b;
  Table2D<fullPrecisionReal> coef_deriv_table;
  int N = BreakupRef.BasisDimension();
  A.resize(N, N);
  b.resize(N, 0.0);
  coef_deriv_table.resize(N, KGrid.size());
  for (int n = 0; n < N; n++)
  {
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      fullPrecisionReal k = KGrid[ki][0];
      coef_deriv_table(n, ki) = BreakupRef.coef_deriv_k(n, k);
    }
  }
  A = 0.0;
  for (int l = 0; l < N; l++)
  {
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      fullPrecisionReal k2 = KGrid[ki][0] * KGrid[ki][0];
      b[l] += k2 * KGrid[ki][1] * (dFk[ki]) * coef_deriv_table(l, ki);
      for (int n = 0; n < N; n++)
        A(l, n) += k2 * KGrid[ki][1] * coef_deriv_table(l, ki) * coef_deriv_table(n, ki);
    }
  }
  int M = N;
  for (int i = 0; i < N; i++)
    if (!param_delta[i])
      M--;
  Table2D<fullPrecisionReal> Ac;
  Ac.resize(M, M);
  std::vector<fullPrecisionReal> bc(M, 0.0), tc(M, 0.0);
  int j = 0;
  for (int col = 0; col < N; col++)
  {
    if (param_delta[col])
    {
      int i = 0;
      for (int row = 0; row < N; row++)
        if (param_delta[row])
        {
          Ac(i, j) = A(row, col);
          i++;
        }
      j++;
    }
    else
    {
      for (int row = 0; row < N; row++)
        b[row] -= A(row, col) * t[col];
    }
  }
  j = 0;
  for (int row = 0; row < N; row++)
    if (param_delta[row])
    {
      bc[j] = b[row];
      j++;
    }
  int m = Ac.rows();
  int n = Ac.cols();
  Table2D<fullPrecisionReal> TransposeA(n, m);
  Table2D<fullPrecisionReal> U, V;
  U.resize(std::min(m, n), m);
  V.resize(n, std::min(m, n));
  std::vector<fullPrecisionReal> S, BasisInv;
  S.resize(std::min(n, m));
  for (int i = 0; i < m; i++)
  {
    for (int j = 0; j < n; j++)
      TransposeA(j, i) = Ac(i, j);
  }
  char LEFT_MODE  = 'S';
  char RIGHT_MODE = 'S';
  int LDA    = m;
  int LDU    = m;
  int RIGHT_LEAD_DIM   = std::min(m, n);
  int WORK_SIZE  = 10 * std::max(3 * std::min(n, m) + std::max(m, n), 5 * std::min(m, n));
  std::vector<fullPrecisionReal> SCRATCH(WORK_SIZE);
  int SVD_STATUS;
  LAPACK::svd_decompose(LEFT_MODE, RIGHT_MODE, m, n, TransposeA.data(), LDA, &S[0], U.data(), LDU, V.data(), RIGHT_LEAD_DIM, &SCRATCH[0], WORK_SIZE, SVD_STATUS);
  assert(SVD_STATUS == 0);
  int ur = U.rows();
  int uc = U.cols();
  Table2D<fullPrecisionReal> LeftTransposed(uc, ur);
  for (int i = 0; i < ur; i++)
  {
    for (int j = 0; j < uc; j++)
      LeftTransposed(j, i) = U(i, j);
  }
  U.resize(uc, ur);
  U = LeftTransposed;
  fullPrecisionReal SigmaMax = S[0];
  for (int i = 1; i < M; i++)
    SigmaMax = std::max(S[i], SigmaMax);
  for (int i = 0; i < M; i++)
    if (S[i] < 0.0)
      std::cout << "negative singlar value.\n";
  BasisInv.resize(S.size());
  for (int i = 0; i < M; i++)
    BasisInv[i] = (S[i] < (tolerance * SigmaMax)) ? 0.0 : (1.0 / S[i]);
  int droppedModes = 0;
  for (int i = 0; i < BasisInv.size(); i++)
    if (BasisInv[i] == 0.0)
      droppedModes++;
  if (droppedModes > 0)
    std::cout << "There were " << droppedModes << " singular values in breakup.\n";
  for (int i = 0; i < M; i++)
  {
    fullPrecisionReal mode_weight = 0.0;
    for (int j = 0; j < M; j++)
      mode_weight += U(j, i) * bc[j];
    mode_weight *= BasisInv[i];
    for (int k = 0; k < M; k++)
      tc[k] += mode_weight * V(k, i);
  }
  j = 0;
  for (int i = 0; i < N; i++)
    if (param_delta[i])
    {
      t[i] = tc[j];
      j++;
    }
  fullPrecisionReal Yk, fitResidual;
  fitResidual = 0.0;
  for (int ki = 0; ki < KGrid.size(); ki++)
  {
    Yk = dFk[ki];
    for (int n = 0; n < N; n++)
    {
      Yk -= coef_deriv_table(n, ki) * t[n];
    }
    fitResidual += KGrid[ki][0] * KGrid[ki][0] * KGrid[ki][1] * Yk * Yk;
  }
  return (fitResidual);
}


template<class BasisType>
void PeriodicPartition<BasisType>::FitAllPartitions(fullPrecisionReal* residual_list,
                                           fullPrecisionReal* Fk,
                                           fullPrecisionReal* dFk,
                                           fullPrecisionReal* t,
                                           fullPrecisionReal* gt,
                                           fullPrecisionReal* dt,
                                           fullPrecisionReal* param_delta)
{
  const fullPrecisionReal tolerance = std::numeric_limits<fullPrecisionReal>::epsilon();
  Table2D<fullPrecisionReal> A;
  Table2D<fullPrecisionReal> Af;
  Table2D<fullPrecisionReal> As;

  std::vector<fullPrecisionReal> b;
  std::vector<fullPrecisionReal> bf;
  std::vector<fullPrecisionReal> bs;

  Table2D<fullPrecisionReal> cnk;
  Table2D<fullPrecisionReal> coef_deriv_table;

  int N = BreakupRef.BasisDimension();

  A.resize(N, N);
  Af.resize(N, N);
  As.resize(N, N);

  b.resize(N, 0.0);
  bf.resize(N, 0.0);
  bs.resize(N, 0.0);

  cnk.resize(N, KGrid.size());
  coef_deriv_table.resize(N, KGrid.size());
  for (int n = 0; n < N; n++)
  {
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      fullPrecisionReal k = KGrid[ki][0];
      cnk(n, ki)  = BreakupRef.c(n, k);
      coef_deriv_table(n, ki) = BreakupRef.coef_deriv_k(n, k);
    }
  }
  A  = 0.0;
  Af = 0.0;
  As = 0.0;

  for (int l = 0; l < N; l++)
  {
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      fullPrecisionReal k2 = KGrid[ki][0] * KGrid[ki][0];

      fullPrecisionReal workspace_buf = KGrid[ki][1] * Fk[ki] * cnk(l, ki);
      b[l] += workspace_buf;
      bf[l] += k2 * workspace_buf;
      bs[l] += k2 * KGrid[ki][1] * dFk[ki] * coef_deriv_table(l, ki);

      for (int n = 0; n < N; n++)
      {
        workspace_buf = KGrid[ki][1] * cnk(l, ki) * cnk(n, ki);
        A(l, n) += workspace_buf;
        Af(l, n) += k2 * workspace_buf;
        As(l, n) += k2 * KGrid[ki][1] * coef_deriv_table(l, ki) * coef_deriv_table(n, ki);
      }
    }
  }

  int M = N;
  for (int i = 0; i < N; i++)
    if (!param_delta[i])
      M--;
  Table2D<fullPrecisionReal> Ac;
  Table2D<fullPrecisionReal> Afc;
  Table2D<fullPrecisionReal> Asc;
  Ac.resize(M, M);
  Afc.resize(M, M);
  Asc.resize(M, M);
  std::vector<fullPrecisionReal> bc(M, 0.0), bfc(M, 0.0), bsc(M, 0.0), tc(M, 0.0), tfc(M, 0.0), tsc(M, 0.0);
  int j = 0;
  for (int col = 0; col < N; col++)
  {
    if (param_delta[col])
    {
      int i = 0;
      for (int row = 0; row < N; row++)
        if (param_delta[row])
        {
          Ac(i, j)  = A(row, col);
          Afc(i, j) = Af(row, col);
          Asc(i, j) = As(row, col);
          i++;
        }
      j++;
    }
    else
    {
      for (int row = 0; row < N; row++)
      {
        b[row] -= A(row, col) * t[col];
        bf[row] -= Af(row, col) * gt[col];
        bs[row] -= As(row, col) * dt[col];
      }
    }
  }
  j = 0;
  for (int row = 0; row < N; row++)
    if (param_delta[row])
    {
      bc[j]  = b[row];
      bfc[j] = bf[row];
      bsc[j] = bs[row];
      j++;
    }
  int m = Ac.rows();
  int n = Ac.cols();
  Table2D<fullPrecisionReal> fit_transposed(n, m);
  Table2D<fullPrecisionReal> value_transposed(n, m);
  Table2D<fullPrecisionReal> deriv_transposed(n, m);
  Table2D<fullPrecisionReal> U, V;
  Table2D<fullPrecisionReal> Uf, Vf;
  Table2D<fullPrecisionReal> Us, Vs;

  U.resize(std::min(m, n), m);
  V.resize(n, std::min(m, n));

  Uf.resize(std::min(m, n), m);
  Vf.resize(n, std::min(m, n));

  Us.resize(std::min(m, n), m);
  Vs.resize(n, std::min(m, n));

  std::vector<fullPrecisionReal> S, BasisInv;
  S.resize(std::min(n, m));

  std::vector<fullPrecisionReal> Sf, ValueSigmaInv;
  Sf.resize(std::min(n, m));

  std::vector<fullPrecisionReal> Ss, DerivSigmaInv;
  Ss.resize(std::min(n, m));
  for (int i = 0; i < m; i++)
  {
    for (int j = 0; j < n; j++)
    {
      fit_transposed(j, i)  = Ac(i, j);
      value_transposed(j, i) = Afc(i, j);
      deriv_transposed(j, i) = Asc(i, j);
    }
  }
  char LEFT_MODE  = 'S';
  char RIGHT_MODE = 'S';
  int LDA    = m;
  int LDU    = m;
  int RIGHT_LEAD_DIM   = std::min(m, n);
  int WORK_SIZE  = 10 * std::max(3 * std::min(n, m) + std::max(m, n), 5 * std::min(m, n));
  std::vector<fullPrecisionReal> SCRATCH(WORK_SIZE);
  int SVD_STATUS;
  LAPACK::svd_decompose(LEFT_MODE, RIGHT_MODE, m, n, fit_transposed.data(), LDA, &S[0], U.data(), LDU, V.data(), RIGHT_LEAD_DIM, &SCRATCH[0], WORK_SIZE, SVD_STATUS);
  assert(SVD_STATUS == 0);

  LAPACK::svd_decompose(LEFT_MODE, RIGHT_MODE, m, n, value_transposed.data(), LDA, &Sf[0], Uf.data(), LDU, Vf.data(), RIGHT_LEAD_DIM, &SCRATCH[0], WORK_SIZE,
                SVD_STATUS);
  assert(SVD_STATUS == 0);

  LAPACK::svd_decompose(LEFT_MODE, RIGHT_MODE, m, n, deriv_transposed.data(), LDA, &Ss[0], Us.data(), LDU, Vs.data(), RIGHT_LEAD_DIM, &SCRATCH[0], WORK_SIZE,
                SVD_STATUS);
  assert(SVD_STATUS == 0);

  int ur = U.rows();
  int uc = U.cols();
  Table2D<fullPrecisionReal> fit_left_transposed(uc, ur);
  Table2D<fullPrecisionReal> value_left_transposed(uc, ur);
  Table2D<fullPrecisionReal> deriv_left_transposed(uc, ur);
  for (int i = 0; i < ur; i++)
  {
    for (int j = 0; j < uc; j++)
    {
      fit_left_transposed(j, i)  = U(i, j);
      value_left_transposed(j, i) = Uf(i, j);
      deriv_left_transposed(j, i) = Us(i, j);
    }
  }
  U.resize(uc, ur);
  U = fit_left_transposed;

  Uf.resize(uc, ur);
  Uf = value_left_transposed;

  Us.resize(uc, ur);
  Us = deriv_left_transposed;

  auto invertSingularValues = [M, tolerance](const std::vector<fullPrecisionReal>& sigma,
                                             std::vector<fullPrecisionReal>& sigma_inv, const char* kind) {
    fullPrecisionReal SigmaMax = sigma[0];
    for (int i = 1; i < M; i++)
      SigmaMax = std::max(sigma[i], SigmaMax);
    for (int i = 0; i < M; i++)
      if (sigma[i] < 0.0)
        std::cout << "negative singlar value.\n";
    sigma_inv.resize(sigma.size());
    for (int i = 0; i < M; i++)
      sigma_inv[i] = (sigma[i] < (tolerance * SigmaMax)) ? 0.0 : (1.0 / sigma[i]);
    int droppedModes = 0;
    for (int i = 0; i < sigma_inv.size(); i++)
      if (sigma_inv[i] == 0.0)
        droppedModes++;
    if (droppedModes > 0)
      std::cout << "There were " << droppedModes << " singular values in " << kind << " breakup.\n";
  };
  invertSingularValues(S, BasisInv, "energy_unit_set");
  invertSingularValues(Sf, ValueSigmaInv, "force");
  invertSingularValues(Ss, DerivSigmaInv, "strain");

  for (int i = 0; i < M; i++)
  {
    fullPrecisionReal mode_weight   = 0.0;
    fullPrecisionReal value_mode_weight = 0.0;
    fullPrecisionReal deriv_mode_weight = 0.0;

    for (int j = 0; j < M; j++)
    {
      mode_weight += U(j, i) * bc[j];
      value_mode_weight += Uf(j, i) * bfc[j];
      deriv_mode_weight += Us(j, i) * bsc[j];
    }

    mode_weight *= BasisInv[i];
    value_mode_weight *= ValueSigmaInv[i];
    deriv_mode_weight *= DerivSigmaInv[i];

    for (int k = 0; k < M; k++)
    {
      tc[k] += mode_weight * V(k, i);
      tfc[k] += value_mode_weight * Vf(k, i);
      tsc[k] += deriv_mode_weight * Vs(k, i);
    }
  }
  j = 0;
  for (int i = 0; i < N; i++)
    if (param_delta[i])
    {
      t[i]  = tc[j];
      gt[i] = tfc[j];
      dt[i] = tsc[j];
      j++;
    }
  fullPrecisionReal Yk(0.0), fitResidual(0.0);
  fullPrecisionReal target_value(0.0), chi2_value(0.0);
  fullPrecisionReal target_deriv(0.0), chi2_deriv(0.0);

  for (int ki = 0; ki < KGrid.size(); ki++)
  {
    Yk   = Fk[ki];
    target_value = Fk[ki];
    target_deriv = dFk[ki];

    for (int n = 0; n < N; n++)
    {
      Yk -= cnk(n, ki) * t[n];
      target_value -= cnk(n, ki) * gt[n];
      target_deriv -= coef_deriv_table(n, ki) * dt[n];
    }
    fitResidual += KGrid[ki][1] * Yk * Yk;
    chi2_value += KGrid[ki][0] * KGrid[ki][0] * KGrid[ki][1] * target_value * target_value;
    chi2_deriv += KGrid[ki][0] * KGrid[ki][0] * KGrid[ki][1] * target_deriv * target_deriv;
  }

  residual_list[0] = fitResidual;
  residual_list[1] = chi2_value;
  residual_list[2] = chi2_deriv;

}

}

#endif
