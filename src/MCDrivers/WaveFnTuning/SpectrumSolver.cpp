

#include "SpectrumSolver.h"
#include <vector>
#include <CPU/BLAS.hpp>
#include "MathKernels/DenseMatOps.h"
#include "MathKernels/InvDetKernels.h"


namespace simlib
{


void SpectrumSolver::solveGeneralizedSpectrum(Table2D<WorkFloat>& A,
                                              Table2D<WorkFloat>& B,
                                              std::vector<WorkFloat>& spectrum_values,
                                              Table2D<WorkFloat>& spectrum_vectors)
{
  int Nl = A.rows();
  assert(A.rows() == A.cols());
  assert(Nl == spectrum_values.size());
  assert(Nl == spectrum_vectors.rows());
  assert(Nl == spectrum_vectors.cols());

  for (int i = 0; i < Nl; i++)
    for (int j = i + 1; j < Nl; j++)
    {
      std::swap(A(i, j), A(j, i));
      std::swap(B(i, j), B(j, i));
    }

  char jl('N');
  char jr('V');
  std::vector<WorkFloat> real_eig(Nl), imag_eig(Nl), beta(Nl);
  int info;
  int scratch_size(-1);
  std::vector<WorkFloat> work(1);
  WorkFloat tt(0);
  int t(1);
  LAPACK::eig_generalized(&jl, &jr, &Nl, A.data(), &Nl, B.data(), &Nl, real_eig.data(), imag_eig.data(), beta.data(), &tt, &t,
               spectrum_vectors.data(), &Nl, work.data(), &scratch_size, &info);
  scratch_size = int(work[0]);
  work.resize(scratch_size);

  LAPACK::eig_generalized(&jl, &jr, &Nl, A.data(), &Nl, B.data(), &Nl, real_eig.data(), imag_eig.data(), beta.data(), &tt, &t,
               spectrum_vectors.data(), &Nl, work.data(), &scratch_size, &info);
  if (info != 0)
    throw std::runtime_error("Invalid Table2D Diagonalization Function, eig_generalized info = " + std::to_string(info));

  for (int i = 0; i < Nl; i++)
    spectrum_values[i] = real_eig[i] / beta[i];
}


void SpectrumSolver::solveGeneralizedSpectrum_Inv(Table2D<WorkFloat>& A,
                                                  Table2D<WorkFloat>& B,
                                                  std::vector<WorkFloat>& spectrum_values,
                                                  Table2D<WorkFloat>& spectrum_vectors)
{
  int Nl = A.rows();
  assert(A.rows() == A.cols());
  assert(Nl == spectrum_values.size());
  assert(Nl == spectrum_vectors.rows());
  assert(Nl == spectrum_vectors.cols());

  invert_square_matrix(B, false);

  Table2D<WorkFloat> invBProduct(Nl, Nl);

  DenseMatOps::matmul(B, A, invBProduct);

  for (int i = 0; i < Nl; i++)
    for (int j = i + 1; j < Nl; j++)
      std::swap(invBProduct(i, j), invBProduct(j, i));

  char jl('N');
  char jr('V');
  std::vector<WorkFloat> imag_eig(Nl);
  Table2D<WorkFloat> leftVecScratch(Nl, Nl);
  int info;
  int scratch_size(-1);
  std::vector<WorkFloat> work(1);
  LAPACK::eig_general(&jl, &jr, &Nl, invBProduct.data(), &Nl, spectrum_values.data(), imag_eig.data(), leftVecScratch.data(), &Nl,
               spectrum_vectors.data(), &Nl, work.data(), &scratch_size, &info);
  scratch_size = int(work[0]);
  work.resize(scratch_size);

  LAPACK::eig_general(&jl, &jr, &Nl, invBProduct.data(), &Nl, spectrum_values.data(), imag_eig.data(), leftVecScratch.data(), &Nl,
               spectrum_vectors.data(), &Nl, work.data(), &scratch_size, &info);
  if (info != 0)
    throw std::runtime_error("Invalid Table2D Diagonalization Function, eig_general info = " + std::to_string(info));
}

}
