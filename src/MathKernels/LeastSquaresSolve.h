

#ifndef LEAST_SQUARES_SOLVE_H
#define LEAST_SQUARES_SOLVE_H

#include <vector>
#include <stdexcept>
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/CoreMatrix.h"
#include "MathKernels/InvDetKernels.h"


namespace simlib
{
template<typename T>
inline void LeastSquaresSolve(std::vector<T>& y, Table2D<T>& A, std::vector<T>& param_vec)
{
  int N = A.size(0);
  int M = A.size(1);
  if (y.size() != N)
    throw std::runtime_error("Differernt number of rows in basis functions that in data points in LeastSquaresSolve.");
  Table2D<T> alpha(M, M);
  alpha = 0.0;
  for (int j = 0; j < M; j++)
    for (int k = 0; k < M; k++)
      for (int i = 0; i < N; i++)
        alpha(k, j) += A(i, j) * A(i, k);
  std::vector<T> beta(M, 0.0);
  for (int k = 0; k < M; k++)
    for (int i = 0; i < N; i++)
      beta[k] += y[i] * A(i, k);
  invert_square_matrix(alpha, false);
  param_vec.resize(M, 0.0);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < M; j++)
      param_vec[i] += alpha(i, j) * beta[j];
}
}

#endif
