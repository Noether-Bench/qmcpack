
#include "spline_build.h"
#include <array>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <vector>

void init_simd_data();

void fit_coefs_1d_d(UniformAxis bin_counts, BoundarySpec_d bc, double* data, intptr_t data_stride, double* param_vec, intptr_t coef_stride);


void solve_clamped_1d_d(double band_list[], double param_vec[], int M, int coef_stride)
{
  band_list[4 * (0) + 1] /= band_list[4 * (0) + 0];
  band_list[4 * (0) + 2] /= band_list[4 * (0) + 0];
  band_list[4 * (0) + 3] /= band_list[4 * (0) + 0];
  band_list[4 * (0) + 0] = 1.0;
  band_list[4 * (1) + 1] -= band_list[4 * (1) + 0] * band_list[4 * (0) + 1];
  band_list[4 * (1) + 2] -= band_list[4 * (1) + 0] * band_list[4 * (0) + 2];
  band_list[4 * (1) + 3] -= band_list[4 * (1) + 0] * band_list[4 * (0) + 3];
  band_list[4 * (0) + 0] = 0.0;
  band_list[4 * (1) + 2] /= band_list[4 * (1) + 1];
  band_list[4 * (1) + 3] /= band_list[4 * (1) + 1];
  band_list[4 * (1) + 1] = 1.0;

  for (int row = 2; row < (M + 1); row++)
  {
    band_list[4 * (row) + 1] -= band_list[4 * (row) + 0] * band_list[4 * (row - 1) + 2];
    band_list[4 * (row) + 3] -= band_list[4 * (row) + 0] * band_list[4 * (row - 1) + 3];
    band_list[4 * (row) + 2] /= band_list[4 * (row) + 1];
    band_list[4 * (row) + 3] /= band_list[4 * (row) + 1];
    band_list[4 * (row) + 0] = 0.0;
    band_list[4 * (row) + 1] = 1.0;
  }

  band_list[4 * (M + 1) + 1] -= band_list[4 * (M + 1) + 0] * band_list[4 * (M - 1) + 2];
  band_list[4 * (M + 1) + 3] -= band_list[4 * (M + 1) + 0] * band_list[4 * (M - 1) + 3];
  band_list[4 * (M + 1) + 2] -= band_list[4 * (M + 1) + 1] * band_list[4 * (M) + 2];
  band_list[4 * (M + 1) + 3] -= band_list[4 * (M + 1) + 1] * band_list[4 * (M) + 3];
  band_list[4 * (M + 1) + 3] /= band_list[4 * (M + 1) + 2];
  band_list[4 * (M + 1) + 2] = 1.0;

  param_vec[(M + 1) * coef_stride] = band_list[4 * (M + 1) + 3];
  for (int row = M; row > 0; row--)
    param_vec[row * coef_stride] = band_list[4 * (row) + 3] - band_list[4 * (row) + 2] * param_vec[coef_stride * (row + 1)];

  param_vec[0] = band_list[4 * (0) + 3] - band_list[4 * (0) + 1] * param_vec[1 * coef_stride] - band_list[4 * (0) + 2] * param_vec[2 * coef_stride];
}

void solve_periodic_1d_d(double band_list[], double param_vec[], double wrapColumn[], int M, size_t coef_stride)
{
  band_list[4 * (0) + 2] /= band_list[4 * (0) + 1];
  band_list[4 * (0) + 0] /= band_list[4 * (0) + 1];
  band_list[4 * (0) + 3] /= band_list[4 * (0) + 1];
  band_list[4 * (0) + 1] = 1.0;
  band_list[4 * (M - 1) + 1] -= band_list[4 * (M - 1) + 2] * band_list[4 * (0) + 0];
  band_list[4 * (M - 1) + 3] -= band_list[4 * (M - 1) + 2] * band_list[4 * (0) + 3];
  band_list[4 * (M - 1) + 2] = -band_list[4 * (M - 1) + 2] * band_list[4 * (0) + 2];
  wrapColumn[0]             = band_list[4 * (0) + 0];

  for (int row = 1; row < (M - 1); row++)
  {
    band_list[4 * (row) + 1] -= band_list[4 * (row) + 0] * band_list[4 * (row - 1) + 2];
    band_list[4 * (row) + 3] -= band_list[4 * (row) + 0] * band_list[4 * (row - 1) + 3];
    wrapColumn[row]         = -band_list[4 * (row) + 0] * wrapColumn[row - 1];
    band_list[4 * (row) + 0] = 0.0;
    band_list[4 * (row) + 2] /= band_list[4 * (row) + 1];
    band_list[4 * (row) + 3] /= band_list[4 * (row) + 1];
    wrapColumn[row] /= band_list[4 * (row) + 1];
    band_list[4 * (row) + 1] = 1.0;
    if (row < (M - 2))
    {
      band_list[4 * (M - 1) + 3] -= band_list[4 * (M - 1) + 2] * band_list[4 * (row) + 3];
      band_list[4 * (M - 1) + 1] -= band_list[4 * (M - 1) + 2] * wrapColumn[row];
      band_list[4 * (M - 1) + 2] = -band_list[4 * (M - 1) + 2] * band_list[4 * (row) + 2];
    }
  }

  band_list[4 * (M - 1) + 0] += band_list[4 * (M - 1) + 2];
  band_list[4 * (M - 1) + 1] -= band_list[4 * (M - 1) + 0] * (band_list[4 * (M - 2) + 2] + wrapColumn[M - 2]);
  band_list[4 * (M - 1) + 3] -= band_list[4 * (M - 1) + 0] * band_list[4 * (M - 2) + 3];
  band_list[4 * (M - 1) + 3] /= band_list[4 * (M - 1) + 1];
  param_vec[M * coef_stride] = band_list[4 * (M - 1) + 3];
  for (int row = M - 2; row >= 0; row--)
    param_vec[(row + 1) * coef_stride] =
        band_list[4 * (row) + 3] - band_list[4 * (row) + 2] * param_vec[(row + 2) * coef_stride] - wrapColumn[row] * param_vec[M * coef_stride];

  param_vec[0 * coef_stride]       = param_vec[M * coef_stride];
  param_vec[(M + 1) * coef_stride] = param_vec[1 * coef_stride];
  param_vec[(M + 2) * coef_stride] = param_vec[2 * coef_stride];
}

void solve_antiperiodic_1d_d(double band_list[], double param_vec[], double wrapColumn[], int M, size_t coef_stride)
{
  band_list[4 * 0 + 0] *= -1.0;
  band_list[4 * (M - 1) + 2] *= -1.0;
  band_list[4 * (0) + 2] /= band_list[4 * (0) + 1];
  band_list[4 * (0) + 0] /= band_list[4 * (0) + 1];
  band_list[4 * (0) + 3] /= band_list[4 * (0) + 1];
  band_list[4 * (0) + 1] = 1.0;
  band_list[4 * (M - 1) + 1] -= band_list[4 * (M - 1) + 2] * band_list[4 * (0) + 0];
  band_list[4 * (M - 1) + 3] -= band_list[4 * (M - 1) + 2] * band_list[4 * (0) + 3];
  band_list[4 * (M - 1) + 2] = -band_list[4 * (M - 1) + 2] * band_list[4 * (0) + 2];
  wrapColumn[0]             = band_list[4 * (0) + 0];

  for (int row = 1; row < (M - 1); row++)
  {
    band_list[4 * (row) + 1] -= band_list[4 * (row) + 0] * band_list[4 * (row - 1) + 2];
    band_list[4 * (row) + 3] -= band_list[4 * (row) + 0] * band_list[4 * (row - 1) + 3];
    wrapColumn[row]         = -band_list[4 * (row) + 0] * wrapColumn[row - 1];
    band_list[4 * (row) + 0] = 0.0;
    band_list[4 * (row) + 2] /= band_list[4 * (row) + 1];
    band_list[4 * (row) + 3] /= band_list[4 * (row) + 1];
    wrapColumn[row] /= band_list[4 * (row) + 1];
    band_list[4 * (row) + 1] = 1.0;
    if (row < (M - 2))
    {
      band_list[4 * (M - 1) + 3] -= band_list[4 * (M - 1) + 2] * band_list[4 * (row) + 3];
      band_list[4 * (M - 1) + 1] -= band_list[4 * (M - 1) + 2] * wrapColumn[row];
      band_list[4 * (M - 1) + 2] = -band_list[4 * (M - 1) + 2] * band_list[4 * (row) + 2];
    }
  }

  band_list[4 * (M - 1) + 0] += band_list[4 * (M - 1) + 2];
  band_list[4 * (M - 1) + 1] -= band_list[4 * (M - 1) + 0] * (band_list[4 * (M - 2) + 2] + wrapColumn[M - 2]);
  band_list[4 * (M - 1) + 3] -= band_list[4 * (M - 1) + 0] * band_list[4 * (M - 2) + 3];
  band_list[4 * (M - 1) + 3] /= band_list[4 * (M - 1) + 1];
  param_vec[M * coef_stride] = band_list[4 * (M - 1) + 3];
  for (int row = M - 2; row >= 0; row--)
    param_vec[(row + 1) * coef_stride] =
        band_list[4 * (row) + 3] - band_list[4 * (row) + 2] * param_vec[(row + 2) * coef_stride] - wrapColumn[row] * param_vec[M * coef_stride];

  param_vec[0 * coef_stride]       = -param_vec[M * coef_stride];
  param_vec[(M + 1) * coef_stride] = -param_vec[1 * coef_stride];
  param_vec[(M + 2) * coef_stride] = -param_vec[2 * coef_stride];
}


namespace
{
std::array<double, 4> make_boundary_row(boundary_kind code, double value, double inv_step)
{
  switch (code)
  {
  case CLAMPED:
  case BC_FIRST_DERIV:
    return {-0.5 * inv_step, 0.0, 0.5 * inv_step, (!(code == CLAMPED) ? (value) : (0.0))};
  case ZERO_CURVATURE:
  case BC_SECOND_DERIV:
    return {inv_step * inv_step, -2.0 * inv_step * inv_step, inv_step * inv_step, (!(code == ZERO_CURVATURE) ? (value) : (0.0))};
  default:
    throw std::invalid_argument("Expected a derivative B-spline boundary condition");
  }
}
}

void fit_coefs_1d_d(UniformAxis bin_counts, BoundarySpec_d bc, double* data, intptr_t data_stride, double* param_vec, intptr_t coef_stride)
{
  int M           = bin_counts.num;
  double cubic_weights[4] = {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0, 0.0};
  if (!(bc.left_kind == CYCLIC || bc.left_kind == SIGN_FLIP_PERIODIC)) {
    const auto left_boundary_row  = make_boundary_row(bc.left_kind, bc.left_value, bin_counts.inv_step);
    const auto right_boundary_row = make_boundary_row(bc.rBoundCode, bc.rightVal, bin_counts.inv_step);

    std::vector<double> band_list((M + 2) * 4);

    for (int i = 0; i < 4; i++)
    {
      band_list[4 * (0) + i]     = left_boundary_row[i];
      band_list[4 * (M + 1) + i] = right_boundary_row[i];
    }
    for (int i = 0; i < M; i++)
    {
      for (int j = 0; j < 3; j++)
        band_list[4 * (i + 1) + j] = cubic_weights[j];
      band_list[4 * (i + 1) + 3] = data[i * data_stride];
    }
    solve_clamped_1d_d(band_list.data(), param_vec, M, coef_stride);
  } else {
    std::vector<double> band_list(4 * M);
    std::vector<double> wrapColumn(M);

    for (int i = 0; i < M; i++)
    {
      band_list[4 * i + 0] = cubic_weights[0];
      band_list[4 * i + 1] = cubic_weights[1];
      band_list[4 * i + 2] = cubic_weights[2];
      band_list[4 * i + 3] = data[i * data_stride];
    }

    if (bc.left_kind == SIGN_FLIP_PERIODIC)
      solve_antiperiodic_1d_d(band_list.data(), param_vec, wrapColumn.data(), M, coef_stride);
    else
      solve_periodic_1d_d(band_list.data(), param_vec, wrapColumn.data(), M, coef_stride);
  }
}


UniformSpline_1d_d* make_uniform_1d_d(UniformAxis x_axis, BoundarySpec_d xBC, double* data)
{
  UniformSpline_1d_d* restrict spline = static_cast<UniformSpline_1d_d*>(std::malloc(sizeof(UniformSpline_1d_d)));
  spline->spline_kind                 = U1D;
  spline->scalar_type                  = STORE_DOUBLE;
  spline->xBC                    = xBC;

  int M = x_axis.num;
  int N;

  if (!(xBC.left_kind == CYCLIC || xBC.left_kind == SIGN_FLIP_PERIODIC)) {
    x_axis.delta = (x_axis.end - x_axis.start) / (double)(x_axis.num - 1);
    N            = M + 2;
  } else {
    x_axis.delta = (x_axis.end - x_axis.start) / (double)(x_axis.num);
    N            = M + 3;
  }

  x_axis.inv_step = 1.0 / x_axis.delta;
  spline->x_axis   = x_axis;

  spline->param_vec = static_cast<double*>(std::malloc(sizeof(double) * N));
  if (data != nullptr)
    fit_coefs_1d_d(spline->x_axis, xBC, data, 1, spline->param_vec, 1);

  init_simd_data();
  return spline;
}


UniformSpline_3d_d* make_uniform_3d_d(UniformAxis x_axis,
                                    UniformAxis y_axis,
                                    UniformAxis z_axis,
                                    BoundarySpec_d xBC,
                                    BoundarySpec_d yBC,
                                    BoundarySpec_d zBC,
                                    double* data)
{
  UniformSpline_3d_d* restrict spline = static_cast<UniformSpline_3d_d*>(std::malloc(sizeof(UniformSpline_3d_d)));
  spline->spline_kind                 = U3D;
  spline->scalar_type                  = STORE_DOUBLE;
  spline->xBC                    = xBC;
  spline->yBC                    = yBC;
  spline->zBC                    = zBC;

  int Mx = x_axis.num;
  int My = y_axis.num;
  int Mz = z_axis.num;
  int Nx, Ny, Nz;

  if (xBC.left_kind == CYCLIC || xBC.left_kind == SIGN_FLIP_PERIODIC)
    Nx = Mx + 3;
  else
    Nx = Mx + 2;
  x_axis.delta     = (x_axis.end - x_axis.start) / (double)(Nx - 3);
  x_axis.inv_step = 1.0 / x_axis.delta;
  spline->x_axis   = x_axis;

  if (yBC.left_kind == CYCLIC || yBC.left_kind == SIGN_FLIP_PERIODIC)
    Ny = My + 3;
  else
    Ny = My + 2;
  y_axis.delta     = (y_axis.end - y_axis.start) / (double)(Ny - 3);
  y_axis.inv_step = 1.0 / y_axis.delta;
  spline->y_axis   = y_axis;

  if (zBC.left_kind == CYCLIC || zBC.left_kind == SIGN_FLIP_PERIODIC)
    Nz = Mz + 3;
  else
    Nz = Mz + 2;
  z_axis.delta     = (z_axis.end - z_axis.start) / (double)(Nz - 3);
  z_axis.inv_step = 1.0 / z_axis.delta;
  spline->z_axis   = z_axis;

  spline->x_pitch = Ny * Nz;
  spline->y_coef_stride = Nz;

  spline->coef_count = (size_t)Nx * (size_t)Ny * (size_t)Nz;

  spline->param_vec = static_cast<double*>(std::malloc(sizeof(double) * spline->coef_count));

  if (data != nullptr)
  {
#pragma omp parallel for
    for (int iy = 0; iy < My; iy++)
      for (int iz = 0; iz < Mz; iz++)
      {
        intptr_t data_base = iy * Mz + iz;
        intptr_t coef_base = iy * Nz + iz;
        fit_coefs_1d_d(spline->x_axis, xBC, data + data_base, My * Mz, spline->param_vec + coef_base, Ny * Nz);
      }

#pragma omp parallel for
    for (int ix = 0; ix < Nx; ix++)
      for (int iz = 0; iz < Nz; iz++)
      {
        intptr_t data_base = ix * Ny * Nz + iz;
        intptr_t coef_base = ix * Ny * Nz + iz;
        fit_coefs_1d_d(spline->y_axis, yBC, spline->param_vec + data_base, Nz, spline->param_vec + coef_base, Nz);
      }

#pragma omp parallel for
    for (int ix = 0; ix < Nx; ix++)
      for (int iy = 0; iy < Ny; iy++)
      {
        intptr_t data_base = (ix * Ny + iy) * Nz;
        intptr_t coef_base = (ix * Ny + iy) * Nz;
        fit_coefs_1d_d(spline->z_axis, zBC, spline->param_vec + data_base, 1, spline->param_vec + coef_base, 1);
      }
  }
  init_simd_data();
  return spline;
}

namespace
{
class TridiagLineSolver
{
  struct Row
  {
    double diag_inverse;
    double upper;
    double corner_coef        = 0.0;
    double closing_weight = 0.0;
  };

  static constexpr double a = 1.0 / 6.0;
  static constexpr double b = 2.0 / 3.0;
  const int point_count_;
  const double wrap_sign_;
  std::vector<Row> pivot_rows_;
  double closing_lower_    = 0.0;
  double closing_inv_diag_ = 0.0;
  double left_bc_upper_  = 0.0;
  double left_bc_rhs_           = 0.0;
  double right_bc_lower_ = 0.0;
  double right_bc_rhs_          = 0.0;

  static double chain_pivot(double prior_upper) { return b - a * prior_upper; }

  void factor_bc_system(UniformAxis bin_counts, BoundarySpec_d bc)
  {
    const auto left  = make_boundary_row(bc.left_kind, bc.left_value, bin_counts.inv_step);
    const auto right = make_boundary_row(bc.rBoundCode, bc.rightVal, bin_counts.inv_step);
    const int m      = point_count_;
    pivot_rows_.resize(m + 1);

    pivot_rows_[0]                 = {1.0 / left[0], left[1] / left[0]};
    left_bc_upper_       = left[2] / left[0];
    left_bc_rhs_                = left[3] / left[0];
    const double head_pivot = chain_pivot(pivot_rows_[0].upper);
    pivot_rows_[1]                 = {1.0 / head_pivot, (a - a * left_bc_upper_) / head_pivot};
    for (int i = 2; i <= m; ++i)
    {
      const double rowSwaps = chain_pivot(pivot_rows_[i - 1].upper);
      pivot_rows_[i]           = {1.0 / rowSwaps, a / rowSwaps};
    }

    right_bc_lower_ = right[0];
    closing_lower_         = right[1] - right_bc_lower_ * pivot_rows_[m - 1].upper;
    closing_inv_diag_      = 1.0 / (right[2] - closing_lower_ * pivot_rows_[m].upper);
    right_bc_rhs_          = right[3];
  }

  void solve_bc_system(const double* data,
                        intptr_t data_stride,
                        double* param_vec,
                        intptr_t coef_stride,
                        std::vector<double>& rhs) const
  {
    const int m = point_count_;
    rhs[0]      = left_bc_rhs_;
    for (int i = 1; i <= m; ++i)
      rhs[i] = (data[(i - 1) * data_stride] - a * rhs[i - 1]) * pivot_rows_[i].diag_inverse;

    double next              = (right_bc_rhs_ - right_bc_lower_ * rhs[m - 1] - closing_lower_ * rhs[m]) * closing_inv_diag_;
    param_vec[(m + 1) * coef_stride] = next;
    for (int i = m; i > 0; --i)
    {
      next               = rhs[i] - pivot_rows_[i].upper * next;
      param_vec[i * coef_stride] = next;
    }
    param_vec[0] = left_bc_rhs_ - pivot_rows_[0].upper * next - left_bc_upper_ * param_vec[2 * coef_stride];
  }

  void factor_periodic()
  {
    const int m = point_count_;
    pivot_rows_.resize(m - 1);
    pivot_rows_[0]         = {1.0 / b, a / b, wrap_sign_ * a / b, wrap_sign_ * a};
    double closing_diag = b - pivot_rows_[0].closing_weight * pivot_rows_[0].corner_coef;
    double walker_weight    = -pivot_rows_[0].closing_weight * pivot_rows_[0].upper;

    for (int i = 1; i < m - 1; ++i)
    {
      const double diag = chain_pivot(pivot_rows_[i - 1].upper);
      pivot_rows_[i]          = {1.0 / diag, a / diag, -a * pivot_rows_[i - 1].corner_coef / diag, walker_weight};
      if (i < m - 2)
      {
        closing_diag -= walker_weight * pivot_rows_[i].corner_coef;
        walker_weight = -walker_weight * pivot_rows_[i].upper;
      }
    }
    closing_lower_    = a + walker_weight;
    closing_inv_diag_ = 1.0 / (closing_diag - closing_lower_ * (pivot_rows_.back().upper + pivot_rows_.back().corner_coef));
  }

public:
  TridiagLineSolver(UniformAxis bin_counts, BoundarySpec_d bc)
      : point_count_(bin_counts.num),
        wrap_sign_(bc.left_kind == CYCLIC           ? 1.0
                  : (!(bc.left_kind == SIGN_FLIP_PERIODIC) ? (0.0) : (-1.0)))
  {
    if (wrap_sign_ == 0.0)
      factor_bc_system(bin_counts, bc);
    else
      factor_periodic();
  }

  std::vector<double> make_scratch() const { return std::vector<double>(pivot_rows_.size()); }

  void solve_line(const double* data, intptr_t data_stride, double* param_vec, intptr_t coef_stride, std::vector<double>& rhs) const
  {
    if (wrap_sign_ == 0.0)
    {
      solve_bc_system(data, data_stride, param_vec, coef_stride, rhs);
      return;
    }

    const int m = point_count_;

    rhs[0]      = data[0] * pivot_rows_[0].diag_inverse;
    double last = data[(m - 1) * data_stride] - pivot_rows_[0].closing_weight * rhs[0];
    for (int i = 1; i < m - 2; ++i)
    {
      rhs[i] = (data[i * data_stride] - a * rhs[i - 1]) * pivot_rows_[i].diag_inverse;
      last -= pivot_rows_[i].closing_weight * rhs[i];
    }
    if (m > 2)
      rhs[m - 2] = (data[(m - 2) * data_stride] - a * rhs[m - 3]) * pivot_rows_.back().diag_inverse;

    last               = (last - closing_lower_ * rhs.back()) * closing_inv_diag_;
    double next        = last;
    param_vec[m * coef_stride] = last;
    for (int i = m - 2; i >= 0; --i)
    {
      next                     = rhs[i] - pivot_rows_[i].upper * next - pivot_rows_[i].corner_coef * last;
      param_vec[(i + 1) * coef_stride] = next;
    }
    param_vec[0]                 = wrap_sign_ * last;
    param_vec[(m + 1) * coef_stride] = wrap_sign_ * param_vec[coef_stride];
    param_vec[(m + 2) * coef_stride] = wrap_sign_ * param_vec[2 * coef_stride];
  }
};
}

void refit_uniform_3d_d(UniformSpline_3d_d* spline, double* data)
{
  int Mx = spline->x_axis.num;
  int My = spline->y_axis.num;
  int Mz = spline->z_axis.num;
  int Nx, Ny, Nz;

  if (spline->xBC.left_kind == CYCLIC || spline->xBC.left_kind == SIGN_FLIP_PERIODIC)
    Nx = Mx + 3;
  else
    Nx = Mx + 2;
  if (spline->yBC.left_kind == CYCLIC || spline->yBC.left_kind == SIGN_FLIP_PERIODIC)
    Ny = My + 3;
  else
    Ny = My + 2;
  if (spline->zBC.left_kind == CYCLIC || spline->zBC.left_kind == SIGN_FLIP_PERIODIC)
    Nz = Mz + 3;
  else
    Nz = Mz + 2;

  {
    const TridiagLineSolver x_line_solver(spline->x_axis, spline->xBC);
#pragma omp parallel
    {
      auto rhs = x_line_solver.make_scratch();
#pragma omp for
      for (int iy = 0; iy < My; iy++)
        for (int iz = 0; iz < Mz; iz++)
        {
          intptr_t data_base = iy * Mz + iz;
          intptr_t coef_base = iy * Nz + iz;
          x_line_solver.solve_line(data + data_base, My * Mz, spline->param_vec + coef_base, Ny * Nz, rhs);
        }
    }
  }

  {
    const TridiagLineSolver y_line_solver(spline->y_axis, spline->yBC);
#pragma omp parallel
    {
      auto rhs = y_line_solver.make_scratch();
#pragma omp for
      for (int ix = 0; ix < Nx; ix++)
        for (int iz = 0; iz < Nz; iz++)
        {
          intptr_t data_base = ix * Ny * Nz + iz;
          intptr_t coef_base = ix * Ny * Nz + iz;
          y_line_solver.solve_line(spline->param_vec + data_base, Nz, spline->param_vec + coef_base, Nz, rhs);
        }
    }
  }


  {
    const TridiagLineSolver z_line_solver(spline->z_axis, spline->zBC);
#pragma omp parallel
    {
      auto rhs = z_line_solver.make_scratch();
#pragma omp for
      for (int ix = 0; ix < Nx; ix++)
        for (int iy = 0; iy < Ny; iy++)
        {
          intptr_t data_base = (ix * Ny + iy) * Nz;
          intptr_t coef_base = (ix * Ny + iy) * Nz;
          z_line_solver.solve_line(spline->param_vec + data_base, 1, spline->param_vec + coef_base, 1, rhs);
        }
    }
  }
}

void release_uniform_spline(CubicSpline* spline)
{
  std::free(spline->param_vec);
  std::free(spline);
}

void destroy_multi_UniformSpline(CubicSpline* spline);

void release_spline_any(void* spline)
{
  CubicSpline* sp = static_cast<CubicSpline*>(spline);
  if (sp->layout_code <= U3D)
    release_uniform_spline(sp);
  else if (sp->layout_code <= PACKED_3D)
    destroy_multi_UniformSpline(sp);
  else
  {
    std::fprintf(stderr, "Error in release_spline_any:  invalide spline code %d.\n", sp->layout_code);
    std::abort();
  }
}
