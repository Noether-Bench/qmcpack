
#include "multi_uniform_spline_create.h"
#include <cstdlib>
#include <cstdio>
#include <cstdint>

void init_simd_data();


multi_UniformSpline_1d_s* create_multi_UniformSpline_1d_s(UniformAxis x_axis, BoundarySpec_s xBC, int aligned_spline_count)
{
  multi_UniformSpline_1d_s* restrict spline = static_cast<multi_UniformSpline_1d_s*>(std::malloc(sizeof(multi_UniformSpline_1d_s)));
  if (!spline)
  {
    std::fprintf(stderr, "Out of memory allocating spline in create_multi_UniformSpline_1d_s.\n");
    std::abort();
  }
  spline->spline_kind      = PACKED_1D;
  spline->scalar_type       = STORE_SINGLE;
  spline->xBC         = xBC;
  spline->x_axis      = x_axis;
  spline->aligned_spline_count = aligned_spline_count;

  int Mx = x_axis.num;
  int Nx;

  if (!(xBC.left_kind == CYCLIC || xBC.left_kind == SIGN_FLIP_PERIODIC)) {
    x_axis.delta = (x_axis.end - x_axis.start) / (double)(x_axis.num - 1);
    Nx           = Mx + 2;
  } else {
    x_axis.delta = (x_axis.end - x_axis.start) / (double)(x_axis.num);
    Nx           = Mx + 3;
  }

  int N = aligned_spline_count;

  spline->x_pitch = N;
  x_axis.inv_step = 1.0 / x_axis.delta;
  spline->x_axis   = x_axis;
  void* aligned_block = nullptr;
  if (posix_memalign(&aligned_block, 64, (sizeof(float) * Nx * N)) != 0)
    aligned_block = nullptr;
  spline->param_vec = static_cast<float*>(aligned_block);
  spline->coef_count = static_cast<size_t>(Nx) * static_cast<size_t>(N);
  if (!spline->param_vec)
  {
    std::fprintf(stderr, "Out of memory allocating spline control values in create_multi_UniformSpline_1d_s.\n");
    std::abort();
  }


  return spline;
}


multi_UniformSpline_1d_d* create_multi_UniformSpline_1d_d(UniformAxis x_axis, BoundarySpec_d xBC, int aligned_spline_count)
{
  multi_UniformSpline_1d_d* restrict spline = static_cast<multi_UniformSpline_1d_d*>(std::malloc(sizeof(multi_UniformSpline_1d_d)));
  if (!spline)
  {
    std::fprintf(stderr, "Out of memory allocating spline in create_multi_UniformSpline_1d_d.\n");
    std::abort();
  }
  spline->spline_kind      = PACKED_1D;
  spline->scalar_type       = STORE_DOUBLE;
  spline->xBC         = xBC;
  spline->aligned_spline_count = aligned_spline_count;

  int Mx = x_axis.num;
  int Nx;

  if (!(xBC.left_kind == CYCLIC || xBC.left_kind == SIGN_FLIP_PERIODIC)) {
    x_axis.delta = (x_axis.end - x_axis.start) / (double)(x_axis.num - 1);
    Nx           = Mx + 2;
  } else {
    x_axis.delta = (x_axis.end - x_axis.start) / (double)(x_axis.num);
    Nx           = Mx + 3;
  }

  x_axis.inv_step = 1.0 / x_axis.delta;
  spline->x_axis   = x_axis;

  int N = aligned_spline_count;
  spline->x_pitch = N;

  void* aligned_block = nullptr;
  if (posix_memalign(&aligned_block, 64, sizeof(double) * Nx * N) != 0)
    aligned_block = nullptr;
  spline->param_vec = static_cast<double*>(aligned_block);
  spline->coef_count = static_cast<size_t>(Nx) * static_cast<size_t>(N);
  if (!spline->param_vec)
  {
    std::fprintf(stderr, "Out of memory allocating spline control values in create_multi_UniformSpline_1d_d.\n");
    std::abort();
  }

  return spline;
}

void destroy_multi_UniformSpline(CubicSpline* spline)
{
  std::free(spline->param_vec);
  std::free(spline);
}
