
#include <cmath>
#include <cassert>
#include "spline_base.h"
#include "uspline_structs.h"
#include "uniform_spline_eval_d.h"

extern const double* restrict Ad;
extern const double* restrict dAd;
extern const double* restrict basis_deriv2_ptr_d;

inline void coeff_offset_UBspline_d(const UniformAxis* const restrict bin_counts,
                                    const BoundarySpec_d* const restrict BC,
                                    double x,
                                    int& i,
                                    double& t)
{
  x -= bin_counts->start;
  double u = x * bin_counts->inv_step;
  double integer_part;
  t = modf(u, &integer_part);
  i = integer_part;
#ifndef NDEBUG
  assert(integer_part >= 0);
  if (BC->left_kind == ZERO_CURVATURE)
  {
    assert(integer_part <= bin_counts->num - 2);
  }
  else
  {
    assert(integer_part <= bin_counts->num - 1);
  }
#endif
}




void eval_UniformSpline_3d_d(UniformSpline_3d_d* restrict spline, double x, double y, double z, double* restrict val)
{
  int ix;
  int iy;
  int iz;
  double tx;
  double ty;
  double tz;
  coeff_offset_UBspline_d(&(spline->x_axis), &(spline->xBC), x, ix, tx);
  coeff_offset_UBspline_d(&(spline->y_axis), &(spline->yBC), y, iy, ty);
  coeff_offset_UBspline_d(&(spline->z_axis), &(spline->zBC), z, iz, tz);
  double tpx[4], tpy[4], tpz[4], a[4], b[4], c[4];
  tpx[0]                 = tx * tx * tx;
  tpx[1]                 = tx * tx;
  tpx[2]                 = tx;
  tpx[3]                 = 1.0;
  tpy[0]                 = ty * ty * ty;
  tpy[1]                 = ty * ty;
  tpy[2]                 = ty;
  tpy[3]                 = 1.0;
  tpz[0]                 = tz * tz * tz;
  tpz[1]                 = tz * tz;
  tpz[2]                 = tz;
  tpz[3]                 = 1.0;
  double* restrict param_vec = spline->param_vec;
  a[0]                   = (Ad[0] * tpx[0] + Ad[1] * tpx[1] + Ad[2] * tpx[2] + Ad[3] * tpx[3]);
  a[1]                   = (Ad[4] * tpx[0] + Ad[5] * tpx[1] + Ad[6] * tpx[2] + Ad[7] * tpx[3]);
  a[2]                   = (Ad[8] * tpx[0] + Ad[9] * tpx[1] + Ad[10] * tpx[2] + Ad[11] * tpx[3]);
  a[3]                   = (Ad[12] * tpx[0] + Ad[13] * tpx[1] + Ad[14] * tpx[2] + Ad[15] * tpx[3]);
  b[0]                   = (Ad[0] * tpy[0] + Ad[1] * tpy[1] + Ad[2] * tpy[2] + Ad[3] * tpy[3]);
  b[1]                   = (Ad[4] * tpy[0] + Ad[5] * tpy[1] + Ad[6] * tpy[2] + Ad[7] * tpy[3]);
  b[2]                   = (Ad[8] * tpy[0] + Ad[9] * tpy[1] + Ad[10] * tpy[2] + Ad[11] * tpy[3]);
  b[3]                   = (Ad[12] * tpy[0] + Ad[13] * tpy[1] + Ad[14] * tpy[2] + Ad[15] * tpy[3]);
  c[0]                   = (Ad[0] * tpz[0] + Ad[1] * tpz[1] + Ad[2] * tpz[2] + Ad[3] * tpz[3]);
  c[1]                   = (Ad[4] * tpz[0] + Ad[5] * tpz[1] + Ad[6] * tpz[2] + Ad[7] * tpz[3]);
  c[2]                   = (Ad[8] * tpz[0] + Ad[9] * tpz[1] + Ad[10] * tpz[2] + Ad[11] * tpz[3]);
  c[3]                   = (Ad[12] * tpz[0] + Ad[13] * tpz[1] + Ad[14] * tpz[2] + Ad[15] * tpz[3]);
  int xs                 = spline->x_pitch;
  int ys                 = spline->y_coef_stride;
#define P(i, j, k) param_vec[(ix + (i)) * xs + (iy + (j)) * ys + (iz + (k))]
  *val = (a[0] *
              (b[0] * (P(0, 0, 0) * c[0] + P(0, 0, 1) * c[1] + P(0, 0, 2) * c[2] + P(0, 0, 3) * c[3]) +
               b[1] * (P(0, 1, 0) * c[0] + P(0, 1, 1) * c[1] + P(0, 1, 2) * c[2] + P(0, 1, 3) * c[3]) +
               b[2] * (P(0, 2, 0) * c[0] + P(0, 2, 1) * c[1] + P(0, 2, 2) * c[2] + P(0, 2, 3) * c[3]) +
               b[3] * (P(0, 3, 0) * c[0] + P(0, 3, 1) * c[1] + P(0, 3, 2) * c[2] + P(0, 3, 3) * c[3])) +
          a[1] *
              (b[0] * (P(1, 0, 0) * c[0] + P(1, 0, 1) * c[1] + P(1, 0, 2) * c[2] + P(1, 0, 3) * c[3]) +
               b[1] * (P(1, 1, 0) * c[0] + P(1, 1, 1) * c[1] + P(1, 1, 2) * c[2] + P(1, 1, 3) * c[3]) +
               b[2] * (P(1, 2, 0) * c[0] + P(1, 2, 1) * c[1] + P(1, 2, 2) * c[2] + P(1, 2, 3) * c[3]) +
               b[3] * (P(1, 3, 0) * c[0] + P(1, 3, 1) * c[1] + P(1, 3, 2) * c[2] + P(1, 3, 3) * c[3])) +
          a[2] *
              (b[0] * (P(2, 0, 0) * c[0] + P(2, 0, 1) * c[1] + P(2, 0, 2) * c[2] + P(2, 0, 3) * c[3]) +
               b[1] * (P(2, 1, 0) * c[0] + P(2, 1, 1) * c[1] + P(2, 1, 2) * c[2] + P(2, 1, 3) * c[3]) +
               b[2] * (P(2, 2, 0) * c[0] + P(2, 2, 1) * c[1] + P(2, 2, 2) * c[2] + P(2, 2, 3) * c[3]) +
               b[3] * (P(2, 3, 0) * c[0] + P(2, 3, 1) * c[1] + P(2, 3, 2) * c[2] + P(2, 3, 3) * c[3])) +
          a[3] *
              (b[0] * (P(3, 0, 0) * c[0] + P(3, 0, 1) * c[1] + P(3, 0, 2) * c[2] + P(3, 0, 3) * c[3]) +
               b[1] * (P(3, 1, 0) * c[0] + P(3, 1, 1) * c[1] + P(3, 1, 2) * c[2] + P(3, 1, 3) * c[3]) +
               b[2] * (P(3, 2, 0) * c[0] + P(3, 2, 1) * c[1] + P(3, 2, 2) * c[2] + P(3, 2, 3) * c[3]) +
               b[3] * (P(3, 3, 0) * c[0] + P(3, 3, 1) * c[1] + P(3, 3, 2) * c[2] + P(3, 3, 3) * c[3])));
#undef P
}
