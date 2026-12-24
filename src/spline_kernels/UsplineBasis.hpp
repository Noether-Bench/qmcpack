#ifndef SPLINE_KERNELS_MULTI_USPLINE_BASIS_HPP
#define SPLINE_KERNELS_MULTI_USPLINE_BASIS_HPP

namespace spline_kernels
{
template<typename T>
struct UsplineBasis
{
  /// The four cubic B-spline pieces at the fraction tx between two knots.
  inline static void compute_basis_weights(T a[4], T tx)
  {
    // Horner terms of each piece, leading term first
    constexpr T cubic[4][4] = {{-1.0 / 6.0, 3.0 / 6.0, -3.0 / 6.0, 1.0 / 6.0},
                               {3.0 / 6.0, -6.0 / 6.0, 0.0 / 6.0, 4.0 / 6.0},
                               {-3.0 / 6.0, 3.0 / 6.0, 3.0 / 6.0, 1.0 / 6.0},
                               {1.0 / 6.0, 0.0 / 6.0, 0.0 / 6.0, 0.0 / 6.0}};
    for (int k = 0; k < 4; k++)
      a[k] = ((cubic[k][0] * tx + cubic[k][1]) * tx + cubic[k][2]) * tx + cubic[k][3];
  }

  /// As above, with their first and second derivatives in tx.
  inline static void compute_basis_weights(T a[4], T da[4], T d2a[4], T tx)
  {
    constexpr T slope[4][3]     = {{-0.5, 1.0, -0.5}, {1.5, -2.0, 0.0}, {-1.5, 1.0, 0.5}, {0.5, 0.0, 0.0}};
    constexpr T curvature[4][2] = {{-1.0, 1.0}, {3.0, -2.0}, {-3.0, 1.0}, {1.0, 0.0}};
    compute_basis_weights(a, tx);
    for (int k = 0; k < 4; k++)
    {
      da[k]  = (slope[k][0] * tx + slope[k][1]) * tx + slope[k][2];
      d2a[k] = curvature[k][0] * tx + curvature[k][1];
    }
  }

  /// As above, with the constant derivatives of order three.
  inline static void compute_basis_weights(T a[4], T da[4], T d2a[4], T d3a[4], T tx)
  {
    compute_basis_weights(a, da, d2a, tx);
    d3a[0] = -1.0;
    d3a[1] = 3.0;
    d3a[2] = -3.0;
    d3a[3] = 1.0;
  }
};

}

#endif
