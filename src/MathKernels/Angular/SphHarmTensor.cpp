

#include "SphHarmTensor.h"

namespace simlib
{
#pragma omp begin declare target
template<typename T>
FixedVector<T, 3> SphHarmTensor<T>::gradient_step(const int l, const int m, const T fac, const T* restrict lower)
{
  constexpr T cnil(0);
  constexpr T half_factor(0.5);
  const int ma = std::abs(m);
  const int lm = index(l - 1, 0);
  const T cp = std::sqrt(fac * (l - ma - 1) * (l - ma));
  const T cm = std::sqrt(fac * (l + ma - 1) * (l + ma));
  const T c0 = std::sqrt(fac * (l - ma) * (l + ma));

  const auto raising_term = [&](T* d) {
    if (l > ma + 1)
    {
      d[0] = cp * lower[lm + ma + 1];
      d[1] = cp * lower[lm - ma - 1];
    }
    else
    {
      d[0] = cnil;
      d[1] = cnil;
    }
  };
  const auto lowering_term = [&](T* d) {
    if (l > 1)
    {
      switch (ma)
      {
      case 0:
        d[0] = -cm * lower[lm + 1];
        d[1] = cm * lower[lm - 1];
        break;
      case 1:
        d[0] = cm * lower[lm];
        d[1] = cnil;
        break;
      default:
        d[0] = cm * lower[lm + ma - 1];
        d[1] = cm * lower[lm - ma + 1];
      }
    }
    else
    {
      d[0] = cm * lower[lm];
      d[1] = cnil;
    }
  };

  T dp[2], dm[2];
  T gx, gy;
  const T gz = (l > ma) ? c0 * lower[lm + m] : cnil;
  raising_term(dp);
  lowering_term(dm);
  if (m < 0)
  {
    gx = half_factor * (dp[1] - dm[1]);
    gy = -half_factor * (dp[0] + dm[0]);
  }
  else
  {
    gx = half_factor * (dp[0] - dm[0]);
    gy = half_factor * (dp[1] + dm[1]);
  }
  return {gx, gy, gz};
}
#pragma omp end declare target
template<typename T>
void SphHarmTensor<T>::evaluateVDH(T x, T y, T z)
{
  const int Nlm = sphValueStore.size();
  evaluateVdl_raw(x, y, z, sphValueStore.data(), MaxAngular, host_tables(), sphValueStore.capacity());

  constexpr T cnil(0);
  constexpr T half_factor(0.5);
  const T* sphGradX = sphValueStore.data(1);
  const T* sphGradY = sphValueStore.data(2);
  const T* sphGradZ = sphValueStore.data(3);
  T* restrict sphHessXX      = sphValueStore.data(4);
  T* restrict sphHessXY      = sphValueStore.data(5);
  T* restrict sphHessXZ      = sphValueStore.data(6);
  T* restrict sphHessYY      = sphValueStore.data(7);
  T* restrict sphHessYZ      = sphValueStore.data(8);
  T* restrict sphHessZZ      = sphValueStore.data(9);

  sphHessXX[0] = cnil;
  sphHessXY[0] = cnil;
  sphHessXZ[0] = cnil;
  sphHessYY[0] = cnil;
  sphHessYZ[0] = cnil;
  sphHessZZ[0] = cnil;

  for (int l = 1; l <= MaxAngular; ++l)
  {
    const T fac = secondFactorL_[l];
    for (int m = -l; m <= l; ++m)
    {
      const int lm = index(l, m);

      const FixedVector<T, 3> d_sph_grad_x = gradient_step(l, m, fac, sphGradX);
      const FixedVector<T, 3> d_sph_grad_y = gradient_step(l, m, fac, sphGradY);
      const FixedVector<T, 3> d_sph_grad_z = gradient_step(l, m, fac, sphGradZ);

      const T norm = normalization_[lm];
      sphHessXX[lm]   = norm * d_sph_grad_x[0];
      sphHessXY[lm]   = norm * half_factor * (d_sph_grad_x[1] + d_sph_grad_y[0]);
      sphHessXZ[lm]   = norm * half_factor * (d_sph_grad_x[2] + d_sph_grad_z[0]);
      sphHessYY[lm]   = norm * d_sph_grad_y[1];
      sphHessYZ[lm]   = norm * half_factor * (d_sph_grad_y[2] + d_sph_grad_z[1]);
      sphHessZZ[lm]   = norm * d_sph_grad_z[2];
    }
  }

  apply_norm_factors(normalization_.data(), Nlm, sphValueStore.capacity(), sphValueStore.data());
}

template<typename T>
void SphHarmTensor<T>::evaluateVDHDH(T x, T y, T z)
{
  throw std::runtime_error("SphHarmTensor<T>::evaluateVDHDH(x,y,z):  Not implemented\n");
}

template class SphHarmTensor<float>;
template class SphHarmTensor<double>;

}
