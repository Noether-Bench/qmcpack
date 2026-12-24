

#include "EwaldLatticeSum.h"
#include <cmath>
#include "ConfigDefs.h"
#include "MiscTools/TimerRegistry.h"

namespace simlib
{
namespace ewaldlatticesum
{

class DirectSpaceMadelungTerm
{
private:
  const DimTensor a;
  const scalar_t erfcCoeff;

public:
  DirectSpaceMadelungTerm(const DimTensor& cell_matrix_in, scalar_t erfc_coeff_in) : a(cell_matrix_in), erfcCoeff(erfc_coeff_in) {}

  scalar_t operator()(const LatticeIndex& i) const
  {
    SpatialVector Rv = dot(i, a);
    scalar_t R   = std::sqrt(dot(Rv, Rv));
    scalar_t rm  = std::erfc(erfcCoeff * R) / R;
    return rm;
  }
};


class ReciprocalSpaceMadelungTerm
{
private:
  const DimTensor b;
  const scalar_t expCoeff;
  const scalar_t recipPrefactor;

public:
  ReciprocalSpaceMadelungTerm(const DimTensor& reciprocal_in, scalar_t exp_coeff_in, scalar_t recip_prefactor_in)
      : b(reciprocal_in), expCoeff(exp_coeff_in), recipPrefactor(recip_prefactor_in)
  {}

  scalar_t operator()(const LatticeIndex& i) const
  {
    SpatialVector Kv = dot(i, b);
    scalar_t K2  = dot(Kv, Kv);
    scalar_t km  = recipPrefactor * std::exp(expCoeff * K2) / K2;
    return km;
  }
};


class DirectSpaceEwaldTerm
{
private:
  const SpatialVector r;
  const DimTensor a;
  const scalar_t erfcCoeff;

public:
  DirectSpaceEwaldTerm(const SpatialVector& position_in, const DimTensor& cell_matrix_in, scalar_t erfc_coeff_in) : r(position_in), a(cell_matrix_in), erfcCoeff(erfc_coeff_in) {}

  scalar_t operator()(const LatticeIndex& i) const
  {
    SpatialVector Rv = dot(i, a);
    for (index_t d : {0, 1, 2})
      Rv[d] -= r[d];
    scalar_t R  = std::sqrt(dot(Rv, Rv));
    scalar_t rm = std::erfc(erfcCoeff * R) / R;
    return rm;
  }
};


class ReciprocalSpaceEwaldTerm
{
private:
  const SpatialVector r;
  const DimTensor b;
  const scalar_t expCoeff;
  const scalar_t recipPrefactor;

public:
  ReciprocalSpaceEwaldTerm(const SpatialVector& position_in, const DimTensor& reciprocal_in, scalar_t exp_coeff_in, scalar_t recip_prefactor_in)
      : r(position_in), b(reciprocal_in), expCoeff(exp_coeff_in), recipPrefactor(recip_prefactor_in)
  {}

  scalar_t operator()(const LatticeIndex& i) const
  {
    SpatialVector Kv = dot(i, b);
    scalar_t K2  = dot(Kv, Kv);
    scalar_t Kr  = dot(Kv, r);
    scalar_t km  = recipPrefactor * std::exp(expCoeff * K2) * std::cos(Kr) / K2;
    return km;
  }
};


template<typename T>
scalar_t latticeSum(T& function, bool zero = true, scalar_t tol = 1e-11)
{
  scalar_t dv  = std::numeric_limits<scalar_t>::max();
  scalar_t dva = std::numeric_limits<scalar_t>::max();
  scalar_t v   = 0.0;
  index_t im   = 0;
  index_t jm   = 0;
  index_t km   = 0;
  LatticeIndex iv;
  if (zero)
  {
    iv = 0;
    v += function(iv);
  }
  while (std::abs(dva) > tol)
  {
    dva = 0.0;
    dv  = 0.0;
    im += 1;
    for (index_t i : {-im, im})
      for (index_t j = -jm; j < jm + 1; ++j)
        for (index_t k = -km; k < km + 1; ++k)
        {
          iv[0]    = i;
          iv[1]    = j;
          iv[2]    = k;
          scalar_t f = function(iv);
          dv += f;
          dva += std::abs(f);
        }
    jm += 1;
    for (index_t j : {-jm, jm})
      for (index_t k = -km; k < km + 1; ++k)
        for (index_t i = -im; i < im + 1; ++i)
        {
          iv[0]    = i;
          iv[1]    = j;
          iv[2]    = k;
          scalar_t f = function(iv);
          dv += f;
          dva += std::abs(f);
        }
    km += 1;
    for (index_t k : {-km, km})
      for (index_t i = -im; i < im + 1; ++i)
        for (index_t j = -jm; j < jm + 1; ++j)
        {
          iv[0]    = i;
          iv[1]    = j;
          iv[2]    = k;
          scalar_t f = function(iv);
          dv += f;
          dva += std::abs(f);
        }
    v += dv;
  }

  return v;
}


scalar_t getMadelungSplitting(scalar_t box_volume)
{
  scalar_t reach_dist = std::pow(3. * box_volume / (4 * M_PI), 1. / 3);
  return std::sqrt(M_PI) / reach_dist;
}


scalar_t madelungConstant(const DimTensor& a, scalar_t tol = 1e-10)
{
  scalar_t box_volume = std::abs(det(a));
  DimTensor b = 2 * M_PI * swapped_axes(invert_tensor(a));
  scalar_t splitParam = getMadelungSplitting(box_volume);

  scalar_t erfcCoeff  = splitParam;
  scalar_t expCoeff  = -1. / (4 * std::pow(splitParam, 2));
  scalar_t recipPrefactor = 4 * M_PI / box_volume;

  DirectSpaceMadelungTerm short_spline(a, erfcCoeff);
  ReciprocalSpaceMadelungTerm reciprocalFunc(b, expCoeff, recipPrefactor);

  scalar_t constantPart = -M_PI / (std::pow(splitParam, 2) * box_volume) - 2 * splitParam / std::sqrt(M_PI);
  scalar_t directPart = latticeSum(short_spline, false, tol);
  scalar_t reciprocalPart = latticeSum(reciprocalFunc, false, tol);

  scalar_t ms = constantPart + directPart + reciprocalPart;

  return ms;
}


scalar_t getEwaldSplitting(scalar_t box_volume)
{
  scalar_t reach_dist = std::pow(3. * box_volume / (4 * M_PI), 1. / 3);
  return reach_dist / std::sqrt(2 * M_PI);
}


scalar_t pairPotential(const SpatialVector& r, const DimTensor& a, scalar_t tol = 1e-10)
{
  scalar_t box_volume = std::abs(det(a));
  DimTensor b = 2 * M_PI * swapped_axes(invert_tensor(a));
  scalar_t splitParam = getEwaldSplitting(box_volume);

  scalar_t erfcCoeff  = 1. / (std::sqrt(2.) * splitParam);
  scalar_t expCoeff  = -std::pow(splitParam, 2) / 2;
  scalar_t recipPrefactor = 4 * M_PI / box_volume;

  DirectSpaceEwaldTerm short_spline(r, a, erfcCoeff);
  ReciprocalSpaceEwaldTerm reciprocalFunc(r, b, expCoeff, recipPrefactor);

  scalar_t constantPart = -2 * M_PI * std::pow(splitParam, 2) / box_volume;
  scalar_t directPart = latticeSum(short_spline, true, tol);
  scalar_t reciprocalPart = latticeSum(reciprocalFunc, false, tol);

  scalar_t es = constantPart + directPart + reciprocalPart;

  return es;
}


scalar_t periodicEnergy(const DimTensor& a, const PositionList& R, const PointChargeList& Q, scalar_t tol)
{
  ScopedWallTimer totalEnergyTimer(allocGlobalTimer("EwaldLatticeSum"));

  const size_t N = R.size();

  scalar_t ve = 0.0;

  {
    ScopedWallTimer totalConstantTimer(allocGlobalTimer("MadelungSum"));
    scalar_t maxChargeSq = 0.0;
    for (size_t i = 0; i < N; ++i)
      maxChargeSq = std::max(std::abs(Q[i] * Q[i]), maxChargeSq);

    scalar_t vm = madelungConstant(a, tol * 2. / maxChargeSq);

    for (size_t i = 0; i < N; ++i)
      ve += Q[i] * Q[i] * vm / 2;
  }

  {
    ScopedWallTimer PairSumTimer(allocGlobalTimer("EwaldSum"));

#pragma omp parallel for reduction(+ : ve)
    for (size_t i = 1; i < N / 2 + 1; ++i)
    {
      for (size_t j = 0; j < i; ++j)
      {
        scalar_t qq       = Q[i] * Q[j];
        SpatialVector fractional_shift = dot(R[i] - R[j], invert_tensor(a));
        for (size_t dim = 0; dim < DIM; dim++)
          fractional_shift[dim] -= std::floor(fractional_shift[dim]);
        SpatialVector rr = dot(fractional_shift, a);
        ve += qq * pairPotential(rr, a, tol / qq);
      }

      const size_t mirror_index = N - i;
      if (i == mirror_index)
        continue;

      for (size_t j = 0; j < mirror_index; ++j)
      {
        scalar_t qq       = Q[mirror_index] * Q[j];
        SpatialVector fractional_shift = dot(R[mirror_index] - R[j], invert_tensor(a));
        for (size_t dim = 0; dim < DIM; dim++)
          fractional_shift[dim] -= std::floor(fractional_shift[dim]);
        SpatialVector rr = dot(fractional_shift, a);
        ve += qq * pairPotential(rr, a, tol / qq);
      }
    }
  }

  return ve;
}

}
}
