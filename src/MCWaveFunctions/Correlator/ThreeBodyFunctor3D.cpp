
#include "ThreeBodyFunctor3D.h"
#include "MiscTools/TraceScopeLog.h"
#include "CoreData/AttributeCollection.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <sstream>

namespace simlib
{

ThreeBodyFunctor3D::ThreeBodyFunctor3D(const std::string& buffer_label,
                                         component_type elec_elec_cusp,
                                         component_type elec_ion_cusp,
                                         std::string ion_label,
                                         std::string first_elec_species,
                                         std::string second_elec_species)
    : TunableObject(buffer_label),
      N_ElecIon(0),
      N_ElecElec(0),
      cutoff_distance(0.0),
      L_(0.0),
      NumRelations(0),
      NumCoefs(0),
      ionGroup(std::move(ion_label)),
      elecGroupFirst(std::move(first_elec_species)),
      elecGroupSecond(std::move(second_elec_species)),
      scale(1.0),
      isFrozen(false)
{
  if (std::abs(elec_elec_cusp) > 0.0 || std::abs(elec_ion_cusp) > 0.0)
  {
    run_error_stream() << "ThreeBodyFunctor3D does not support nonzero cusp.\n";
    abort();
  }
}

ThreeBodyFunctor3D::component_type ThreeBodyFunctor3D::tally_walker_energies(component_type elec_elec_dist, component_type elec1_ion_dist, component_type elec2_ion_dist) const
{
  constexpr component_type cnil(0);

  const component_type L = L_;
  if (elec1_ion_dist >= L || elec2_ion_dist >= L)
    return cnil;
  component_type val = cnil;
  for (int l = N_ElecIon; l >= 0; --l)
  {
    component_type val_mid = cnil;
    for (int m = N_ElecIon; m >= 0; --m)
    {
      component_type val_inner = gamma(l, m, N_ElecElec);
      for (int n = N_ElecElec - 1; n >= 0; --n)
        val_inner = val_inner * elec_elec_dist + gamma(l, m, n);
      val_mid = val_mid * elec2_ion_dist + val_inner;
    }
    val = val * elec1_ion_dist + val_mid;
  }
  const component_type cut_shift_product = (elec1_ion_dist - L) * (elec2_ion_dist - L);
  return val * cut_shift_product * cut_shift_product * cut_shift_product;
}

ThreeBodyFunctor3D::component_type ThreeBodyFunctor3D::tally_walker_energies(component_type elec_elec_dist,
                                                             component_type elec1_ion_dist,
                                                             component_type elec2_ion_dist,
                                                             FixedVector<component_type, 3>& per_ion_gradient,
                                                             FullTensor<component_type, 3>& pair_hessian) const
{
  constexpr component_type cnil(0);
  constexpr component_type cunit(1);
  constexpr component_type const_two(2);

  const component_type L = L_;
  if (elec1_ion_dist >= L || elec2_ion_dist >= L)
  {
    per_ion_gradient = cnil;
    pair_hessian = cnil;
    return cnil;
  }
  component_type val = cnil;
  per_ion_gradient          = cnil;
  pair_hessian          = cnil;
  component_type r2l(cunit), r2_pow_l_d1(cnil), r2_pow_l_d2(cnil), lf(cnil);
  for (int l = 0; l <= N_ElecIon; l++)
  {
    component_type r2m(cunit), r2_pow_m_d1(cnil), r2_pow_m_d2(cnil), mf(cnil);
    for (int m = 0; m <= N_ElecIon; m++)
    {
      component_type r2n(cunit), r2_pow_n_d1(cnil), r2_pow_n_d2(cnil), nf(cnil);
      for (int n = 0; n <= N_ElecElec; n++)
      {
        const component_type g    = gamma(l, m, n);
        const component_type gpow = g * r2l * r2m;
        const component_type gpow_d1 = g * r2_pow_l_d1 * r2m;
        const component_type gpow_d2 = g * r2l * r2_pow_m_d1;
        const component_type gpow_n = g * r2n;

        val += gpow * r2n;
        per_ion_gradient[0] += gpow * r2_pow_n_d1;
        per_ion_gradient[1] += gpow_d1 * r2n;
        per_ion_gradient[2] += gpow_d2 * r2n;
        pair_hessian(0, 0) += gpow * r2_pow_n_d2;
        pair_hessian(0, 1) += gpow_d1 * r2_pow_n_d1;
        pair_hessian(0, 2) += gpow_d2 * r2_pow_n_d1;
        pair_hessian(1, 1) += gpow_n * r2_pow_l_d2 * r2m;
        pair_hessian(1, 2) += gpow_n * r2_pow_l_d1 * r2_pow_m_d1;
        pair_hessian(2, 2) += gpow_n * r2l * r2_pow_m_d2;
        nf += cunit;
        r2_pow_n_d2 = r2_pow_n_d1 * nf;
        r2_pow_n_d1 = r2n * nf;
        r2n *= elec_elec_dist;
      }
      mf += cunit;
      r2_pow_m_d2 = r2_pow_m_d1 * mf;
      r2_pow_m_d1 = r2m * mf;
      r2m *= elec2_ion_dist;
    }
    lf += cunit;
    r2_pow_l_d2 = r2_pow_l_d1 * lf;
    r2_pow_l_d1 = r2l * lf;
    r2l *= elec1_ion_dist;
  }

  const component_type elec2_ion_cut_shift = elec2_ion_dist - L;
  const component_type elec1_ion_cut_shift = elec1_ion_dist - L;
  const component_type cut_shift_product = elec2_ion_cut_shift * elec1_ion_cut_shift;
  for (int i = 0; i < C; i++)
  {
    pair_hessian(0, 0) = cut_shift_product * pair_hessian(0, 0);
    pair_hessian(0, 1) = cut_shift_product * pair_hessian(0, 1) + elec2_ion_cut_shift * per_ion_gradient[0];
    pair_hessian(0, 2) = cut_shift_product * pair_hessian(0, 2) + elec1_ion_cut_shift * per_ion_gradient[0];
    pair_hessian(1, 1) = cut_shift_product * pair_hessian(1, 1) + const_two * elec2_ion_cut_shift * per_ion_gradient[1];
    pair_hessian(1, 2) = cut_shift_product * pair_hessian(1, 2) + elec1_ion_cut_shift * per_ion_gradient[1] + elec2_ion_cut_shift * per_ion_gradient[2] + val;
    pair_hessian(2, 2) = cut_shift_product * pair_hessian(2, 2) + const_two * elec1_ion_cut_shift * per_ion_gradient[2];
    per_ion_gradient[0]    = cut_shift_product * per_ion_gradient[0];
    per_ion_gradient[1]    = cut_shift_product * per_ion_gradient[1] + elec2_ion_cut_shift * val;
    per_ion_gradient[2]    = cut_shift_product * per_ion_gradient[2] + elec1_ion_cut_shift * val;
    val *= cut_shift_product;
  }
  pair_hessian(1, 0) = pair_hessian(0, 1);
  pair_hessian(2, 0) = pair_hessian(0, 2);
  pair_hessian(2, 1) = pair_hessian(1, 2);
  return val;
}

ThreeBodyFunctor3D::component_type ThreeBodyFunctor3D::tally_walker_energies(const component_type elec_elec_dist,
                                                             const component_type elec1_ion_dist,
                                                             const component_type elec2_ion_dist,
                                                             FixedVector<component_type, 3>& per_ion_gradient,
                                                             FullTensor<component_type, 3>& pair_hessian,
                                                             FixedVector<FullTensor<component_type, 3>, 3>& d3) const
{
  per_ion_gradient              = 0.0;
  pair_hessian              = 0.0;
  d3                = per_ion_gradient;
  const component_type L = L_;
  if (elec1_ion_dist >= L || elec2_ion_dist >= L)
    return 0.0;
  component_type val = 0.0;
  component_type r2l(1.0), r2_pow_l_d1(0.0), r2_pow_l_d2(0.0), r2_pow_l_d3(0.0), lf(0.0);
  for (int l = 0; l <= N_ElecIon; l++)
  {
    component_type r2m(1.0), r2_pow_m_d1(0.0), r2_pow_m_d2(0.0), r2_pow_m_d3(0.0), mf(0.0);
    for (int m = 0; m <= N_ElecIon; m++)
    {
      component_type r2n(1.0), r2_pow_n_d1(0.0), r2_pow_n_d2(0.0), r2_pow_n_d3(0.0), nf(0.0);
      for (int n = 0; n <= N_ElecElec; n++)
      {
        component_type g = gamma(l, m, n);
        val += g * r2l * r2m * r2n;
        per_ion_gradient[0] += nf * g * r2l * r2m * r2_pow_n_d1;
        per_ion_gradient[1] += lf * g * r2_pow_l_d1 * r2m * r2n;
        per_ion_gradient[2] += mf * g * r2l * r2_pow_m_d1 * r2n;
        pair_hessian(0, 0) += nf * (nf - 1.0) * g * r2l * r2m * r2_pow_n_d2;
        pair_hessian(0, 1) += nf * lf * g * r2_pow_l_d1 * r2m * r2_pow_n_d1;
        pair_hessian(0, 2) += nf * mf * g * r2l * r2_pow_m_d1 * r2_pow_n_d1;
        pair_hessian(1, 1) += lf * (lf - 1.0) * g * r2_pow_l_d2 * r2m * r2n;
        pair_hessian(1, 2) += lf * mf * g * r2_pow_l_d1 * r2_pow_m_d1 * r2n;
        pair_hessian(2, 2) += mf * (mf - 1.0) * g * r2l * r2_pow_m_d2 * r2n;
        d3[0](0, 0) += nf * (nf - 1.0) * (nf - 2.0) * g * r2l * r2m * r2_pow_n_d3;
        d3[0](0, 1) += nf * (nf - 1.0) * lf * g * r2_pow_l_d1 * r2m * r2_pow_n_d2;
        d3[0](0, 2) += nf * (nf - 1.0) * mf * g * r2l * r2_pow_m_d1 * r2_pow_n_d2;
        d3[0](1, 1) += nf * lf * (lf - 1.0) * g * r2_pow_l_d2 * r2m * r2_pow_n_d1;
        d3[0](1, 2) += nf * lf * mf * g * r2_pow_l_d1 * r2_pow_m_d1 * r2_pow_n_d1;
        d3[0](2, 2) += nf * mf * (mf - 1.0) * g * r2l * r2_pow_m_d2 * r2_pow_n_d1;
        d3[1](1, 1) += lf * (lf - 1.0) * (lf - 2.0) * g * r2_pow_l_d3 * r2m * r2n;
        d3[1](1, 2) += lf * (lf - 1.0) * mf * g * r2_pow_l_d2 * r2_pow_m_d1 * r2n;
        d3[1](2, 2) += lf * mf * (mf - 1.0) * g * r2_pow_l_d1 * r2_pow_m_d2 * r2n;
        d3[2](2, 2) += mf * (mf - 1.0) * (mf - 2.0) * g * r2l * r2_pow_m_d3 * r2n;
        r2_pow_n_d3 = r2_pow_n_d2;
        r2_pow_n_d2 = r2_pow_n_d1;
        r2_pow_n_d1 = r2n;
        r2n *= elec_elec_dist;
        nf += 1.0;
      }
      r2_pow_m_d3 = r2_pow_m_d2;
      r2_pow_m_d2 = r2_pow_m_d1;
      r2_pow_m_d1 = r2m;
      r2m *= elec2_ion_dist;
      mf += 1.0;
    }
    r2_pow_l_d3 = r2_pow_l_d2;
    r2_pow_l_d2 = r2_pow_l_d1;
    r2_pow_l_d1 = r2l;
    r2l *= elec1_ion_dist;
    lf += 1.0;
  }
  for (int i = 0; i < C; i++)
  {
    d3[0](0, 0) = (elec1_ion_dist - L) * (elec2_ion_dist - L) * d3[0](0, 0);
    d3[0](0, 1) = (elec1_ion_dist - L) * (elec2_ion_dist - L) * d3[0](0, 1) + (elec2_ion_dist - L) * pair_hessian(0, 0);
    d3[0](0, 2) = (elec1_ion_dist - L) * (elec2_ion_dist - L) * d3[0](0, 2) + (elec1_ion_dist - L) * pair_hessian(0, 0);
    d3[0](1, 1) = (elec1_ion_dist - L) * (elec2_ion_dist - L) * d3[0](1, 1) + 2.0 * (elec2_ion_dist - L) * pair_hessian(0, 1);
    d3[0](1, 2) = (elec1_ion_dist - L) * (elec2_ion_dist - L) * d3[0](1, 2) + (elec1_ion_dist - L) * pair_hessian(0, 1) + (elec2_ion_dist - L) * pair_hessian(0, 2) + per_ion_gradient[0];
    d3[0](2, 2) = (elec1_ion_dist - L) * (elec2_ion_dist - L) * d3[0](2, 2) + 2.0 * (elec1_ion_dist - L) * pair_hessian(0, 2);
    d3[1](1, 1) = (elec1_ion_dist - L) * (elec2_ion_dist - L) * d3[1](1, 1) + 3.0 * (elec2_ion_dist - L) * pair_hessian(1, 1);
    d3[1](1, 2) = (elec1_ion_dist - L) * (elec2_ion_dist - L) * d3[1](1, 2) + 2.0 * (elec2_ion_dist - L) * pair_hessian(1, 2) + 2.0 * per_ion_gradient[1] +
        (elec1_ion_dist - L) * pair_hessian(1, 1);
    d3[1](2, 2) = (elec1_ion_dist - L) * (elec2_ion_dist - L) * d3[1](2, 2) + 2.0 * (elec1_ion_dist - L) * pair_hessian(1, 2) + 2.0 * per_ion_gradient[2] +
        (elec2_ion_dist - L) * pair_hessian(2, 2);
    d3[2](2, 2) = (elec1_ion_dist - L) * (elec2_ion_dist - L) * d3[2](2, 2) + 3.0 * (elec1_ion_dist - L) * pair_hessian(2, 2);
    pair_hessian(0, 0)  = (elec1_ion_dist - L) * (elec2_ion_dist - L) * pair_hessian(0, 0);
    pair_hessian(0, 1)  = (elec1_ion_dist - L) * (elec2_ion_dist - L) * pair_hessian(0, 1) + (elec2_ion_dist - L) * per_ion_gradient[0];
    pair_hessian(0, 2)  = (elec1_ion_dist - L) * (elec2_ion_dist - L) * pair_hessian(0, 2) + (elec1_ion_dist - L) * per_ion_gradient[0];
    pair_hessian(1, 1)  = (elec1_ion_dist - L) * (elec2_ion_dist - L) * pair_hessian(1, 1) + 2.0 * (elec2_ion_dist - L) * per_ion_gradient[1];
    pair_hessian(1, 2)  = (elec1_ion_dist - L) * (elec2_ion_dist - L) * pair_hessian(1, 2) + (elec1_ion_dist - L) * per_ion_gradient[1] + (elec2_ion_dist - L) * per_ion_gradient[2] + val;
    pair_hessian(2, 2)  = (elec1_ion_dist - L) * (elec2_ion_dist - L) * pair_hessian(2, 2) + 2.0 * (elec1_ion_dist - L) * per_ion_gradient[2];
    per_ion_gradient[0]     = (elec1_ion_dist - L) * (elec2_ion_dist - L) * per_ion_gradient[0];
    per_ion_gradient[1]     = (elec1_ion_dist - L) * (elec2_ion_dist - L) * per_ion_gradient[1] + (elec2_ion_dist - L) * val;
    per_ion_gradient[2]     = (elec1_ion_dist - L) * (elec2_ion_dist - L) * per_ion_gradient[2] + (elec1_ion_dist - L) * val;
    val *= (elec1_ion_dist - L) * (elec2_ion_dist - L);
  }
  pair_hessian(1, 0)  = pair_hessian(0, 1);
  pair_hessian(2, 0)  = pair_hessian(0, 2);
  pair_hessian(2, 1)  = pair_hessian(1, 2);
  d3[0](1, 0) = d3[0](0, 1);
  d3[0](2, 0) = d3[0](0, 2);
  d3[0](2, 1) = d3[0](1, 2);
  d3[1](0, 0) = d3[0](1, 1);
  d3[1](0, 1) = d3[0](0, 1);
  d3[1](0, 2) = d3[0](1, 2);
  d3[1](1, 0) = d3[0](0, 1);
  d3[1](2, 0) = d3[0](1, 2);
  d3[1](2, 1) = d3[1](1, 2);
  d3[2](0, 0) = d3[0](0, 2);
  d3[2](0, 1) = d3[0](1, 2);
  d3[2](0, 2) = d3[0](2, 2);
  d3[2](1, 0) = d3[0](1, 2);
  d3[2](1, 1) = d3[1](1, 2);
  d3[2](1, 2) = d3[1](2, 2);
  d3[2](2, 0) = d3[0](2, 2);
  d3[2](2, 1) = d3[1](2, 2);
  return val;
}

template<typename T>
void ThreeBodyFunctor3D::tallyParamDerivatives(const component_type elec_elec_dist,
                                             const component_type elec1_ion_dist,
                                             const component_type elec2_ion_dist,
                                             const T walker_weight,
                                             T* restrict param_grads) const
{
  constexpr component_type cunit(1);
  const component_type cut_shift_product = (elec2_ion_dist - L_) * (elec1_ion_dist - L_);
  const T pref                 = walker_weight * (scale * cut_shift_product * cut_shift_product * cut_shift_product);

  int num = 0;
  component_type r1_mpow(cunit), r2_mpow(cunit);
  for (int m = 0; m <= N_ElecIon; m++)
  {
    component_type r1_lpow(r1_mpow), r2_lpow(r2_mpow);
    for (int l = m; l <= N_ElecIon; l++)
    {
      const T pair_term_weight = pref * (l == m ? r1_mpow * r2_mpow : (r1_lpow * r2_mpow + r1_mpow * r2_lpow));
      component_type r2n(cunit);
      for (int n = 0; n <= N_ElecElec; n++, num++)
      {
        param_grads[num] += pair_term_weight * r2n;
        r2n *= elec_elec_dist;
      }
      r1_lpow *= elec1_ion_dist;
      r2_lpow *= elec2_ion_dist;
    }
    r1_mpow *= elec1_ion_dist;
    r2_mpow *= elec2_ion_dist;
  }
}

void ThreeBodyFunctor3D::tallyParamDerivativesVectorized(int ParticleNum,
                                              const component_type* restrict elec_elec_dist_array,
                                              const component_type* restrict elec1_ion_dist_array,
                                              const component_type* restrict elec2_ion_dist_array,
                                              const component_type walker_weight,
                                              component_type* restrict param_grads) const
{
  constexpr component_type cunit(1);
  const component_type L      = L_;
  const component_type weight_scale = walker_weight * scale;

  for (int one_particle = 0; one_particle < ParticleNum; ++one_particle)
  {
    const component_type elec_elec_dist         = elec_elec_dist_array[one_particle];
    const component_type elec1_ion_dist         = elec1_ion_dist_array[one_particle];
    const component_type elec2_ion_dist         = elec2_ion_dist_array[one_particle];
    const component_type cut_shift_product = (elec2_ion_dist - L) * (elec1_ion_dist - L);
    const component_type pref         = weight_scale * cut_shift_product * cut_shift_product * cut_shift_product;

    int num = 0;
    component_type r1_mpow(cunit), r2_mpow(cunit);
    for (int m = 0; m <= N_ElecIon; m++)
    {
      component_type r1_lpow(r1_mpow), r2_lpow(r2_mpow);
      for (int l = m; l <= N_ElecIon; l++)
      {
        const component_type pair_term_weight = pref * (l == m ? r1_mpow * r2_mpow : (r1_lpow * r2_mpow + r1_mpow * r2_lpow));
        component_type r2n(cunit);
        for (int n = 0; n <= N_ElecElec; n++, num++)
        {
          param_grads[num] += pair_term_weight * r2n;
          r2n *= elec_elec_dist;
        }
        r1_lpow *= elec1_ion_dist;
        r2_lpow *= elec2_ion_dist;
      }
      r1_mpow *= elec1_ion_dist;
      r2_mpow *= elec2_ion_dist;
    }
  }
}

template<typename T>
void ThreeBodyFunctor3D::tallyParamDerivativesPinnedR1(int ParticleNum,
                                                    const component_type* restrict elec_elec_dist_array,
                                                    const component_type elec1_ion_dist,
                                                    const component_type* restrict elec2_ion_dist_array,
                                                    const T* restrict weight_values,
                                                    T* restrict param_grads,
                                                    component_type* restrict r1_pow_table) const
{
  constexpr component_type cunit(1);
  const component_type L          = L_;
  const component_type elec1_cut_shift = elec1_ion_dist - L;
  const component_type coef_logpsi      = scale * elec1_cut_shift * elec1_cut_shift * elec1_cut_shift;

  r1_pow_table[0] = cunit;
  for (int l = 1; l <= N_ElecIon; ++l)
    r1_pow_table[l] = r1_pow_table[l - 1] * elec1_ion_dist;

  for (int q = 0; q < ParticleNum; ++q)
  {
    const component_type elec_elec_dist       = elec_elec_dist_array[q];
    const component_type elec2_ion_dist       = elec2_ion_dist_array[q];
    const component_type elec2_cut_shift = elec2_ion_dist - L;
    const T pref               = weight_values[q] * (coef_logpsi * elec2_cut_shift * elec2_cut_shift * elec2_cut_shift);

    int num = 0;
    component_type r2_mpow(cunit);
    for (int m = 0; m <= N_ElecIon; m++)
    {
      const component_type r1_mpow = r1_pow_table[m];
      component_type r2_lpow(r2_mpow);
      for (int l = m; l <= N_ElecIon; l++)
      {
        const T pair_term_weight = pref * (l == m ? r1_mpow * r2_mpow : (r1_pow_table[l] * r2_mpow + r1_mpow * r2_lpow));
        component_type r2n(cunit);
        for (int n = 0; n <= N_ElecElec; n++, num++)
        {
          param_grads[num] += pair_term_weight * r2n;
          r2n *= elec_elec_dist;
        }
        r2_lpow *= elec2_ion_dist;
      }
      r2_mpow *= elec2_ion_dist;
    }
  }
}

void ThreeBodyFunctor3D::tallyParamDerivativesAndKinetic(const component_type elec_elec_dist,
                                                       const component_type elec1_ion_dist,
                                                       const component_type elec2_ion_dist,
                                                       const KineticPairWeights& factors,
                                                       component_type* restrict log_psi_grad_acc,
                                                       component_type* restrict kinetic_ratio_acc) const
{
  constexpr component_type cnil(0);
  constexpr component_type cunit(1);
  constexpr component_type half_const(0.5);

  const component_type A   = elec1_ion_dist - L_;
  const component_type B   = elec2_ion_dist - L_;
  const component_type f   = A * B;
  const component_type f2  = f * f;
  const component_type f3  = f2 * f;
  const component_type kP  = 3 * f2 * (B * factors.mover + A * factors.partner) + 3 * f * (A * A + B * B);
  const component_type k0  = f3 * factors.pair + 3 * f2 * (B * factors.hess_pair_mover + A * factors.hess_pair_partner);
  const component_type k1  = f3 * factors.mover + 3 * f2 * B;
  const component_type k2  = f3 * factors.partner + 3 * f2 * A;
  const component_type k00 = f3;
  const component_type k01 = f3 * factors.hess_pair_mover;
  const component_type k02 = f3 * factors.hess_pair_partner;
  const component_type k11 = half_const * f3;
  const component_type k22 = half_const * f3;

  component_type r2l(cunit), r2_pow_l_d1(cnil), r2_pow_l_d2(cnil), lf(cnil);
  for (int l = 0; l <= N_ElecIon; l++)
  {
    component_type r2m(cunit), r2_pow_m_d1(cnil), r2_pow_m_d2(cnil), mf(cnil);
    for (int m = 0; m <= N_ElecIon; m++)
    {
      int num = index(l, m, 0);
      component_type r2n(cunit), r2_pow_n_d1(cnil), r2_pow_n_d2(cnil), nf(cnil);
      for (int n = 0; n <= N_ElecElec; n++, num++)
      {
        const component_type P   = r2l * r2m * r2n;
        const component_type P0  = r2l * r2m * r2_pow_n_d1;
        const component_type P1  = r2_pow_l_d1 * r2m * r2n;
        const component_type P2  = r2l * r2_pow_m_d1 * r2n;
        const component_type P00 = r2l * r2m * r2_pow_n_d2;
        const component_type P01 = r2_pow_l_d1 * r2m * r2_pow_n_d1;
        const component_type P02 = r2l * r2_pow_m_d1 * r2_pow_n_d1;
        const component_type P11 = r2_pow_l_d2 * r2m * r2n;
        const component_type P22 = r2l * r2_pow_m_d2 * r2n;

        log_psi_grad_acc[num] -= scale * f3 * P;
        kinetic_ratio_acc[num] +=
            scale * (kP * P + k0 * P0 + k1 * P1 + k2 * P2 + k00 * P00 + k01 * P01 + k02 * P02 + k11 * P11 + k22 * P22);

        nf += cunit;
        r2_pow_n_d2 = r2_pow_n_d1 * nf;
        r2_pow_n_d1 = r2n * nf;
        r2n *= elec_elec_dist;
      }
      mf += cunit;
      r2_pow_m_d2 = r2_pow_m_d1 * mf;
      r2_pow_m_d1 = r2m * mf;
      r2m *= elec2_ion_dist;
    }
    lf += cunit;
    r2_pow_l_d2 = r2_pow_l_d1 * lf;
    r2_pow_l_d1 = r2l * lf;
    r2l *= elec1_ion_dist;
  }
}

bool ThreeBodyFunctor3D::put(xmlNodePtr cur)
{
  ScopeTracer PRE("ThreeBodyFunctor3D", "put(xmlNodePtr)");
  cutoff_distance = 0.0;
  CoreAttributeSet param_option_set;
  param_option_set.add(N_ElecElec, "esize");
  param_option_set.add(N_ElecIon, "member_size_attr");
  param_option_set.add(cutoff_distance, "cut_radius");
  param_option_set.put(cur);
  if (N_ElecIon == 0)
    PRE.error("You must specify a positive ordinal for \"member_size_attr\"", true);
  if (N_ElecElec == 0)
    PRE.error("You must specify a positive ordinal for \"esize\"", true);
  run_summary() << "     Ion: " << ionGroup << "   electron-electron: " << elecGroupFirst << " - " << elecGroupSecond
                << std::endl;
  run_summary() << "      Number of parameters for e-e: " << N_ElecElec << ", for e-I: " << N_ElecIon << std::endl;
  run_summary() << "      Cutoff reach_dist: " << cutoff_distance << std::endl;
  run_summary() << std::endl;
  resize(N_ElecIon, N_ElecElec);

  xmlNodePtr coef_node = cur->xmlChildrenNode;
  while (coef_node != NULL)
  {
    std::string cname((const char*)coef_node->name);
    if (cname == "expansion_weights_tag")
    {
      std::string type("0"), id("0"), opt("yes");
      CoreAttributeSet xmlAttrSet;
      xmlAttrSet.add(id, "id");
      xmlAttrSet.add(type, "type");
      xmlAttrSet.add(opt, "optimize");
      xmlAttrSet.put(coef_node);
      isFrozen = (opt == "no");
      if (type != "NdArray")
      {
        PRE.error("Unknown correlation type " + type + " in ThreeBodyFunctor3D." + "Resetting to \"NdArray\"");
        xmlNewProp(coef_node, (const xmlChar*)"type", (const xmlChar*)"NdArray");
      }
      std::vector<component_type> params;
      loadArrayContent(params, coef_node);
      if (params.size() == ParamValues.size())
        ParamValues = params;
      else
      {
        run_log() << "Expected " << ParamValues.size() << " value_tags,"
                  << " but found " << params.size() << " in ThreeBodyFunctor3D.\n";
        if (params.size() != 0)
          abort();
      }
      for (int i = 0; i < ParamValues.size(); i++)
      {
        std::stringstream labelBuf;
        labelBuf << id << "_" << i;
        if (!isFrozen)
          myParams.insert(labelBuf.str(), ParamValues[i], optimize::FUNCTOR_P, true);
      }
      if (!isFrozen)
      {
        int report_indent_cols = 6;
        myParams.print(run_log(), report_indent_cols, true);
        run_log() << std::endl;
      }
    }
    coef_node = coef_node->next;
  }
  clearCoefficients();
  return true;
}

void ThreeBodyFunctor3D::resize(int neI, int nee)
{
  N_ElecIon           = neI;
  N_ElecElec           = nee;
  L_             = component_type(0.5) * cutoff_distance;
  const double L = L_;
  gamma.resize(N_ElecIon + 1, N_ElecIon + 1, N_ElecElec + 1);
  index.resize(N_ElecIon + 1, N_ElecIon + 1, N_ElecElec + 1);
  NumCoefs       = ((N_ElecIon + 1) * (N_ElecIon + 2) / 2 * (N_ElecElec + 1));
  NumRelations = (2 * N_ElecIon + 1) + (N_ElecIon + N_ElecElec + 1);
  int paramCount  = NumCoefs - NumRelations;
  ParamValues.resize(paramCount);
  CoefList.resize(NumCoefs);
  RelationTable.resize(NumRelations, NumCoefs);

  int num = 0;
  for (int m = 0; m <= N_ElecIon; m++)
    for (int l = m; l <= N_ElecIon; l++)
      for (int n = 0; n <= N_ElecElec; n++)
        index(l, m, n) = index(m, l, n) = num++;
  assert(num == NumCoefs);

  RelationTable = 0.0;
  int k;
  for (k = 0; k <= 2 * N_ElecIon; k++)
  {
    for (int m = 0; m <= k; m++)
    {
      int l = k - m;
      if (l <= N_ElecIon && m <= N_ElecIon)
      {
        int i = index(l, m, 1);
        if (l > m)
          RelationTable(k, i) = 2.0;
        else if (l == m)
          RelationTable(k, i) = 1.0;
      }
    }
  }
  for (int kp = 0; kp <= N_ElecIon + N_ElecElec; kp++)
  {
    if (kp <= N_ElecElec)
    {
      RelationTable(k + kp, index(0, 0, kp)) = (component_type)C;
      RelationTable(k + kp, index(0, 1, kp)) = -L;
    }
    for (int l = 1; l <= kp; l++)
    {
      int n = kp - l;
      if (n >= 0 && n <= N_ElecElec && l <= N_ElecIon)
      {
        RelationTable(k + kp, index(l, 0, n)) = (component_type)C;
        RelationTable(k + kp, index(l, 1, n)) = -L;
      }
    }
  }

  FreeFlags.resize(NumCoefs, false);
  std::fill(FreeFlags.begin(), FreeFlags.end(), false);
  int col = -1;
  for (int row = 0; row < NumRelations; row++)
  {
    int pivot_row;
    component_type largest_mag;
    do
    {
      col++;
      pivot_row = row;
      largest_mag = std::abs(RelationTable(row, col));
      for (int ri = row + 1; ri < NumRelations; ri++)
      {
        component_type pivot_abs = std::abs(RelationTable(ri, col));
        if (pivot_abs > largest_mag)
        {
          pivot_row = ri;
          largest_mag = pivot_abs;
        }
      }
      if (largest_mag < 1.0e-6)
        FreeFlags[col] = true;
    } while (largest_mag < 1.0e-6);
    RelationTable.exchange_rows(row, pivot_row);
    component_type pivot_inverse = 1.0 / RelationTable(row, col);
    for (int c = 0; c < NumCoefs; c++)
      RelationTable(row, c) *= pivot_inverse;
    for (int ri = 0; ri < NumRelations; ri++)
    {
      if (ri != row)
      {
        component_type val = RelationTable(ri, col);
        for (int c = 0; c < NumCoefs; c++)
          RelationTable(ri, c) -= val * RelationTable(row, c);
      }
    }
  }
  std::fill(FreeFlags.begin() + (col + 1), FreeFlags.end(), true);
}

void ThreeBodyFunctor3D::clearCoefficients()
{
  const double L = L_;
  std::fill(CoefList.begin(), CoefList.end(), 0.0);

  int var = 0;
  for (int i = 0; i < NumCoefs; i++)
    if (FreeFlags[i])
      CoefList[i] = scale * ParamValues[var++];
  assert(var == ParamValues.size());

  var = 0;
  for (int i = 0; i < NumCoefs; i++)
    if (!FreeFlags[i])
    {
      assert(std::abs(RelationTable(var, i) - 1.0) < 1.0e-6);
      for (int j = 0; j < NumCoefs; j++)
        if (i != j)
          CoefList[i] -= RelationTable(var, j) * CoefList[j];
      var++;
    }

  int num = 0;
  for (int m = 0; m <= N_ElecIon; m++)
    for (int l = m; l <= N_ElecIon; l++)
      for (int n = 0; n <= N_ElecElec; n++)
        gamma(m, l, n) = gamma(l, m, n) = CoefList[num++];

  for (int k = 0; k <= 2 * N_ElecIon; k++)
  {
    component_type sum = 0.0;
    for (int l = 0; l <= k; l++)
    {
      int m = k - l;
      if (m <= N_ElecIon && l <= N_ElecIon)
        sum += gamma(l, m, 1);
    }
    if (std::abs(sum) > 1.0e-6)
    {
      run_error_stream() << "e-e condition not satisfied in ThreeBodyFunctor3D:  k=" << k << "  sum=" << sum << std::endl;
      abort();
    }
  }
  for (int k = 0; k <= N_ElecIon + N_ElecElec; k++)
  {
    component_type sum = 0.0;
    for (int m = 0; m <= k; m++)
    {
      int n = k - m;
      if (m <= N_ElecIon && n <= N_ElecElec)
        sum += (component_type)C * gamma(0, m, n) - L * gamma(1, m, n);
    }
    if (std::abs(sum) > 1.0e-6)
    {
      run_error_stream() << "e-I condition not satisfied in ThreeBodyFunctor3D:  k=" << k << "  sum=" << sum << std::endl;
      abort();
    }
  }
}

ThreeBodyFunctor3D::component_type ThreeBodyFunctor3D::sumPairValues(int ParticleNum,
                                                              const component_type* restrict elec_elec_dist_array,
                                                              const component_type* restrict elec1_ion_dist_array,
                                                              const component_type* restrict elec2_ion_dist_array) const
{
  constexpr component_type cnil(0);

  const component_type L = L_;
  component_type val_total = cnil;

#pragma omp simd aligned(elec_elec_dist_array, elec1_ion_dist_array, elec2_ion_dist_array : MC_SIMD_ALIGNMENT) reduction(+ : val_total)
  for (int one_particle = 0; one_particle < ParticleNum; one_particle++)
  {
    const component_type elec_elec_dist = elec_elec_dist_array[one_particle];
    const component_type elec1_ion_dist = elec1_ion_dist_array[one_particle];
    const component_type elec2_ion_dist = elec2_ion_dist_array[one_particle];
    component_type val        = cnil;
    for (int l = N_ElecIon; l >= 0; --l)
    {
      component_type val_mid = cnil;
      for (int m = N_ElecIon; m >= 0; --m)
      {
        component_type val_inner = gamma(l, m, N_ElecElec);
        for (int n = N_ElecElec - 1; n >= 0; --n)
          val_inner = val_inner * elec_elec_dist + gamma(l, m, n);
        val_mid = val_mid * elec2_ion_dist + val_inner;
      }
      val = val * elec1_ion_dist + val_mid;
    }
    const component_type cut_shift_product = (elec2_ion_dist - L) * (elec1_ion_dist - L);
    val_total += val * cut_shift_product * cut_shift_product * cut_shift_product;
  }

  return val_total;
}

ThreeBodyFunctor3D::component_type ThreeBodyFunctor3D::valueAndGradient(component_type elec_elec_dist,
                                                                 component_type elec1_ion_dist,
                                                                 component_type elec2_ion_dist,
                                                                 FixedVector<component_type, 3>& per_ion_gradient) const
{
  constexpr component_type cnil(0);
  constexpr component_type cunit(1);

  const component_type L = L_;
  if (elec1_ion_dist >= L || elec2_ion_dist >= L)
  {
    per_ion_gradient = cnil;
    return cnil;
  }
  component_type val = cnil;
  per_ion_gradient          = cnil;
  component_type r2l(cunit), r2_pow_l_d1(cnil), lf(cnil);
  for (int l = 0; l <= N_ElecIon; l++)
  {
    component_type r2m(cunit), r2_pow_m_d1(cnil), mf(cnil);
    for (int m = 0; m <= N_ElecIon; m++)
    {
      component_type r2n(cunit), r2_pow_n_d1(cnil), nf(cnil);
      for (int n = 0; n <= N_ElecElec; n++)
      {
        const component_type g    = gamma(l, m, n);
        const component_type gpow = g * r2l * r2m;
        val += gpow * r2n;
        per_ion_gradient[0] += gpow * r2_pow_n_d1;
        per_ion_gradient[1] += g * r2_pow_l_d1 * r2m * r2n;
        per_ion_gradient[2] += g * r2l * r2_pow_m_d1 * r2n;
        nf += cunit;
        r2_pow_n_d1 = r2n * nf;
        r2n *= elec_elec_dist;
      }
      mf += cunit;
      r2_pow_m_d1 = r2m * mf;
      r2m *= elec2_ion_dist;
    }
    lf += cunit;
    r2_pow_l_d1 = r2l * lf;
    r2l *= elec1_ion_dist;
  }

  const component_type elec2_ion_cut_shift = elec2_ion_dist - L;
  const component_type elec1_ion_cut_shift = elec1_ion_dist - L;
  const component_type cut_shift_product = elec2_ion_cut_shift * elec1_ion_cut_shift;
  for (int i = 0; i < C; i++)
  {
    per_ion_gradient[0] = cut_shift_product * per_ion_gradient[0];
    per_ion_gradient[1] = cut_shift_product * per_ion_gradient[1] + elec2_ion_cut_shift * val;
    per_ion_gradient[2] = cut_shift_product * per_ion_gradient[2] + elec1_ion_cut_shift * val;
    val *= cut_shift_product;
  }
  return val;
}

void ThreeBodyFunctor3D::evaluateVdl(int ParticleNum,
                                      const component_type* restrict elec_elec_dist_array,
                                      const component_type* restrict elec1_ion_dist_array,
                                      const component_type* restrict elec2_ion_dist_array,
                                      SoaStorage<component_type, NUM_VDL_CHANNELS>& mVDL) const
{
  constexpr component_type cnil(0);
  constexpr component_type cunit(1);
  constexpr component_type const_two(2);

  component_type* restrict value_array    = mVDL.data(VAL);
  component_type* restrict d1_r12_array  = mVDL.data(DERIV_AXIS0);
  component_type* restrict d1_r1I_array  = mVDL.data(DERIV_AXIS1);
  component_type* restrict d1_r2I_array  = mVDL.data(DERIV_AXIS2);
  component_type* restrict d2_r12_r12_array = mVDL.data(SECOND_DERIV_00);
  component_type* restrict d2_r1I_r1I_array = mVDL.data(SECOND_DERIV_11);
  component_type* restrict d2_r2I_r2I_array = mVDL.data(SECOND_DERIV_22);
  component_type* restrict d2_r12_r1I_array = mVDL.data(SECOND_DERIV_01);
  component_type* restrict d2_r12_r2I_array = mVDL.data(SECOND_DERIV_02);

  const component_type L = L_;
#pragma omp simd aligned(elec_elec_dist_array, elec1_ion_dist_array, elec2_ion_dist_array, value_array, d1_r12_array, d1_r1I_array, d1_r2I_array, \
                             d2_r12_r12_array, d2_r1I_r1I_array, d2_r2I_r2I_array, d2_r12_r1I_array,                           \
                             d2_r12_r2I_array : MC_SIMD_ALIGNMENT)
  for (int one_particle = 0; one_particle < ParticleNum; one_particle++)
  {
    const component_type elec_elec_dist = elec_elec_dist_array[one_particle];
    const component_type elec1_ion_dist = elec1_ion_dist_array[one_particle];
    const component_type elec2_ion_dist = elec2_ion_dist_array[one_particle];

    component_type val(cnil);
    component_type d1_r12(cnil);
    component_type particle_grads(cnil);
    component_type d1_r2I(cnil);
    component_type d2_r12_r12(cnil);
    component_type d2_r1I_r1I(cnil);
    component_type d2_r2I_r2I(cnil);
    component_type d2_r12_r1I(cnil);
    component_type d2_r12_r2I(cnil);

    component_type r2l(cunit), r2_pow_l_d1(cnil), r2_pow_l_d2(cnil), lf(cnil);
    for (int l = 0; l <= N_ElecIon; l++)
    {
      component_type r2m(cunit), r2_pow_m_d1(cnil), r2_pow_m_d2(cnil), mf(cnil);
      for (int m = 0; m <= N_ElecIon; m++)
      {
        component_type r2n(cunit), r2_pow_n_d1(cnil), r2_pow_n_d2(cnil), nf(cnil);
        for (int n = 0; n <= N_ElecElec; n++)
        {
          const component_type g    = gamma(l, m, n);
          const component_type gpow = g * r2l * r2m;
          const component_type gpow_d1 = g * r2_pow_l_d1 * r2m;
          const component_type gpow_d2 = g * r2l * r2_pow_m_d1;
          const component_type gpow_n = g * r2n;

          val += gpow * r2n;
          d1_r12 += gpow * r2_pow_n_d1;
          particle_grads += gpow_d1 * r2n;
          d1_r2I += gpow_d2 * r2n;
          d2_r12_r12 += gpow * r2_pow_n_d2;
          d2_r12_r1I += gpow_d1 * r2_pow_n_d1;
          d2_r12_r2I += gpow_d2 * r2_pow_n_d1;
          d2_r1I_r1I += gpow_n * r2_pow_l_d2 * r2m;
          d2_r2I_r2I += gpow_n * r2l * r2_pow_m_d2;
          nf += cunit;
          r2_pow_n_d2 = r2_pow_n_d1 * nf;
          r2_pow_n_d1 = r2n * nf;
          r2n *= elec_elec_dist;
        }
        mf += cunit;
        r2_pow_m_d2 = r2_pow_m_d1 * mf;
        r2_pow_m_d1 = r2m * mf;
        r2m *= elec2_ion_dist;
      }
      lf += cunit;
      r2_pow_l_d2 = r2_pow_l_d1 * lf;
      r2_pow_l_d1 = r2l * lf;
      r2l *= elec1_ion_dist;
    }

    const component_type elec2_ion_cut_shift = elec2_ion_dist - L;
    const component_type elec1_ion_cut_shift = elec1_ion_dist - L;
    const component_type cut_shift_product = elec2_ion_cut_shift * elec1_ion_cut_shift;
    for (int i = 0; i < C; i++)
    {
      d2_r12_r12 = cut_shift_product * d2_r12_r12;
      d2_r12_r1I = cut_shift_product * d2_r12_r1I + elec2_ion_cut_shift * d1_r12;
      d2_r12_r2I = cut_shift_product * d2_r12_r2I + elec1_ion_cut_shift * d1_r12;
      d2_r1I_r1I = cut_shift_product * d2_r1I_r1I + const_two * elec2_ion_cut_shift * particle_grads;
      d2_r2I_r2I = cut_shift_product * d2_r2I_r2I + const_two * elec1_ion_cut_shift * d1_r2I;
      d1_r12  = cut_shift_product * d1_r12;
      particle_grads  = cut_shift_product * particle_grads + elec2_ion_cut_shift * val;
      d1_r2I  = cut_shift_product * d1_r2I + elec1_ion_cut_shift * val;
      val *= cut_shift_product;
    }

    const component_type elec_elec_dist_inv = cunit / elec_elec_dist;
    const component_type elec1_ion_dist_inv = cunit / elec1_ion_dist;
    const component_type elec2_ion_dist_inv = cunit / elec2_ion_dist;

    value_array[one_particle]    = val;
    d1_r12_array[one_particle]  = d1_r12 * elec_elec_dist_inv;
    d1_r1I_array[one_particle]  = particle_grads * elec1_ion_dist_inv;
    d1_r2I_array[one_particle]  = d1_r2I * elec2_ion_dist_inv;
    d2_r12_r12_array[one_particle] = d2_r12_r12;
    d2_r1I_r1I_array[one_particle] = d2_r1I_r1I;
    d2_r2I_r2I_array[one_particle] = d2_r2I_r2I;
    d2_r12_r1I_array[one_particle] = d2_r12_r1I * elec_elec_dist_inv * elec1_ion_dist_inv;
    d2_r12_r2I_array[one_particle] = d2_r12_r2I * elec_elec_dist_inv * elec2_ion_dist_inv;
  }
}

template<typename T>
void ThreeBodyFunctor3D::reduceToFreeParams(const T* gamma_grad_in, T* params_out) const
{
  int var = 0;
  for (int i = 0; i < NumCoefs; i++)
    if (FreeFlags[i])
      params_out[var++] = gamma_grad_in[i];
  int relation_row = 0;
  for (int i = 0; i < NumCoefs; i++)
  {
    if (!FreeFlags[i])
    {
      int free_index = 0;
      for (int j = 0; j < NumCoefs; j++)
        if (FreeFlags[j])
          params_out[free_index++] -= RelationTable(relation_row, j) * gamma_grad_in[i];
        else if (i != j)
          assert(std::abs(RelationTable(relation_row, j)) < 1.0e-10);
      relation_row++;
    }
  }
}

void ThreeBodyFunctor3D::applyParamValuesExclusive(const TunableParamSet& active)
{
  if (isFrozen)
    return;

  for (int i = 0; i < ParamValues.size(); ++i)
  {
    int loc = myParams.mirror_sign(i);
    if (loc >= 0)
      ParamValues[i] = std::real(myParams[i] = active[loc]);
  }

  clearCoefficients();
}

template void ThreeBodyFunctor3D::reduceToFreeParams<ThreeBodyFunctor3D::component_type>(const component_type*,
                                                                                      component_type*) const;
template void ThreeBodyFunctor3D::reduceToFreeParams<std::complex<ThreeBodyFunctor3D::component_type>>(
    const std::complex<component_type>*,
    std::complex<component_type>*) const;

template void ThreeBodyFunctor3D::tallyParamDerivatives<ThreeBodyFunctor3D::component_type>(component_type,
                                                                                      component_type,
                                                                                      component_type,
                                                                                      component_type,
                                                                                      component_type* restrict) const;
template void ThreeBodyFunctor3D::tallyParamDerivatives<std::complex<ThreeBodyFunctor3D::component_type>>(
    component_type,
    component_type,
    component_type,
    std::complex<component_type>,
    std::complex<component_type>* restrict) const;

template void ThreeBodyFunctor3D::tallyParamDerivativesPinnedR1<ThreeBodyFunctor3D::component_type>(
    int,
    const component_type* restrict,
    component_type,
    const component_type* restrict,
    const component_type* restrict,
    component_type* restrict,
    component_type* restrict) const;
template void ThreeBodyFunctor3D::tallyParamDerivativesPinnedR1<std::complex<ThreeBodyFunctor3D::component_type>>(
    int,
    const component_type* restrict,
    component_type,
    const component_type* restrict,
    const std::complex<component_type>* restrict,
    std::complex<component_type>* restrict,
    component_type* restrict) const;

}
