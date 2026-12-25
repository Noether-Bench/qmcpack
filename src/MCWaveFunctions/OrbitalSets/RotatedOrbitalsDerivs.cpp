#include "RotatedOrbitals.h"
#include "MathKernels/DenseMatOps.h"
#include "MathKernels/InvDetKernels.h"
#include "CPU/BLAS.hpp"
#include "io/hdf/h5io_store.h"
#include "type_traits/complex_support.hpp"

namespace simlib
{
void RotatedOrbitals::computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                              const TunableParamSet& optimizable_params,
                                              const std::vector<ValueType>& weight_values,
                                              const std::vector<ValueType>& coeff_ratio_vals,
                                              Vector<ValueType>& param_deriv_local_op,
                                              int StartSlot,
                                              int EndSlot)
{
  const size_t nq = coeff_ratio_vals.size();
  assert(weight_values.size() == nq);
  assert(VP.particleCount() == nq);

  const size_t nel = EndSlot - StartSlot;
  const size_t nmo = base_orbitals_->getOrbitalExtent();

  rotated_inverse.resize(nel, nel);
  orb_values_all.resize(nel, nmo);
  orb_gradients_all.resize(nel, nmo);
  orb_laplacians_all.resize(nel, nmo);

  rotated_inverse   = 0;
  orb_values_all   = 0;
  orb_gradients_all  = 0;
  orb_laplacians_all = 0;

  const ParticleSystem& P = VP.getBasePS();
  int iel              = VP.refParticleIndex;

  base_orbitals_->evaluate_by_particle(P, StartSlot, EndSlot, orb_values_all, orb_gradients_all, orb_laplacians_all);

  for (int i = 0; i < nel; i++)
    for (int j = 0; j < nel; j++)
      rotated_inverse(i, j) = orb_values_all(i, j);

  InvertInPlace(rotated_inverse.data(), nel, nel);

  const ValueType* const A(orb_values_all.data());
  const ValueType* const Ainv(rotated_inverse.data());
  ORBITALSet::OrbitalValueTable unrotated_ref_mat;
  unrotated_ref_mat.resize(nel, nmo);

  BLAS::mat_mat_mul('N', 'N', nmo, nel, nel, ValueType(1.0), A, nmo, Ainv, nel, ValueType(0.0), unrotated_ref_mat.data(), nmo);

  ORBITALSet::OrbitalValueTable T;
  T.resize(nel, nmo);

  OrbitalValues scratch_orbital_row;
  scratch_orbital_row.resize(nmo);

  for (int iat = 0; iat < VP.particleCount(); iat++)
  {
    const ValueType wq = weight_values[iat] * coeff_ratio_vals[iat];

    base_orbitals_->evaluateValuesOnly(VP, iat, scratch_orbital_row);

    for (int j = 0; j < nmo; j++)
      orb_values_all(iel - StartSlot, j) = scratch_orbital_row[j];

    for (int i = 0; i < nel; i++)
      for (int j = 0; j < nel; j++)
        rotated_inverse(i, j) = orb_values_all(i, j);

    InvertInPlace(rotated_inverse.data(), nel, nel);

    const ValueType* const A(orb_values_all.data());
    const ValueType* const Ainv(rotated_inverse.data());

    BLAS::mat_mat_mul('N', 'N', nmo, nel, nel, ValueType(1.0), A, nmo, Ainv, nel, ValueType(0.0), T.data(), nmo);

    for (int i = 0; i < myParams.size(); i++)
    {
      int kk = myParams.mirror_sign(i);
      if (kk >= 0)
      {
        int j         = ComplexTrait<ValueType>::value ? i / 2 : i;
        const int p   = active_rotation_pairs_.at(j).first;
        const int q   = active_rotation_pairs_.at(j).second;
        ValueType drv = T(p, q) - unrotated_ref_mat(p, q);
#ifdef MC_COMPLEX
        if (i % 2 == 1)
          drv *= ComplexNum(0, 1);
#endif
        param_deriv_local_op[kk] += wq * drv;
      }
    }
  }
}

void RotatedOrbitals::collectOptimizerDerivsWF(ParticleSystem& P,
                                        const TunableParamSet& optimizable_params,
                                        Vector<ValueType>& logpsi_param_derivs,
                                        int StartSlot,
                                        int EndSlot)
{
  const size_t nel = EndSlot - StartSlot;
  const size_t nmo = base_orbitals_->getOrbitalExtent();


  rotated_inverse.resize(nel, nel);
  orb_values_all.resize(nel, nmo);
  orb_gradients_all.resize(nel, nmo);
  orb_laplacians_all.resize(nel, nmo);

  rotated_inverse   = 0;
  orb_values_all   = 0;
  orb_gradients_all  = 0;
  orb_laplacians_all = 0;

  base_orbitals_->evaluate_by_particle(P, StartSlot, EndSlot, orb_values_all, orb_gradients_all, orb_laplacians_all);

  for (int i = 0; i < nel; i++)
    for (int j = 0; j < nel; j++)
      rotated_inverse(i, j) = orb_values_all(i, j);

  InvertInPlace(rotated_inverse.data(), nel, nel);

  const ValueType* const A(orb_values_all.data());
  const ValueType* const Ainv(rotated_inverse.data());
  ORBITALSet::OrbitalValueTable T;
  T.resize(nel, nmo);

  BLAS::mat_mat_mul('N', 'N', nmo, nel, nel, ValueType(1.0), A, nmo, Ainv, nel, ValueType(0.0), T.data(), nmo);

  for (int i = 0; i < myParams.size(); i++)
  {
    int kk = myParams.mirror_sign(i);
    if (kk >= 0)
    {
      int j       = ComplexTrait<ValueType>::value ? i / 2 : i;
      const int p = active_rotation_pairs_.at(j).first;
      const int q = active_rotation_pairs_.at(j).second;
      logpsi_param_derivs[kk] = T(p, q);
#ifdef MC_COMPLEX
      if (i % 2 == 1)
        logpsi_param_derivs[kk] *= ComplexNum(0, 1);
#endif
    }
  }
}

void RotatedOrbitals::collectOptimizerDerivs(ParticleSystem& P,
                                      const TunableParamSet& optimizable_params,
                                      Vector<ValueType>& logpsi_param_derivs,
                                      Vector<ValueType>& param_deriv_local_op,
                                      const int& StartSlot,
                                      const int& EndSlot)
{
  const size_t nel = EndSlot - StartSlot;
  const size_t nmo = base_orbitals_->getOrbitalExtent();

  myGradTmp.resize(nel);
  myGradJastrow.resize(nel);
  myLaplTmp.resize(nel);
  myLaplJastrow.resize(nel);

  myGradTmp = 0;
  myGradJastrow    = 0;
  myLaplTmp = 0;
  myLaplJastrow    = 0;

  JastrowWeighted.resize(nel, nmo);
  rotated_inverse.resize(nel, nel);
  orb_values_all.resize(nel, nmo);
  orb_gradients_all.resize(nel, nmo);
  orb_laplacians_all.resize(nel, nmo);

  JastrowWeighted       = 0;
  rotated_inverse   = 0;
  orb_values_all   = 0;
  orb_gradients_all  = 0;
  orb_laplacians_all = 0;


  base_orbitals_->evaluate_by_particle(P, StartSlot, EndSlot, orb_values_all, orb_gradients_all, orb_laplacians_all);

  for (int i = 0; i < nel; i++)
    for (int j = 0; j < nel; j++)
      rotated_inverse(i, j) = orb_values_all(i, j);

  InvertInPlace(rotated_inverse.data(), nel, nel);

  for (int a = 0; a < nel; a++)
    for (int i = 0; i < nel; i++)
      for (int k = 0; k < 3; k++)
        myGradTmp[a][k] += rotated_inverse(i, a) * orb_gradients_all(a, i)[k];
  for (int a = 0; a < nel; a++)
  {
    for (int i = 0; i < nel; i++)
      myLaplTmp[a] += rotated_inverse(i, a) * orb_laplacians_all(a, i);
  }

  for (int a = 0, iat = StartSlot; a < nel; a++, iat++)
  {
    myGradJastrow[a] = (P.G[iat] - myGradTmp[a]);
    myLaplJastrow[a] = (P.L[iat] + dot(P.G[iat], P.G[iat]) - myLaplTmp[a]);
  }
  for (int i = 0; i < nel; i++)
    for (int j = 0; j < nmo; j++)
      JastrowWeighted(i, j) = orb_laplacians_all(i, j) + ValueType(2.0) * ValueType(dot(myGradJastrow[i], orb_gradients_all(i, j))) +
          ValueType(myLaplJastrow[i]) * orb_values_all(i, j);


  const ValueType* const A(orb_values_all.data());
  const ValueType* const Ainv(rotated_inverse.data());
  const ValueType* const B(JastrowWeighted.data());
  ORBITALSet::OrbitalValueTable T;
  ORBITALSet::OrbitalValueTable Y1;
  ORBITALSet::OrbitalValueTable Y2;
  ORBITALSet::OrbitalValueTable Y3;
  ORBITALSet::OrbitalValueTable Y4;
  T.resize(nel, nmo);
  Y1.resize(nel, nel);
  Y2.resize(nel, nmo);
  Y3.resize(nel, nmo);
  Y4.resize(nel, nmo);


  BLAS::mat_mat_mul('N', 'N', nmo, nel, nel, ValueType(1.0), A, nmo, Ainv, nel, ValueType(0.0), T.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nel, nel, nel, ValueType(1.0), B, nmo, Ainv, nel, ValueType(0.0), Y1.data(), nel);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nel, ValueType(1.0), T.data(), nmo, Y1.data(), nel, ValueType(0.0), Y2.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nel, ValueType(1.0), B, nmo, Ainv, nel, ValueType(0.0), Y3.data(), nmo);

  Y4 = Y3 - Y2;

  for (int i = 0; i < myParams.size(); i++)
  {
    int kk = myParams.mirror_sign(i);
    if (kk >= 0)
    {
      int j       = ComplexTrait<ValueType>::value ? i / 2 : i;
      const int p = active_rotation_pairs_.at(j).first;
      const int q = active_rotation_pairs_.at(j).second;

      ValueType coef_logpsi = ValueType(1.0);
      ValueType coef_hpsi = ValueType(-0.5);
#ifdef MC_COMPLEX
      if (i % 2 == 1)
      {
        coef_logpsi *= ComplexNum(0, 1);
        coef_hpsi *= ComplexNum(0, 1);
      }
#endif
      logpsi_param_derivs[kk] += coef_logpsi * T(p, q);
      param_deriv_local_op[kk] += coef_hpsi * Y4(p, q);
    }
  }
}

void RotatedOrbitals::collectOptimizerDerivs(ParticleSystem& P,
                                      const TunableParamSet& optimizable_params,
                                      Vector<ValueType>& logpsi_param_derivs,
                                      Vector<ValueType>& param_deriv_local_op,
                                      const ValueType& waveValueNow,
                                      const std::vector<ValueType>& Amplitude,
                                      const std::vector<size_t>& coeff_to_up_det,
                                      const std::vector<size_t>& coeff_to_dn_det,
                                      const OrbitalValues& uniqueVals_up,
                                      const OrbitalValues& uniqueVals_dn,
                                      const OrbitalGradTable& grad_mat_up,
                                      const OrbitalGradTable& grad_mat_dn,
                                      const OrbitalValueTable& lapl_mat_up,
                                      const OrbitalValueTable& lapl_mat_dn,
                                      const OrbitalValueTable& slater_mat_up,
                                      const OrbitalValueTable& slater_mat_dn,
                                      const OrbitalValueTable& slater_inv_up,
                                      const OrbitalValueTable& slater_inv_dn,
                                      const OrbitalGradTable& Basis_gradients,
                                      const OrbitalValueTable& orbital_lapl_mat,
                                      const std::vector<int>& packedList_up,
                                      const size_t N1,
                                      const size_t N2,
                                      const size_t NP1,
                                      const size_t NP2,
                                      const std::vector<std::vector<int>>& index_to_elecs)
{
#ifndef MC_COMPLEX
  bool need_rebuild(false);
  for (int k = 0; k < myParams.size(); ++k)
  {
    int kk = myParams.mirror_sign(k);
    if (kk < 0)
      continue;
    need_rebuild = true;
  }
  if (need_rebuild)
  {
    ParticleSystem::ParticleDerivVec myGradTmp, myGradJastrow;
    ParticleSystem::ParticleSecondDeriv myLaplTmp, myLaplJastrow;
    const int NP = P.particleCount();
    myGradTmp.resize(NP);
    myGradTmp = 0.0;
    myLaplTmp.resize(NP);
    myLaplTmp = 0.0;
    myGradJastrow.resize(NP);
    myGradJastrow = 0.0;
    myLaplJastrow.resize(NP);
    myLaplJastrow            = 0.0;
    const size_t nmo = base_orbitals_->getOrbitalExtent();
    const size_t nel = P.last(0) - P.first(0);

    const WorkFloatType* restrict C_p = Amplitude.data();
    for (int i = 0; i < Amplitude.size(); i++)
    {
      const size_t upC     = coeff_to_up_det[i];
      const size_t dnC     = coeff_to_dn_det[i];
      const ValueType paired_weights = C_p[i] * uniqueVals_dn[dnC];
      const ValueType coeff_up_weight = C_p[i] * uniqueVals_up[upC];
      for (size_t k = 0, j = N1; k < NP1; k++, j++)
      {
        myGradTmp[j] += paired_weights * grad_mat_up(upC, k);
        myLaplTmp[j] += paired_weights * lapl_mat_up(upC, k);
      }
      for (size_t k = 0, j = N2; k < NP2; k++, j++)
      {
        myGradTmp[j] += coeff_up_weight * grad_mat_dn(dnC, k);
        myLaplTmp[j] += coeff_up_weight * lapl_mat_dn(dnC, k);
      }
    }

    myGradTmp *= (1 / waveValueNow);
    myLaplTmp *= (1 / waveValueNow);

    for (int iat = 0; iat < (myLaplTmp.size()); iat++)
    {
      myGradJastrow[iat] = (P.G[iat] - myGradTmp[iat]);
      myLaplJastrow[iat] = (P.L[iat] + dot(P.G[iat], P.G[iat]) - myLaplTmp[iat]);
    }


    const SpinDetTables up_tables{uniqueVals_up, grad_mat_up, lapl_mat_up, slater_mat_up, slater_inv_up};
    const SpinDetTables dn_tables{uniqueVals_dn, grad_mat_dn, lapl_mat_dn, slater_mat_dn, slater_inv_dn};
    evalDerivsWithTable(logpsi_param_derivs, param_deriv_local_op, myLaplJastrow, myGradJastrow, nel, nmo, waveValueNow, Amplitude, coeff_to_up_det, coeff_to_dn_det,
                      up_tables, dn_tables, Basis_gradients, orbital_lapl_mat, packedList_up, N1, N2, NP1, NP2, index_to_elecs);
  }
#endif
}

void RotatedOrbitals::collectOptimizerDerivsWF(ParticleSystem& P,
                                        const TunableParamSet& optimizable_params,
                                        Vector<ValueType>& logpsi_param_derivs,
                                        const PreciseValue& waveValueNow,
                                        const std::vector<ValueType>& Amplitude,
                                        const std::vector<size_t>& coeff_to_up_det,
                                        const std::vector<size_t>& coeff_to_dn_det,
                                        const OrbitalValues& uniqueVals_up,
                                        const OrbitalValues& uniqueVals_dn,
                                        const OrbitalValueTable& slater_mat_up,
                                        const OrbitalValueTable& slater_mat_dn,
                                        const OrbitalValueTable& slater_inv_up,
                                        const OrbitalValueTable& slater_inv_dn,
                                        const std::vector<int>& packedList_up,
                                        const std::vector<std::vector<int>>& index_to_elecs)
{
#ifndef MC_COMPLEX
  bool need_rebuild(false);
  for (int k = 0; k < myParams.size(); ++k)
  {
    int kk = myParams.mirror_sign(k);
    if (kk < 0)
      continue;
    need_rebuild = true;
  }
  if (need_rebuild)
  {
    const size_t nmo = base_orbitals_->getOrbitalExtent();
    const size_t nel = P.last(0) - P.first(0);

    evalLogDerivsWithTable(logpsi_param_derivs, nel, nmo, waveValueNow, Amplitude, coeff_to_up_det, coeff_to_dn_det, uniqueVals_up, uniqueVals_dn, slater_mat_up,
                        slater_mat_dn, slater_inv_up, slater_inv_dn, packedList_up, index_to_elecs);
  }
#endif
}

void RotatedOrbitals::evalDerivsWithTable(Vector<ValueType>& logpsi_param_derivs,
                                    Vector<ValueType>& param_deriv_local_op,
                                    const ParticleSystem::ParticleSecondDeriv& myLaplJastrow,
                                    const ParticleSystem::ParticleDerivVec& myGradJastrow,
                                    const size_t nel,
                                    const size_t nmo,
                                    const ValueType& waveValueNow,
                                    const std::vector<WorkFloatType>& Amplitude,
                                    const std::vector<size_t>& coeff_to_up_det,
                                    const std::vector<size_t>& coeff_to_dn_det,
                                    const SpinDetTables& spin_up,
                                    const SpinDetTables& spin_dn,
                                    const OrbitalGradTable& Basis_gradients,
                                    const OrbitalValueTable& orbital_lapl_mat,
                                    const std::vector<int>& packedList_up,
                                    const size_t N1,
                                    const size_t N2,
                                    const size_t NP1,
                                    const size_t NP2,
                                    const std::vector<std::vector<int>>& index_to_elecs)
{
#ifndef MC_COMPLEX
  OrbitalValueTable OrbValueBlock;
  OrbitalValueTable JastrowWeighted;
  OrbitalValueTable Y1, Y2, Y3, Y4, Y5, Y6, Y7, Y11, Y23, Y24, Y25, Y26;
  OrbitalValueTable pK1, K1T, TPROJ1T, pK2, ainv_b_proj2, tbl_ainv_b_proj2, COEFF_PRODUCT, TPROJ2XA, K2T, TPROJ2T, SCALED_TERM_B, pK3, K3T, TPROJ3T, pK5, K5T, TPROJ5T;

  OrbValueBlock.resize(nel, nmo);

  JastrowWeighted.resize(nel, nmo);

  Y1.resize(nel, nel);
  Y2.resize(nel, nmo);
  Y3.resize(nel, nmo);
  Y4.resize(nel, nmo);

  pK1.resize(nmo, nel);
  K1T.resize(nmo, nmo);
  TPROJ1T.resize(nel, nmo);

  pK2.resize(nmo, nel);
  ainv_b_proj2.resize(nmo, nmo);
  tbl_ainv_b_proj2.resize(nel, nmo);
  COEFF_PRODUCT.resize(nmo, nmo);
  TPROJ2XA.resize(nel, nmo);
  K2T.resize(nmo, nmo);
  TPROJ2T.resize(nel, nmo);
  SCALED_TERM_B.resize(nel, nmo);

  pK3.resize(nmo, nel);
  K3T.resize(nmo, nmo);
  TPROJ3T.resize(nel, nmo);

  pK5.resize(nmo, nel);
  K5T.resize(nmo, nmo);
  TPROJ5T.resize(nel, nmo);

  const int param_span(active_rotation_pairs_.size());
  const int first_param_index(0);

  const size_t unique_up_count(spin_up.values.size());
  const size_t unique_dn_count(spin_dn.values.size());

  const WorkFloatType* restrict coeff_data_ptr = Amplitude.data();
  const size_t nc               = Amplitude.size();
  const size_t* restrict upC(coeff_to_up_det.data());
  const size_t* restrict dnC(coeff_to_dn_det.data());

  const int base_index1(N1);
  const int base_index2(N2);
  const int OtherSpinCount(NP2);

  WorkFloatType* T(OrbValueBlock.data());

  for (int i = 0; i < nel; i++)
    for (int j = 0; j < nmo; j++)
      JastrowWeighted(i, j) = orbital_lapl_mat(i, j) + 2 * dot(myGradJastrow[i + base_index1], Basis_gradients(i, j)) + myLaplJastrow[i + base_index1] * spin_up.slater(i, j);

  const WorkFloatType* restrict B(JastrowWeighted.data());
  const WorkFloatType* restrict A(spin_up.slater.data());
  const WorkFloatType* restrict Ainv(spin_up.slater_inv.data());
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nel, WorkFloatType(1.0), A, nmo, Ainv, nel, WorkFloatType(0.0), T, nmo);

  BLAS::mat_mat_mul('N', 'N', nel, nel, nel, WorkFloatType(1.0), B, nmo, Ainv, nel, WorkFloatType(0.0), Y1.data(), nel);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nel, WorkFloatType(1.0), T, nmo, Y1.data(), nel, WorkFloatType(0.0), Y2.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nel, WorkFloatType(1.0), B, nmo, Ainv, nel, WorkFloatType(0.0), Y3.data(), nmo);

  Y4 = Y3 - Y2;

  std::vector<WorkFloatType> Oi(unique_dn_count);

  for (int index = 0; index < unique_dn_count; index++)
    for (int iat = 0; iat < OtherSpinCount; iat++)
      Oi[index] += spin_dn.lapl_mat(index, iat) + 2 * dot(spin_dn.grad_mat(index, iat), myGradJastrow[base_index2 + iat]) +
          myLaplJastrow[base_index2 + iat] * spin_dn.values[index];

  WorkFloatType sum_dn_ratio(0.0), sum_oi_ratio(0.0), sum_update_ratio(0.0);
  for (size_t i = 0; i < nc; ++i)
  {
    const WorkFloatType c  = coeff_data_ptr[i];
    const size_t up   = upC[i];
    const size_t down = dnC[i];

    sum_dn_ratio += c * spin_dn.values[down] * (spin_up.values[up] / spin_up.values[0]);
    sum_oi_ratio += c * Oi[down] * (spin_up.values[up] / spin_up.values[0]);
  }

  std::fill(pK1.begin(), pK1.end(), 0.0);
  std::fill(pK2.begin(), pK2.end(), 0.0);
  std::fill(pK3.begin(), pK3.end(), 0.0);
  std::fill(pK5.begin(), pK5.end(), 0.0);

  const int* restrict pack_cursor = packedList_up.data();
  for (int index = 0, pack_offset = 0; index < unique_up_count; index++)
  {
    const int k = pack_cursor[pack_offset];

    if (k == 0)
    {
      pack_offset += 3 * k + 1;
    }

    else
    {
      const int p_block_rows = k;
      const int p_block_cols = nel;
      const int q_block_rows = nmo;
      const int q_block_cols = k;

      Y5.resize(nel, k);
      Y6.resize(k, k);

      std::fill(Y5.begin(), Y5.end(), 0.0);
      for (int i = 0; i < k; i++)
      {
        BLAS::copy(nel, T + pack_cursor[pack_offset + 1 + k + i], nmo, Y5.data() + i, k);
      }

      std::fill(Y6.begin(), Y6.end(), 0.0);
      for (int i = 0; i < k; i++)
      {
        BLAS::copy(k, Y5.data() + (pack_cursor[pack_offset + 1 + i]) * k, 1, (Y6.data() + i * k), 1);
      }


      Vector<ValueType> WS;
      Vector<IndexInteger> Piv;
      WS.resize(k);
      Piv.resize(k);
      std::complex<WorkFloatType> log_slater_value = 0.0;
      InvertAndLogDet(Y6.data(), k, k, WS.data(), Piv.data(), log_slater_value);

      Y11.resize(nel, k);
      Y23.resize(k, k);
      Y24.resize(k, k);
      Y25.resize(k, k);
      Y26.resize(k, nel);

      std::fill(Y11.begin(), Y11.end(), 0.0);
      for (int i = 0; i < k; i++)
      {
        BLAS::copy(nel, Y4.data() + (pack_cursor[pack_offset + 1 + k + i]), nmo, Y11.data() + i, k);
      }

      std::fill(Y23.begin(), Y23.end(), 0.0);
      for (int i = 0; i < k; i++)
      {
        BLAS::copy(k, Y11.data() + (pack_cursor[pack_offset + 1 + i]) * k, 1, (Y23.data() + i * k), 1);
      }

      BLAS::mat_mat_mul('N', 'N', k, k, k, WorkFloatType(1.0), Y23.data(), k, Y6.data(), k, WorkFloatType(0.0), Y24.data(), k);
      BLAS::mat_mat_mul('N', 'N', k, k, k, WorkFloatType(1.0), Y6.data(), k, Y24.data(), k, WorkFloatType(0.0), Y25.data(), k);


      Y26.resize(k, nel);

      std::fill(Y26.begin(), Y26.end(), 0.0);
      for (int i = 0; i < k; i++)
      {
        BLAS::copy(k, Y25.data() + i, k, Y26.data() + (pack_cursor[pack_offset + 1 + i]), nel);
      }


      Y7.resize(k, nel);

      std::fill(Y7.begin(), Y7.end(), 0.0);
      for (int i = 0; i < k; i++)
      {
        BLAS::copy(k, Y6.data() + i, k, Y7.data() + (pack_cursor[pack_offset + 1 + i]), nel);
      }

      WorkFloatType diag_trace_sum = 0.0;
      for (int i = 0; i < k; i++)
      {
        diag_trace_sum += Y24(i, i);
      }

      for (int p = 0; p < index_to_elecs[index].size(); p++)
      {
        const int elec_idx(index_to_elecs[index][p]);
        const WorkFloatType c  = coeff_data_ptr[elec_idx];
        const size_t up   = upC[elec_idx];
        const size_t down = dnC[elec_idx];

        const WorkFloatType update_weight1(c * spin_dn.values[down] * spin_up.values[up] / spin_up.values[0] * diag_trace_sum);
        const WorkFloatType update_weight2(c * spin_dn.values[down] * spin_up.values[up] / spin_up.values[0]);
        const WorkFloatType update_weight3(c * Oi[down] * spin_up.values[up] / spin_up.values[0]);

        sum_update_ratio += update_weight1;

        for (int i = 0; i < k; i++)
        {
          BLAS::add_scaled(nel, update_weight1, Y7.data() + i * nel, 1, pK1.data() + (pack_cursor[pack_offset + 1 + k + i]) * nel, 1);
          BLAS::add_scaled(nel, update_weight2, Y7.data() + i * nel, 1, pK2.data() + (pack_cursor[pack_offset + 1 + k + i]) * nel, 1);
          BLAS::add_scaled(nel, update_weight3, Y7.data() + i * nel, 1, pK3.data() + (pack_cursor[pack_offset + 1 + k + i]) * nel, 1);
          BLAS::add_scaled(nel, update_weight2, Y26.data() + i * nel, 1, pK5.data() + (pack_cursor[pack_offset + 1 + k + i]) * nel, 1);
        }
      }
      pack_offset += 3 * k + 1;
    }
  }


  BLAS::mat_mat_mul('N', 'N', nmo, nmo, nel, 1.0 / sum_dn_ratio, T, nmo, pK1.data(), nel, WorkFloatType(0.0), K1T.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nmo, WorkFloatType(1.0), K1T.data(), nmo, T, nmo, WorkFloatType(0.0), TPROJ1T.data(), nmo);

  BLAS::mat_mat_mul('N', 'N', nmo, nmo, nel, 1.0 / sum_dn_ratio, Y3.data(), nmo, pK2.data(), nel, WorkFloatType(0.0), ainv_b_proj2.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nmo, WorkFloatType(1.0), ainv_b_proj2.data(), nmo, T, nmo, WorkFloatType(0.0), tbl_ainv_b_proj2.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nmo, nel, 1.0 / sum_dn_ratio, Y2.data(), nmo, pK2.data(), nel, WorkFloatType(0.0), COEFF_PRODUCT.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nmo, WorkFloatType(1.0), COEFF_PRODUCT.data(), nmo, T, nmo, WorkFloatType(0.0), TPROJ2XA.data(), nmo);

  BLAS::mat_mat_mul('N', 'N', nmo, nmo, nel, sum_oi_ratio / (sum_dn_ratio * sum_dn_ratio), T, nmo, pK2.data(), nel, WorkFloatType(0.0), K2T.data(),
             nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nmo, WorkFloatType(1.0), K2T.data(), nmo, T, nmo, WorkFloatType(0.0), TPROJ2T.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nmo, sum_dn_ratio / sum_oi_ratio, K2T.data(), nmo, Y4.data(), nmo, WorkFloatType(0.0), SCALED_TERM_B.data(),
             nmo);

  BLAS::mat_mat_mul('N', 'N', nmo, nmo, nel, 1.0 / sum_dn_ratio, T, nmo, pK3.data(), nel, WorkFloatType(0.0), K3T.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nmo, WorkFloatType(1.0), K3T.data(), nmo, T, nmo, WorkFloatType(0.0), TPROJ3T.data(), nmo);

  BLAS::mat_mat_mul('N', 'N', nmo, nmo, nel, 1.0 / sum_dn_ratio, T, nmo, pK5.data(), nel, WorkFloatType(0.0), K5T.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nmo, WorkFloatType(1.0), K5T.data(), nmo, T, nmo, WorkFloatType(0.0), TPROJ5T.data(), nmo);


  for (int mu = 0, k = first_param_index; k < (first_param_index + param_span); k++, mu++)
  {
    int kk = myParams.mirror_sign(k);
    if (kk >= 0)
    {
      const int i(active_rotation_pairs_[mu].first), j(active_rotation_pairs_[mu].second);
      if (i <= nel - 1 && j > nel - 1)
      {
        param_deriv_local_op[kk] +=
            ValueType(-0.5 * Y4(i, j) -
                      0.5 *
                          (-K5T(i, j) + K5T(j, i) + TPROJ5T(i, j) + ainv_b_proj2(i, j) - ainv_b_proj2(j, i) - tbl_ainv_b_proj2(i, j) - COEFF_PRODUCT(i, j) +
                           COEFF_PRODUCT(j, i) + TPROJ2XA(i, j) - SCALED_TERM_B(i, j) + K1T(i, j) - K1T(j, i) - TPROJ1T(i, j) -
                           sum_update_ratio / sum_oi_ratio * K2T(i, j) + sum_update_ratio / sum_oi_ratio * K2T(j, i) + sum_update_ratio / sum_oi_ratio * TPROJ2T(i, j) +
                           K3T(i, j) - K3T(j, i) - TPROJ3T(i, j) - K2T(i, j) + K2T(j, i) + TPROJ2T(i, j)));
      }
      else if (i <= nel - 1 && j <= nel - 1)
      {
        param_deriv_local_op[kk] += ValueType(
            -0.5 * (Y4(i, j) - Y4(j, i)) -
            0.5 *
                (-K5T(i, j) + K5T(j, i) + TPROJ5T(i, j) - TPROJ5T(j, i) + ainv_b_proj2(i, j) - ainv_b_proj2(j, i) - tbl_ainv_b_proj2(i, j) +
                 tbl_ainv_b_proj2(j, i) - COEFF_PRODUCT(i, j) + COEFF_PRODUCT(j, i) + TPROJ2XA(i, j) - TPROJ2XA(j, i) - SCALED_TERM_B(i, j) + SCALED_TERM_B(j, i) +
                 K1T(i, j) - K1T(j, i) - TPROJ1T(i, j) + TPROJ1T(j, i) - sum_update_ratio / sum_oi_ratio * K2T(i, j) +
                 sum_update_ratio / sum_oi_ratio * K2T(j, i) + sum_update_ratio / sum_oi_ratio * TPROJ2T(i, j) - sum_update_ratio / sum_oi_ratio * TPROJ2T(j, i) + K3T(i, j) -
                 K3T(j, i) - TPROJ3T(i, j) + TPROJ3T(j, i) - K2T(i, j) + K2T(j, i) + TPROJ2T(i, j) - TPROJ2T(j, i)));
      }
      else
      {
        param_deriv_local_op[kk] += ValueType(-0.5 *
                                      (-K5T(i, j) + K5T(j, i) + ainv_b_proj2(i, j) - ainv_b_proj2(j, i) - COEFF_PRODUCT(i, j) + COEFF_PRODUCT(j, i)

                                       + K1T(i, j) - K1T(j, i) - sum_update_ratio / sum_oi_ratio * K2T(i, j) +
                                       sum_update_ratio / sum_oi_ratio * K2T(j, i) + K3T(i, j) - K3T(j, i) - K2T(i, j) + K2T(j, i)));
      }
    }
  }
#endif
}

void RotatedOrbitals::evalLogDerivsWithTable(Vector<ValueType>& logpsi_param_derivs,
                                      const size_t nel,
                                      const size_t nmo,
                                      const ValueType& waveValueNow,
                                      const std::vector<WorkFloatType>& Amplitude,
                                      const std::vector<size_t>& coeff_to_up_det,
                                      const std::vector<size_t>& coeff_to_dn_det,
                                      const OrbitalValues& uniqueVals_up,
                                      const OrbitalValues& uniqueVals_dn,
                                      const OrbitalValueTable& slater_mat_up,
                                      const OrbitalValueTable& slater_mat_dn,
                                      const OrbitalValueTable& slater_inv_up,
                                      const OrbitalValueTable& slater_inv_dn,
                                      const std::vector<int>& packedList_up,
                                      const std::vector<std::vector<int>>& index_to_elecs)
{
#ifndef MC_COMPLEX
  OrbitalValueTable OrbValueBlock;
  OrbitalValueTable Y5, Y6, Y7;
  OrbitalValueTable pK4, K4T, TPROJ4T;

  OrbValueBlock.resize(nel, nmo);

  JastrowWeighted.resize(nel, nmo);

  pK4.resize(nmo, nel);
  K4T.resize(nmo, nmo);
  TPROJ4T.resize(nel, nmo);

  const int param_span(active_rotation_pairs_.size());
  const int first_param_index(0);

  const size_t unique_up_count(uniqueVals_up.size());
  const size_t unique_dn_count(uniqueVals_dn.size());

  const WorkFloatType* restrict coeff_data_ptr = Amplitude.data();
  const size_t nc               = Amplitude.size();
  const size_t* restrict upC(coeff_to_up_det.data());
  const size_t* restrict dnC(coeff_to_dn_det.data());

  WorkFloatType* T(OrbValueBlock.data());

  const WorkFloatType* restrict A(slater_mat_up.data());
  const WorkFloatType* restrict Ainv(slater_inv_up.data());
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nel, WorkFloatType(1.0), A, nmo, Ainv, nel, WorkFloatType(0.0), T, nmo);

  WorkFloatType sum_dn_ratio(0.0), sum_oi_ratio(0.0), sum_update_ratio(0.0);
  for (size_t i = 0; i < nc; ++i)
  {
    const WorkFloatType c  = coeff_data_ptr[i];
    const size_t up   = upC[i];
    const size_t down = dnC[i];

    sum_dn_ratio += c * uniqueVals_dn[down] * (uniqueVals_up[up] / uniqueVals_up[0]);
  }

  std::fill(pK4.begin(), pK4.end(), 0.0);

  const int* restrict pack_cursor = packedList_up.data();
  for (int index = 0, pack_offset = 0; index < unique_up_count; index++)
  {
    const int k = pack_cursor[pack_offset];

    if (k == 0)
    {
      pack_offset += 3 * k + 1;
    }

    else
    {
      const int p_block_rows = k;
      const int p_block_cols = nel;
      const int q_block_rows = nmo;
      const int q_block_cols = k;

      Y5.resize(nel, k);
      Y6.resize(k, k);

      std::fill(Y5.begin(), Y5.end(), 0.0);
      for (int i = 0; i < k; i++)
      {
        BLAS::copy(nel, T + pack_cursor[pack_offset + 1 + k + i], nmo, Y5.data() + i, k);
      }

      std::fill(Y6.begin(), Y6.end(), 0.0);
      for (int i = 0; i < k; i++)
      {
        BLAS::copy(k, Y5.data() + (pack_cursor[pack_offset + 1 + i]) * k, 1, (Y6.data() + i * k), 1);
      }

      Vector<ValueType> WS;
      Vector<IndexInteger> Piv;
      WS.resize(k);
      Piv.resize(k);
      std::complex<WorkFloatType> log_slater_value = 0.0;
      InvertAndLogDet(Y6.data(), k, k, WS.data(), Piv.data(), log_slater_value);

      Y7.resize(k, nel);

      std::fill(Y7.begin(), Y7.end(), 0.0);
      for (int i = 0; i < k; i++)
      {
        BLAS::copy(k, Y6.data() + i, k, Y7.data() + (pack_cursor[pack_offset + 1 + i]), nel);
      }

      for (int p = 0; p < index_to_elecs[index].size(); p++)
      {
        const int elec_idx(index_to_elecs[index][p]);
        const WorkFloatType c  = coeff_data_ptr[elec_idx];
        const size_t up   = upC[elec_idx];
        const size_t down = dnC[elec_idx];

        const WorkFloatType update_weight4(c * uniqueVals_dn[down] * uniqueVals_up[up] * (1 / waveValueNow));

        for (int i = 0; i < k; i++)
        {
          BLAS::add_scaled(nel, update_weight4, Y7.data() + i * nel, 1, pK4.data() + (pack_cursor[pack_offset + 1 + k + i]) * nel, 1);
        }
      }
      pack_offset += 3 * k + 1;
    }
  }

  BLAS::mat_mat_mul('N', 'N', nmo, nmo, nel, WorkFloatType(1.0), T, nmo, pK4.data(), nel, WorkFloatType(0.0), K4T.data(), nmo);
  BLAS::mat_mat_mul('N', 'N', nmo, nel, nmo, WorkFloatType(1.0), K4T.data(), nmo, T, nmo, WorkFloatType(0.0), TPROJ4T.data(), nmo);

  for (int mu = 0, k = first_param_index; k < (first_param_index + param_span); k++, mu++)
  {
    int kk = myParams.mirror_sign(k);
    if (kk >= 0)
    {
      const int i(active_rotation_pairs_[mu].first), j(active_rotation_pairs_[mu].second);
      if (i <= nel - 1 && j > nel - 1)
      {
        logpsi_param_derivs[kk] += ValueType(uniqueVals_up[0] * (OrbValueBlock(i, j)) * sum_dn_ratio * (1 / waveValueNow) +
                                 (K4T(i, j) - K4T(j, i) - TPROJ4T(i, j)));
      }
      else if (i <= nel - 1 && j <= nel - 1)
      {
        logpsi_param_derivs[kk] += ValueType(uniqueVals_up[0] * (OrbValueBlock(i, j) - OrbValueBlock(j, i)) * sum_dn_ratio * (1 / waveValueNow) +
                                 (K4T(i, j) - TPROJ4T(i, j) - K4T(j, i) + TPROJ4T(j, i)));
      }
      else
      {
        logpsi_param_derivs[kk] += ValueType((K4T(i, j) - K4T(j, i)));
      }
    }
  }
#endif
}

}
