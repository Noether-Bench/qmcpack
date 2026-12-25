
#include "ThreeBodyJastrowSoA.h"
#include "SpatialSets/ProbeParticleSet.h"
#include "type_traits/CoerceToReal.h"
#include <algorithm>
#include <iomanip>
#include <limits>
#include <sstream>

namespace simlib
{

template<class FT>
ThreeBodyJastrowSoA<FT>::ThreeBodyJastrowSoA(const std::string& obj_name, const ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_set)
    : PsiPart(obj_name),
      elec_elec_table_ID_(electron_particle_set.attachDistTable(electron_particle_set, DistTableMode::HOST_TEMP_DATA | DistTableMode::VP_FULL_TABLE_HOST)),
      elec_ion_table_ID_(electron_particle_set.attachDistTable(ion_pset_ptr, DistTableMode::FULL_TABLE_ALWAYS | DistTableMode::VP_FULL_TABLE_HOST)),
      IonSet(ion_pset_ptr)
{
  if (estimator_name_.empty())
    throw std::runtime_error("ThreeBodyJastrowSoA object name cannot be empty!");
  init(electron_particle_set);
}

template<class FT>
std::unique_ptr<PsiPart> ThreeBodyJastrowSoA<FT>::makeReplica(ParticleSystem& electron_particle_set) const
{
  auto clonedPairJastrow = std::make_unique<ThreeBodyJastrowSoA<FT>>(estimator_name_, IonSet, electron_particle_set);
  std::map<const FT*, FT*> functorCloneMap;
  for (int iG = 0; iG < numIonGroups; iG++)
    for (int eG1 = 0; eG1 < numElecGroups; eG1++)
      for (int eG2 = 0; eG2 < numElecGroups; eG2++)
      {
        if (F(iG, eG1, eG2) == nullptr)
          continue;
        auto fit = functorCloneMap.find(F(iG, eG1, eG2));
        if (fit == functorCloneMap.end())
        {
          auto fc                = std::make_unique<FT>(*F(iG, eG1, eG2));
          functorCloneMap[F(iG, eG1, eG2)] = fc.get();
          clonedPairJastrow->addProfile(iG, eG1, eG2, std::move(fc));
        }
      }
  clonedPairJastrow->myParams.clear();
  clonedPairJastrow->myParams.mergeFrom(myParams);
  clonedPairJastrow->buildFunctorSlotMap();
  return clonedPairJastrow;
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::buildFunctorSlotMap()
{
  DistinctFunctors.clear();
  std::map<FT*, int> functor_to_slot;
  for (auto& functorEntry : TripletFunctorMap)
  {
    functor_to_slot[functorEntry.second.get()] = static_cast<int>(DistinctFunctors.size());
    DistinctFunctors.push_back(functorEntry.second.get());
  }

  FunctorIndex.resize(numIonGroups, numElecGroups, numElecGroups);
  FunctorIndex = -1;
  if (myParams.size())
  {
    for (int ig = 0; ig < numIonGroups; ig++)
      for (int jg = 0; jg < numElecGroups; jg++)
        for (int kg = 0; kg < numElecGroups; kg++)
        {
          FT* triplet_ptr = F(ig, jg, kg);
          if (triplet_ptr == nullptr || !triplet_ptr->hasTunableParams())
            continue;
          FunctorIndex(ig, jg, kg) = functor_to_slot[triplet_ptr];
        }
  }
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::init(ParticleSystem& p)
{
  NumElec        = p.particleCount();
  Electron_count_padded = paddedElemCount<scalarT>(NumElec);
  IonTotal         = IonSet.particleCount();
  numIonGroups      = IonSet.speciesRegistry().particleCount();
  numElecGroups      = p.species_total();

  Uat.resize(NumElec);
  perElecGrad.resize(NumElec);
  lapU.resize(NumElec);

  oldPartnerU.resize(NumElec);
  oldPartnerGrad.resize(NumElec);
  oldPartnerLap.resize(NumElec);
  newPartnerU.resize(NumElec);
  newPartnerGrad.resize(NumElec);
  newPartnerLap.resize(NumElec);

  F.resize(numIonGroups, numElecGroups, numElecGroups);
  F = nullptr;
  elecs_in_cutoff.resize(numElecGroups, IonTotal);
  elecs_in_cutoff_dist.resize(numElecGroups, IonTotal);
  elecs_in_cutoff_disp.resize(numElecGroups, IonTotal);
  near_ion_list_old.resize(IonTotal);
  nearby_ions_new.resize(IonTotal);
  probe_nearby_ions.resize(IonTotal);
  Ion_radius_limit.resize(IonTotal, 0.0);

  ScratchLen = NumElec;
  mVDL.resize(ScratchLen);
  Packed_separation_jk.resize(ScratchLen);
  Dist_mover_ion_Packed.resize(ScratchLen);
  Dist_partner_ion_Packed.resize(ScratchLen);
  Packed_offset_jk.resize(ScratchLen);
  Disp_mover_ion_Packed.resize(ScratchLen);
  Disp_partner_ion_Packed.resize(ScratchLen);
  Elec_index_k.resize(ScratchLen);
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::addProfile(int ionGroup, int elecGroupFirst, int elecGroupSecond, std::unique_ptr<FT> j)
{
  if (elecGroupFirst == elecGroupSecond)
  {
    if (elecGroupFirst == 0)
      for (int eG1 = 0; eG1 < numElecGroups; eG1++)
        for (int eG2 = 0; eG2 < numElecGroups; eG2++)
        {
          if (F(ionGroup, eG1, eG2) == 0)
            F(ionGroup, eG1, eG2) = j.get();
        }
  }
  else
  {
    F(ionGroup, elecGroupFirst, elecGroupSecond) = j.get();
    F(ionGroup, elecGroupSecond, elecGroupFirst) = j.get();
  }
  if (j)
  {
    WorkFloatType cut_radius = j->getIonCutoffRadius();
    for (int i = 0; i < IonTotal; i++)
      if (IonSet.SpeciesIndex[i] == ionGroup)
        Ion_radius_limit[i] = cut_radius;
  }
  else
  {
    RUN_ABORT("ThreeBodyJastrowSoA::addProfile  Correlator function pointer is NULL");
  }
  std::stringstream attribute_name;
  attribute_name << ionGroup << "_" << elecGroupFirst << "_" << elecGroupSecond;
  TripletFunctorMap.emplace(attribute_name.str(), std::move(j));
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::syncVariableIndices(const TunableParamSet& active)
{
  myParams.clear();

  for (auto& functorEntry : TripletFunctorMap)
  {
    functorEntry.second->syncVariableIndices(active);
    myParams.mergeFrom(functorEntry.second->getTunableParams());
  }

  myParams.resolveSlot(active);
  buildFunctorSlotMap();
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::verify_coverage()
{
  bool all_covered = true;
  for (int i = 0; i < numIonGroups; ++i)
  {
    int filledCount = 0;
    bool partial;
    for (int e1 = 0; e1 < numElecGroups; ++e1)
      for (int e2 = 0; e2 < numElecGroups; ++e2)
        if (F(i, e1, e2) != 0)
          filledCount++;
    partial = filledCount > 0 && filledCount < numElecGroups * numElecGroups;
    if (partial)
      run_log() << "J3 eeI is missing correlation for ion " << i << std::endl;
    all_covered = all_covered && !partial;
  }
  if (!all_covered)
  {
    RUN_ABORT("ThreeBodyJastrowSoA::verify_coverage  J3 eeI is missing correlation terms\n  see preceding messages "
              "for details");
  }
  for (int i = 0; i < IonTotal; ++i)
  {
    FT* f = F(IonSet.SpeciesIndex[i], 0, 0);
    if (f != 0)
      Ion_radius_limit[i] = f->getIonCutoffRadius();
  }
  bool all_cutoffs_agree = true;
  for (int i = 0; i < numIonGroups; ++i)
  {
    if (F(i, 0, 0) != 0)
    {
      bool cutoff_agrees = true;
      WorkFloatType cut_radius    = F(i, 0, 0)->getIonCutoffRadius();
      for (int e1 = 0; e1 < numElecGroups; ++e1)
        for (int e2 = 0; e2 < numElecGroups; ++e2)
          cutoff_agrees = cutoff_agrees && F(i, e1, e2)->getIonCutoffRadius() == cut_radius;
      if (!cutoff_agrees)
        run_log() << "eeI functors for ion species " << i << " have different radii" << std::endl;
      all_cutoffs_agree = all_cutoffs_agree && cutoff_agrees;
    }
  }
  if (!all_cutoffs_agree)
  {
    RUN_ABORT("ThreeBodyJastrowSoA::check_radii  J3 eeI are inconsistent for some ion species\n  see preceding messages "
              "for details");
  }
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::collect_cutoff_lists(const ParticleSystem& P)
{
  const auto& elec_ion_dists  = P.getCrossDistTable(elec_ion_table_ID_).getSeparations();
  const auto& elec_ion_disps = P.getCrossDistTable(elec_ion_table_ID_).getShifts();

  for (int iat = 0; iat < IonTotal; ++iat)
    for (int jg = 0; jg < numElecGroups; ++jg)
    {
      elecs_in_cutoff(jg, iat).clear();
      elecs_in_cutoff_dist(jg, iat).clear();
      elecs_in_cutoff_disp(jg, iat).clear();
    }

  for (int jg = 0; jg < numElecGroups; ++jg)
    for (int jel = P.first(jg); jel < P.last(jg); jel++)
      for (int iat = 0; iat < IonTotal; ++iat)
        if (elec_ion_dists[jel][iat] < Ion_radius_limit[iat])
        {
          elecs_in_cutoff(jg, iat).push_back(jel);
          elecs_in_cutoff_dist(jg, iat).push_back(elec_ion_dists[jel][iat]);
          elecs_in_cutoff_disp(jg, iat).push_back(elec_ion_disps[jel][iat]);
        }
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::computeHessian(ParticleSystem& P, SecondDerivVector& hessians_out)
{
  constexpr scalarT cnil(0);
  constexpr scalarT cunit(1);

  const auto& elec_ion_table = P.getCrossDistTable(elec_ion_table_ID_);
  const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);
  SeparationTable::SeparationRow elec_dist_row(NumElec);
  SeparationTable::ShiftRow elec_disp_row(NumElec);

  FixedVector<scalarT, 3> tripletGrad;
  FullTensor<scalarT, 3> tripletHess;
  FullTensor<scalarT, CORE_DIM> unit_tensor;
  hessians_out = cnil;
  unit_tensor.setDiagonal(cunit);
  log_amplitude_ = cnil;

  collect_cutoff_lists(P);

  for (int jg = 0; jg < numElecGroups; ++jg)
    for (int jel = P.first(jg); jel < P.last(jg); ++jel)
    {
      if (jel == 0)
        continue;
      const auto& elec_ion_dist_row  = elec_ion_table.distanceRowAt(jel);
      const auto& elec_ion_disp_row = elec_ion_table.getShiftRow(jel);
      bool row_loaded       = false;
      for (int iat = 0; iat < IonTotal; ++iat)
      {
        const scalarT mover_ion_r_rev = elec_ion_dist_row[iat];
        if (mover_ion_r_rev >= Ion_radius_limit[iat])
          continue;
        if (!row_loaded)
        {
          elec_elec_table.fillSepRow(P, jel, elec_dist_row, elec_disp_row, 0, jel);
          row_loaded = true;
        }
        const int ig        = IonSet.SpeciesIndex[iat];
        const spatialT mover_ion_disp_rev  = elec_ion_disp_row[iat];
        const scalarT mover_ion_rinv_rev = cunit / mover_ion_r_rev;

        for (int kg = 0; kg < numElecGroups; ++kg)
          for (int kind = 0; kind < elecs_in_cutoff(kg, iat).size(); kind++)
          {
            const int kel = elecs_in_cutoff(kg, iat)[kind];
            if (kel < jel)
            {
              const scalarT partner_ion_r_rev     = elecs_in_cutoff_dist(kg, iat)[kind];
              const spatialT partner_ion_disp_rev  = elecs_in_cutoff_disp(kg, iat)[kind];
              const scalarT partner_ion_rinv_rev = cunit / partner_ion_r_rev;

              const scalarT pair_r     = elec_dist_row[kel];
              const spatialT pair_disp  = elec_disp_row[kel];
              const scalarT pair_rinv = cunit / pair_r;

              const FT& tripletFunctor(*F(ig, jg, kg));
              log_amplitude_ -= tripletFunctor.tally_walker_energies(pair_r, mover_ion_r_rev, partner_ion_r_rev, tripletGrad, tripletHess);
              tripletGrad[0] *= pair_rinv;
              tripletGrad[1] *= mover_ion_rinv_rev;
              tripletGrad[2] *= partner_ion_rinv_rev;

              auto pair_hess = pair_rinv * pair_rinv * dyadicProduct(pair_disp, pair_disp) * (tripletHess(0, 0) - tripletGrad[0]) +
                  unit_tensor * tripletGrad[0];
              auto mover_ion_hess = mover_ion_rinv_rev * mover_ion_rinv_rev * dyadicProduct(mover_ion_disp_rev, mover_ion_disp_rev) * (tripletHess(1, 1) - tripletGrad[1]) +
                  unit_tensor * tripletGrad[1];
              auto partner_ion_hess = partner_ion_rinv_rev * partner_ion_rinv_rev * dyadicProduct(partner_ion_disp_rev, partner_ion_disp_rev) * (tripletHess(2, 2) - tripletGrad[2]) +
                  unit_tensor * tripletGrad[2];

              hessians_out[jel] -= pair_hess + mover_ion_hess +
                  pair_rinv * mover_ion_rinv_rev * tripletHess(0, 1) *
                      (dyadicProduct(pair_disp, mover_ion_disp_rev) + dyadicProduct(mover_ion_disp_rev, pair_disp));
              hessians_out[kel] -= pair_hess + partner_ion_hess -
                  pair_rinv * partner_ion_rinv_rev * tripletHess(0, 2) *
                      (dyadicProduct(pair_disp, partner_ion_disp_rev) + dyadicProduct(partner_ion_disp_rev, pair_disp));
            }
          }
      }
    }
}

template<class FT>
typename ThreeBodyJastrowSoA<FT>::WaveAmplitude ThreeBodyJastrowSoA<FT>::ratio(ParticleSystem& P, int iat)
{
  ScopeMode = SINGLE_MOVE_RATIO;

  const auto& elec_ion_table = P.getCrossDistTable(elec_ion_table_ID_);
  const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);
  proposed_u_total = computeLogTerm(P, iat, P.SpeciesIndex[iat], elec_ion_table.getTempSeparations(), elec_elec_table.getTempSeparations(), nearby_ions_new);
  MoveDeltaU = Uat[iat] - proposed_u_total;
  return std::exp(static_cast<WaveAmplitude>(MoveDeltaU));
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values)
{
  assert(VP.particleCount() == ratio_values.size());
  for (int k = 0; k < ratio_values.size(); ++k)
    ratio_values[k] = std::exp(Uat[VP.refParticleIndex] -
                         computeLogTerm(VP.getBasePS(), VP.refParticleIndex, VP.getBasePS().SpeciesIndex[VP.refParticleIndex],
                                  VP.getCrossDistTable(elec_ion_table_ID_).distanceRowAt(k),
                                  VP.getCrossDistTable(elec_elec_table_ID_).distanceRowAt(k), probe_nearby_ions));
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values)
{
  const auto& elec_ion_table = P.getCrossDistTable(elec_ion_table_ID_);
  const auto& elec_ion_dists = elec_ion_table.getSeparations();
  const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);

  for (int jg = 0; jg < numElecGroups; ++jg)
  {
    const scalarT groupUSum = computeLogTerm(P, -1, jg, elec_ion_table.getTempSeparations(), elec_elec_table.getTempSeparations(), nearby_ions_new);

    for (int j = P.first(jg); j < P.last(jg); ++j)
    {
      scalarT selfTerm(0);
      for (int iat = 0; iat < IonTotal; ++iat)
      {
        const scalarT& mover_ion_r_rev = elec_ion_table.getTempSeparations()[iat];
        const scalarT& partner_ion_r_rev = elec_ion_dists[j][iat];
        if (mover_ion_r_rev < Ion_radius_limit[iat] && partner_ion_r_rev < Ion_radius_limit[iat])
        {
          const int ig = IonSet.SpeciesIndex[iat];
          selfTerm += F(ig, jg, jg)->tally_walker_energies(elec_elec_table.getTempSeparations()[j], mover_ion_r_rev, partner_ion_r_rev);
        }
      }
      ratio_values[j] = std::exp(Uat[j] + selfTerm - groupUSum);
    }
  }
}

template<class FT>
typename ThreeBodyJastrowSoA<FT>::WaveAmplitude ThreeBodyJastrowSoA<FT>::ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient)
{
  ScopeMode = SINGLE_MOVE_PARTIAL;

  const auto& elec_ion_table = P.getCrossDistTable(elec_ion_table_ID_);
  const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);
  computeDerivs(P, iat, elec_ion_table.getTempSeparations(), elec_ion_table.getTempShifts(), elec_elec_table.getTempSeparations(),
            elec_elec_table.getTempShifts(), proposed_u_total, proposed_grad_total, cur_lap_u, newPartnerU, newPartnerGrad, newPartnerLap, nearby_ions_new);
  MoveDeltaU = Uat[iat] - proposed_u_total;
  single_move_gradient += proposed_grad_total;
  return std::exp(static_cast<WaveAmplitude>(MoveDeltaU));
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::commitMove(ParticleSystem& P, int iat, bool allow_delayed_update)
{
  const auto& elec_ion_table = P.getCrossDistTable(elec_ion_table_ID_);
  const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);
  computeDerivs(P, iat, elec_ion_table.distanceRowAt(iat), elec_ion_table.getShiftRow(iat), elec_elec_table.getOldSeparations(), elec_elec_table.getOldShifts(),
            Uat[iat], temp_grad_u, lapU[iat], oldPartnerU, oldPartnerGrad, oldPartnerLap, near_ion_list_old);
  if (ScopeMode == SINGLE_MOVE_RATIO)
  {
    computeDerivs(P, iat, elec_ion_table.getTempSeparations(), elec_ion_table.getTempShifts(), elec_elec_table.getTempSeparations(),
              elec_elec_table.getTempShifts(), proposed_u_total, proposed_grad_total, cur_lap_u, newPartnerU, newPartnerGrad, newPartnerLap, nearby_ions_new);
  }

#pragma omp simd
  for (int jel = 0; jel < NumElec; jel++)
  {
    Uat[jel] += newPartnerU[jel] - oldPartnerU[jel];
    lapU[jel] += newPartnerLap[jel] - oldPartnerLap[jel];
  }
  for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
  {
    scalarT* restrict save_grad_dim      = perElecGrad.data(cart_axis);
    const scalarT* restrict new_grad_dim = newPartnerGrad.data(cart_axis);
    const scalarT* restrict old_grad_dim = oldPartnerGrad.data(cart_axis);
#pragma omp simd aligned(save_grad_dim, new_grad_dim, old_grad_dim : MC_SIMD_ALIGNMENT)
    for (int jel = 0; jel < NumElec; jel++)
      save_grad_dim[jel] += new_grad_dim[jel] - old_grad_dim[jel];
  }

  log_amplitude_ += Uat[iat] - proposed_u_total;
  Uat[iat]   = proposed_u_total;
  perElecGrad(iat)  = proposed_grad_total;
  lapU[iat] = cur_lap_u;

  const int ig = P.SpeciesIndex[iat];
  for (int nearby_slot = 0; nearby_slot < near_ion_list_old.size(); nearby_slot++)
  {
    int jat         = near_ion_list_old[nearby_slot];
    auto iter       = std::find(elecs_in_cutoff(ig, jat).begin(), elecs_in_cutoff(ig, jat).end(), iat);
    auto cut_dist_iter  = elecs_in_cutoff_dist(ig, jat).begin() + std::distance(elecs_in_cutoff(ig, jat).begin(), iter);
    auto cut_disp_iter = elecs_in_cutoff_disp(ig, jat).begin() + std::distance(elecs_in_cutoff(ig, jat).begin(), iter);
    if (iter == elecs_in_cutoff(ig, jat).end())
    {
      std::ostringstream msg;
      msg << "Report bug! Updating electron iat = " << iat << " near ion " << jat
          << " distance = " << std::setprecision(std::numeric_limits<float>::digits10 + 1)
          << elec_ion_table.distanceRowAt(iat)[jat] << ". Failed to find it in elecs_in_cutoff!" << std::endl;
      throw std::runtime_error(msg.str());
    }
#ifndef NDEBUG
    else if (std::abs(elec_ion_table.distanceRowAt(iat)[jat] - *cut_dist_iter) >= 10 * std::numeric_limits<float>::epsilon())
    {
      std::ostringstream msg;
      msg << "Report bug! Inconsistent electron iat = " << iat << " near ion " << jat << " pair_separation "
          << std::setprecision(std::numeric_limits<float>::digits10 + 1) << elec_ion_table.distanceRowAt(iat)[jat]
          << " stored value = " << *cut_dist_iter
          << ". eI distance stored value elecs_in_cutoff_dist does not match distance table!" << std::endl;
      throw std::runtime_error(msg.str());
    }
#endif

    if (elec_ion_table.getTempSeparations()[jat] < Ion_radius_limit[jat])
    {
      *cut_dist_iter                                                      = elec_ion_table.getTempSeparations()[jat];
      *cut_disp_iter                                                     = elec_ion_table.getTempShifts()[jat];
      *std::find(nearby_ions_new.begin(), nearby_ions_new.end(), jat) = -1;
    }
    else
    {
      *iter = elecs_in_cutoff(ig, jat).back();
      elecs_in_cutoff(ig, jat).pop_back();
      *cut_dist_iter = elecs_in_cutoff_dist(ig, jat).back();
      elecs_in_cutoff_dist(ig, jat).pop_back();
      *cut_disp_iter = elecs_in_cutoff_disp(ig, jat).back();
      elecs_in_cutoff_disp(ig, jat).pop_back();
    }
  }

  for (int nearby_slot = 0; nearby_slot < nearby_ions_new.size(); nearby_slot++)
  {
    int jat = nearby_ions_new[nearby_slot];
    if (jat >= 0)
    {
      elecs_in_cutoff(ig, jat).push_back(iat);
      elecs_in_cutoff_dist(ig, jat).push_back(elec_ion_table.getTempSeparations()[jat]);
      elecs_in_cutoff_disp(ig, jat).push_back(elec_ion_table.getTempShifts()[jat]);
    }
  }
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::rebuild_state(const ParticleSystem& P)
{
  const auto& elec_ion_table = P.getCrossDistTable(elec_ion_table_ID_);
  const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);
  SeparationTable::SeparationRow elec_dist_row(NumElec);
  SeparationTable::ShiftRow elec_disp_row(NumElec);

  collect_cutoff_lists(P);

  for (int jel = 0; jel < NumElec; ++jel)
  {
    elec_elec_table.fillSepRow(P, jel, elec_dist_row, elec_disp_row, 0, jel);
    computeDerivs(P, jel, elec_ion_table.distanceRowAt(jel), elec_ion_table.getShiftRow(jel), elec_dist_row, elec_disp_row, Uat[jel], temp_grad_u,
              lapU[jel], newPartnerU, newPartnerGrad, newPartnerLap, nearby_ions_new, true);
    perElecGrad(jel) = temp_grad_u;
#pragma omp simd
    for (int kel = 0; kel < jel; kel++)
    {
      Uat[kel] += newPartnerU[kel];
      lapU[kel] += newPartnerLap[kel];
    }
    for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
    {
      scalarT* restrict save_grad_dim      = perElecGrad.data(cart_axis);
      const scalarT* restrict new_grad_dim = newPartnerGrad.data(cart_axis);
#pragma omp simd aligned(save_grad_dim, new_grad_dim : MC_SIMD_ALIGNMENT)
      for (int kel = 0; kel < jel; kel++)
        save_grad_dim[kel] += new_grad_dim[kel];
    }
  }
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::batch_rebuildState(const RefListWithHead<PsiPart>& component_ref_list,
                                      const RefListWithHead<ParticleSystem>& particle_sets,
                                      const std::vector<bool>& rebuild_state) const
{
  PsiPart::batch_rebuildState(component_ref_list, particle_sets, rebuild_state);
  for (int iw = 0; iw < component_ref_list.size(); iw++)
    if (!rebuild_state[iw])
      component_ref_list.getDowncastElement<ThreeBodyJastrowSoA>(iw).collect_cutoff_lists(particle_sets[iw]);
}

template<class FT>
typename ThreeBodyJastrowSoA<FT>::scalarT ThreeBodyJastrowSoA<FT>::computeLogTerm(const ParticleSystem& P,
                                                               int jel,
                                                               int jg,
                                                               const SeparationRow& moverIonDists,
                                                               const SeparationRow& moverElecDists,
                                                               std::vector<int>& nearby_ions)
{
  nearby_ions.clear();
  for (int iat = 0; iat < IonTotal; ++iat)
    if (moverIonDists[iat] < Ion_radius_limit[iat])
      nearby_ions.push_back(iat);

  scalarT Uj = scalarT(0);
  for (int kg = 0; kg < numElecGroups; ++kg)
  {
    int packed_count = 0;
    for (int nearby_slot = 0; nearby_slot < nearby_ions.size(); ++nearby_slot)
    {
      const int iat   = nearby_ions[nearby_slot];
      const int ig    = IonSet.SpeciesIndex[iat];
      const scalarT mover_ion_r = moverIonDists[iat];
      for (int kind = 0; kind < elecs_in_cutoff(kg, iat).size(); kind++)
      {
        const int kel = elecs_in_cutoff(kg, iat)[kind];
        if (kel != jel)
        {
          Dist_partner_ion_Packed[packed_count] = elecs_in_cutoff_dist(kg, iat)[kind];
          Packed_separation_jk[packed_count] = moverElecDists[kel];
          Dist_mover_ion_Packed[packed_count] = mover_ion_r;
          packed_count++;
          if (packed_count == ScratchLen)
          {
            const FT& tripletFunctor(*F(ig, jg, kg));
            Uj += tripletFunctor.sumPairValues(packed_count, Packed_separation_jk.data(), Dist_mover_ion_Packed.data(),
                                 Dist_partner_ion_Packed.data());
            packed_count = 0;
          }
        }
      }
      if ((nearby_slot + 1 == nearby_ions.size() || ig != IonSet.SpeciesIndex[nearby_ions[nearby_slot + 1]]) && packed_count > 0)
      {
        const FT& tripletFunctor(*F(ig, jg, kg));
        Uj +=
            tripletFunctor.sumPairValues(packed_count, Packed_separation_jk.data(), Dist_mover_ion_Packed.data(), Dist_partner_ion_Packed.data());
        packed_count = 0;
      }
    }
  }
  return Uj;
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::triplet_block_evaluate(const ParticleSystem& P,
                                          const FT& tripletFunctor,
                                          int packed_count,
                                          scalarT& Uj,
                                          spatialT& dUj,
                                          scalarT& moverLapU,
                                          Vector<scalarT>& Uk,
                                          grad_soa_type& dUk,
                                          Vector<scalarT>& partnerLapU)
{
  constexpr scalarT cnil(0);
  constexpr scalarT cunit(1);
  constexpr scalarT const_two(2);
  constexpr scalarT lap_factor = CORE_DIM - cunit;

  tripletFunctor.evaluateVdl(packed_count, Packed_separation_jk.data(), Dist_mover_ion_Packed.data(), Dist_partner_ion_Packed.data(), mVDL);

  scalarT* restrict val     = mVDL.data(FT::VAL);
  scalarT* restrict gradPair  = mVDL.data(FT::DERIV_AXIS0);
  scalarT* restrict gradMover  = mVDL.data(FT::DERIV_AXIS1);
  scalarT* restrict gradPartner  = mVDL.data(FT::DERIV_AXIS2);
  scalarT* restrict hessPair = mVDL.data(FT::SECOND_DERIV_00);
  scalarT* restrict hessMover = mVDL.data(FT::SECOND_DERIV_11);
  scalarT* restrict hessPartner = mVDL.data(FT::SECOND_DERIV_22);
  scalarT* restrict hessPairMover = mVDL.data(FT::SECOND_DERIV_01);
  scalarT* restrict hessPairPartner = mVDL.data(FT::SECOND_DERIV_02);

  Uj               = simd::reduce_sum_n(val, packed_count, Uj);
  scalarT grad_pair_sum  = simd::reduce_sum_n(gradPair, packed_count, cnil);
  scalarT grad_mover_sum  = simd::reduce_sum_n(gradMover, packed_count, cnil);
  scalarT hess_pair_sum = simd::reduce_sum_n(hessPair, packed_count, cnil);
  scalarT hess_mover_sum = simd::reduce_sum_n(hessMover, packed_count, cnil);
  moverLapU -= hess_pair_sum + hess_mover_sum + lap_factor * (grad_pair_sum + grad_mover_sum);
  std::fill_n(hessMover, packed_count, cnil);
  for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
  {
    scalarT* restrict jk = Packed_offset_jk.data(cart_axis);
    scalarT* restrict jI = Disp_mover_ion_Packed.data(cart_axis);
    scalarT* restrict kI = Disp_partner_ion_Packed.data(cart_axis);
    scalarT mover_grad_acc(0);
#pragma omp simd aligned(gradPair, gradMover, gradPartner, hessMover, jk, jI, kI : MC_SIMD_ALIGNMENT) reduction(+ : mover_grad_acc)
    for (int packed_slot = 0; packed_slot < packed_count; packed_slot++)
    {
      hessMover[packed_slot] += kI[packed_slot] * jk[packed_slot];
      mover_grad_acc += gradMover[packed_slot] * jI[packed_slot];
      const scalarT workspace_buf = jk[packed_slot] * gradPair[packed_slot];
      mover_grad_acc += workspace_buf;
      jk[packed_slot] *= jI[packed_slot];
      kI[packed_slot] = kI[packed_slot] * gradPartner[packed_slot] - workspace_buf;
    }
    dUj[cart_axis] += mover_grad_acc;

    scalarT* restrict jk0 = Packed_offset_jk.data(0);
    if (cart_axis > 0)
    {
#pragma omp simd aligned(jk, jk0 : MC_SIMD_ALIGNMENT)
      for (int packed_slot = 0; packed_slot < packed_count; packed_slot++)
        jk0[packed_slot] += jk[packed_slot];
    }

    scalarT* restrict partner_grad_acc = dUk.data(cart_axis);
    for (int packed_slot = 0; packed_slot < packed_count; packed_slot++)
      partner_grad_acc[Elec_index_k[packed_slot]] += kI[packed_slot];
  }
  scalarT sum(0);
  scalarT* restrict jk0 = Packed_offset_jk.data(0);
#pragma omp simd aligned(jk0, hessPairMover : MC_SIMD_ALIGNMENT) reduction(+ : sum)
  for (int packed_slot = 0; packed_slot < packed_count; packed_slot++)
    sum += hessPairMover[packed_slot] * jk0[packed_slot];
  moverLapU -= const_two * sum;

#pragma omp simd aligned(hessPair, hessPartner, gradPair, gradPartner, hessPairPartner, hessMover : MC_SIMD_ALIGNMENT)
  for (int packed_slot = 0; packed_slot < packed_count; packed_slot++)
    hessPair[packed_slot] = hessPair[packed_slot] + hessPartner[packed_slot] + lap_factor * (gradPair[packed_slot] + gradPartner[packed_slot]) -
        const_two * hessPairPartner[packed_slot] * hessMover[packed_slot];

  for (int packed_slot = 0; packed_slot < packed_count; packed_slot++)
  {
    const int kel = Elec_index_k[packed_slot];
    Uk[kel] += val[packed_slot];
    partnerLapU[kel] -= hessPair[packed_slot];
  }
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::computeDerivs(const ParticleSystem& P,
                                   int jel,
                                   const SeparationRow& moverIonDists,
                                   const ShiftRow& moverIonDisps,
                                   const SeparationRow& moverElecDists,
                                   const ShiftRow& moverElecDisps,
                                   scalarT& Uj,
                                   spatialT& dUj,
                                   scalarT& moverLapU,
                                   Vector<scalarT>& Uk,
                                   grad_soa_type& dUk,
                                   Vector<scalarT>& partnerLapU,
                                   std::vector<int>& nearby_ions,
                                   bool upperOnly)
{
  constexpr scalarT cnil(0);

  Uj   = cnil;
  dUj  = spatialT();
  moverLapU = cnil;

  const int jg = P.SpeciesIndex[jel];

  const int partnerLimit = upperOnly ? jel : NumElec;
  std::fill_n(Uk.data(), partnerLimit, cnil);
  std::fill_n(partnerLapU.data(), partnerLimit, cnil);
  for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
    std::fill_n(dUk.data(cart_axis), partnerLimit, cnil);

  nearby_ions.clear();
  for (int iat = 0; iat < IonTotal; ++iat)
    if (moverIonDists[iat] < Ion_radius_limit[iat])
      nearby_ions.push_back(iat);

  for (int kg = 0; kg < numElecGroups; ++kg)
  {
    int packed_count = 0;
    for (int nearby_slot = 0; nearby_slot < nearby_ions.size(); ++nearby_slot)
    {
      const int iat      = nearby_ions[nearby_slot];
      const int ig       = IonSet.SpeciesIndex[iat];
      const scalarT mover_ion_r    = moverIonDists[iat];
      const spatialT mover_ion_disp_rev = moverIonDisps[iat];
      for (int kind = 0; kind < elecs_in_cutoff(kg, iat).size(); kind++)
      {
        const int kel = elecs_in_cutoff(kg, iat)[kind];
        if (kel < partnerLimit && kel != jel)
        {
          Dist_partner_ion_Packed[packed_count]  = elecs_in_cutoff_dist(kg, iat)[kind];
          Dist_mover_ion_Packed[packed_count]  = mover_ion_r;
          Packed_separation_jk[packed_count]  = moverElecDists[kel];
          Disp_partner_ion_Packed(packed_count) = elecs_in_cutoff_disp(kg, iat)[kind];
          Disp_mover_ion_Packed(packed_count) = mover_ion_disp_rev;
          Packed_offset_jk(packed_count) = moverElecDisps[kel];
          Elec_index_k[packed_count]       = kel;
          packed_count++;
          if (packed_count == ScratchLen)
          {
            const FT& tripletFunctor(*F(ig, jg, kg));
            triplet_block_evaluate(P, tripletFunctor, packed_count, Uj, dUj, moverLapU, Uk, dUk, partnerLapU);
            packed_count = 0;
          }
        }
      }
      if ((nearby_slot + 1 == nearby_ions.size() || ig != IonSet.SpeciesIndex[nearby_ions[nearby_slot + 1]]) && packed_count > 0)
      {
        const FT& tripletFunctor(*F(ig, jg, kg));
        triplet_block_evaluate(P, tripletFunctor, packed_count, Uj, dUj, moverLapU, Uk, dUk, partnerLapU);
        packed_count = 0;
      }
    }
  }
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::declareWalkerFields(ParticleSystem& P, StateBufferType& buf)
{
  if (Wf_buffer_nbytes == 0)
  {
    Wf_buffer_nbytes = buf.current();
    buf.add(Uat.begin(), Uat.end());
    buf.add(perElecGrad.data(), perElecGrad.end());
    buf.add(lapU.begin(), lapU.end());
    Wf_buffer_nbytes = buf.current() - Wf_buffer_nbytes;
    Uat.free();
    perElecGrad.free();
    lapU.free();
  }
  else
  {
    buf.forward(Wf_buffer_nbytes);
  }
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::collectOptimizerDerivs(ParticleSystem& P,
                                             const TunableParamSet& optimizable_params,
                                             Vector<ValueType>& logpsi_param_derivs,
                                             Vector<ValueType>& param_deriv_local_op)
{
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
    constexpr scalarT cnil(0);
    constexpr scalarT cunit(1);
    constexpr scalarT half_const(0.5);
    constexpr scalarT minusOne(-1);
    constexpr scalarT lap_factor = CORE_DIM - cunit;

    const auto& elec_ion_table = P.getCrossDistTable(elec_ion_table_ID_);
    const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);
    SeparationTable::SeparationRow elec_dist_row(NumElec);
    SeparationTable::ShiftRow elec_disp_row(NumElec);

    collect_cutoff_lists(P);

    const size_t numFunctors = DistinctFunctors.size();
    std::vector<std::vector<WorkFloatType>> log_psi_grad_acc(numFunctors);
    std::vector<std::vector<WorkFloatType>> kinetic_ratio_acc(numFunctors);
    for (size_t f = 0; f < numFunctors; ++f)
    {
      log_psi_grad_acc[f].assign(DistinctFunctors[f]->getNumDerivSlots(), cnil);
      kinetic_ratio_acc[f].assign(DistinctFunctors[f]->getNumDerivSlots(), cnil);
    }

    for (int jg = 0; jg < numElecGroups; ++jg)
      for (int jel = P.first(jg); jel < P.last(jg); ++jel)
      {
        if (jel == 0)
          continue;
        const auto& elec_ion_dist_row  = elec_ion_table.distanceRowAt(jel);
        const auto& elec_ion_disp_row = elec_ion_table.getShiftRow(jel);
        spatialT mover_grad;
        coerceToReal(P.G[jel], mover_grad);
        bool row_loaded = false;
        for (int iat = 0; iat < IonTotal; ++iat)
        {
          const scalarT mover_ion_r_rev = elec_ion_dist_row[iat];
          if (mover_ion_r_rev >= Ion_radius_limit[iat])
            continue;
          if (!row_loaded)
          {
            elec_elec_table.fillSepRow(P, jel, elec_dist_row, elec_disp_row, 0, jel);
            row_loaded = true;
          }
          const int ig        = IonSet.SpeciesIndex[iat];
          const spatialT mover_ion_disp_rev  = minusOne * elec_ion_disp_row[iat];
          const scalarT mover_ion_rinv_rev = cunit / mover_ion_r_rev;
          const scalarT coef_mover     = (half_const * lap_factor + dot(mover_grad, mover_ion_disp_rev)) * mover_ion_rinv_rev;

          for (int kg = 0; kg < numElecGroups; ++kg)
          {
            const int functor_slot = FunctorIndex(ig, jg, kg);
            if (functor_slot < 0)
              continue;
            FT& func = *DistinctFunctors[functor_slot];
            for (int kind = 0; kind < elecs_in_cutoff(kg, iat).size(); kind++)
            {
              const int kel = elecs_in_cutoff(kg, iat)[kind];
              if (kel < jel)
              {
                const scalarT partner_ion_r_rev     = elecs_in_cutoff_dist(kg, iat)[kind];
                const spatialT partner_ion_disp_rev  = minusOne * elecs_in_cutoff_disp(kg, iat)[kind];
                const scalarT partner_ion_rinv_rev = cunit / partner_ion_r_rev;

                const scalarT pair_r     = elec_dist_row[kel];
                const spatialT pair_disp  = elec_disp_row[kel];
                const scalarT pair_rinv = cunit / pair_r;

                spatialT partner_grad;
                coerceToReal(P.G[kel], partner_grad);
                const scalarT coef_pair  = (lap_factor + dot(partner_grad - mover_grad, pair_disp)) * pair_rinv;
                const scalarT coef_partner  = (half_const * lap_factor + dot(partner_grad, partner_ion_disp_rev)) * partner_ion_rinv_rev;
                const scalarT coef_hess_pair_mover = -dot(pair_disp, mover_ion_disp_rev) * pair_rinv * mover_ion_rinv_rev;
                const scalarT coef_hess_pair_partner = dot(pair_disp, partner_ion_disp_rev) * pair_rinv * partner_ion_rinv_rev;

                const typename FT::KineticPairWeights factors{coef_pair, coef_mover, coef_partner, coef_hess_pair_mover,
                                                              coef_hess_pair_partner};
                func.tallyParamDerivativesAndKinetic(pair_r, mover_ion_r_rev, partner_ion_r_rev, factors,
                                                  log_psi_grad_acc[functor_slot].data(), kinetic_ratio_acc[functor_slot].data());
              }
            }
          }
        }
      }

    std::vector<WorkFloatType> param_logpsi_deriv, param_hpsi_deriv;
    for (size_t f = 0; f < numFunctors; ++f)
    {
      FT& func = *DistinctFunctors[f];
      if (!func.hasTunableParams())
        continue;
      const int record_width = func.getParamCount();
      param_logpsi_deriv.resize(record_width);
      param_hpsi_deriv.resize(record_width);
      func.reduceToFreeParams(log_psi_grad_acc[f].data(), param_logpsi_deriv.data());
      func.reduceToFreeParams(kinetic_ratio_acc[f].data(), param_hpsi_deriv.data());
      const auto& functorVars = func.getTunableParams();
      for (int ip = 0; ip < record_width; ++ip)
      {
        const int kk = functorVars.mirror_sign(ip);
        if (kk < 0)
          continue;
        logpsi_param_derivs[kk]      = static_cast<ValueType>(param_logpsi_deriv[ip]);
        param_deriv_local_op[kk] = static_cast<ValueType>(param_hpsi_deriv[ip]);
      }
    }
  }
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& optimizable_params, Vector<ValueType>& logpsi_param_derivs)
{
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
    constexpr scalarT cnil(0);
    constexpr scalarT minusOne(-1);

    const auto& elec_ion_table = P.getCrossDistTable(elec_ion_table_ID_);
    const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);
    SeparationTable::SeparationRow elec_dist_row(NumElec);
    SeparationTable::ShiftRow elec_disp_row(NumElec);

    collect_cutoff_lists(P);

    const size_t numFunctors = DistinctFunctors.size();
    std::vector<std::vector<WorkFloatType>> log_psi_grad_acc(numFunctors);
    for (size_t f = 0; f < numFunctors; ++f)
      log_psi_grad_acc[f].assign(DistinctFunctors[f]->getNumDerivSlots(), cnil);

    for (int jg = 0; jg < numElecGroups; ++jg)
      for (int jel = P.first(jg); jel < P.last(jg); ++jel)
      {
        if (jel == 0)
          continue;
        const auto& elec_ion_dist_row = elec_ion_table.distanceRowAt(jel);
        bool row_loaded      = false;
        for (int iat = 0; iat < IonTotal; ++iat)
        {
          const scalarT mover_ion_r_rev = elec_ion_dist_row[iat];
          if (mover_ion_r_rev >= Ion_radius_limit[iat])
            continue;
          if (!row_loaded)
          {
            elec_elec_table.fillSepRow(P, jel, elec_dist_row, elec_disp_row, 0, jel);
            row_loaded = true;
          }
          const int ig = IonSet.SpeciesIndex[iat];

          for (int kg = 0; kg < numElecGroups; ++kg)
          {
            const int functor_slot = FunctorIndex(ig, jg, kg);
            if (functor_slot < 0)
              continue;
            FT& func        = *DistinctFunctors[functor_slot];
            int packed_count = 0;

            for (int kind = 0; kind < elecs_in_cutoff(kg, iat).size(); kind++)
            {
              const int kel = elecs_in_cutoff(kg, iat)[kind];
              if (kel < jel)
              {
                Dist_partner_ion_Packed[packed_count] = elecs_in_cutoff_dist(kg, iat)[kind];
                Packed_separation_jk[packed_count] = elec_dist_row[kel];
                Dist_mover_ion_Packed[packed_count] = mover_ion_r_rev;
                packed_count++;
                if (packed_count == ScratchLen)
                {
                  func.tallyParamDerivativesVectorized(packed_count, Packed_separation_jk.data(), Dist_mover_ion_Packed.data(),
                                           Dist_partner_ion_Packed.data(), minusOne, log_psi_grad_acc[functor_slot].data());
                  packed_count = 0;
                }
              }
            }
            if (packed_count > 0)
              func.tallyParamDerivativesVectorized(packed_count, Packed_separation_jk.data(), Dist_mover_ion_Packed.data(),
                                       Dist_partner_ion_Packed.data(), minusOne, log_psi_grad_acc[functor_slot].data());
          }
        }
      }

    std::vector<WorkFloatType> param_logpsi_deriv;
    for (size_t f = 0; f < numFunctors; ++f)
    {
      FT& func = *DistinctFunctors[f];
      if (!func.hasTunableParams())
        continue;
      const int record_width = func.getParamCount();
      param_logpsi_deriv.resize(record_width);
      func.reduceToFreeParams(log_psi_grad_acc[f].data(), param_logpsi_deriv.data());
      const auto& functorVars = func.getTunableParams();
      for (int ip = 0; ip < record_width; ++ip)
      {
        const int kk = functorVars.mirror_sign(ip);
        if (kk < 0)
          continue;
        logpsi_param_derivs[kk] = static_cast<ValueType>(param_logpsi_deriv[ip]);
      }
    }
  }
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                                     const TunableParamSet& optimizable_params,
                                                     const std::vector<ValueType>& weight_values,
                                                     const std::vector<ValueType>& coeff_ratio_vals,
                                                     Vector<ValueType>& param_deriv_local_op)
{
  const int nVP = VP.particleCount();
  assert(weight_values.size() == nVP);
  assert(coeff_ratio_vals.size() == nVP);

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
    const auto& basePS    = VP.getBasePS();
    const auto& ref_ion_dists = basePS.getCrossDistTable(elec_ion_table_ID_).getSeparations();

    const auto& probe_elec_dists = VP.getCrossDistTable(elec_elec_table_ID_).getSeparations();
    const auto& probe_ion_dists = VP.getCrossDistTable(elec_ion_table_ID_).getSeparations();

    const size_t numFunctors = DistinctFunctors.size();
    std::vector<std::vector<ValueType>> param_grads(numFunctors);
    int max_scratch = 0;
    for (size_t f = 0; f < numFunctors; ++f)
    {
      param_grads[f].assign(DistinctFunctors[f]->getNumDerivSlots(), ValueType(0));
      max_scratch = std::max(max_scratch, DistinctFunctors[f]->getFixedR1ScratchSize());
    }
    std::vector<scalarT> fixed_r1_scratch(max_scratch);

    std::vector<ValueType> eff_weights(nVP);
    ValueType weighted_total(0);
    for (int ivp = 0; ivp < nVP; ++ivp)
    {
      eff_weights[ivp] = weight_values[ivp] * coeff_ratio_vals[ivp];
      weighted_total += eff_weights[ivp];
    }

    const int kel = VP.refParticleIndex;
    const int kg  = basePS.getGroupIndex(kel);
    SeparationTable::SeparationRow ref_elec_dists(NumElec);
    SeparationTable::ShiftRow ref_elec_disps(NumElec);
    bool ref_row_loaded = false;

    std::vector<int> active_probes;
    std::vector<scalarT> batch_ion_r;
    std::vector<scalarT> batch_pair_r;
    std::vector<ValueType> batch_weight;
    active_probes.reserve(nVP);
    batch_ion_r.reserve(nVP + 1);
    batch_pair_r.reserve(nVP + 1);
    batch_weight.reserve(nVP + 1);

    for (int iat = 0; iat < IonTotal; ++iat)
    {
      const scalarT cut_radius       = Ion_radius_limit[iat];
      const scalarT ref_partner_ion_r   = ref_ion_dists[kel][iat];
      const bool ref_in_cutoff = (ref_partner_ion_r < cut_radius);

      active_probes.clear();
      batch_ion_r.clear();
      batch_weight.clear();
      for (int ivp = 0; ivp < nVP; ++ivp)
        if (probe_ion_dists[ivp][iat] < cut_radius)
        {
          active_probes.push_back(ivp);
          batch_ion_r.push_back(probe_ion_dists[ivp][iat]);
          batch_weight.push_back(-eff_weights[ivp]);
        }
      if (ref_in_cutoff)
      {
        batch_ion_r.push_back(ref_partner_ion_r);
        batch_weight.push_back(weighted_total);
      }

      const int entries_in_batch = static_cast<int>(batch_weight.size());
      if (entries_in_batch == 0)
        continue;

      if (ref_in_cutoff && !ref_row_loaded)
      {
        basePS.getSelfDistTable(elec_elec_table_ID_).fillSepRow(basePS, kel, ref_elec_dists, ref_elec_disps, 0, NumElec);
        ref_row_loaded = true;
      }

      batch_pair_r.resize(entries_in_batch);
      const int n_active_probes = static_cast<int>(active_probes.size());
      const int ig       = IonSet.getGroupIndex(iat);
      for (int jg = 0; jg < numElecGroups; ++jg)
      {
        const int functor_slot = FunctorIndex(ig, jg, kg);
        if (functor_slot < 0 || elecs_in_cutoff(jg, iat).empty())
          continue;
        FT& func = *DistinctFunctors[functor_slot];
        for (int cut_slot = 0; cut_slot < elecs_in_cutoff(jg, iat).size(); cut_slot++)
        {
          const int jel = elecs_in_cutoff(jg, iat)[cut_slot];
          if (jel == kel)
            continue;
          const scalarT mover_ion_r_rev = elecs_in_cutoff_dist(jg, iat)[cut_slot];

          for (int q = 0; q < n_active_probes; ++q)
            batch_pair_r[q] = probe_elec_dists[active_probes[q]][jel];
          if (ref_in_cutoff)
            batch_pair_r[n_active_probes] = ref_elec_dists[jel];

          func.tallyParamDerivativesPinnedR1(entries_in_batch, batch_pair_r.data(), mover_ion_r_rev, batch_ion_r.data(), batch_weight.data(),
                                         param_grads[functor_slot].data(), fixed_r1_scratch.data());
        }
      }
    }

    std::vector<ValueType> probe_param_deriv;
    for (size_t f = 0; f < numFunctors; ++f)
    {
      FT& func = *DistinctFunctors[f];
      if (!func.hasTunableParams())
        continue;
      const int record_width = func.getParamCount();
      probe_param_deriv.resize(record_width);
      func.reduceToFreeParams(param_grads[f].data(), probe_param_deriv.data());
      const auto& functorVars = func.getTunableParams();
      for (int ip = 0; ip < record_width; ++ip)
      {
        const int kk = functorVars.mirror_sign(ip);
        if (kk < 0)
          continue;
        param_deriv_local_op[kk] += probe_param_deriv[ip];
      }
    }
  }
}

template<class FT>
typename ThreeBodyJastrowSoA<FT>::SpatialDeriv ThreeBodyJastrowSoA<FT>::computeSourceGradient(ParticleSystem& P, ParticleSystem& emitter, int src_idx)
{
  constexpr scalarT cunit(1);
  constexpr scalarT minusOne(-1);

  const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);
  SeparationTable::SeparationRow elec_dist_row(NumElec);
  SeparationTable::ShiftRow elec_disp_row(NumElec);

  FixedVector<WorkFloatType, 3> tripletGrad;
  const int iat = src_idx;

  spatialT ion_grad_total(0);
  const int ig = IonSet.SpeciesIndex[iat];
  for (int jg = 0; jg < numElecGroups; ++jg)
    for (int cut_slot = 0; cut_slot < elecs_in_cutoff(jg, iat).size(); cut_slot++)
    {
      const int jel       = elecs_in_cutoff(jg, iat)[cut_slot];
      const scalarT mover_ion_r_rev     = elecs_in_cutoff_dist(jg, iat)[cut_slot];
      const spatialT mover_ion_disp_rev  = minusOne * elecs_in_cutoff_disp(jg, iat)[cut_slot];
      const scalarT mover_ion_rinv_rev = cunit / mover_ion_r_rev;
      elec_elec_table.fillSepRow(P, jel, elec_dist_row, elec_disp_row, 0, jel);

      for (int kg = 0; kg < numElecGroups; ++kg)
        for (int kind = 0; kind < elecs_in_cutoff(kg, iat).size(); kind++)
        {
          const FT& tripletFunctor(*F(ig, jg, kg));
          const int kel = elecs_in_cutoff(kg, iat)[kind];
          if (kel < jel)
          {
            const scalarT partner_ion_r_rev     = elecs_in_cutoff_dist(kg, iat)[kind];
            const spatialT partner_ion_disp_rev  = minusOne * elecs_in_cutoff_disp(kg, iat)[kind];
            const scalarT partner_ion_rinv_rev = cunit / partner_ion_r_rev;

            const scalarT pair_r = elec_dist_row[kel];
            tripletFunctor.valueAndGradient(pair_r, mover_ion_r_rev, partner_ion_r_rev, tripletGrad);
            ion_grad_total += tripletGrad[1] * mover_ion_disp_rev * mover_ion_rinv_rev + tripletGrad[2] * partner_ion_disp_rev * partner_ion_rinv_rev;
          }
        }
    }
  return ion_grad_total;
}

template<class FT>
typename ThreeBodyJastrowSoA<FT>::SpatialDeriv ThreeBodyJastrowSoA<FT>::computeSourceGradient(
    ParticleSystem& P,
    ParticleSystem& emitter,
    int src_idx,
    FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
    FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim)
{
  constexpr scalarT cunit(1);
  constexpr scalarT minusOne(-1);
  constexpr scalarT const_two(2);
  constexpr scalarT lap_factor = CORE_DIM - cunit;

  const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);
  SeparationTable::SeparationRow elec_dist_row(NumElec);
  SeparationTable::ShiftRow elec_disp_row(NumElec);

  FixedVector<WorkFloatType, 3> per_ion_gradient;
  FullTensor<WorkFloatType, 3> pair_hessian;
  FixedVector<FullTensor<WorkFloatType, 3>, 3> d3;

  FixedVector<WorkFloatType, 3> e1(1, 0, 0);
  FixedVector<WorkFloatType, 3> e2(0, 1, 0);
  FixedVector<WorkFloatType, 3> e3(0, 0, 1);

  FixedVector<FixedVector<WorkFloatType, 3>, 3> unitAxes(e1, e2, e3);

  const int iat = src_idx;

  spatialT ion_grad_total(0);
  const int ig = IonSet.SpeciesIndex[iat];
  for (int jg = 0; jg < numElecGroups; ++jg)
    for (int cut_slot = 0; cut_slot < elecs_in_cutoff(jg, iat).size(); cut_slot++)
    {
      const int jel           = elecs_in_cutoff(jg, iat)[cut_slot];
      const scalarT mover_ion_r_rev         = elecs_in_cutoff_dist(jg, iat)[cut_slot];
      const spatialT mover_ion_disp_rev      = minusOne * elecs_in_cutoff_disp(jg, iat)[cut_slot];
      const scalarT mover_ion_rinv_rev     = cunit / mover_ion_r_rev;
      const spatialT mover_ion_unit_rev = mover_ion_disp_rev * mover_ion_rinv_rev;
      elec_elec_table.fillSepRow(P, jel, elec_dist_row, elec_disp_row, 0, jel);

      for (int kg = 0; kg < numElecGroups; ++kg)
        for (int kind = 0; kind < elecs_in_cutoff(kg, iat).size(); kind++)
        {
          const FT& tripletFunctor(*F(ig, jg, kg));
          const int kel = elecs_in_cutoff(kg, iat)[kind];
          if (kel < jel)
          {
            const scalarT partner_ion_r_rev         = elecs_in_cutoff_dist(kg, iat)[kind];
            const spatialT partner_ion_disp_rev      = minusOne * elecs_in_cutoff_disp(kg, iat)[kind];
            const scalarT partner_ion_rinv_rev     = cunit / partner_ion_r_rev;
            const spatialT partner_ion_unit_rev = partner_ion_disp_rev * partner_ion_rinv_rev;

            const scalarT pair_r         = elec_dist_row[kel];
            const spatialT pair_disp      = elec_disp_row[kel];
            const scalarT pair_rinv     = cunit / pair_r;
            const spatialT pair_unit = pair_disp * pair_rinv;

            const scalarT pair_dot_mover = dot(pair_unit, mover_ion_unit_rev);
            const scalarT pair_dot_partner = dot(pair_unit, partner_ion_unit_rev);
            per_ion_gradient                   = 0.0;
            pair_hessian                   = 0.0;
            d3                     = 0.0;
            tripletFunctor.tally_walker_energies(pair_r, mover_ion_r_rev, partner_ion_r_rev, per_ion_gradient, pair_hessian, d3);
            ion_grad_total += per_ion_gradient[1] * mover_ion_disp_rev * mover_ion_rinv_rev + per_ion_gradient[2] * partner_ion_disp_rev * partner_ion_rinv_rev;

            for (int cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
            {
              const spatialT igrad_mover_ion_unit =
                  -(unitAxes[cart_axis] * mover_ion_rinv_rev - mover_ion_disp_rev * mover_ion_disp_rev[cart_axis] * mover_ion_rinv_rev * mover_ion_rinv_rev * mover_ion_rinv_rev);
              const spatialT igrad_partner_ion_unit =
                  -(unitAxes[cart_axis] * partner_ion_rinv_rev - partner_ion_disp_rev * partner_ion_disp_rev[cart_axis] * partner_ion_rinv_rev * partner_ion_rinv_rev * partner_ion_rinv_rev);
              const spatialT igrad_coef_pair = -(pair_hessian(0, 1) * mover_ion_unit_rev[cart_axis] + pair_hessian(0, 2) * partner_ion_unit_rev[cart_axis]);
              const spatialT igrad_coef_mover = -(pair_hessian(1, 1) * mover_ion_unit_rev[cart_axis] + pair_hessian(1, 2) * partner_ion_unit_rev[cart_axis]);
              const spatialT igrad_coef_partner = -(pair_hessian(1, 2) * mover_ion_unit_rev[cart_axis] + pair_hessian(2, 2) * partner_ion_unit_rev[cart_axis]);

              const spatialT igrad_hess_pair =
                  -(d3[0](0, 1) * mover_ion_disp_rev[cart_axis] * mover_ion_rinv_rev + d3[0](0, 2) * partner_ion_disp_rev[cart_axis] * partner_ion_rinv_rev);
              const spatialT igrad_hess_mover =
                  -(d3[1](1, 1) * mover_ion_disp_rev[cart_axis] * mover_ion_rinv_rev + d3[1](1, 2) * partner_ion_disp_rev[cart_axis] * partner_ion_rinv_rev);
              const spatialT igrad_hess_partner =
                  -(d3[1](2, 2) * mover_ion_disp_rev[cart_axis] * mover_ion_rinv_rev + d3[2](2, 2) * partner_ion_disp_rev[cart_axis] * partner_ion_rinv_rev);
              const spatialT igrad_hess_pair_mover =
                  -(d3[0](1, 1) * mover_ion_disp_rev[cart_axis] * mover_ion_rinv_rev + d3[0](1, 2) * partner_ion_disp_rev[cart_axis] * partner_ion_rinv_rev);
              const spatialT igrad_hess_pair_partner =
                  -(d3[0](1, 2) * mover_ion_disp_rev[cart_axis] * mover_ion_rinv_rev + d3[0](2, 2) * partner_ion_disp_rev[cart_axis] * partner_ion_rinv_rev);
              const spatialT igrad_pair_dot_mover = -(pair_unit[cart_axis] - pair_dot_mover * mover_ion_unit_rev) * mover_ion_rinv_rev;
              const spatialT igrad_pair_dot_partner = -(pair_unit[cart_axis] - pair_dot_partner * partner_ion_unit_rev) * partner_ion_rinv_rev;

              second_grads[cart_axis][jel] -= igrad_coef_mover * mover_ion_unit_rev + per_ion_gradient[1] * igrad_mover_ion_unit - igrad_coef_pair * pair_unit;
              second_grads[cart_axis][kel] -= igrad_coef_partner * partner_ion_unit_rev + per_ion_gradient[2] * igrad_partner_ion_unit + igrad_coef_pair * pair_unit;

              lapl_per_dim[cart_axis][jel] -= igrad_hess_pair[cart_axis] + lap_factor * igrad_coef_pair[cart_axis] * pair_rinv -
                  const_two * (igrad_hess_pair_mover[cart_axis] * pair_dot_mover + pair_hessian(0, 1) * igrad_pair_dot_mover[cart_axis]) + igrad_hess_mover[cart_axis] +
                  lap_factor * (igrad_coef_mover[cart_axis] * mover_ion_rinv_rev - per_ion_gradient[1] * mover_ion_rinv_rev * mover_ion_rinv_rev * (-mover_ion_unit_rev[cart_axis]));
              lapl_per_dim[cart_axis][kel] -= igrad_hess_pair[cart_axis] + lap_factor * igrad_coef_pair[cart_axis] * pair_rinv +
                  const_two * (igrad_hess_pair_partner[cart_axis] * pair_dot_partner + pair_hessian(0, 2) * igrad_pair_dot_partner[cart_axis]) + igrad_hess_partner[cart_axis] +
                  lap_factor * (igrad_coef_partner[cart_axis] * partner_ion_rinv_rev - per_ion_gradient[2] * partner_ion_rinv_rev * partner_ion_rinv_rev * (-partner_ion_unit_rev[cart_axis]));
            }
          }
        }
    }
  return ion_grad_total;
}

template<class FT>
void ThreeBodyJastrowSoA<FT>::fillStrainRatios(const ProbeParticleSet& VP,
                                                   const int mu,
                                                   const int nu,
                                                   std::vector<ValueType>& ratio_values,
                                                   std::vector<ValueType>& deriv_ratios)
{
  constexpr scalarT cnil(0);
  constexpr scalarT cunit(1);

  const auto& basePS = VP.getBasePS();
  const int refParticleIndex = VP.refParticleIndex;
  const int kg      = basePS.getGroupIndex(refParticleIndex);

  const auto& ref_elec_table = basePS.getSelfDistTable(elec_elec_table_ID_);
  const auto& ref_ion_table = basePS.getCrossDistTable(elec_ion_table_ID_);

  const auto& probe_elec_table = VP.getCrossDistTable(elec_elec_table_ID_);
  const auto& probe_ion_table = VP.getCrossDistTable(elec_ion_table_ID_);

  const int nVP = VP.particleCount();
  ratio_values.resize(nVP);
  deriv_ratios.resize(nVP);

  FixedVector<scalarT, 3> per_ion_gradient;

  scalarT Usum_ref(cnil);
  scalarT dUsum_ref(cnil);

  const auto& ref_ion_row_dist  = ref_ion_table.distanceRowAt(refParticleIndex);
  const auto& ref_ion_row_disp = ref_ion_table.getShiftRow(refParticleIndex);

  probe_nearby_ions.clear();
  for (int iat = 0; iat < IonTotal; ++iat)
    if (ref_ion_row_dist[iat] < Ion_radius_limit[iat])
      probe_nearby_ions.push_back(iat);

  if (!probe_nearby_ions.empty())
  {
    SeparationTable::SeparationRow ref_elec_dists(NumElec);
    SeparationTable::ShiftRow ref_elec_disps(NumElec);
    ref_elec_table.fillSepRow(basePS, refParticleIndex, ref_elec_dists, ref_elec_disps, 0, NumElec);

    for (int iat : probe_nearby_ions)
    {
      const int ig        = IonSet.SpeciesIndex[iat];
      const scalarT partner_ion_r     = ref_ion_row_dist[iat];
      const spatialT partner_ion_disp  = ref_ion_row_disp[iat];
      const scalarT dc       = partner_ion_disp[mu] * partner_ion_disp[nu] / partner_ion_r;

      for (int jg = 0; jg < numElecGroups; ++jg)
      {
        const FT* fptr = F(ig, jg, kg);
        if (fptr == nullptr)
          continue;
        const FT& func = *fptr;
        for (int cut_slot = 0; cut_slot < elecs_in_cutoff(jg, iat).size(); ++cut_slot)
        {
          const int jel = elecs_in_cutoff(jg, iat)[cut_slot];
          if (jel == refParticleIndex)
            continue;

          const scalarT mover_ion_r    = elecs_in_cutoff_dist(jg, iat)[cut_slot];
          const spatialT mover_ion_disp = elecs_in_cutoff_disp(jg, iat)[cut_slot];
          const scalarT pair_r    = ref_elec_dists[jel];
          const spatialT pair_disp = ref_elec_disps[jel];

          const scalarT funcValue = func.valueAndGradient(pair_r, mover_ion_r, partner_ion_r, per_ion_gradient);
          Usum_ref -= funcValue;
          dUsum_ref -= per_ion_gradient[0] * pair_disp[mu] * pair_disp[nu] / pair_r + per_ion_gradient[1] * mover_ion_disp[mu] * mover_ion_disp[nu] / mover_ion_r +
              per_ion_gradient[2] * dc;
        }
      }
    }
  }

  for (int ivp = 0; ivp < nVP; ++ivp)
  {
    scalarT S_q(cnil);
    scalarT dUsum_q(cnil);

    const auto& probe_ion_row_dist  = probe_ion_table.distanceRowAt(ivp);
    const auto& probe_ion_row_disp = probe_ion_table.getShiftRow(ivp);
    const auto& probe_elec_row_dist  = probe_elec_table.distanceRowAt(ivp);
    const auto& probe_elec_row_disp = probe_elec_table.getShiftRow(ivp);

    probe_nearby_ions.clear();
    for (int iat = 0; iat < IonTotal; ++iat)
      if (probe_ion_row_dist[iat] < Ion_radius_limit[iat])
        probe_nearby_ions.push_back(iat);

    for (int iat : probe_nearby_ions)
    {
      const int ig       = IonSet.SpeciesIndex[iat];
      const scalarT partner_ion_r    = probe_ion_row_dist[iat];
      const spatialT partner_ion_disp = probe_ion_row_disp[iat];
      const scalarT dc      = partner_ion_disp[mu] * partner_ion_disp[nu] / partner_ion_r;

      for (int jg = 0; jg < numElecGroups; ++jg)
      {
        const FT* fptr = F(ig, jg, kg);
        if (fptr == nullptr)
          continue;
        const FT& func = *fptr;
        for (int cut_slot = 0; cut_slot < elecs_in_cutoff(jg, iat).size(); ++cut_slot)
        {
          const int jel = elecs_in_cutoff(jg, iat)[cut_slot];
          if (jel == refParticleIndex)
            continue;

          const scalarT mover_ion_r    = elecs_in_cutoff_dist(jg, iat)[cut_slot];
          const spatialT mover_ion_disp = elecs_in_cutoff_disp(jg, iat)[cut_slot];
          const scalarT pair_r    = probe_elec_row_dist[jel];
          const spatialT pair_disp = probe_elec_row_disp[jel];

          const scalarT funcValue = func.valueAndGradient(pair_r, mover_ion_r, partner_ion_r, per_ion_gradient);
          S_q -= funcValue;
          dUsum_q -= per_ion_gradient[0] * pair_disp[mu] * pair_disp[nu] / pair_r + per_ion_gradient[1] * mover_ion_disp[mu] * mover_ion_disp[nu] / mover_ion_r +
              per_ion_gradient[2] * dc;
        }
      }
    }

    const scalarT probe_ratio = std::exp(S_q - Usum_ref);
    ratio_values[ivp]          = ValueType(probe_ratio);
    deriv_ratios[ivp]         = ValueType(probe_ratio * (dUsum_q - dUsum_ref));
  }
}

template<class FT>
typename ThreeBodyJastrowSoA<FT>::ValueType ThreeBodyJastrowSoA<FT>::evalStrainLogDeriv(const ParticleSystem& P,
                                                                          const int mu,
                                                                          const int nu,
                                                                          ParticleSystem::ParticleDerivVec& G,
                                                                          ParticleSystem::ParticleSecondDeriv& L)
{
  constexpr scalarT cnil(0);
  constexpr scalarT cunit(1);
  constexpr scalarT minusOne(-1);
  constexpr scalarT const_two(2);
  constexpr scalarT lap_factor = CORE_DIM - cunit;

  const auto& elec_ion_table = P.getCrossDistTable(elec_ion_table_ID_);
  const auto& elec_elec_table = P.getSelfDistTable(elec_elec_table_ID_);
  SeparationTable::SeparationRow mover_dist_row(NumElec);
  SeparationTable::ShiftRow mover_disp_row(NumElec);

  collect_cutoff_lists(P);

  FixedVector<scalarT, 3> per_ion_gradient;
  FullTensor<scalarT, 3> pair_hessian;
  FixedVector<FullTensor<scalarT, 3>, 3> d3;

  scalarT stress_accum = cnil;

  for (int jg = 0; jg < numElecGroups; ++jg)
  {
    for (int jel = P.first(jg); jel < P.last(jg); ++jel)
    {
      if (jel == 0)
        continue;
      const auto& elec_ion_dist_row  = elec_ion_table.distanceRowAt(jel);
      const auto& elec_ion_disp_row = elec_ion_table.getShiftRow(jel);
      bool row_loaded       = false;

      for (int iat = 0; iat < IonTotal; ++iat)
      {
        const scalarT mover_ion_r = elec_ion_dist_row[iat];
        if (mover_ion_r >= Ion_radius_limit[iat])
          continue;
        if (!row_loaded)
        {
          elec_elec_table.fillSepRow(P, jel, mover_dist_row, mover_disp_row, 0, jel);
          row_loaded = true;
        }

        const int ig        = IonSet.SpeciesIndex[iat];
        const spatialT mover_ion_disp  = minusOne * elec_ion_disp_row[iat];
        const scalarT mover_ion_rinv = cunit / mover_ion_r;
        const spatialT mover_ion_u     = mover_ion_disp * mover_ion_rinv;
        const scalarT db       = mover_ion_disp[mu] * mover_ion_disp[nu] * mover_ion_rinv;
        spatialT mover_ion_duhat       = -(db * mover_ion_rinv) * mover_ion_u;
        mover_ion_duhat[nu] += mover_ion_u[mu];

        for (int kg = 0; kg < numElecGroups; ++kg)
        {
          const FT* fptr = F(ig, jg, kg);
          if (fptr == nullptr)
            continue;
          const FT& func = *fptr;

          for (int kind = 0; kind < elecs_in_cutoff(kg, iat).size(); ++kind)
          {
            const int kel = elecs_in_cutoff(kg, iat)[kind];
            if (kel >= jel)
              continue;

            const scalarT partner_ion_r     = elecs_in_cutoff_dist(kg, iat)[kind];
            const spatialT partner_ion_disp  = minusOne * elecs_in_cutoff_disp(kg, iat)[kind];
            const scalarT partner_ion_rinv = cunit / partner_ion_r;
            const spatialT partner_ion_u     = partner_ion_disp * partner_ion_rinv;

            const scalarT pair_r     = mover_dist_row[kel];
            const spatialT pair_disp  = mover_disp_row[kel];
            const scalarT pair_rinv = cunit / pair_r;
            const spatialT pair_u     = pair_disp * pair_rinv;

            const scalarT pair_dot_mover = dot(pair_u, mover_ion_u);
            const scalarT pair_dot_partner = dot(pair_u, partner_ion_u);

            func.tally_walker_energies(pair_r, mover_ion_r, partner_ion_r, per_ion_gradient, pair_hessian, d3);

            const scalarT da = pair_disp[mu] * pair_disp[nu] * pair_rinv;
            const scalarT dc = partner_ion_disp[mu] * partner_ion_disp[nu] * partner_ion_rinv;

            stress_accum -= per_ion_gradient[0] * da + per_ion_gradient[1] * db + per_ion_gradient[2] * dc;

            const scalarT dUa = pair_hessian(0, 0) * da + pair_hessian(0, 1) * db + pair_hessian(0, 2) * dc;
            const scalarT dUb = pair_hessian(0, 1) * da + pair_hessian(1, 1) * db + pair_hessian(1, 2) * dc;
            const scalarT dUc = pair_hessian(0, 2) * da + pair_hessian(1, 2) * db + pair_hessian(2, 2) * dc;

            spatialT pair_duhat = -(da * pair_rinv) * pair_u;
            pair_duhat[nu] += pair_u[mu];
            spatialT partner_ion_duhat = -(dc * partner_ion_rinv) * partner_ion_u;
            partner_ion_duhat[nu] += partner_ion_u[mu];

            G[jel] -= -dUa * pair_u - per_ion_gradient[0] * pair_duhat + dUb * mover_ion_u + per_ion_gradient[1] * mover_ion_duhat;
            G[kel] -= dUa * pair_u + per_ion_gradient[0] * pair_duhat + dUc * partner_ion_u + per_ion_gradient[2] * partner_ion_duhat;

            const scalarT pairD2 = d3[0](0, 0) * da + d3[0](0, 1) * db + d3[0](0, 2) * dc;
            const scalarT moverIonD2 = d3[0](1, 1) * da + d3[1](1, 1) * db + d3[1](1, 2) * dc;
            const scalarT partnerIonD2 = d3[0](2, 2) * da + d3[1](2, 2) * db + d3[2](2, 2) * dc;
            const scalarT crossPairMover = d3[0](0, 1) * da + d3[0](1, 1) * db + d3[0](1, 2) * dc;
            const scalarT crossPairPartner = d3[0](0, 2) * da + d3[0](1, 2) * db + d3[0](2, 2) * dc;

            const scalarT pair_curv = (dUa - per_ion_gradient[0] * da * pair_rinv) * pair_rinv;
            const scalarT mover_ion_curv = (dUb - per_ion_gradient[1] * db * mover_ion_rinv) * mover_ion_rinv;
            const scalarT partner_ion_curv = (dUc - per_ion_gradient[2] * dc * partner_ion_rinv) * partner_ion_rinv;

            const scalarT moverCrossDot = dot(pair_duhat, mover_ion_u) + dot(pair_u, mover_ion_duhat);
            const scalarT partnerCrossDot  = dot(pair_duhat, partner_ion_u) + dot(pair_u, partner_ion_duhat);

            const scalarT pair_d2_term = pairD2 + lap_factor * pair_curv;
            L[jel] -= pair_d2_term - const_two * (crossPairMover * pair_dot_mover + pair_hessian(0, 1) * moverCrossDot) + moverIonD2 + lap_factor * mover_ion_curv;
            L[kel] -= pair_d2_term + const_two * (crossPairPartner * pair_dot_partner + pair_hessian(0, 2) * partnerCrossDot) + partnerIonD2 + lap_factor * partner_ion_curv;
          }
        }
      }
    }
  }

  return ValueType(stress_accum);
}

template class ThreeBodyJastrowSoA<ThreeBodyFunctor3D>;

}
