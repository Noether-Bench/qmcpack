

#include "recipCorrelator.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <type_traits>
#include "CPU/unit_phase.h"
#include "CPU/math.hpp"
#include "SpatialSets/ProbeParticleSet.h"
#include "type_traits/CoerceToReal.h"

namespace simlib
{
namespace
{
inline bool isPositiveHalfIndex(int i, int j, int k)
{
  if (i > 0)
    return true;
  else if (i == 0)
  {
    if (j > 0)
      return true;
    else if ((j == 0) && (k > 0))
      return true;
  }
  return false;
}

FixedVector<MCTraits::FullReal, CORE_DIM> computeRecipVecHighPrec(const ParticleSystem& ion_pset_ptr,
                                                           const FixedVector<int, CORE_DIM>& idx)
{
  const auto& Gv = ion_pset_ptr.cellLattice().Gv;
  FixedVector<MCTraits::FullReal, CORE_DIM> recip_vec(0.0);
  for (int d = 0; d < CORE_DIM; ++d)
    for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
      recip_vec[cart_axis] += static_cast<MCTraits::FullReal>(idx[d]) * static_cast<MCTraits::FullReal>(Gv[d][cart_axis]);
  recip_vec *= static_cast<MCTraits::FullReal>(2.0 * M_PI);
  return recip_vec;
}
}

template<typename T>
recipCorrelator::TunableWeights<T>::TunableWeights(const std::string& id, const RecipVecSet& recip_set)
    : TunableObject(id),
      symmetry_groups_(recip_set.symmetry_groups),
      symmetry_weights_(recip_set.symmetry_groups.size()),
      unpacked_weights_(recip_set.GVectorList.size())
{
  for (size_t i = 0; i < symmetry_weights_.size(); ++i)
  {
    if constexpr (std::is_same_v<T, ComplexNum>)
    {
      std::stringstream label_real, label_imag;
      label_real << id << "_" << 2 * i;
      label_imag << id << "_" << 2 * i + 1;
      myParams.insert(label_real.str(), symmetry_weights_[i].real(), true, optimize::FUNCTOR_P);
      myParams.insert(label_imag.str(), symmetry_weights_[i].imag(), true, optimize::FUNCTOR_P);
    }
    else
    {
      std::stringstream name;
      name << id << "_" << i;
      myParams.insert(name.str(), symmetry_weights_[i], true, optimize::FUNCTOR_P);
    }
  }
}

template<typename T>
recipCorrelator::TunableWeights<T>::TunableWeights(const TunableWeights& old, const RecipVecSet& recip_set)
    : TunableObject(old.displayName()),
      symmetry_groups_(recip_set.symmetry_groups),
      symmetry_weights_(old.symmetry_weights_),
      unpacked_weights_(old.unpacked_weights_)
{
  myParams = old.myParams;
}

recipCorrelator::RecipVecSet recipCorrelator::buildRecipSet(const ParticleSystem& ion_pset_ptr,
                                                   WorkFloatType kc,
                                                   SymmetryMode k_symmetry_kind,
                                                   bool use_struct_factor)
{
  RecipVecSet result;
  if (kc <= WorkFloatType(0))
    return result;

  int ion_species_count = 0;
  for (int iat = 0; iat < ion_pset_ptr.particleCount(); iat++)
    ion_species_count = std::max(ion_species_count, ion_pset_ptr.SpeciesIndex[iat] + 1);

  const FullReal kmax_hp  = static_cast<FullReal>(kc);
  const FullReal kmax_sq_hp = kmax_hp * kmax_hp;
  std::array<int, CORE_DIM> top_index;
  for (int i = 0; i < CORE_DIM; i++)
  {
    HighPrecPos lattice_vec_hp;
    for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
      lattice_vec_hp[cart_axis] = static_cast<FullReal>(ion_pset_ptr.cellLattice().a(i)[cart_axis]);
    top_index[i] = 2 + static_cast<int>(std::floor(std::sqrt(dot(lattice_vec_hp, lattice_vec_hp)) * kmax_hp / (2.0 * M_PI)));
  }

  std::vector<HighPrecComplex> species_struct_factor(ion_species_count);
  for (int i = 0; i <= top_index[0]; i++)
    for (int j = -top_index[1]; j <= top_index[1]; j++)
      for (int k = -top_index[2]; k <= top_index[2]; k++)
      {
        if (isPositiveHalfIndex(i, j, k))
        {
          const RecipIndex idx(i, j, k);
          const HighPrecPos recip_vec_hp = computeRecipVecHighPrec(ion_pset_ptr, idx);
          if (dot(recip_vec_hp, recip_vec_hp) <= kmax_sq_hp)
          {
            bool include_recip_vec = !use_struct_factor;
            if (use_struct_factor)
            {
              computeStructFactor(ion_pset_ptr, ion_species_count, recip_vec_hp, species_struct_factor);
              for (int sp = 0; sp < ion_species_count; sp++)
                include_recip_vec = include_recip_vec || (std::norm(species_struct_factor[sp]) > 1.0e-12);
            }
            if (include_recip_vec)
            {
              result.GVectorList.push_back(PointVec(recip_vec_hp));
              result.recip_indices.push_back(idx);
              result.axis_limits[0] = std::max(result.axis_limits[0], std::abs(i));
              result.axis_limits[1] = std::max(result.axis_limits[1], std::abs(j));
              result.axis_limits[2] = std::max(result.axis_limits[2], std::abs(k));
            }
          }
        }
      }

  const size_t n_G = result.GVectorList.size();
  if (n_G == 0)
    return result;

  if (k_symmetry_kind == LATTICE_SYMMETRY)
  {
    struct RecipEntry
    {
      PointVec recip_vec;
      RecipIndex idx;
      FullReal G2;
      std::vector<FullReal> SG;
    };
    const size_t pair_total =
        (ion_species_count > 1) ? static_cast<size_t>(ion_species_count * (ion_species_count - 1) / 2) : 0;
    std::vector<RecipEntry> recip_entries(n_G);
    for (size_t m = 0; m < n_G; ++m)
    {
      const HighPrecPos recip_vec_hp = computeRecipVecHighPrec(ion_pset_ptr, result.recip_indices[m]);
      recip_entries[m].recip_vec           = result.GVectorList[m];
      recip_entries[m].idx             = result.recip_indices[m];
      recip_entries[m].G2              = dot(recip_vec_hp, recip_vec_hp);
      if (pair_total > 0)
      {
        recip_entries[m].SG.reserve(pair_total);
        computeStructFactor(ion_pset_ptr, ion_species_count, recip_vec_hp, species_struct_factor);
        for (int i = 0; i < ion_species_count; ++i)
          for (int j = i + 1; j < ion_species_count; ++j)
            recip_entries[m].SG.push_back(std::real(species_struct_factor[i] * std::conj(species_struct_factor[j])));
      }
    }
    const auto recipEntryLess = [](const RecipEntry& a, const RecipEntry& b) {
      if (std::abs(a.G2 - b.G2) > 1.0e-8)
        return a.G2 < b.G2;
      for (size_t p = 0; p < a.SG.size(); ++p)
        if (std::abs(a.SG[p] - b.SG[p]) > 1.0e-8)
          return a.SG[p] < b.SG[p];
      return false;
    };
    std::sort(recip_entries.begin(), recip_entries.end(), recipEntryLess);
    for (size_t m = 0; m < n_G; ++m)
    {
      result.GVectorList[m]        = recip_entries[m].recip_vec;
      result.recip_indices[m] = recip_entries[m].idx;
    }
    std::pair<int, int> group{0, 0};
    for (int i = 1; i < static_cast<int>(n_G); i++)
      if (!recipEntryLess(recip_entries[i], recip_entries[i - 1]) && !recipEntryLess(recip_entries[i - 1], recip_entries[i]))
        group.second = i;
      else
      {
        result.symmetry_groups.push_back(group);
        group = {i, i};
      }
    result.symmetry_groups.push_back(group);
  }
  else if (k_symmetry_kind == SPHERICAL_SYMM)
  {
    struct RecipEntry
    {
      PointVec recip_vec;
      RecipIndex idx;
      FullReal G2;
    };
    std::vector<RecipEntry> recip_entries(n_G);
    for (size_t m = 0; m < n_G; ++m)
    {
      const HighPrecPos recip_vec_hp = computeRecipVecHighPrec(ion_pset_ptr, result.recip_indices[m]);
      recip_entries[m]                 = {result.GVectorList[m], result.recip_indices[m], dot(recip_vec_hp, recip_vec_hp)};
    }
    std::sort(recip_entries.begin(), recip_entries.end(), [](const RecipEntry& a, const RecipEntry& b) { return a.G2 < b.G2; });
    for (size_t m = 0; m < n_G; ++m)
    {
      result.GVectorList[m]        = recip_entries[m].recip_vec;
      result.recip_indices[m] = recip_entries[m].idx;
    }
    FullReal current_shell_mag_sq = recip_entries[0].G2;
    std::pair<int, int> group{0, 0};
    for (size_t i = 1; i < n_G; i++)
    {
      const FullReal shell_mag_sq = recip_entries[i].G2;
      if (std::abs(shell_mag_sq - current_shell_mag_sq) < 1.0e-10)
        group.second = static_cast<int>(i);
      else
      {
        result.symmetry_groups.push_back(group);
        group    = {static_cast<int>(i), static_cast<int>(i)};
        current_shell_mag_sq = shell_mag_sq;
      }
    }
    result.symmetry_groups.push_back(group);
  }
  else if (k_symmetry_kind == UNSYMMETRIZED)
  {
    result.symmetry_groups.resize(n_G);
    for (size_t i = 0; i < n_G; i++)
      result.symmetry_groups[i] = {static_cast<int>(i), static_cast<int>(i)};
  }

  run_log() << "Using a total of " << n_G << " G-vectors in " << result.symmetry_groups.size() << " symmetry groups.\n";
  run_log() << "fourier_jastrow amplitude groups:\n";
  for (size_t i = 0; i < result.symmetry_groups.size(); i++)
  {
    run_log() << "  Group " << i << ":\n";
    for (int j = result.symmetry_groups[i].first; j <= result.symmetry_groups[i].second; j++)
      run_log() << "    " << result.GVectorList[j] << "    " << std::sqrt(dot(result.GVectorList[j], result.GVectorList[j]))
                << std::endl;
  }
  return result;
}

std::vector<int> recipCorrelator::buildVariableIndexMap(const RecipVecSet& recip_set, int stride)
{
  std::vector<int> variable_index_map(recip_set.GVectorList.size());
  int running_index = 0;
  for (const auto& [group_begin, group_end] : recip_set.symmetry_groups)
  {
    for (int i = group_begin; i <= group_end; ++i)
      variable_index_map[i] = running_index;
    running_index += stride;
  }
  return variable_index_map;
}

recipCorrelator::recipCorrelator(const ParticleSystem& ion_pset_ptr,
                             ParticleSystem& electron_particle_set,
                             const TermSettings& one_body,
                             const TermSettings& two_body)
    : PsiPart(electron_particle_set.displayName()),
      ion_set_(ion_pset_ptr),
      inv_volume_(static_cast<WorkFloatType>(1.0 / electron_particle_set.cellLattice().CellMeasure)),
      one_body_recip_set_(buildRecipSet(ion_pset_ptr, one_body.shells.k_cut, one_body.shells.sym_mode, true)),
      two_body_recip_set_(buildRecipSet(ion_pset_ptr, two_body.shells.k_cut, two_body.shells.sym_mode, false)),
      one_body_variable_index_map_(buildVariableIndexMap(one_body_recip_set_, 2)),
      two_body_variable_index_map_(buildVariableIndexMap(two_body_recip_set_, 1)),
      one_body_tunable_(one_body.tag.empty() ? "cG1" : one_body.tag, one_body_recip_set_),
      two_body_tunable_(two_body.tag.empty() ? "cG2" : two_body.tag, two_body_recip_set_),
      two_body_struct_factor_(two_body_recip_set_.GVectorList.size()),
      one_body_per_elec_(electron_particle_set.particleCount(), WorkFloatType(0)),
      one_body_recip_phasors_(one_body_recip_set_.GVectorList.size()),
      two_body_recip_phasors_new_(two_body_recip_set_.GVectorList.size()),
      two_body_recip_phasors_old_(two_body_recip_set_.GVectorList.size())
{
  if (one_body.spin_resolved)
    run_log() << "One-body k-space Correlator is spin-dependent.\n";
  if (two_body.spin_resolved)
    run_log() << "Two-body k-space Correlator is spin-dependent.\n";

  resizeAngleTables();
}

recipCorrelator::recipCorrelator(const recipCorrelator& old)
    : PsiPart(old.estimator_name_),
      ion_set_(old.ion_set_),
      inv_volume_(old.inv_volume_),
      one_body_recip_set_(old.one_body_recip_set_),
      two_body_recip_set_(old.two_body_recip_set_),
      one_body_variable_index_map_(old.one_body_variable_index_map_),
      two_body_variable_index_map_(old.two_body_variable_index_map_),
      one_body_tunable_(old.one_body_tunable_, one_body_recip_set_),
      two_body_tunable_(old.two_body_tunable_, two_body_recip_set_),
      two_body_struct_factor_(old.two_body_struct_factor_),
      one_body_per_elec_(old.one_body_per_elec_),
      one_body_recip_phasors_(old.one_body_recip_phasors_.size()),
      two_body_recip_phasors_new_(old.two_body_recip_phasors_new_.size()),
      two_body_recip_phasors_old_(old.two_body_recip_phasors_old_.size())
{
  resizeAngleTables();
}

void recipCorrelator::resizeAngleTables()
{
  for (int d = 0; d < CORE_DIM; ++d)
  {
    const int max_mode = std::max(one_body_recip_set_.axis_limits[d], two_body_recip_set_.axis_limits[d]);
    angle_1d_[d].resize(max_mode + 1);
    phasor_1d_[d].resize(2 * max_mode + 1);
  }
}

void recipCorrelator::computeStructFactor(const ParticleSystem& ion_pset_ptr,
                                    int ion_species_count,
                                    const HighPrecPos& recip_vec,
                                    std::vector<HighPrecComplex>& species_struct_factor)
{
  for (int i = 0; i < ion_species_count; i++)
    species_struct_factor[i] = HighPrecComplex();
  for (int iat = 0; iat < ion_pset_ptr.particleCount(); iat++)
  {
    HighPrecPos r;
    for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
      r[cart_axis] = static_cast<FullReal>(ion_pset_ptr.R[iat][cart_axis]);
    const FullReal wave_angle = dot(r, recip_vec);
    const int id                 = ion_pset_ptr.SpeciesIndex[iat];
    species_struct_factor[id] += HighPrecComplex(std::cos(wave_angle), std::sin(wave_angle));
  }
}

recipCorrelator::LogPsiValue recipCorrelator::computeLogValue(const ParticleSystem& P,
                                                   ParticleSystem::ParticleDerivVec& G,
                                                   ParticleSystem::ParticleSecondDeriv& L)
{
  const int electron_tally   = P.particleCount();
  const size_t two_body_count = two_body_recip_set_.GVectorList.size();
  for (size_t i = 0; i < two_body_count; i++)
    two_body_struct_factor_[i] = ComplexNum();
  for (int iat = 0; iat < electron_tally; iat++)
  {
    fillRecipPhasors(P.R[iat], two_body_recip_set_, two_body_recip_phasors_new_);
    for (size_t iG = 0; iG < two_body_count; iG++)
      two_body_struct_factor_[iG] += two_body_recip_phasors_new_[iG];
  }
  return computeLogGradLap(P, G, L, false);
}

recipCorrelator::LogPsiValue recipCorrelator::computeLogGradLap(const ParticleSystem& P,
                                                  ParticleSystem::ParticleDerivVec& G,
                                                  ParticleSystem::ParticleSecondDeriv& L,
                                                  bool fullrecompute)
{
  if (fullrecompute)
    return computeLogValue(P, G, L);

  WorkFloatType j1(0), j2(0);
  const int electron_tally           = P.particleCount();
  const size_t one_body_count         = one_body_recip_set_.GVectorList.size();
  const size_t two_body_count         = two_body_recip_set_.GVectorList.size();
  const auto& one_body_weights = one_body_tunable_.param_vec();
  const auto& two_body_weights = two_body_tunable_.param_vec();
  const ComplexNum eye(0, 1);

  for (size_t i = 0; i < two_body_count; i++)
    j2 += two_body_weights[i] * norm(two_body_struct_factor_[i]);
  j2 *= inv_volume_;

  for (int iat = 0; iat < electron_tally; iat++)
  {
    WorkFloatType one_body_val_iat(0);
    SpatialDeriv particle_grad(0);
    WorkFloatType particle_lap(0);
    fillRecipPhasors(P.R[iat], one_body_recip_set_, one_body_recip_phasors_);
    for (size_t i = 0; i < one_body_count; i++)
    {
      const ComplexNum z = one_body_weights[i] * simlib::conj(one_body_recip_phasors_[i]);
      one_body_val_iat += real(z);
      particle_grad += -real(z * eye) * one_body_recip_set_.GVectorList[i];
      particle_lap += -dot(one_body_recip_set_.GVectorList[i], one_body_recip_set_.GVectorList[i]) * real(z);
    }
    one_body_val_iat *= inv_volume_;
    one_body_per_elec_[iat] = one_body_val_iat;
    j1 += one_body_val_iat;

    fillRecipPhasors(P.R[iat], two_body_recip_set_, two_body_recip_phasors_new_);
    for (size_t i = 0; i < two_body_count; i++)
    {
      const PointVec& recip_vec = two_body_recip_set_.GVectorList[i];
      const ComplexNum z  = two_body_recip_phasors_new_[i];
      const WorkFloatType c2    = WorkFloatType(2) * two_body_weights[i];
      particle_grad += -c2 * recip_vec * imag(simlib::conj(two_body_struct_factor_[i]) * z);
      particle_lap += c2 * dot(recip_vec, recip_vec) * (-real(z * simlib::conj(two_body_struct_factor_[i])) + WorkFloatType(1));
    }
    G[iat] += inv_volume_ * particle_grad;
    L[iat] += inv_volume_ * particle_lap;
  }
  log_amplitude_ = j1 + j2;
  return log_amplitude_;
}

void recipCorrelator::gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs)
{
  if (!one_body_recip_set_.GVectorList.empty())
    optim_object_refs.push_back(one_body_tunable_);
  if (!two_body_recip_set_.GVectorList.empty())
    optim_object_refs.push_back(two_body_tunable_);
}

template<typename T>
void recipCorrelator::TunableWeights<T>::applyParamValuesExclusive(const TunableParamSet& active)
{
  int ii = 0;
  for (size_t i = 0; i < symmetry_weights_.size(); ++i)
  {
    if constexpr (std::is_same_v<T, ComplexNum>)
    {
      const int slot_real = myParams.mirror_sign(ii);
      if (slot_real >= 0)
      {
        myParams[ii]     = active[slot_real];
        symmetry_weights_[i] = ComplexNum(std::real(myParams[ii]), symmetry_weights_[i].imag());
        ii++;
      }
      const int slot_imag = myParams.mirror_sign(ii);
      if (slot_imag >= 0)
      {
        myParams[ii]     = active[slot_imag];
        symmetry_weights_[i] = ComplexNum(symmetry_weights_[i].real(), std::real(myParams[ii]));
        ii++;
      }
    }
    else
    {
      const int loc = myParams.mirror_sign(ii);
      if (loc >= 0)
      {
        myParams[ii]     = active[loc];
        symmetry_weights_[i] = std::real(myParams[ii]);
      }
      ii++;
    }
  }
  broadcastGroupWeights();
}

void recipCorrelator::syncVariableIndices(const TunableParamSet& active)
{
  one_body_tunable_.syncVariableIndices(active);
  two_body_tunable_.syncVariableIndices(active);
}

template<typename T>
void recipCorrelator::TunableWeights<T>::broadcastGroupWeights()
{
  for (size_t g = 0; g < symmetry_groups_.size(); ++g)
    for (int i = symmetry_groups_[g].first; i <= symmetry_groups_[g].second; ++i)
      unpacked_weights_[i] = symmetry_weights_[g];
}

template<typename T>
void recipCorrelator::TunableWeights<T>::assignWeights(const std::vector<WorkFloatType>& param_vec, const char* label)
{
  constexpr size_t stride = std::is_same_v<T, ComplexNum> ? 2 : 1;
  const size_t expected_coef_count   = stride * symmetry_weights_.size();
  int kk                  = 0;
  if (param_vec.size() != expected_coef_count)
  {
    run_warning() << "Warning!  Wrong number of amplitudes specified in "
                  << "recipCorrelator's " << label << " expansion_weights_tag.\n"
                  << param_vec.size() << " were specified.  Should have been " << expected_coef_count << std::endl;
    for (size_t i = 0; i < symmetry_weights_.size(); ++i)
    {
      symmetry_weights_[i] = T();
      for (size_t s = 0; s < stride; ++s)
        myParams[kk++] = 0.0;
    }
  }
  else
  {
    for (size_t i = 0; i < symmetry_weights_.size(); ++i)
    {
      if constexpr (std::is_same_v<T, ComplexNum>)
      {
        symmetry_weights_[i] = ComplexNum(param_vec[2 * i + 0], param_vec[2 * i + 1]);
        myParams[kk++]   = param_vec[2 * i + 0];
        myParams[kk++]   = param_vec[2 * i + 1];
      }
      else
      {
        symmetry_weights_[i] = param_vec[i];
        myParams[kk++]   = param_vec[i];
      }
    }
  }
  broadcastGroupWeights();
}

template<typename T>
bool recipCorrelator::TunableWeights<T>::anyVarActive() const
{
  for (int k = 0; k < myParams.size(); ++k)
    if (myParams.mirror_sign(k) >= 0)
      return true;
  return false;
}

void recipCorrelator::fillRecipPhasors(const PointVec& r, const RecipVecSet& recip_set, std::vector<ComplexNum>& recipPhasors)
{
  const size_t n_G = recip_set.recip_indices.size();
  if (n_G == 0)
    return;

  const auto& Gv = ion_set_.cellLattice().Gv;
  ComplexNum* phasor_planes[CORE_DIM];
  for (int d = 0; d < CORE_DIM; ++d)
  {
    const int max_mode      = recip_set.axis_limits[d];
    const WorkFloatType theta = static_cast<WorkFloatType>(2.0 * M_PI) * dot(Gv[d], r);
    WorkFloatType* phi        = angle_1d_[d].data();
    for (int n = 0; n <= max_mode; ++n)
      phi[n] = static_cast<WorkFloatType>(n) * theta;
    ComplexNum* z0 = phasor_1d_[d].data() + max_mode;
    eval_unit_phase(max_mode + 1, phi, z0);
    for (int n = 1; n <= max_mode; ++n)
      z0[-n] = simlib::conj(z0[n]);
    phasor_planes[d] = z0;
  }

  const ComplexNum* z0 = phasor_planes[0];
  const ComplexNum* z1 = phasor_planes[1];
  const ComplexNum* z2 = phasor_planes[2];
  for (size_t i = 0; i < n_G; ++i)
  {
    const auto& idx = recip_set.recip_indices[i];
    recipPhasors[i]        = z0[idx[0]] * z1[idx[1]] * z2[idx[2]];
  }
}

void recipCorrelator::assignWeights(std::vector<WorkFloatType>& one_body_weights, std::vector<WorkFloatType>& two_body_weights)
{
  one_body_tunable_.assignWeights(one_body_weights, "one-body");
  two_body_tunable_.assignWeights(two_body_weights, "two-body");
}


recipCorrelator::SpatialDeriv recipCorrelator::computeGradient(ParticleSystem& P, int iat)
{
  recipCorrelator::SpatialDeriv per_ion_gradient(0);
  const ComplexNum eye(0, 1);
  const PointVec& r(P.R[iat]);
  const size_t one_body_count         = one_body_recip_set_.GVectorList.size();
  const auto& one_body_weights = one_body_tunable_.param_vec();
  fillRecipPhasors(r, one_body_recip_set_, one_body_recip_phasors_);
  for (size_t i = 0; i < one_body_count; i++)
  {
    const ComplexNum z = one_body_weights[i] * simlib::conj(one_body_recip_phasors_[i]);
    per_ion_gradient += -real(z * eye) * one_body_recip_set_.GVectorList[i];
  }
  const size_t two_body_count         = two_body_recip_set_.GVectorList.size();
  const auto& two_body_weights = two_body_tunable_.param_vec();
  fillRecipPhasors(r, two_body_recip_set_, two_body_recip_phasors_new_);
  for (size_t i = 0; i < two_body_count; i++)
  {
    const PointVec& recip_vec = two_body_recip_set_.GVectorList[i];
    const ComplexNum z  = two_body_recip_phasors_new_[i];
    per_ion_gradient += -WorkFloatType(2) * recip_vec * two_body_weights[i] * imag(simlib::conj(two_body_struct_factor_[i]) * z);
  }
  return inv_volume_ * per_ion_gradient;
}

recipCorrelator::WaveAmplitude recipCorrelator::ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient)
{
  const ComplexNum eye(0, 1);
  WorkFloatType one_body_val_new(0), dj2(0);
  SpatialDeriv per_ion_gradient(0);
  const WorkFloatType one_body_val_old = one_body_per_elec_[iat];
  const PointVec &proposed_pos(P.getActivePosition()), &current_pos(P.R[iat]);
  const size_t one_body_count         = one_body_recip_set_.GVectorList.size();
  const auto& one_body_weights = one_body_tunable_.param_vec();
  fillRecipPhasors(proposed_pos, one_body_recip_set_, one_body_recip_phasors_);
  for (size_t i = 0; i < one_body_count; i++)
  {
    const ComplexNum z = one_body_weights[i] * simlib::conj(one_body_recip_phasors_[i]);
    one_body_val_new += real(z);
    per_ion_gradient += -real(z * eye) * one_body_recip_set_.GVectorList[i];
  }
  const size_t two_body_count         = two_body_recip_set_.GVectorList.size();
  const auto& two_body_weights = two_body_tunable_.param_vec();
  fillRecipPhasors(current_pos, two_body_recip_set_, two_body_recip_phasors_old_);
  fillRecipPhasors(proposed_pos, two_body_recip_set_, two_body_recip_phasors_new_);
  for (size_t i = 0; i < two_body_count; i++)
  {
    const ComplexNum struct_factor_old = two_body_struct_factor_[i];
    const ComplexNum de      = two_body_recip_phasors_new_[i] - two_body_recip_phasors_old_[i];
    const ComplexNum struct_factor_new = struct_factor_old + de;
    const WorkFloatType c          = two_body_weights[i];
    dj2 += c * (std::norm(de) + WorkFloatType(2) * std::real(simlib::conj(struct_factor_old) * de));
    per_ion_gradient += -WorkFloatType(2) * c * two_body_recip_set_.GVectorList[i] * imag(simlib::conj(struct_factor_new) * two_body_recip_phasors_new_[i]);
  }
  one_body_val_new *= inv_volume_;
  dj2 *= inv_volume_;
  single_move_gradient += inv_volume_ * per_ion_gradient;
  queued_one_body_val_new_    = one_body_val_new;
  queued_log_ratio_ = (one_body_val_new - one_body_val_old) + dj2;
  return std::exp(static_cast<WaveAmplitude>(queued_log_ratio_));
}

recipCorrelator::WaveAmplitude recipCorrelator::ratio(ParticleSystem& P, int iat)
{
  WorkFloatType one_body_val_new(0), dj2(0);
  const WorkFloatType one_body_val_old = one_body_per_elec_[iat];
  const PointVec &proposed_pos(P.getActivePosition()), &current_pos(P.R[iat]);
  const size_t one_body_count         = one_body_recip_set_.GVectorList.size();
  const auto& one_body_weights = one_body_tunable_.param_vec();
  fillRecipPhasors(proposed_pos, one_body_recip_set_, one_body_recip_phasors_);
  for (size_t i = 0; i < one_body_count; i++)
    one_body_val_new += real(one_body_weights[i] * simlib::conj(one_body_recip_phasors_[i]));
  const size_t two_body_count         = two_body_recip_set_.GVectorList.size();
  const auto& two_body_weights = two_body_tunable_.param_vec();
  fillRecipPhasors(current_pos, two_body_recip_set_, two_body_recip_phasors_old_);
  fillRecipPhasors(proposed_pos, two_body_recip_set_, two_body_recip_phasors_new_);
  for (size_t i = 0; i < two_body_count; i++)
  {
    const ComplexNum de = two_body_recip_phasors_new_[i] - two_body_recip_phasors_old_[i];
    dj2 += two_body_weights[i] * (std::norm(de) + WorkFloatType(2) * std::real(simlib::conj(two_body_struct_factor_[i]) * de));
  }
  one_body_val_new *= inv_volume_;
  dj2 *= inv_volume_;
  queued_one_body_val_new_    = one_body_val_new;
  queued_log_ratio_ = (one_body_val_new - one_body_val_old) + dj2;
  return std::exp(static_cast<WaveAmplitude>(queued_log_ratio_));
}

void recipCorrelator::computeRatios(const ProbeParticleSet& VP, std::vector<recipCorrelator::ValueType>& ratio_values)
{
  const int ref_particle_index         = VP.refParticleIndex;
  const WorkFloatType one_body_val_old      = one_body_per_elec_[ref_particle_index];
  const size_t one_body_count         = one_body_recip_set_.GVectorList.size();
  const size_t two_body_count         = two_body_recip_set_.GVectorList.size();
  const auto& one_body_weights = one_body_tunable_.param_vec();
  const auto& two_body_weights = two_body_tunable_.param_vec();

  fillRecipPhasors(VP.getBasePS().R[ref_particle_index], two_body_recip_set_, two_body_recip_phasors_old_);

  for (size_t k = 0; k < ratio_values.size(); ++k)
  {
    const PointVec& proposed_pos = VP.R[k];
    WorkFloatType one_body_val_new(0);
    fillRecipPhasors(proposed_pos, one_body_recip_set_, one_body_recip_phasors_);
    for (size_t i = 0; i < one_body_count; ++i)
      one_body_val_new += real(one_body_weights[i] * simlib::conj(one_body_recip_phasors_[i]));

    WorkFloatType dj2(0);
    fillRecipPhasors(proposed_pos, two_body_recip_set_, two_body_recip_phasors_new_);
    for (size_t i = 0; i < two_body_count; ++i)
    {
      const ComplexNum de = two_body_recip_phasors_new_[i] - two_body_recip_phasors_old_[i];
      dj2 += two_body_weights[i] * (std::norm(de) + WorkFloatType(2) * std::real(simlib::conj(two_body_struct_factor_[i]) * de));
    }
    ratio_values[k] = std::exp((inv_volume_ * (one_body_val_new + dj2)) - one_body_val_old);
  }
}

void recipCorrelator::computeRatiosAllToOne(ParticleSystem& P, std::vector<recipCorrelator::ValueType>& ratio_values)
{
  WorkFloatType one_body_val_new(0);
  const PointVec& proposed_pos(P.getActivePosition());
  const size_t one_body_count         = one_body_recip_set_.GVectorList.size();
  const auto& one_body_weights = one_body_tunable_.param_vec();
  fillRecipPhasors(proposed_pos, one_body_recip_set_, one_body_recip_phasors_);
  for (size_t i = 0; i < one_body_count; i++)
    one_body_val_new += real(one_body_weights[i] * simlib::conj(one_body_recip_phasors_[i]));
  one_body_val_new *= inv_volume_;
  const size_t two_body_count         = two_body_recip_set_.GVectorList.size();
  const auto& two_body_weights = two_body_tunable_.param_vec();
  fillRecipPhasors(proposed_pos, two_body_recip_set_, two_body_recip_phasors_new_);
  const int electron_tally = P.particleCount();
  for (int n = 0; n < electron_tally; n++)
  {
    WorkFloatType dj2(0);
    const WorkFloatType one_body_val_old = one_body_per_elec_[n];
    const PointVec& current_pos(P.R[n]);
    fillRecipPhasors(current_pos, two_body_recip_set_, two_body_recip_phasors_old_);
    for (size_t i = 0; i < two_body_count; i++)
    {
      const ComplexNum de = two_body_recip_phasors_new_[i] - two_body_recip_phasors_old_[i];
      dj2 += two_body_weights[i] * (std::norm(de) + WorkFloatType(2) * std::real(simlib::conj(two_body_struct_factor_[i]) * de));
    }
    ratio_values[n] = std::exp((one_body_val_new - one_body_val_old) + inv_volume_ * dj2);
  }
}


std::unique_ptr<PsiPart> recipCorrelator::makeReplica(ParticleSystem& tqp) const
{
  return std::unique_ptr<PsiPart>(new recipCorrelator(*this));
}

void recipCorrelator::revertMove(int iat)
{
  queued_log_ratio_ = 0;
  queued_one_body_val_new_    = 0;
}

void recipCorrelator::commitMove(ParticleSystem& P, int iat, bool allow_delayed_update)
{
  for (size_t i = 0; i < two_body_recip_phasors_new_.size(); i++)
    two_body_struct_factor_[i] += two_body_recip_phasors_new_[i] - two_body_recip_phasors_old_[i];
  one_body_per_elec_[iat] = queued_one_body_val_new_;
  log_amplitude_ += queued_log_ratio_;
}

void recipCorrelator::declareWalkerFields(ParticleSystem& P, StateBufferType& buf)
{
  if (Wf_buffer_nbytes == 0)
  {
    Wf_buffer_nbytes = buf.current();
    buf.add(two_body_struct_factor_.data(), two_body_struct_factor_.data() + two_body_struct_factor_.size());
    buf.add(one_body_per_elec_.data(), one_body_per_elec_.data() + one_body_per_elec_.size());
    Wf_buffer_nbytes = buf.current() - Wf_buffer_nbytes;
  }
  else
  {
    buf.forward(Wf_buffer_nbytes);
  }
}

recipCorrelator::LogPsiValue recipCorrelator::packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute)
{
  log_amplitude_ = computeLogGradLap(P, P.G, P.L, fullrecompute);
  buf.put(two_body_struct_factor_.data(), two_body_struct_factor_.data() + two_body_struct_factor_.size());
  buf.put(one_body_per_elec_.data(), one_body_per_elec_.data() + one_body_per_elec_.size());
  return log_amplitude_;
}

void recipCorrelator::readStateFromBuffer(ParticleSystem& P, StateBufferType& buf)
{
  buf.get(two_body_struct_factor_.data(), two_body_struct_factor_.data() + two_body_struct_factor_.size());
  buf.get(one_body_per_elec_.data(), one_body_per_elec_.data() + one_body_per_elec_.size());
}

bool recipCorrelator::put(xmlNodePtr cur) { return true; }

void recipCorrelator::dumpOneBodyTable(std::ostream& os)
{
  const auto& param_vec = one_body_tunable_.param_vec();
  for (size_t i = 0; i < param_vec.size(); i++)
  {
    const PointVec PrintedRecipVec      = one_body_recip_set_.GVectorList[i];
    const ComplexNum weights_tag = param_vec[i];
    os << std::fixed << std::setprecision(6) << std::setw(12) << PrintedRecipVec[0] << std::setw(12) << PrintedRecipVec[1] << std::setw(12)
       << PrintedRecipVec[2] << std::setw(24) << weights_tag.real() << std::setw(24) << weights_tag.imag() << std::endl;
  }
}

void recipCorrelator::dumpTwoBodyTable(std::ostream& os)
{
  const auto& param_vec = two_body_tunable_.param_vec();
  for (size_t i = 0; i < param_vec.size(); i++)
  {
    const PointVec PrintedRecipVec      = two_body_recip_set_.GVectorList[i];
    const ComplexNum weights_tag = param_vec[i];
    os << std::fixed << std::setprecision(6) << std::setw(12) << PrintedRecipVec[0] << std::setw(12) << PrintedRecipVec[1] << std::setw(12)
       << PrintedRecipVec[2] << std::setw(24) << weights_tag.real() << std::setw(24) << weights_tag.imag() << std::endl;
  }
}

void recipCorrelator::collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& active, Vector<ValueType>& logpsi_param_derivs)
{
  const int electron_tally = P.particleCount();

  if (one_body_tunable_.anyVarActive())
  {
    const ComplexNum eye(0, 1);
    const size_t one_body_count = one_body_recip_set_.GVectorList.size();
    for (int iat = 0; iat < electron_tally; iat++)
    {
      fillRecipPhasors(P.R[iat], one_body_recip_set_, one_body_recip_phasors_);
      for (size_t i = 0; i < one_body_count; i++)
      {
        const int kk = one_body_tunable_.activeSlot(one_body_variable_index_map_[i]);
        if (kk >= 0)
        {
          const ComplexNum z = simlib::conj(one_body_recip_phasors_[i]);
          logpsi_param_derivs[kk] += ValueType(inv_volume_ * real(z));
          logpsi_param_derivs[kk + 1] += ValueType(inv_volume_ * real(eye * z));
        }
      }
    }
  }

  if (two_body_tunable_.anyVarActive())
  {
    const size_t two_body_count = two_body_recip_set_.GVectorList.size();
    for (size_t i = 0; i < two_body_count; i++)
      two_body_struct_factor_[i] = ComplexNum();
    for (int iat = 0; iat < electron_tally; iat++)
    {
      fillRecipPhasors(P.R[iat], two_body_recip_set_, two_body_recip_phasors_new_);
      for (size_t iG = 0; iG < two_body_count; iG++)
        two_body_struct_factor_[iG] += two_body_recip_phasors_new_[iG];
    }
    for (size_t i = 0; i < two_body_count; i++)
    {
      const int kk = two_body_tunable_.activeSlot(two_body_variable_index_map_[i]);
      if (kk >= 0)
        logpsi_param_derivs[kk] += ValueType(inv_volume_ * norm(two_body_struct_factor_[i]));
    }
  }
}

void recipCorrelator::collectOptimizerDerivs(ParticleSystem& P,
                                        const TunableParamSet& active,
                                        Vector<ValueType>& logpsi_param_derivs,
                                        Vector<ValueType>& param_deriv_local_op)
{
  const int electron_tally = P.particleCount();
  WorkFloatType grad_proj;

  if (one_body_tunable_.anyVarActive())
  {
    const ComplexNum eye(0, 1);
    const size_t one_body_count = one_body_recip_set_.GVectorList.size();
    for (int iat = 0; iat < electron_tally; iat++)
    {
      fillRecipPhasors(P.R[iat], one_body_recip_set_, one_body_recip_phasors_);
      for (size_t i = 0; i < one_body_count; i++)
      {
        const int kk = one_body_tunable_.activeSlot(one_body_variable_index_map_[i]);
        if (kk >= 0)
        {
          const ComplexNum z = simlib::conj(one_body_recip_phasors_[i]);
          logpsi_param_derivs[kk] += ValueType(inv_volume_ * real(z));
          coerceToReal(dot(P.G[iat], one_body_recip_set_.GVectorList[i]), grad_proj);
          param_deriv_local_op[kk] +=
              ValueType(WorkFloatType(0.5) * inv_volume_ * dot(one_body_recip_set_.GVectorList[i], one_body_recip_set_.GVectorList[i]) * real(z) +
                        inv_volume_ * real(z * eye) * grad_proj);
          logpsi_param_derivs[kk + 1] += ValueType(inv_volume_ * real(eye * z));
          param_deriv_local_op[kk + 1] +=
              ValueType(WorkFloatType(0.5) * inv_volume_ * dot(one_body_recip_set_.GVectorList[i], one_body_recip_set_.GVectorList[i]) * real(eye * z) -
                        inv_volume_ * real(z) * grad_proj);
        }
      }
    }
  }

  if (two_body_tunable_.anyVarActive())
  {
    const size_t two_body_count = two_body_recip_set_.GVectorList.size();
    for (size_t i = 0; i < two_body_count; i++)
      two_body_struct_factor_[i] = ComplexNum();
    for (int iat = 0; iat < electron_tally; iat++)
    {
      fillRecipPhasors(P.R[iat], two_body_recip_set_, two_body_recip_phasors_new_);
      for (size_t iG = 0; iG < two_body_count; iG++)
        two_body_struct_factor_[iG] += two_body_recip_phasors_new_[iG];
    }
    for (size_t i = 0; i < two_body_count; i++)
    {
      const int kk = two_body_tunable_.activeSlot(two_body_variable_index_map_[i]);
      if (kk >= 0)
      {
        const WorkFloatType struct_factor_norm = norm(two_body_struct_factor_[i]);
        logpsi_param_derivs[kk] += ValueType(inv_volume_ * struct_factor_norm);
        param_deriv_local_op[kk] -=
            ValueType(inv_volume_ * dot(two_body_recip_set_.GVectorList[i], two_body_recip_set_.GVectorList[i]) * (WorkFloatType(electron_tally) - struct_factor_norm));
      }
    }
    for (int iat = 0; iat < electron_tally; iat++)
    {
      fillRecipPhasors(P.R[iat], two_body_recip_set_, two_body_recip_phasors_new_);
      for (size_t i = 0; i < two_body_count; i++)
      {
        const int kk = two_body_tunable_.activeSlot(two_body_variable_index_map_[i]);
        if (kk >= 0)
        {
          coerceToReal(dot(P.G[iat], two_body_recip_set_.GVectorList[i]), grad_proj);
          param_deriv_local_op[kk] += ValueType(inv_volume_ * WorkFloatType(2) * grad_proj *
                                        imag(simlib::conj(two_body_struct_factor_[i]) * two_body_recip_phasors_new_[i]));
        }
      }
    }
  }
}

}
