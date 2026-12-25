

#include "KSpaceGrid.h"
#include <map>
#include <cstdint>
#include "Transport/MpiContext.h"
#include "PeriodicCoulombSingleton.h"
#include "MiscTools/mc_run_state.h"

namespace simlib
{


template<typename ELEM_TYPE>
int KSpaceGridT<ELEM_TYPE>::getOppositeIndex(int k) const
{
  assert(k < opp_index.size());
  return opp_index[k];
}

template<typename ELEM_TYPE>
void KSpaceGridT<ELEM_TYPE>::updateKGrid(const PeriodicCell& sim_cell,
                                     HighPrecNumber kc,
                                     unsigned ndim,
                                     const SpatialLocation& k_twist,
                                     bool sphericalCut)
{
  cutoff_norm = kc;
  twist_shift_  = k_twist;
  if (cutoff_norm <= 0.0)
  {
    RUN_ABORT("  Illegal cutoff for KSpaceGrid");
  }
  estimateIndexBounds(sim_cell, ndim);
  BuildKGrid(sim_cell, k_twist, sphericalCut);

  run_log() << "  KSpaceGrid initialised with cutoff " << cutoff_norm << std::endl;
  run_log() << "   # of K-shell  = " << shell_bounds.size() << std::endl;
  run_log() << "   # of K anchor_points = " << k_idx_.size() << std::endl;
  run_log() << std::endl;
}

template<typename ELEM_TYPE>
void KSpaceGridT<ELEM_TYPE>::estimateIndexBounds(const PeriodicCell& sim_cell, unsigned ndim)
{
  for (int i = 0; i < DIM; i++)
    k_mesh_extent[i] = static_cast<int>(std::floor(std::sqrt(dot(sim_cell.a(i), sim_cell.a(i))) * cutoff_norm / (2 * M_PI))) + 1;

  k_mesh_extent[DIM] = k_mesh_extent[0];
  for (int i = 1; i < DIM; ++i)
    k_mesh_extent[DIM] = std::max(k_mesh_extent[i], k_mesh_extent[DIM]);

  if (PeriodicCoulombSingleton::isSlabMode())
  {
    run_log() << "  No kspace sum perpendicular to slab " << std::endl;
    k_mesh_extent[2] = 0;
  }
  if (ndim < 3)
  {
    run_log() << "  No kspace sum along z " << std::endl;
    k_mesh_extent[2] = 0;
  }
  if (ndim < 2)
    k_mesh_extent[1] = 0;
}

template<typename ELEM_TYPE>
void KSpaceGridT<ELEM_TYPE>::BuildKGrid(const PeriodicCell& sim_cell,
                                    const SpatialLocation& k_twist,
                                    bool sphericalCut)
{
  FixedVector<int, DIM + 1> ObservedMaxIndex;
  FixedVector<int, DIM> index_vec;
  std::vector<FixedVector<int, DIM>> k_idx_tmp;
  std::vector<SpatialLocation> recip_vecs_tmp;
  std::vector<HighPrecNumber> norm_sq_tmp;
  if (sphericalCut)
  {
    const HighPrecNumber cutoff_sq = cutoff_norm * cutoff_norm;
    for (int i = -k_mesh_extent[0]; i <= k_mesh_extent[0]; i++)
    {
      index_vec[0] = i;
      for (int j = -k_mesh_extent[1]; j <= k_mesh_extent[1]; j++)
      {
        index_vec[1] = j;
        for (int k = -k_mesh_extent[2]; k <= k_mesh_extent[2]; k++)
        {
          index_vec[2] = k;
          if (i == 0 && j == 0 && k == 0)
            continue;
          auto cart_vec = sim_cell.frac_k_to_cart(index_vec + k_twist);
          const auto vec_sq = dot(cart_vec, cart_vec);
          if (vec_sq > cutoff_sq)
            continue;
          k_idx_tmp.push_back(index_vec);
          recip_vecs_tmp.push_back(cart_vec);
          norm_sq_tmp.push_back(vec_sq);
          for (int cart_axis = 0; cart_axis < 3; cart_axis++)
            if (std::abs(index_vec[cart_axis]) > ObservedMaxIndex[cart_axis])
              ObservedMaxIndex[cart_axis] = std::abs(index_vec[cart_axis]);
        }
      }
    }
  }
  else
  {
    const int i_span = k_mesh_extent[0] * 2;
    const int j_span = k_mesh_extent[1] * 2;
    const int k_span = k_mesh_extent[2] * 2;
    for (int i = 0; i < i_span; i++)
    {
      index_vec[0] = i;
      if (index_vec[0] > k_mesh_extent[0])
        index_vec[0] -= i_span;
      for (int j = 0; j < j_span; j++)
      {
        index_vec[1] = j;
        if (index_vec[1] > k_mesh_extent[1])
          index_vec[1] -= j_span;
        for (int k = 0; k < k_span; k++)
        {
          index_vec[2] = k;
          if (index_vec[2] > k_mesh_extent[2])
            index_vec[2] -= k_span;
          auto cart_vec   = sim_cell.frac_k_to_cart(index_vec);
          const auto vec_sq = dot(cart_vec, cart_vec);
          k_idx_tmp.push_back(index_vec);
          recip_vecs_tmp.push_back(cart_vec);
          norm_sq_tmp.push_back(vec_sq);
        }
      }
    }
    ObservedMaxIndex[0] = k_mesh_extent[0];
    ObservedMaxIndex[1] = k_mesh_extent[1];
    ObservedMaxIndex[2] = k_mesh_extent[2];
  }

  num_pts = k_idx_tmp.size();
  std::map<int64_t, std::vector<int>*> shells_by_norm;
  for (int ik = 0; ik < num_pts; ik++)
  {
    const int64_t norm_key = static_cast<int64_t>(norm_sq_tmp[ik] * 10000000);
    auto it(shells_by_norm.find(norm_key));
    if (it == shells_by_norm.end())
    {
      std::vector<int>* new_bucket = new std::vector<int>;
      shells_by_norm[norm_key]       = new_bucket;
      new_bucket->push_back(ik);
    }
    else
    {
      (*it).second->push_back(ik);
    }
  }
  std::map<int64_t, std::vector<int>*>::iterator it(shells_by_norm.begin());
  k_idx_.resize(num_pts);
  recip_vecs_.resize(num_pts);
  norm_sq_.resize(num_pts);
  shell_bounds.resize(shells_by_norm.size() + 1, 0);
  int ok = 0, ish = 0;
  while (it != shells_by_norm.end())
  {
    const std::vector<int>& shell_members = *(*it).second;
    auto vit                              = shell_members.begin();
    const auto shell_members_end          = shell_members.end();
    while (vit != shell_members_end)
    {
      int ik             = (*vit);
      k_idx_[ok]          = k_idx_tmp[ik];
      recip_vecs_[ok] = recip_vecs_tmp[ik];
      norm_sq_[ok]       = norm_sq_tmp[ik];
      ++vit;
      ++ok;
    }
    shell_bounds[ish + 1] = shell_bounds[ish] + shell_members.size();
    ++it;
    ++ish;
  }

  it = shells_by_norm.begin();
  std::map<int64_t, std::vector<int>*>::iterator sorted_map_end(shells_by_norm.end());
  while (it != sorted_map_end)
  {
    delete it->second;
    it++;
  }
  k_mesh_extent[DIM] = 0;
  for (int cart_axis = 0; cart_axis < DIM; cart_axis++)
  {
    k_mesh_extent[cart_axis] = ObservedMaxIndex[cart_axis];
    k_mesh_extent[DIM]  = std::max(k_mesh_extent[cart_axis], k_mesh_extent[DIM]);
  }
  opp_index.resize(num_pts);

  auto indexHashKey = [](const auto& vec_in, int hashBase) -> int64_t {
    int64_t hash = 0;
    for (int i = 0; i < vec_in.NumStored; ++i)
      hash += vec_in[i] + hash * hashBase;
    return hash;
  };

  std::map<int64_t, int> indexByHash;
  for (int ki = 0; ki < num_pts; ki++)
  {
    indexByHash[indexHashKey(k_idx_[ki], num_pts)] = ki;
  }
  for (int ki = 0; ki < num_pts; ki++)
  {
    opp_index[ki] = indexByHash[indexHashKey(-1 * k_idx_[ki], num_pts)];
  }
}

template class KSpaceGridT<double>;
}
