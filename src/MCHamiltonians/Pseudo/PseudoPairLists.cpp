

#include "PseudoPairLists.h"

namespace simlib
{
PseudoPairLists::PseudoPairLists(size_t electron_slots,
                                               size_t ion_slots,
                                               const std::vector<PseudoCoreComponent*>& pp)
    : electron_near_ions_(electron_slots), ion_near_electrons_(ion_slots), PP(pp)
{}

void PseudoPairLists::updateNeighborFlags(const SeparationTableAB& pair_dist_table,
                                               int iel,
                                               std::vector<bool>& tmove_affected_flags)
{
  std::vector<int>& near_ions = electron_near_ions_.neighbor_list_of(iel);
  for (int iat = 0; iat < PP.size(); iat++)
  {
    if (PP[iat] == nullptr)
      continue;
    auto current_dist = pair_dist_table.distanceRowAt(iel)[iat];
    auto trial_dist = pair_dist_table.getTempSeparations()[iat];
    auto crossed_cutoff        = false;
    if (current_dist < PP[iat]->radiusBound() && trial_dist >= PP[iat]->radiusBound())
    {
      crossed_cutoff                = true;
      auto& near_electrons = ion_near_electrons_.neighbor_list_of(iat);
      auto ion_slot_iter         = std::find(near_ions.begin(), near_ions.end(), iat);
      auto electron_slot_iter         = std::find(near_electrons.begin(), near_electrons.end(), iel);
      if (ion_slot_iter == near_ions.end())
        throw std::runtime_error("BUG! PseudoPairLists::updateNeighborFlags atom not found in the neighbor list.");
      if (electron_slot_iter == near_electrons.end())
        throw std::runtime_error(
            "BUG! PseudoPairLists::updateNeighborFlags electron not found in the neighbor list.");
      *ion_slot_iter = near_ions.back();
      *electron_slot_iter = near_electrons.back();
      near_ions.pop_back();
      near_electrons.pop_back();
      tmove_affected_flags[iel] = true;
    }
    if (current_dist >= PP[iat]->radiusBound() && trial_dist < PP[iat]->radiusBound())
    {
      crossed_cutoff                = true;
      auto& near_electrons = ion_near_electrons_.neighbor_list_of(iat);
      near_electrons.push_back(iel);
      near_ions.push_back(iat);
    }
    if (crossed_cutoff || (current_dist < PP[iat]->radiusBound() && trial_dist < PP[iat]->radiusBound()))
    {
      auto& near_electrons = ion_near_electrons_.neighbor_list_of(iat);
      for (int jel = 0; jel < near_electrons.size(); ++jel)
        tmove_affected_flags[near_electrons[jel]] = true;
    }
  }
}

void PseudoPairLists::clear()
{
  for (int iat = 0; iat < ion_near_electrons_.size(); iat++)
    ion_near_electrons_.neighbor_list_of(iat).clear();
  for (int jel = 0; jel < electron_near_ions_.size(); jel++)
    electron_near_ions_.neighbor_list_of(jel).clear();
}

void PseudoPairLists::registerNeighborPair(int jel, int iat)
{
  electron_near_ions_.neighbor_list_of(jel).push_back(iat);
  ion_near_electrons_.neighbor_list_of(iat).push_back(jel);
}
}
