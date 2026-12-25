

#ifndef SIMLIB_PSEUDO_PAIR_LISTS_H
#define SIMLIB_PSEUDO_PAIR_LISTS_H

#include <vector>
#include "PseudoCoreComponent.h"
#include <Distances/SeparationTable.h>

namespace simlib
{
class NeighborTable
{
  std::vector<std::vector<int>> index_lists_;

public:
  NeighborTable(size_t reference_total) : index_lists_(reference_total) {}

  size_t size() const { return index_lists_.size(); }
  std::vector<int>& neighbor_list_of(int emitter) { return index_lists_[emitter]; }
  const std::vector<int>& neighbor_list_of(int emitter) const { return index_lists_[emitter]; }
};

class PseudoPairLists
{
  NeighborTable electron_near_ions_;
  NeighborTable ion_near_electrons_;
  const std::vector<PseudoCoreComponent*>& PP;

public:
  PseudoPairLists(size_t electron_slots, size_t ion_slots, const std::vector<PseudoCoreComponent*>& pp);

  const std::vector<int>& getNearIons(int jel) const { return electron_near_ions_.neighbor_list_of(jel); }

  void updateNeighborFlags(const SeparationTableAB& pair_dist_table, int iel, std::vector<bool>& tmove_affected_flags);

  void clear();

  void registerNeighborPair(int jel, int iat);
};

}
#endif
