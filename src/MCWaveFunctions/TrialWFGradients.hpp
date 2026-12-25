

#ifndef SIMLIB_TRIAL_WF_GRADS_HPP
#define SIMLIB_TRIAL_WF_GRADS_HPP

#include "ConfigDefs.h"
#include "SpatialSets/MoveOffsets.hpp"

namespace simlib
{
template<OffsetKind CT>
struct TrialWFGradients;

template<>
struct TrialWFGradients<OffsetKind::POS>
{
  TrialWFGradients(const std::size_t size);

  TrialWFGradients& operator+=(const TrialWFGradients& rhs);

  std::vector<MCTraits::SpatialDeriv> position_gradient_list;
};

template<>
struct TrialWFGradients<OffsetKind::SPIN_AUGMENTED>
{
  TrialWFGradients(const std::size_t size);

  TrialWFGradients& operator+=(const TrialWFGradients& rhs);

  std::vector<MCTraits::SpatialDeriv> position_gradient_list;
  std::vector<MCTraits::ComplexNum> spin_gradient_list;
};

extern template struct TrialWFGradients<OffsetKind::POS>;
extern template struct TrialWFGradients<OffsetKind::SPIN_AUGMENTED>;
}

#endif
