
#include "TrialWFGradients.hpp"

namespace simlib
{
TrialWFGradients<OffsetKind::POS>::TrialWFGradients(const std::size_t size) : position_gradient_list(size) {}

TrialWFGradients<OffsetKind::POS>& TrialWFGradients<OffsetKind::POS>::operator+=(const TrialWFGradients<OffsetKind::POS>& rhs)
{
  assert(position_gradient_list.size() == rhs.position_gradient_list.size());
  for (std::size_t i = 0; i < position_gradient_list.size(); ++i)
    position_gradient_list[i] += rhs.position_gradient_list[i];
  return *this;
}

TrialWFGradients<OffsetKind::SPIN_AUGMENTED>::TrialWFGradients(const std::size_t size) : position_gradient_list(size), spin_gradient_list(size) {}

TrialWFGradients<OffsetKind::SPIN_AUGMENTED>& TrialWFGradients<OffsetKind::SPIN_AUGMENTED>::operator+=(const TrialWFGradients<OffsetKind::SPIN_AUGMENTED>& rhs)
{
  assert(position_gradient_list.size() == rhs.position_gradient_list.size());
  for (std::size_t i = 0; i < position_gradient_list.size(); ++i)
    position_gradient_list[i] += rhs.position_gradient_list[i];
  for (std::size_t i = 0; i < spin_gradient_list.size(); ++i)
    spin_gradient_list[i] += rhs.spin_gradient_list[i];
  return *this;
}

template struct TrialWFGradients<OffsetKind::POS>;
template struct TrialWFGradients<OffsetKind::SPIN_AUGMENTED>;
}
