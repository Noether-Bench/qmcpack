
#include "MoveOffsets.hpp"

namespace simlib
{

MoveOffsets<OffsetKind::POS>::MoveOffsets(std::initializer_list<MCTraits::PointVec> coord_list) : position_keys(coord_list) {}

MoveOffsets<OffsetKind::SPIN_AUGMENTED>::MoveOffsets(
    std::pair<std::initializer_list<MCTraits::PointVec>, std::initializer_list<MCTraits::FullReal>> coord_spins)
    : position_keys(coord_spins.first), spin_moves(coord_spins.second)
{}


void MoveOffsets<OffsetKind::POS>::takeSlice(const std::size_t offset,
                                          const std::size_t size,
                                          MoveOffsets<OffsetKind::POS>& out) const
{
  std::copy_n(position_keys.begin() + offset, size, out.position_keys.begin());
}

MoveOffsets<OffsetKind::POS>& MoveOffsets<OffsetKind::POS>::operator+=(const MoveOffsets<OffsetKind::POS>& rhs)
{
  assert(position_keys.size() == rhs.position_keys.size());
  std::transform(position_keys.begin(), position_keys.end(), rhs.position_keys.begin(), position_keys.begin(),
                 [](const MCTraits::PointVec& x, const MCTraits::PointVec& y) { return x + y; });
  return *this;
}

void MoveOffsets<OffsetKind::SPIN_AUGMENTED>::takeSlice(const std::size_t offset,
                                               const std::size_t size,
                                               MoveOffsets<OffsetKind::SPIN_AUGMENTED>& out) const
{
  std::copy_n(position_keys.begin() + offset, size, out.position_keys.begin());
  std::copy_n(spin_moves.begin() + offset, size, out.spin_moves.begin());
}

MoveOffsets<OffsetKind::SPIN_AUGMENTED>& MoveOffsets<OffsetKind::SPIN_AUGMENTED>::operator+=(const MoveOffsets<OffsetKind::SPIN_AUGMENTED>& rhs)
{
  assert(position_keys.size() == rhs.position_keys.size());
  std::transform(position_keys.begin(), position_keys.end(), rhs.position_keys.begin(), position_keys.begin(),
                 [](const MCTraits::PointVec& x, const MCTraits::PointVec& y) { return x + y; });
  std::transform(spin_moves.begin(), spin_moves.end(), rhs.spin_moves.begin(), spin_moves.begin(),
                 [](const MCTraits::FullReal& x, const MCTraits::FullReal& y) { return x + y; });
  return *this;
}

template class MoveOffsets<OffsetKind::POS>;
template class MoveOffsets<OffsetKind::SPIN_AUGMENTED>;
}
