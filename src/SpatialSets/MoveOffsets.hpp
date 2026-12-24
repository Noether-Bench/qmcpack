
#ifndef SIMLIB_MOVE_OFFSETS_HPP
#define SIMLIB_MOVE_OFFSETS_HPP

#include "ConfigDefs.h"
#include <initializer_list>
#include "type_traits/complex_support.hpp"
#include <algorithm>

#include <vector>

namespace simlib
{
enum class OffsetKind
{
  POS,
  SPIN_AUGMENTED
};

template<OffsetKind MCT>
class MoveOffsets;

template<>
class MoveOffsets<OffsetKind::POS>
{
public:
  MoveOffsets(const std::size_t size) : position_keys(size) {}

  MoveOffsets(std::initializer_list<MCTraits::PointVec> coord_list);

  MoveOffsets& operator+=(const MoveOffsets& rhs);

  void takeSlice(const std::size_t offset, const std::size_t size, MoveOffsets<OffsetKind::POS>& out) const;

  std::vector<MCTraits::PointVec> position_keys;
};

template<>
class MoveOffsets<OffsetKind::SPIN_AUGMENTED>
{
public:
  MoveOffsets(const std::size_t size) : position_keys(size), spin_moves(size) {}

  MoveOffsets(std::pair<std::initializer_list<MCTraits::PointVec>, std::initializer_list<MCTraits::FullReal>>
               coord_spin_list);

  MoveOffsets& operator+=(const MoveOffsets& rhs);

  void takeSlice(const std::size_t offset, const std::size_t size, MoveOffsets<OffsetKind::SPIN_AUGMENTED>& out) const;

  std::vector<MCTraits::PointVec> position_keys;
  std::vector<MCTraits::FullReal> spin_moves;
};

extern template class MoveOffsets<OffsetKind::POS>;
extern template class MoveOffsets<OffsetKind::SPIN_AUGMENTED>;
}

#endif
