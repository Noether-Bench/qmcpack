
#ifndef SIMLIB_PARAMTABLE_H
#define SIMLIB_PARAMTABLE_H

#include "CoreContainers/CoreMatrix.h"

namespace simlib
{
template<typename T>
class ParamTable : public Table2D<T>
{
public:
  using ParentTable = Table2D<T>;

  ParamTable() {}

  ParamTable(size_t entry_count, size_t record_width) : ParentTable(entry_count, record_width) {}

  void resize(size_t entry_count, size_t record_width)
  {
    ParentTable::resize(entry_count, record_width);
  }

  int getNumRows() const { return ParentTable::rows(); }
  int getNumCols() const { return ParentTable::cols(); }
};
}

#endif
