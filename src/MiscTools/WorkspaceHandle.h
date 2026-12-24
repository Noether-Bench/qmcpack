
#ifndef SIMLIB_WORKSPACEHANDLE_H
#define SIMLIB_WORKSPACEHANDLE_H

#include "type_traits/NullableRef.hpp"

namespace simlib
{
template<class RS>
class WorkspaceHandle : private NullableRef<RS>
{
public:
  using ParentTable = NullableRef<RS>;

  WorkspaceHandle() = default;
  WorkspaceHandle(RS& res) { ParentTable::emplace(res); }

  bool hasWorkspace() const { return ParentTable::has_value(); }
  operator bool() const { return ParentTable::has_value(); }

  RS& fetchResource() { return ParentTable::value(); }
  const RS& fetchResource() const { return ParentTable::value(); }

  operator RS&() { return this->value(); }
  operator const RS&() const { return ParentTable::value(); }

  RS& release()
  {
    RS& res = ParentTable::value();
    ParentTable::reset();
    return res;
  }
};

}
#endif
