


#ifndef CORE_PARTICLEARRAY_EXPR_H
#define CORE_PARTICLEARRAY_EXPR_H

#include "CoreContainers/FixedVector.h"
#include "CoreContainers/CoreVector.h"
#include "CoreData/CoreElementBase.h"
#include "CoordFrame.h"

namespace simlib
{
template<class T, typename MemPolicy = std::allocator<T>>
class ParticleArray : public Vector<T, MemPolicy>, public CoreElementBase
{
  using __my_base = Vector<T, MemPolicy>;

public:
  CoordFrame coord_frame;

  explicit inline ParticleArray(size_t n = 0) : __my_base(n), coord_frame(CoordFrame::Euclidean) {}

  explicit inline ParticleArray(T* ref, size_t n) : __my_base(ref, n), coord_frame(CoordFrame::Euclidean) {}

  ParticleArray(const ParticleArray& rhs) = default;

  ParticleArray(std::initializer_list<T> ts) : __my_base(ts), coord_frame(CoordFrame::Euclidean){};

  inline ParticleArray& operator=(const ParticleArray& rhs) = default;

  template<class RHS>
  inline ParticleArray& operator=(const RHS& rhs)
  {
    assign(*this, rhs);
    return *this;
  }

  inline void setInputUnit(CoordFrame i) { coord_frame = i; }

  void reset() override {}

  inline CoordFrame getCoordFrame() const { return coord_frame; }

  bool get(std::ostream& os) const override
  {
    os << coord_frame;
    return true;
  }

  bool put(std::istream& is) override
  {
    is >> coord_frame;
    return true;
  }

  bool put(xmlNodePtr cur) override { return true; }
};

template<class T, unsigned D>
inline T* first_component_ptr(ParticleArray<FixedVector<T, D>>& a)
{
  return &(a[0][0]);
}

template<class T, unsigned D>
inline T* past_end_component_ptr(ParticleArray<FixedVector<T, D>>& a)
{
  return &(a[0][0]) + D * a.size();
}

}

#include "ParticleArrayOps.hpp"

#endif
