

#ifndef SIMLIB_CONTAINER_ACCESS_H
#define SIMLIB_CONTAINER_ACCESS_H

#include <stdexcept>
#include <vector>

namespace simlib
{
template<typename CT>
struct container_access
{
  using element_type = typename CT::value_type;

  template<typename I>
  inline static void resize(CT& ref, I* n, int d)
  {
    throw std::runtime_error("Unknown container, resizing is not available!");
  }

  inline static size_t elementCount(const CT& ref) { return ref.size(); }

  inline static auto dataPointer(CT& ref) { return ref.data(); }
};

template<typename T, class MEMPOOL>
struct container_access<std::vector<T, MEMPOOL>>
{
  using element_type = T;
  using CT           = std::vector<T, MEMPOOL>;

  template<typename I>
  inline static void resize(CT& ref, I* n, int d)
  {
    size_t nt = d > 0 ? 1 : 0;
    for (int i = 0; i < d; ++i)
      nt *= n[i];
    ref.resize(nt);
  }

  inline static size_t elementCount(const CT& ref) { return ref.size(); }

  inline static auto dataPointer(CT& ref) { return ref.data(); }
};

}
#endif
