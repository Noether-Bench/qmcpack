

#ifndef SIMLIB_ARENA_BUFFER_H
#define SIMLIB_ARENA_BUFFER_H

#include <complex>
#include <cstring>
#include "CPU/VECTORIZED/simd_default_allocator.hpp"
#include "CoreContainers/CoreVector.h"
#include <stdexcept>

namespace simlib
{
#define ARENA_PAGE_BYTES 4096
template<typename T_element, typename MemPolicy = simd_default_allocator<char, ARENA_PAGE_BYTES>>
struct ArenaBuffer
{
  using T          = char;
  using value_type = T;
  using size_type  = typename Vector<T, MemPolicy>::size_type;

  const int scalar_bytes;
  size_type WritePos, scalar_cursor;
  T_element* scalar_base;
  Vector<T, MemPolicy> dataStart;

  inline ArenaBuffer() : scalar_bytes(sizeof(T_element)), WritePos(0), scalar_cursor(0), scalar_base(nullptr) {}

  ArenaBuffer(const ArenaBuffer& in)
      : scalar_bytes(in.scalar_bytes),
        WritePos(in.WritePos),
        scalar_cursor(in.scalar_cursor),
        dataStart(in.dataStart)
  {
    scalar_base = reinterpret_cast<T_element*>(dataStart.data() + in.scalar_start_index());
  }

  ArenaBuffer& operator=(const ArenaBuffer& in)
  {
    dataStart         = in.dataStart;
    WritePos        = in.WritePos;
    scalar_cursor = in.scalar_cursor;
    scalar_base     = reinterpret_cast<T_element*>(dataStart.data() + in.scalar_start_index());
    return *this;
  }

  inline void clear()
  {
    dataStart.clear();
    WritePos        = 0;
    scalar_base     = nullptr;
    scalar_cursor = 0;
  }

  inline void allocate()
  {
    dataStart.resize(WritePos + scalar_cursor * scalar_bytes);
    if ((size_t(dataStart.data())) & (MC_SIMD_ALIGNMENT - 1))
      throw std::runtime_error("Unaligned memory allocated in ArenaBuffer");
    scalar_base = reinterpret_cast<T_element*>(dataStart.data() + WritePos);
  }

  template<typename T1>
  inline void add(std::complex<T1>& x)
  {
    scalar_cursor += 2;
  }

  template<typename T1>
  inline void add(T1& x)
  {
    scalar_cursor++;
  }

  template<typename T1>
  inline void add(T1* first, T1* last)
  {
    constexpr int multiplier = sizeof(T1);
    WritePos += paddedElemCount<T>((last - first) * multiplier);
  }

  inline size_type get_scalar_cursor() const { return scalar_cursor; }

  template<typename T1>
  inline void get(std::complex<T1>& x)
  {
    x = std::complex<T1>(static_cast<T1>(scalar_base[scalar_cursor]), static_cast<T1>(scalar_base[scalar_cursor + 1]));
    scalar_cursor += 2;
  }

  template<typename T1>
  inline void get(T1& x)
  {
    x = static_cast<T1>(scalar_base[scalar_cursor++]);
  }

  template<typename T1>
  inline void get(T1* first, T1* last)
  {
    const size_t nbytes = (last - first) * sizeof(T1);
    if (nbytes > 0)
      std::memcpy(first, dataStart.data() + WritePos, nbytes);
    WritePos += paddedElemCount<T>(nbytes);
  }

  template<typename T1>
  inline void put(std::complex<T1>& x)
  {
    scalar_base[scalar_cursor++] = static_cast<T_element>(x.real());
    scalar_base[scalar_cursor++] = static_cast<T_element>(x.imag());
  }

  template<typename T1>
  inline void put(T1& x)
  {
    scalar_base[scalar_cursor++] = static_cast<T_element>(x);
  }

  template<typename T1>
  inline void put(T1* first, T1* last)
  {
    const size_t nbytes = (last - first) * sizeof(T1);
    std::memcpy(dataStart.data() + WritePos, first, nbytes);
    WritePos += paddedElemCount<T>(nbytes);
  }

  template<class Msg>
  inline Msg& getFromMessage(Msg& m)
  {
    m.unpackFrom(dataStart.data(), dataStart.size());
    return m;
  }

  inline size_type memoryFootprint() const { return sizeof(T) * dataStart.size(); }

  inline size_type size() const { return dataStart.size(); }

  inline size_type current() const { return WritePos; }

  inline void rewind(size_type cur = 0, size_type scalar_pos = 0)
  {
    WritePos        = cur;
    scalar_cursor = scalar_pos;
  }

  inline void zero() { dataStart.zero(); }

  template<typename T1>
  inline T1* lendSlice(size_type n)
  {
    constexpr int multiplier = sizeof(T1);
    T1* ptr                  = reinterpret_cast<T1*>(dataStart.data() + WritePos);
    WritePos += paddedElemCount<T>(n * multiplier);
    return ptr;
  }

  inline void forward(size_type n) { WritePos += paddedElemCount<T>(n); }

  inline T* data() { return dataStart.data(); }

  inline size_type scalar_start_index() const { return reinterpret_cast<T*>(scalar_base) - dataStart.data(); }

  template<class Msg>
  inline Msg& putIntoMessage(Msg& m)
  {
    m.packInto(dataStart.data(), dataStart.size());
    return m;
  }

  template<typename T1>
  inline ArenaBuffer& operator<<(T1& x)
  {
    put(x);
    return *this;
  }

  template<typename T1>
  inline ArenaBuffer& operator>>(T1& x)
  {
    get(x);
    return *this;
  }
};

}
#endif
