

#ifndef SIMLIB_PACKED_BUFFER_H
#define SIMLIB_PACKED_BUFFER_H
#include <vector>
#include <complex>
#include <limits>
#include <iterator>
#include <cassert>
#include "type_traits/complex_support.hpp"

template<class T>
struct PackedBuffer
{
  using value_type = T;
  using size_type  = typename std::vector<T>::size_type;

  size_type WritePos;
  std::vector<T> dataStart;

  inline PackedBuffer() : WritePos(0) {}

  inline PackedBuffer(size_type n) : WritePos(0) { dataStart.resize(n, T()); }

  inline void clear()
  {
    dataStart.clear();
    WritePos = 0;
  }

  inline void reserve(size_type n)
  {
    dataStart.reserve(n);
    WritePos = 0;
  }

  inline void resize(size_type n, T val = T())
  {
    dataStart.resize(n, val);
    WritePos = 0;
  }

  inline void add(T& x)
  {
    static_assert(!simlib::ComplexTrait<T>::value);
    WritePos++;
    dataStart.push_back(x);
  }

  inline void add(std::complex<T>& x)
  {
    WritePos += 2;
    dataStart.push_back(x.real());
    dataStart.push_back(x.imag());
  }

  template<class T1>
  inline void add(T1& x)
  {
    static_assert(!simlib::ComplexTrait<T1>::value);
    WritePos++;
    dataStart.push_back(static_cast<T>(x));
  }

  template<class _InputIterator>
  inline void add(_InputIterator first, _InputIterator last)
  {
    WritePos += last - first;
    dataStart.insert(dataStart.end(), first, last);
  }

  inline size_type memoryFootprint() const { return sizeof(T) * dataStart.size(); }

  inline size_type size() const { return dataStart.size(); }

  inline size_type current() const { return WritePos; }

  inline void rewind(size_type cur = 0) { WritePos = cur; }

  inline typename std::vector<T>::iterator begin() { return dataStart.begin(); }

  inline typename std::vector<T>::iterator end() { return dataStart.end(); }

  inline T operator[](size_type i) const { return dataStart[i]; }

  inline T& operator[](size_type i) { return dataStart[i]; }

  void add(std::complex<T>* first, std::complex<T>* last);

  void add(const std::complex<T>* first, const std::complex<T>* last);

  template<typename T1>
  void add(std::complex<T1>* first, std::complex<T1>* last);

  inline void get(T& x)
  {
    assert(WritePos < dataStart.size());
    x = dataStart[WritePos++];
  }

  inline void get(std::complex<T>& x)
  {
    assert(WritePos + 1 < dataStart.size());
    x = std::complex<T>(dataStart[WritePos], dataStart[WritePos + 1]);
    WritePos += 2;
  }

  template<class T1>
  inline void get(T1& x)
  {
    x = static_cast<T1>(dataStart[WritePos++]);
  }

  template<class _OutputIterator>
  inline void get(_OutputIterator first, _OutputIterator last)
  {
    size_type now = WritePos;
    WritePos += last - first;
    assert(WritePos <= dataStart.size());
    copy(dataStart.begin() + now, dataStart.begin() + WritePos, first);
  }

  void get(std::complex<T>* first, std::complex<T>* last);

  template<typename T1>
  void get(std::complex<T1>* first, std::complex<T1>* last);

  template<typename T1>
  inline void get(T1* first, T1* last)
  {
    size_type now = WritePos;
    WritePos += last - first;
    assert(WritePos <= dataStart.size());
    std::copy(dataStart.begin() + now, dataStart.begin() + WritePos, first);
  }

  inline void put(T& x) { dataStart[WritePos++] = x; }

  inline void put(std::complex<T>& x)
  {
    dataStart[WritePos++] = x.real();
    dataStart[WritePos++] = x.imag();
  }

  template<typename T1>
  inline void put(T1& x)
  {
    dataStart[WritePos++] = static_cast<T>(x);
  }

  template<class _InputIterator>
  inline void put(_InputIterator first, _InputIterator last)
  {
    copy(first, last, dataStart.begin() + WritePos);
    WritePos += last - first;
  }

  template<typename T1>
  inline void put(T1* first, T1* last)
  {
    std::copy(first, last, dataStart.begin() + WritePos);
    WritePos += last - first;
  }

  template<typename T1>
  inline void put(std::complex<T1>* first, std::complex<T1>* last)
  {
    while (first != last)
    {
      dataStart[WritePos++] = (*first).real();
      dataStart[WritePos++] = (*first).imag();
      ++first;
    }
  }

  inline void print(std::ostream& os) { copy(dataStart.begin(), dataStart.end(), std::ostream_iterator<T>(os, " ")); }

  template<class Msg>
  inline Msg& getFromMessage(Msg& m)
  {
    m.unpackFrom(dataStart.data(), dataStart.size());
    return m;
  }

  inline T* data() { return dataStart.data(); }

  template<class Msg>
  inline Msg& putIntoMessage(Msg& m)
  {
    m.packInto(dataStart.data(), dataStart.size());
    return m;
  }

  inline PackedBuffer<T>& operator+=(const PackedBuffer<T>& other)
  {
    assert(dataStart.size() >= other.size());
    for (int i = 0; i < dataStart.size(); ++i)
      dataStart[i] += other[i];
    return *this;
  }

  inline PackedBuffer<T>& operator*=(T scale)
  {
    for (int i = 0; i < dataStart.size(); ++i)
      dataStart[i] *= scale;
    return *this;
  }
};

template<class T>
bool operator==(const PackedBuffer<T>& a, const PackedBuffer<T>& b)
{
  if (a.size() != b.size())
    return false;
  for (typename PackedBuffer<T>::size_type i = 0; i < a.size(); ++i)
  {
    if (std::abs(a[i] - b[i]) > std::numeric_limits<T>::epsilon())
      return false;
  }
  return true;
}

template<class T>
bool operator!=(const PackedBuffer<T>& a, const PackedBuffer<T>& b)
{
  if (a.size() != b.size())
    return true;
  for (typename PackedBuffer<T>::size_type i = 0; i < a.size(); ++i)
  {
    if (std::abs(a[i] - b[i]) > std::numeric_limits<T>::epsilon())
      return true;
  }
  return false;
}

extern template struct PackedBuffer<float>;
extern template struct PackedBuffer<double>;
extern template void PackedBuffer<double>::add<float>(std::complex<float>* first, std::complex<float>* last);
extern template void PackedBuffer<double>::get<float>(std::complex<float>* first, std::complex<float>* last);

#endif
