
#include "PackedBuffer.h"
#include <cassert>


template<typename T>
void PackedBuffer<T>::add(const std::complex<T>* first, const std::complex<T>* last)
{
  static_assert(!(simlib::ComplexTrait<T>::value));
  long long d_n = 2 * (last - first);
  assert(d_n >= 0);
  dataStart.insert(dataStart.end(), d_n, T{});
  while (first != last)
  {
    dataStart[WritePos++] = (*first).real();
    dataStart[WritePos++] = (*first).imag();
    ++first;
  }
}

template<typename T>
void PackedBuffer<T>::add(std::complex<T>* first, std::complex<T>* last)
{
  static_assert(!(simlib::ComplexTrait<T>::value));
  long long d_n = 2 * (last - first);
  assert(d_n >= 0);
  dataStart.insert(dataStart.end(), d_n, T{});
  while (first != last)
  {
    dataStart[WritePos++] = (*first).real();
    dataStart[WritePos++] = (*first).imag();
    ++first;
  }
}

template<typename T>
template<typename T1>
void PackedBuffer<T>::add(std::complex<T1>* first, std::complex<T1>* last)
{
  static_assert(!(simlib::ComplexTrait<T>::value));
  static_assert(!std::is_same_v<T, T1>);
  static_assert(sizeof(T) > sizeof(T1));

  long long t_n = 2 * (last - first);
  assert(t_n > 0);
  dataStart.insert(dataStart.end(), t_n, T{});
  while (first != last)
  {
    dataStart[WritePos++] = (*first).real();
    dataStart[WritePos++] = (*first).imag();
    ++first;
  }
}

template<typename T>
void PackedBuffer<T>::get(std::complex<T>* first, std::complex<T>* last)
{
  auto read_ptr = first;
  static_assert(!(simlib::ComplexTrait<T>::value));
  while (read_ptr != last)
  {
    read_ptr->real(dataStart[WritePos++]);
    read_ptr->imag(dataStart[WritePos++]);
    ++read_ptr;
  }
}

template<typename T>
template<typename T1>
void PackedBuffer<T>::get(std::complex<T1>* first, std::complex<T1>* last)
{
  auto read_ptr = first;
  static_assert(!simlib::ComplexTrait<T>::value);
  static_assert(!std::is_same_v<T, T1>);
  while (read_ptr != last)
  {
    read_ptr->real(dataStart[WritePos++]);
    read_ptr->imag(dataStart[WritePos++]);
    ++read_ptr;
  }
}

template struct PackedBuffer<float>;
template struct PackedBuffer<double>;
template void PackedBuffer<double>::add<float>(std::complex<float>* first, std::complex<float>* last);
template void PackedBuffer<double>::get<float>(std::complex<float>* first, std::complex<float>* last);
