

#ifndef SIMLIB_BRACE_LITERAL_FORMAT_HPP
#define SIMLIB_BRACE_LITERAL_FORMAT_HPP

#include <array>
#include <cstddef>
#include <iomanip>
#include <string>
#include <unordered_map>
#include <vector>
#include <iostream>
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/CoreVector.h"

namespace simlib
{

template<typename PAYLOAD>
class BraceLiteralView
{
public:
  using payload_type = PAYLOAD;
  BraceLiteralView(const PAYLOAD& obj) : payload_(obj) {}
  const PAYLOAD& get_payload() const { return payload_; }

private:
  PAYLOAD payload_;
};

template<class T, unsigned D>
inline std::ostream& operator<<(std::ostream& out, const BraceLiteralView<FixedVector<T, D>>& brace_vec)
{
  out << "{ ";
  auto vec = brace_vec.get_payload();
  for (int i = 0; i < D - 1; ++i)
    out << std::setw(12) << std::setprecision(10) << vec[i] << ", ";
  out << std::setw(12) << std::setprecision(10) << vec[D - 1] << " }";
  return out;
}

template<class T>
inline std::ostream& operator<<(std::ostream& out, const BraceLiteralView<std::vector<T>>& brace_vec)
{
  out << "{ ";
  auto vec = brace_vec.get_payload();
  for (T& t : vec)
    out << std::setprecision(10) << t << ", ";
  out << " }";
  return out;
}

template<>
inline std::ostream& operator<<(std::ostream& out, const BraceLiteralView<std::vector<bool>>& brace_vec)
{
  out << "{ ";
  auto vec = brace_vec.get_payload();
  for (const bool& t : vec)
  {
    std::string bool_label = (!(t) ? ("false") : ("true"));
    out << std::setprecision(10) << bool_label << ", ";
  }
  out << " }";
  return out;
}

template<class T, std::size_t N>
inline std::ostream& operator<<(std::ostream& out, const BraceLiteralView<std::array<T, N>>& brace_array)
{
  out << "{ ";
  auto arr = brace_array.get_payload();
  for (int i = 0; i < N; ++i)
    out << std::setprecision(10) << arr[i] << ", ";
  out << " }";
  return out;
}

template<class T, class MEMPOOL>
inline std::ostream& operator<<(std::ostream& out, const BraceLiteralView<Vector<T, MEMPOOL>>& brace_vec)
{
  out << "{ ";
  auto vec = brace_vec.get_payload();
  for (T& t : vec)
    if constexpr (ComplexTrait<T>::value)
      out << std::setprecision(10) << '{' << t.real() << ", " << t.imag() << "}, ";
    else
      out << std::setprecision(10) << t << ", ";
  out << " }";
  return out;
}


template<class T>
inline std::ostream& operator<<(
    std::ostream& out,
    const BraceLiteralView<std::unordered_map<std::string, std::vector<Vector<T>>>>& brace_cohort_energy)
{
  out << "{";
  auto& cohort_energy = brace_cohort_energy.get_payload();
  for (auto iter = cohort_energy.begin(); iter != cohort_energy.end(); ++iter)
  {
    out << "{{\"" << iter->first << "\"}, {";
    auto& walker_rows = iter->second;
    for (auto& particle_row : walker_rows)
    {
      out << "{";
      for (const T& t : particle_row)
        out << std::setprecision(10) << t << ", ";
      out << "},";
    }
    out << " }},\n";
  }
  out << "};";
  return out;
}


}

#endif
