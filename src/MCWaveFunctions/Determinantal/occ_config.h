

#ifndef SIMLIB_OCC_CONFIG_H
#define SIMLIB_OCC_CONFIG_H

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace simlib
{
struct occ_config
{
  std::vector<size_t> occupied_flags;

  occ_config() {}

  occ_config(std::vector<size_t>& v) : occupied_flags(v.begin(), v.end()) {}
  occ_config(const occ_config& c) : occupied_flags(c.occupied_flags) {}

  ~occ_config() {}

  inline bool operator==(const occ_config& c) const
  {
    if (occupied_flags.size() != c.occupied_flags.size())
      throw std::runtime_error("occ_config::operator==() - ci_configuration2s are not compatible.");

    for (size_t i = 0; i < occupied_flags.size(); i++)
      if (occupied_flags[i] != c.occupied_flags[i])
        return false;
    return true;
  }

  size_t excitationDegree(const occ_config& c) const
  {
    if (occupied_flags.size() != c.occupied_flags.size())
      throw std::runtime_error("occ_config::operator==() - ci_configuration2s are not compatible.");

    size_t n = 0;
    for (size_t i = 0; i < occupied_flags.size(); i++)
      if (std::find(c.occupied_flags.begin(), c.occupied_flags.end(), occupied_flags[i]) == c.occupied_flags.end())
        n++;
    return n;
  }

  double excitationSign(const occ_config& c,
                              size_t& n,
                              std::vector<size_t>& pos,
                              std::vector<size_t>& ocp,
                              std::vector<size_t>& uno) const
  {
    if (occupied_flags.size() != c.occupied_flags.size())
      throw std::runtime_error("occ_config::operator==() - ci_configuration2s are not compatible.");

    n = 0;
    for (size_t i = 0; i < occupied_flags.size(); i++)
      if (std::find(c.occupied_flags.begin(), c.occupied_flags.end(), occupied_flags[i]) == c.occupied_flags.end())
      {
        pos[n]   = i;
        ocp[n++] = occupied_flags[i];
      }

    if (n == 0)
      return 1.0;

    size_t cnt = 0;
    for (size_t i = 0; i < c.occupied_flags.size(); i++)
      if (std::find(occupied_flags.begin(), occupied_flags.end(), c.occupied_flags[i]) == occupied_flags.end())
        uno[cnt++] = c.occupied_flags[i];

    if (cnt != n)
      throw std::runtime_error(" Error #1 in occ_config::excitationSign() \n");

    double res = 1.0;
    auto trial_occ(occupied_flags);
    for (size_t i = 0; i < n; i++)
      trial_occ[pos[i]] = uno[i];

    for (size_t i = 0; i < trial_occ.size(); i++)
      for (size_t k = i + 1; k < trial_occ.size(); k++)
        if (trial_occ[i] > trial_occ[k])
        {
          size_t q = trial_occ[i];
          trial_occ[i]  = trial_occ[k];
          trial_occ[k]  = q;
          res *= -1.0;
        }
        else if (trial_occ[i] == trial_occ[k])
          throw std::runtime_error(" Error #2 in occ_config::excitationSign() \n");

    return res;
  }
};

inline std::ostream& operator<<(std::ostream& out, const occ_config& c)
{
  out << "ci occ_config: ";
  for (size_t i = 0; i < c.occupied_flags.size(); i++)
    out << c.occupied_flags[i] << " ";
  out << std::endl;
  return out;
};

}
#endif
