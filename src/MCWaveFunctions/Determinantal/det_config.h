

#ifndef SIMLIB_DET_CONFIG_H
#define SIMLIB_DET_CONFIG_H
#include <vector>
#include <iostream>

namespace simlib
{
struct det_config
{
  std::vector<bool> occupied_flags;
  bool is_claimed;
  int excitationRank;

  det_config() : is_claimed(false), excitationRank(0) {}

  det_config(std::vector<bool>& v, int n) : occupied_flags(v), is_claimed(false), excitationRank(n) {}

  det_config(const det_config& c) : occupied_flags(c.occupied_flags), is_claimed(c.is_claimed), excitationRank(c.excitationRank) {}

  ~det_config() {}

  void load_occ_string(std::string& str)
  {
    std::string::size_type text_length = str.size();
    occupied_flags.resize(text_length);
    for (size_t i = 0; i < text_length; i++)
      occupied_flags[i] = str[i] - '0';
  }

  bool operator==(const det_config& c) const
  {
    if (excitationRank != c.excitationRank)
    {
      return false;
    }
    if (occupied_flags.size() != c.occupied_flags.size())
    {
      RUN_ABORT("det_config::operator==() - ci_configurations are not compatible.");
    }
    if (count() != c.count())
    {
      run_log() << "c0: ";
      for (size_t i = 0; i < occupied_flags.size(); i++)
        run_log() << occupied_flags[i];
      run_log() << std::endl << "c1: ";
      for (size_t i = 0; i < c.occupied_flags.size(); i++)
        run_log() << c.occupied_flags[i];
      run_log() << std::endl;
      RUN_ABORT(
          "det_config::operator==() - ci_configurations are not compatible. Unequal number of occupied states. ");
    }
    for (size_t i = 0; i < occupied_flags.size(); i++)
    {
      if (occupied_flags[i] ^ c.occupied_flags[i])
      {
        return false;
      }
    }
    return true;
  }

  bool differsBySingle(const det_config& c, int& rem, int& add) const
  {
    if (c.excitationRank - excitationRank != 1)
      return false;
    if (occupied_flags.size() != c.occupied_flags.size())
    {
      RUN_ABORT("det_config::differsBySingle() - ci_configurations are not compatible.");
    }
    if (count() != c.count())
    {
      RUN_ABORT(
          "det_config::differsBySingle() - ci_configurations are not compatible. Unequal number of occupied states. ");
    }
    int nr = 0, na = 0, r = -1, a = -1;
    for (size_t i = 0; i < occupied_flags.size(); i++)
    {
      if (occupied_flags[i] ^ c.occupied_flags[i])
      {
        if (!(occupied_flags[i])) {
          na++;
          a = i;
        } else {
          nr++;
          r = i;
        }
      }
    }
    if (na == 1 && nr == 1)
    {
      rem = r;
      add = a;
      return true;
    }
    else
      return false;
  }

  int count() const
  {
    int res = 0;
    for (size_t i = 0; i < occupied_flags.size(); i++)
      if (occupied_flags[i])
        res++;
    return res;
  }
};

inline std::ostream& operator<<(std::ostream& out, const det_config& c)
{
  out << "ci det_config: ";
  for (size_t i = 0; i < c.occupied_flags.size(); i++)
    out << c.occupied_flags[i];
  out << std::endl;
  return out;
};
}
#endif
