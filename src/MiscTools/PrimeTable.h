

#ifndef SIMLIB_PRIME_TABLE_H
#define SIMLIB_PRIME_TABLE_H
#include <cstdint>
#include <limits>
#include <vector>

template<typename UnsignedT>
struct PrimeLimits
{};

template<>
struct PrimeLimits<std::uint32_t>
{
  enum
  {
    prime_ceiling        = 49979687,
    initial_count   = 4096,
    offset_modulus = 779156
  };
};

template<>
struct PrimeLimits<std::uint64_t>
{
  enum
  {
    prime_ceiling        = 3037000501U,
    initial_count   = 55108,
    offset_modulus = 146138719U
  };
};

template<typename UnsignedT>
struct PrimeTable : public PrimeLimits<UnsignedT>
{
  using result_type = UnsignedT;
  std::vector<UnsignedT> prime_list;
  using PrimeLimits<UnsignedT>::prime_ceiling;
  using PrimeLimits<UnsignedT>::initial_count;
  using PrimeLimits<UnsignedT>::offset_modulus;

  inline PrimeTable()
  {
    prime_list.reserve(2 * initial_count);
    prime_list.push_back(3);
    result_type top_prime = 3;
    int n               = initial_count;
    while (n)
    {
      top_prime += 2;
      bool prime_flag = true;
      for (int j = 0; j < prime_list.size(); j++)
      {
        if (top_prime % prime_list[j] == 0)
        {
          prime_flag = false;
          break;
        }
        else if (prime_list[j] * prime_list[j] > top_prime)
        {
          break;
        }
      }
      if (prime_flag)
      {
        prime_list.push_back(top_prime);
        n--;
      }
    }
  }

  inline result_type operator[](size_t i) const { return prime_list[i]; }

  inline size_t size() const { return prime_list.size(); }

  inline bool get(UnsignedT offset, int n, std::vector<UnsignedT>& prime_output)
  {
    offset = offset % offset_modulus;
    if (n + offset + 1 < prime_list.size())
    {
      prime_output.insert(prime_output.end(), prime_list.begin() + offset, prime_list.begin() + offset + n);
      return true;
    }
    UnsignedT top_prime = prime_list.back();
    int add_count        = offset + n - prime_list.size();
    while (add_count > 0 && top_prime < prime_ceiling)
    {
      top_prime += 2;
      bool prime_flag = true;
      for (int j = 0; j < prime_list.size(); j++)
      {
        if (top_prime % prime_list[j] == 0)
        {
          prime_flag = false;
          break;
        }
        else if (prime_list[j] * prime_list[j] > top_prime)
        {
          break;
        }
      }
      if (prime_flag)
      {
        prime_list.push_back(top_prime);
        add_count--;
      }
    }
    if (add_count)
    {
      std::ostringstream o;
      o << "  PrimeTable::get Failed to generate " << add_count << " prime numbers among " << n << " requested.";
      RUN_ABORT(o.str());
      return false;
    }
    prime_output.insert(prime_output.end(), prime_list.begin() + offset, prime_list.begin() + offset + n);
    return true;
  }
};
#endif
