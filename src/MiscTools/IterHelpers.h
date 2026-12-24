

#ifndef CORE_ITERATOR_UTILITIES_H
#define CORE_ITERATOR_UTILITIES_H

namespace simlib
{
template<class IT>
inline void release_pointers(IT first, IT last)
{
  while (first != last)
  {
    if (*first)
      delete *first;
    ++first;
  }
}


template<typename IT1, typename IT2>
inline void add_range_into(IT1 first, IT1 last, IT2 res)
{
  while (first != last)
    *res++ += *first++;
}


}
#endif
