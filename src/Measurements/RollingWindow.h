

#ifndef SIMLIB_ROLLING_WINDOW_H
#define SIMLIB_ROLLING_WINDOW_H
#include <deque>

template<class T>
struct RollingWindow
{
  int maxSize;
  T running_sum;
  T invSampleWeight;
  std::deque<T> dataStart;

  using value_type     = T;
  using reference      = T&;
  using size_type      = typename std::deque<T>::size_type;
  using iterator       = typename std::deque<T>::iterator;
  using const_iterator = typename std::deque<T>::const_iterator;

  explicit inline RollingWindow(size_type n = 100) : maxSize(n), running_sum(T()), invSampleWeight(1) {}

  inline void resize(size_type n, const T& x)
  {
    dataStart.resize(n, x);
    running_sum       = n * x;
    invSampleWeight = 1 / static_cast<T>(n);
  }

  inline void reserve(size_type n)
  {
    maxSize = n;
    this->clear();
  }

  inline void clear()
  {
    dataStart.clear();
    running_sum       = T();
    invSampleWeight = 1;
  }

  inline value_type mean() const { return running_sum * invSampleWeight; }

  inline value_type result() const { return running_sum; }

  inline size_type size() const { return dataStart.size(); }

  inline void operator()(const T& x)
  {
    dataStart.push_back(x);
    if (dataStart.size() < maxSize)
      running_sum += x;
    else
    {
      running_sum += x - dataStart.front();
      dataStart.pop_front();
    }
    invSampleWeight = 1 / static_cast<T>(dataStart.size());
  }
};
#endif
