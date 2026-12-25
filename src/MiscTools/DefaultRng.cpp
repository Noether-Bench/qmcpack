

#include "DefaultRng.h"
namespace simlib
{

template<class RNG>
typename RNG::result_type ThreadSafeRng<RNG>::operator()()
{
  result_type result;
#pragma omp critical
  {
    result = RNG::operator()();
  }
  return result;
}

template class ThreadSafeRng<ConstantRandom<CORE_PRECISION_FULL>>;
template class ThreadSafeRng<DefaultRng>;

ThreadSafeRng<ConstantRandom<CORE_PRECISION_FULL>> stub_rng_global;
ThreadSafeRng<DefaultRng> shared_rng;
}
