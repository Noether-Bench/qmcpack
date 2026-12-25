

#ifndef CORE_DEFAULTRNG
#define CORE_DEFAULTRNG
#include "config.h"
#include <cstdint>
#include "config.h"
#include "ConstantRandom.h"
#include "EngineRng.h"

namespace simlib
{
template<class RNG>
class ThreadSafeRng : public RNG
{
public:
  using result_type = typename RNG::result_type;

  result_type operator()() override;
};

extern template class ThreadSafeRng<ConstantRandom<CORE_PRECISION_FULL>>;
extern template class ThreadSafeRng<EngineRng<CORE_PRECISION_FULL>>;

using DefaultRng = EngineRng<CORE_PRECISION_FULL>;
extern ThreadSafeRng<DefaultRng> shared_rng;
#define GlobalRng shared_rng
}

#endif
