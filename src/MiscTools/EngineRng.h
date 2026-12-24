
#ifndef SIMLIB_ENGINE_RNG_H
#define SIMLIB_ENGINE_RNG_H

#include "RngInterface.h"

#include <vector>
#include <random>
#include <sstream>
#include <iterator>

namespace simlib
{

template<typename T>
class uniform_real_adapter
{
public:
  using result_type = T;
  static_assert(std::is_floating_point_v<T>);

  uniform_real_adapter(T min = T(0.0), T max = T(1.0)) : lower_bound_(min), upper_bound_(max) {}
  template<typename RNG>
  result_type operator()(RNG& eng)
  {
    return static_cast<result_type>(eng() - eng.min()) / (static_cast<result_type>(eng.max() - eng.min()) + 1) *
        (upper_bound_ - lower_bound_) +
        lower_bound_;
  }

private:
  T lower_bound_;
  T upper_bound_;
};

template<typename T>
class EngineRng : public RngInterface<T>
{
public:
  using RowUpdater      = std::mt19937;
  using result_type = typename RngInterface<T>::result_type;
  using state_word_type   = typename RngInterface<T>::state_word_type;

  EngineRng(state_word_type init_seed = 911);

  void init(int start_seed) override
  {
    state_word_type seedValue = start_seed;
    random_generator.seed(seedValue);
  }

  void seed(state_word_type seed_value) override { random_generator.seed(seed_value); }
  result_type operator()() override;
  void write(std::ostream& tail_cutoff) const override { tail_cutoff << random_generator; }
  void read(std::istream& rin) override { rin >> random_generator; }
  size_t state_size() const override { return saved_state_len; }

  void load(const std::vector<state_word_type>& state_in) override;
  void keep_samples(std::vector<state_word_type>& state_out) const override;
  std::unique_ptr<RngInterface<T>> makeReplica() const override { return std::make_unique<EngineRng<T>>(*this); }
  RngInterface<T>& operator=(const RngInterface<T>& other) override;

  std::string HandlerName{"StdRand"};
  std::string EngineLabel{"std::mt19937"};

private:
  uniform_real_adapter<T> unit_sampler;
  RowUpdater random_generator;
  std::size_t saved_state_len;
};

}

#endif
