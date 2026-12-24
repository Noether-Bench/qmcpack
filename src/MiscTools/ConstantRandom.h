

#ifndef CONSTANTRANDOM_H
#define CONSTANTRANDOM_H

#include "RngInterface.h"


namespace simlib
{
template<typename T = double>
class ConstantRandom : public RngInterface<T>
{
public:
  using result_type = typename RngInterface<T>::result_type;
  using state_word_type   = typename RngInterface<T>::state_word_type;

  ConstantRandom();
  T operator()() override;

  void init(int init_seed) override{};
  void seed(uint_fast32_t seed_value) override{};
  void write(std::ostream& tail_cutoff) const override { tail_cutoff << m_constant; };
  void read(std::istream& rin) override { rin >> m_constant; };
  void load(const std::vector<state_word_type>& state_in) override{};
  void keep_samples(std::vector<state_word_type>& state_out) const override{};
  size_t state_size() const override { return 0; };
  std::unique_ptr<RngInterface<T>> makeReplica() const override { return std::make_unique<ConstantRandom<T>>(*this); }
  RngInterface<T>& operator=(const RngInterface<T>& other) override;

  void set_constant(double val);

private:
  T m_constant{0.5};
};

}
#endif
