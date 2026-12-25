
#include "EngineRng.h"
namespace simlib
{
template<typename T>
EngineRng<T>::EngineRng(state_word_type init_seed) : random_generator(init_seed)
{
  static_assert(std::is_same_v<RowUpdater::result_type, state_word_type>);
  std::vector<state_word_type> state;
  state.reserve(625);
  std::stringstream state_stream;
  state_stream << random_generator;
  std::copy(std::istream_iterator<state_word_type>(state_stream), std::istream_iterator<state_word_type>(), std::back_inserter(state));
  saved_state_len = state.size();
}

template<typename T>
void EngineRng<T>::load(const std::vector<state_word_type>& state_in)
{
  std::stringstream state_stream;
  std::copy(state_in.begin(), state_in.end(), std::ostream_iterator<state_word_type>(state_stream, " "));
  state_stream >> random_generator;
}

template<typename T>
void EngineRng<T>::keep_samples(std::vector<state_word_type>& state_out) const
{
  state_out.clear();
  std::stringstream state_stream;
  state_stream << random_generator;
  std::copy(std::istream_iterator<state_word_type>(state_stream), std::istream_iterator<state_word_type>(), std::back_inserter(state_out));
}

template<typename T>
typename EngineRng<T>::result_type EngineRng<T>::operator()()
{
  return unit_sampler(random_generator);
}

template<typename T>
RngInterface<T>& EngineRng<T>::operator=(const RngInterface<T>& other)
{
  return *this = dynamic_cast<const EngineRng<T>&>(other);
}

template class EngineRng<double>;
template class EngineRng<float>;
}
