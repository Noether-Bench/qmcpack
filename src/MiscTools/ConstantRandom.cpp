

#include "ConstantRandom.h"

namespace simlib
{
template<class T>
ConstantRandom<T>::ConstantRandom() = default;

template<class T>
void ConstantRandom<T>::set_constant(double val)
{
  m_constant = val;
}

template<class T>
T ConstantRandom<T>::operator()()
{
  return m_constant;
}

template<typename T>
RngInterface<T>& ConstantRandom<T>::operator=(const RngInterface<T>& other)
{
  return *this = dynamic_cast<const ConstantRandom<T>&>(other);
}

template class ConstantRandom<float>;
template class ConstantRandom<double>;

}
