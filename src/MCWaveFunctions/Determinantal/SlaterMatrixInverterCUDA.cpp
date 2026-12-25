
#include "SlaterMatrixInverterCUDA.hpp"

namespace simlib
{
template class SlaterMatrixInverterCUDA<double, float>;
template class SlaterMatrixInverterCUDA<double, double>;
template class SlaterMatrixInverterCUDA<std::complex<double>, std::complex<float>>;
template class SlaterMatrixInverterCUDA<std::complex<double>, std::complex<double>>;
}
