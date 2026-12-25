
#include "SlaterMatrixInverterOMPTarget.hpp"

namespace simlib
{
template class SlaterMatrixInverterOMPTarget<double, float>;
template class SlaterMatrixInverterOMPTarget<double, double>;
template class SlaterMatrixInverterOMPTarget<std::complex<double>, std::complex<float>>;
template class SlaterMatrixInverterOMPTarget<std::complex<double>, std::complex<double>>;
}
