

#include "math.hpp"
#include <cmath>
#include <limits>

namespace simlib
{
float numeric_limits<float>::infinity() { return std::numeric_limits<float>::infinity(); }
float numeric_limits<float>::quiet_NaN() { return std::numeric_limits<float>::quiet_NaN(); }

double numeric_limits<double>::infinity() { return std::numeric_limits<double>::infinity(); }
double numeric_limits<double>::quiet_NaN() { return std::numeric_limits<double>::quiet_NaN(); }

bool isnan(float a) { return std::isnan(a); }
bool isnan(double a) { return std::isnan(a); }

bool isfinite(float a) { return std::isfinite(a); }
bool isfinite(double a) { return std::isfinite(a); }

bool isinf(float a) { return std::isinf(a); }
bool isinf(double a) { return std::isinf(a); }
}
