

#ifndef SIMLIB_ORBITAL_FFT_SPLINE_H
#define SIMLIB_ORBITAL_FFT_SPLINE_H

#include <complex>
#include <uspline/uspline_structs.h>
#include <CoreContainers/FixedVector.h>
#include <CoreContainers/CoreArray.h>

namespace simlib
{
class OrbitalFftSpline
{
  NdArray<std::complex<double>, 3> FftBuffer;
  NdArray<double, 3> spline_samples_re, spline_samples_im;
  double phase_offset_re, phase_offset_im;
  UniformSpline_3d_d* spline_r = nullptr;
  UniformSpline_3d_d* spline_i = nullptr;
  void* FftPlan           = nullptr;

  const FixedVector<int, 3>& grid_dims_;
  const bool hasImagPart_;

  void create(const FixedVector<int, 3>& gridShift);

public:
  OrbitalFftSpline(const FixedVector<int, 3>& grid_dims, const FixedVector<int, 3>& gridShift, const bool hasImagPart);

  ~OrbitalFftSpline();

  auto getPhaseOffset() const { return std::complex<double>(phase_offset_re, phase_offset_im); }
  auto& fetch_grid_re() { return *spline_r; }
  auto& fetch_grid_im() { return *spline_i; }

  void clear();

  void fft_spline(const Vector<std::complex<double>>& cG,
                  const std::vector<FixedVector<int, 3>>& miller_list,
                  const FixedVector<double, 3>& cell_kpoint,
                  const bool rotate);
};
}
#endif
