

#include "OrbitalFftSpline.hpp"
#include <fftw3.h>
#include "spline_kernels/uspline_impl.hpp"
#include "uspline_helper.hpp"

namespace simlib
{
void OrbitalFftSpline::create(const FixedVector<int, 3>& gridShift)
{
  const int nx = grid_dims_[0];
  const int ny = grid_dims_[1];
  const int nz = grid_dims_[2];
  FftBuffer.resize(nx, ny, nz);
  FftPlan = fftw_plan_dft_3d(nx, ny, nz, reinterpret_cast<fftw_complex*>(FftBuffer.data()),
                             reinterpret_cast<fftw_complex*>(FftBuffer.data()), +1, FFTW_ESTIMATE);
  spline_samples_re.resize(nx, ny, nz);
  if (hasImagPart_)
    spline_samples_im.resize(nx, ny, nz);

  FixedVector<double, 3> start(0.0);
  FixedVector<double, 3> end(1.0);
  spline_r = uspline::make_uniform_3d_d(start, end, grid_dims_, gridShift);
  if (hasImagPart_)
    spline_i = uspline::make_uniform_3d_d(start, end, grid_dims_, gridShift);
}

OrbitalFftSpline::OrbitalFftSpline(const FixedVector<int, 3>& grid_dims,
                                   const FixedVector<int, 3>& gridShift,
                                   const bool hasImagPart)
    : grid_dims_(grid_dims), hasImagPart_(hasImagPart)
{ create(gridShift); }

OrbitalFftSpline::~OrbitalFftSpline() { clear(); }

void OrbitalFftSpline::clear()
{
  uspline::destroy(spline_r);
  uspline::destroy(spline_i);
  if (FftPlan != nullptr)
    fftw_destroy_plan(static_cast<fftw_plan>(FftPlan));
  FftPlan = nullptr;
}

void OrbitalFftSpline::fft_spline(const Vector<std::complex<double>>& cG,
                                  const std::vector<FixedVector<int, 3>>& miller_list,
                                  const FixedVector<double, 3>& cell_kpoint,
                                  const bool rotate)
{
  scatter_to_fft_grid(cG, miller_list, grid_dims_, FftBuffer);
  fftw_execute(static_cast<fftw_plan>(FftPlan));
  if (!(hasImagPart_)) {
    rephase_grid_to_real(FftBuffer, cell_kpoint, spline_samples_re, phase_offset_re, phase_offset_im);
    uspline::rebuild_state(spline_r, spline_samples_re.data());
  } else {
    if (rotate)
      rephase_grid_complex(FftBuffer, cell_kpoint, spline_samples_re, spline_samples_im, phase_offset_re, phase_offset_im);
    else
    {
      split_complex_parts(FftBuffer, spline_samples_re, spline_samples_im);
      phase_offset_re = 1.0;
      phase_offset_im = 0.0;
    }
    uspline::rebuild_state(spline_r, spline_samples_re.data());
    uspline::rebuild_state(spline_i, spline_samples_im.data());
  }
}
}
