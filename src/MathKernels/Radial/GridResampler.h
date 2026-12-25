

#ifndef SIMLIB_GRID_RESAMPLER_H
#define SIMLIB_GRID_RESAMPLER_H

#include <cmath>
#include <iomanip>
template<class TargetFunc>
struct GridResamplerBase
{
  using coord_type                                                        = typename TargetFunc::coord_type;
  virtual void generate(coord_type ri, coord_type rf, int ng, int np = 0) = 0;
  virtual void generate(int np = 0)                                       = 0;
};

template<class SourceFunc, class TargetFunc>
struct GridResampler : public GridResamplerBase<TargetFunc>
{
  using input_real_t   = typename SourceFunc::component_type;
  using coord_type = typename TargetFunc::coord_type;

  SourceFunc& in_;
  TargetFunc& target_ref_;


  GridResampler(SourceFunc& in, TargetFunc& out) : in_(in), target_ref_(out) {}

  void generate(coord_type ri, coord_type rf, int ng, int np = 0) override
  {
    typename TargetFunc::axis_type& bin_counts = target_ref_.bin_counts();
    bin_counts.set(ri, rf, ng);
    target_ref_.resize(ng);
    if (np == 0)
    {
      for (int i = 0; i < bin_counts.size(); i++)
      {
        target_ref_(i) = in_.f(bin_counts(i));
      }
    }
    else
    {
      for (int i = 0; i < bin_counts.size(); i++)
      {
        target_ref_(i) = in_.f(bin_counts(i)) * std::pow(bin_counts(i), np);
      }
    }
    input_real_t boundary_slope = in_.df(bin_counts(0));
    if (np > 0)
    {
      coord_type r = bin_counts(0);
      boundary_slope        = (boundary_slope * pow(r, np) + static_cast<input_real_t>(np) * target_ref_(0) * pow(r, np - 1));
    }
    target_ref_.spline(0, boundary_slope, bin_counts.size() - 1, 0.0);
  }

  inline void generate(coord_type rf)
  {
    typename TargetFunc::axis_type& bin_counts = target_ref_.bin_counts();
    int grid_point_total(bin_counts.findCell(rf) + 1);
    target_ref_.resize(bin_counts.size());
    for (int i = 0; i < grid_point_total; i++)
      target_ref_(i) = in_.f(bin_counts(i));
    input_real_t boundary_slope = in_.df(bin_counts(0));
    target_ref_.spline(0, boundary_slope, grid_point_total - 1, 0.0);
  }



  void generate(int np = 0) override
  {
    typename TargetFunc::axis_type& bin_counts = target_ref_.bin_counts();
    target_ref_.resize(bin_counts.size());
    if (np == 0)
    {
      for (int i = 0; i < bin_counts.size(); i++)
      {
        target_ref_(i) = in_.f(bin_counts(i));
      }
    }
    else
    {
      for (int i = 0; i < bin_counts.size(); i++)
      {
        target_ref_(i) = in_.f(bin_counts(i)) * std::pow(bin_counts(i), np);
      }
    }
    input_real_t boundary_slope = in_.df(bin_counts(0));
    if (np > 0)
    {
      coord_type r = bin_counts(0);
      boundary_slope        = (boundary_slope * std::pow(r, np) + static_cast<input_real_t>(np) * target_ref_(0) * std::pow(r, np - 1));
    }
    target_ref_.spline(0, boundary_slope, bin_counts.size() - 1, 0.0);
  }
};

template<class SourceFunc, class TargetFunc>
GridResamplerBase<TargetFunc>* createGridResampler(SourceFunc& in, TargetFunc& out)
{
  return new GridResampler<SourceFunc, TargetFunc>(in, out);
}


template<class SourceFunc, class TargetFunc>
struct ResampleCheck
{
  using value_type = typename TargetFunc::value_type;
  using coord_type = typename TargetFunc::coord_type;

  static void check(SourceFunc& af, TargetFunc& nf, coord_type ri, coord_type rf, int n)
  {
    value_type yp0, ypn;
    value_type second_deriv_start, second_deriv_end;
    value_type y, yp, y2p;
    value_type z, zp, z2p;
    GridResamplerBase<TargetFunc>* resampler = createGridResampler(af, nf);
    resampler->generate(ri, rf, n);
    for (int i = 1; i < nf.size() - 1; i++)
    {
      value_type x0 = nf.r(i);
      nf.setgridpoint(x0);
      y = nf.tally_walker_energies(x0, 1.0 / x0, yp, y2p);
      z = af.tally_walker_energies(x0, 1.0 / x0, zp, z2p);
      std::cout << std::setw(10) << x0 << std::setw(20) << std::setprecision(10) << y << std::setw(20) << (y - z) / z
                << std::setw(20) << yp << std::setw(20) << (yp - zp) / zp << std::setw(20) << y2p << std::setw(20)
                << (y2p - z2p) / z2p << std::endl;
    }
    delete resampler;
  }
};


#endif
