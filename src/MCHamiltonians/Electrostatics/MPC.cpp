

#include "MPC.h"
#include "PeriodicCell/ParticleBoundaries.h"
#include "CoreContainers/CoreArray.h"
#include "CoreData/AttributeCollection.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "SpatialSets/Walkers/WalkerPopulation.h"
#include "MiscTools/IterHelpers.h"

#include <fftw3.h>

#include <array>
#include <string_view>

namespace simlib
{
MPC::MPC(ParticleSystem& one_particle, double min_spacing)
    : GvecEnergyLimit(min_spacing), dist_intra_ID(one_particle.attachDistTable(one_particle, DistTableMode::NO_MODES)), NeedsSetup(true)
{
  initSplit(one_particle);
}

MPC::~MPC() = default;

void MPC::init_recip_vectors(const ParticleSystem& one_particle)
{
  FixedVector<int, CORE_DIM> gvecExtent(0);
  PointVec b[CORE_DIM];
  for (int j = 0; j < CORE_DIM; j++)
    b[j] = static_cast<WorkFloatType>(2.0 * M_PI) * one_particle.cellLattice().b(j);
  int density_coef_count = one_particle.Density_Fourier.size();
  int reduced_gvec_count = one_particle.DensityMillerIndices.size();
  assert(one_particle.Density_Fourier.size() == one_particle.DensityMillerIndices.size());
  for (int iG = 0; iG < one_particle.DensityMillerIndices.size(); iG++)
  {
    FixedVector<int, CORE_DIM> recip_index = one_particle.DensityMillerIndices[iG];
    PointVec G                       = (double)recip_index[0] * b[0];
    for (int j = 1; j < CORE_DIM; j++)
      G += (double)recip_index[j] * b[j];
    if (0.5 * dot(G, G) < GvecEnergyLimit)
    {
      for (int j = 0; j < CORE_DIM; j++)
        gvecExtent[j] = std::max(gvecExtent[j], std::abs(recip_index[j]));
      GVectorList.push_back(G);
      recip_int_vecs.push_back(recip_index);
      density_recip.push_back(one_particle.Density_Fourier[iG]);
    }
  }
  for (int cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    spline_mesh_dims[cart_axis] = 4 * gvecExtent[cart_axis];
  MaxGridExtent = std::max(gvecExtent[0], std::max(gvecExtent[1], gvecExtent[2]));
  run_log() << "  Using " << GVectorList.size() << " G-vectors for MPC interaction.\n";
  run_log() << "   Using real-space box of size [" << spline_mesh_dims[0] << "," << spline_mesh_dims[1] << "," << spline_mesh_dims[2]
            << "] for MPC spline.\n";
}


double MPC::compute_recip_sum(const ParticleSystem& one_particle, std::vector<double>& g_G, int N)
{
  double L     = one_particle.cellLattice().equal_volume_radius;
  double GridLengthInv  = 1.0 / L;
  double inv_radius_cubed = GridLengthInv * GridLengthInv * GridLengthInv;
  NdArray<std::complex<double>, 3> realSpaceKernel(N, N, N);
  NdArray<std::complex<double>, 3> recip_grid(N, N, N);
  DistanceTableBounds<WorkFloatType, 3, SUPERCELL_PERIODIC> min_image_bc(one_particle.cellLattice());
  double inv_mesh_size = 1.0 / (double)N;
  FixedVector<WorkFloatType, 3> u, r;
  for (int ix = 0; ix < N; ix++)
  {
    u[0] = inv_mesh_size * ix;
    for (int iy = 0; iy < N; iy++)
    {
      u[1] = inv_mesh_size * iy;
      for (int iz = 0; iz < N; iz++)
      {
        u[2] = inv_mesh_size * iz;
        r    = one_particle.cellLattice().toEuclidean(u);
        double separation_norm = std::sqrt(min_image_bc.apply_boundary(r));
        if (separation_norm < L)
          realSpaceKernel(ix, iy, iz) = -0.5 * separation_norm * separation_norm * inv_radius_cubed + 1.5 * GridLengthInv;
        else
          realSpaceKernel(ix, iy, iz) = 1.0 / separation_norm;
      }
    }
  }
  fftw_plan fft = fftw_plan_dft_3d(N, N, N, (fftw_complex*)realSpaceKernel.data(), (fftw_complex*)recip_grid.data(), 1, FFTW_ESTIMATE);
  fftw_execute(fft);
  fftw_destroy_plan(fft);
  double norm = inv_mesh_size * inv_mesh_size * inv_mesh_size;
  int recip_count    = recip_int_vecs.size();
  for (int iG = 0; iG < recip_count; iG++)
  {
    FixedVector<int, CORE_DIM> recip_index = recip_int_vecs[iG];
    for (int j = 0; j < CORE_DIM; j++)
      recip_index[j] = (recip_index[j] + N) % N;
    g_G[iG] = norm * real(recip_grid(recip_index[0], recip_index[1], recip_index[2]));
  }
  return norm * real(recip_grid(0, 0, 0));
}


inline double extrapolate_limit(int N, FixedVector<double, 3> recip_vec3)
{
  FullTensor<double, 3> A, Ainv;
  double inv_sq_mesh1             = 1.0 / (double)(N * N);
  double inv_sq_mesh2             = 1.0 / (double)((2 * N) * (2 * N));
  double inv_sq_mesh4             = 1.0 / (double)((4 * N) * (4 * N));
  A(0, 0)                   = 1.0;
  A(0, 1)                   = inv_sq_mesh1;
  A(0, 2)                   = inv_sq_mesh1 * inv_sq_mesh1;
  A(1, 0)                   = 1.0;
  A(1, 1)                   = inv_sq_mesh2;
  A(1, 2)                   = inv_sq_mesh2 * inv_sq_mesh2;
  A(2, 0)                   = 1.0;
  A(2, 1)                   = inv_sq_mesh4;
  A(2, 2)                   = inv_sq_mesh4 * inv_sq_mesh4;
  Ainv                      = invert_tensor(A);
  FixedVector<double, 3> abc = dot(Ainv, recip_vec3);
  return abc[0];
}


inline double extrapolate_limit(int N, FixedVector<double, 2> recip_vec2)
{
  FullTensor<double, 2> A, Ainv;
  double inv_sq_mesh1             = 1.0 / (double)(N * N);
  double inv_sq_mesh2             = 1.0 / (double)((2 * N) * (2 * N));
  A(0, 0)                   = 1.0;
  A(0, 1)                   = inv_sq_mesh1;
  A(1, 0)                   = 1.0;
  A(1, 1)                   = inv_sq_mesh2;
  Ainv                      = invert_tensor(A);
  FixedVector<double, 2> abc = dot(Ainv, recip_vec2);
  return abc[0];
}


std::unique_ptr<HamiltonianTerm> MPC::makeReplica(ParticleSystem& P) const
{
  auto cloned_operator = std::make_unique<MPC>(*this);
  return cloned_operator;
}

void MPC::init_recip_kernel(const ParticleSystem& one_particle)
{
  int recip_count = recip_int_vecs.size();
  f_G.resize(recip_count);
  int N = std::max(64, 2 * MaxGridExtent + 1);
  std::vector<double> recip_sum_N(recip_count), recip_sum_2N(recip_count), recip_sum_4N(recip_count);
  const double zero_recip_N  = compute_recip_sum(one_particle, recip_sum_N, 1 * N);
  const double zero_recip_2N = compute_recip_sum(one_particle, recip_sum_2N, 2 * N);
  const double zero_recip_4N = compute_recip_sum(one_particle, recip_sum_4N, 4 * N);
  double inv_volume = 1.0 / one_particle.cellLattice().CellMeasure;
  double L      = one_particle.cellLattice().equal_volume_radius;
  FixedVector<double, 2> zero_recip_vec2(zero_recip_2N, zero_recip_4N);
  FixedVector<double, 3> zero_recip_vec3(zero_recip_N, zero_recip_2N, zero_recip_4N);
  f_0 = extrapolate_limit(N, zero_recip_vec3);
  run_log().precision(12);
  run_log() << "    Linear extrapolate_limit    = " << std::scientific << extrapolate_limit(2 * N, zero_recip_vec2) << std::endl;
  run_log() << "    Quadratic extrapolate_limit = " << std::scientific << f_0 << std::endl;
  f_0 += 0.4 * M_PI * L * L * inv_volume;
  double largest_gap = 0.0, largest_gap_linear = 0.0, largest_gap_quad = 0.0;
  for (int iG = 0; iG < recip_count; iG++)
  {
    FixedVector<double, 2> recip_vec2(recip_sum_2N[iG], recip_sum_4N[iG]);
    FixedVector<double, 3> recip_vec3(recip_sum_N[iG], recip_sum_2N[iG], recip_sum_4N[iG]);
    double linear_limit = extrapolate_limit(2 * N, recip_vec2);
    double quad_limit   = extrapolate_limit(N, recip_vec3);
    double gauss_step         = std::abs(linear_limit - quad_limit);
    if (gauss_step > largest_gap)
    {
      largest_gap     = gauss_step;
      largest_gap_linear  = linear_limit;
      largest_gap_quad = quad_limit;
    }
    f_G[iG]   = quad_limit;
    double G2 = dot(GVectorList[iG], GVectorList[iG]);
    double G  = std::sqrt(G2);
    f_G[iG] += inv_volume * M_PI * (4.0 / G2 + 12.0 / (L * L * G2 * G2) * (std::cos(G * L) - std::sin(G * L) / (G * L)));
  }
  std::array<char, 1000> msg_buffer;
  int length = std::snprintf(msg_buffer.data(), msg_buffer.size(),
                             "    Worst MPC discrepancy:\n"
                             "      Linear Extrap   : %18.14e\n"
                             "      Quadratic Extrap: %18.14e\n",
                             largest_gap_linear, largest_gap_quad);
  if (length < 0)
    throw std::runtime_error("Error generating buffer string");
  run_log() << std::string_view(msg_buffer.data(), length);
}

void MPC::init_spline(const ParticleSystem& one_particle)
{
  NdArray<std::complex<double>, 3> realSpaceKernel(spline_mesh_dims), recip_grid(spline_mesh_dims);
  NdArray<double, 3> spline_samples(spline_mesh_dims);
  recip_grid   = std::complex<double>();
  const_potential = 0.0;
  const WorkFloatType vol     = one_particle.cellLattice().CellMeasure;
  const WorkFloatType inv_volume  = 1.0 / one_particle.cellLattice().CellMeasure;
  const WorkFloatType half_cell_vol = vol / 2.0;
  for (int iG = 0; iG < GVectorList.size(); iG++)
  {
    FixedVector<int, CORE_DIM> recip_index = recip_int_vecs[iG];
    PointVec G                       = GVectorList[iG];
    double G2                       = dot(G, G);
    FixedVector<int, CORE_DIM> index;
    for (int j = 0; j < CORE_DIM; j++)
      index[j] = (recip_index[j] + spline_mesh_dims[j]) % spline_mesh_dims[j];

    const WorkFloatType xxx(vol * (4.0 * M_PI * inv_volume / G2 - f_G[iG]));
    if (!(index[0] == 0 && index[1] == 0 && index[2] == 0))
    {
      recip_grid(index[0], index[1], index[2]) = xxx * density_recip[iG];
      const_potential -= half_cell_vol * xxx * norm(density_recip[iG]);
    }
  }
  const WorkFloatType vol_zero_kernel = vol * f_0;
  recip_grid(0, 0, 0)       = -vol_zero_kernel * density_recip[0];
  const_potential += half_cell_vol * vol_zero_kernel * norm(density_recip[0]);

  run_log() << "  Constant potential = " << const_potential << std::endl;
  fftw_plan fft = fftw_plan_dft_3d(spline_mesh_dims[0], spline_mesh_dims[1], spline_mesh_dims[2], (fftw_complex*)recip_grid.data(),
                                   (fftw_complex*)realSpaceKernel.data(), -1, FFTW_ESTIMATE);
  fftw_execute(fft);
  fftw_destroy_plan(fft);
  for (int i0 = 0; i0 < spline_mesh_dims[0]; i0++)
    for (int i1 = 0; i1 < spline_mesh_dims[1]; i1++)
      for (int i2 = 0; i2 < spline_mesh_dims[2]; i2++)
        spline_samples(i0, i1, i2) = real(realSpaceKernel(i0, i1, i2));
  BoundarySpec_d bc0, bc1, bc2;
  UniformAxis axis_grid0, axis_grid1, axis_grid2;
  axis_grid0.start = 0.0;
  axis_grid0.end   = 1.0;
  axis_grid0.num   = spline_mesh_dims[0];
  axis_grid1.start = 0.0;
  axis_grid1.end   = 1.0;
  axis_grid1.num   = spline_mesh_dims[1];
  axis_grid2.start = 0.0;
  axis_grid2.end   = 1.0;
  axis_grid2.num   = spline_mesh_dims[2];
  bc0.left_kind = bc0.rBoundCode = CYCLIC;
  bc1.left_kind = bc1.rBoundCode = CYCLIC;
  bc2.left_kind = bc2.rBoundCode = CYCLIC;
  long_range_spline =
      std::shared_ptr<UniformSpline_3d_d>(make_uniform_3d_d(axis_grid0, axis_grid1, axis_grid2, bc0, bc1, bc2, spline_samples.data()),
                                     release_spline_any);
}

void MPC::initSplit(const ParticleSystem& one_particle)
{
  ParticleTotal = one_particle.particleCount();
  run_log() << "\n  === Initializing MPC interaction === " << std::endl;
  init_recip_vectors(one_particle);
  init_recip_kernel(one_particle);
  init_spline(one_particle);
  run_log() << "  === MPC interaction initialized === \n\n";
}

MPC::Result_t MPC::tally_walker_energies(ParticleSystem& P)
{
  stored_value_ = evalShortRange(P) + evalLongRange(P) + const_potential;
  return stored_value_;
}

bool MPC::put(xmlNodePtr cur)
{
  GvecEnergyLimit = -1.0;
  CoreAttributeSet attr_set;
  attr_set.add(GvecEnergyLimit, "min_spacing");
  attr_set.put(cur);
  if (GvecEnergyLimit < 0.0)
  {
    GvecEnergyLimit = 30.0;
    run_log() << "    MPC cutoff not found.  Set using \"min_spacing\" attribute.\n"
              << "    Setting to default value of " << GvecEnergyLimit << std::endl;
  }
  return true;
}

MPC::Result_t MPC::evalShortRange(ParticleSystem& P) const
{
  const auto& dist_intra = P.getSelfDistTable(dist_intra_ID);
  SeparationTable::SeparationRow pair_separation(ParticleTotal);
  SeparationTable::ShiftRow pair_displacements(ParticleTotal);
  WorkFloatType SR = 0.0;
  const WorkFloatType cunit(1);
  for (size_t integer_part = 1; integer_part < ParticleTotal; integer_part++)
  {
    WorkFloatType energy_sum(0);
    dist_intra.fillSepRow(P, integer_part, pair_separation, pair_displacements, 0, integer_part);
    for (size_t j = 0; j < integer_part; ++j)
      energy_sum += cunit / pair_separation[j];
    SR += energy_sum;
  }
  return SR;
}

MPC::Result_t MPC::evalLongRange(ParticleSystem& P) const
{
  WorkFloatType LR = 0.0;
  double val;
  for (int i = 0; i < ParticleTotal; i++)
  {
    const auto u = P.cellLattice().toLatticeWrapped(P.R[i]);
    eval_UniformSpline_3d_d(long_range_spline.get(), u[0], u[1], u[2], &val);
    LR += val;
  }
  return LR;
}

}
