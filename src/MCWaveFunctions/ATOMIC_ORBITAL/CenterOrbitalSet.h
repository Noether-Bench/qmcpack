
#ifndef SIMLIB_SOA_SPHERICALORBITAL_BASISSET_H
#define SIMLIB_SOA_SPHERICALORBITAL_BASISSET_H

#include "CPU/math.hpp"
#include "TunableObject.h"
#include <WorkspacePool.h>
#include "OmpDevice/MappedAlignedAllocators.hpp"

namespace simlib
{
template<typename ROT, typename SH>
class CenterOrbitalSet
{
public:
  using RadialFunctorBatch_t  = ROT;
  using WorkFloatType         = typename ROT::WorkFloatType;
  using GridBaseAlias         = typename ROT::GridBaseAlias;
  using ValueType        = typename MCTraits::ValueType;
  using DeviceArray4D   = NdArray<WorkFloatType, 4, PageLockedMappedAllocator<WorkFloatType>>;
  using DeviceArray3D   = NdArray<WorkFloatType, 3, PageLockedMappedAllocator<WorkFloatType>>;
  using DeviceArray2D   = NdArray<WorkFloatType, 2, PageLockedMappedAllocator<WorkFloatType>>;
  using DeviceVector    = Vector<ValueType, PageLockedMappedAllocator<ValueType>>;
  using OffloadIndexVector = Vector<int, PageLockedMappedAllocator<int>>;
  using ShiftList       = Vector<WorkFloatType, PageLockedMappedAllocator<WorkFloatType>>;
  using CenterIndexList = Vector<size_t, PageLockedMappedAllocator<size_t>>;

  explicit CenterOrbitalSet(int max_l, bool addMSign = false)
      : Ylm(max_l, addMSign),
        image_phase_ptr_(std::make_shared<DeviceVector>()),
        image_shift_ptr_(std::make_shared<DeviceArray2D>()),
        image_phase_(*image_phase_ptr_),
        image_shift_(*image_shift_ptr_),
        radial_index_ptr_(std::make_shared<OffloadIndexVector>()),
        sph_index_ptr_(std::make_shared<OffloadIndexVector>()),
        NL(*radial_index_ptr_),
        LM(*sph_index_ptr_),
        sphharm_timer_(allocGlobalTimer("CenterOrbitalSet::Ylm", timer_level_detailed)),
        radial_timer_(allocGlobalTimer("CenterOrbitalSet::Rnl", timer_level_detailed)),
        image_timer_(allocGlobalTimer("CenterOrbitalSet::image_count", timer_level_detailed)),
        nelec_image_timer_(allocGlobalTimer("CenterOrbitalSet::nelec_pbc_images", timer_level_detailed)),
        twist_timer_(allocGlobalTimer("CenterOrbitalSet::wave_angle", timer_level_detailed)),
        orb_timer_(allocGlobalTimer("CenterOrbitalSet::psi", timer_level_detailed))
  {}

  void registerOptVariables(TunableParamSet& active)
  {
  }

  void syncVariableIndices(const TunableParamSet& active)
  {
  }

  void syncOptParameters(const TunableParamSet& active)
  {
  }

  inline int getBasisCount() const
  {
    return AoBasisSize;
  }

  void setImageParams(const FixedVector<int, 3>& image_count,
                    const FixedVector<double, 3> twist_vector,
                    const DeviceVector& ImagePhases,
                    const DeviceArray2D& ImageShifts)
  {
    PeriodicCopies                     = image_count;
    image_phase_ = ImagePhases;
    image_shift_ = ImageShifts;
    BoundaryTwist                    = twist_vector;

    image_phase_.syncToDevice();
    image_shift_.syncToDevice();
  }


  inline void closeOutBlock()
  {
    AoBasisSize = LM.size();
    NL.syncToDevice();
    LM.syncToDevice();
    basisWorkspace.resize(std::max(Ylm.size(), RadialIdMap.size()));
  }

  template<typename T>
  inline void setRadialLimit(T outermost_radius)
  { CutoffRadius = (outermost_radius > 0) ? outermost_radius : RadialSplineSet.outermost_radius(); }

  inline void bindCenter(int c, int offset) {}

  void flagSTypeOrbitals(std::vector<bool>& s_type_mask) const
  {
    for (int i = 0; i < AoBasisSize; i++)
    {
      s_type_mask[i] = (RadialIdMap[NL[i]][1] == 0);
    }
  }

  template<typename LAT, typename T, typename PointVec, typename VGL>
  inline void evaluateVdl(const LAT& sim_cell, const T r, const PointVec& dr, const size_t offset, VGL& vgl, PointVec Tv)
  {
    int ImageOffsetX, ImageOffsetY, ImageOffsetZ;

    PointVec image_disp;
    T proposed_pos;

#if not defined(MC_COMPLEX)
    const ValueType image_phase_fix = 1;
#else

    WorkFloatType twist_angle = BoundaryTwist[0] * Tv[0] + BoundaryTwist[1] * Tv[1] + BoundaryTwist[2] * Tv[2];
    WorkFloatType s, c;
    simlib::sincos(-twist_angle, &s, &c);
    const ValueType image_phase_fix(c, s);
#endif

    constexpr T cunit(1);
    constexpr T const_two(2);


    WorkFloatType* restrict phi   = basisWorkspace.data(0);
    WorkFloatType* restrict phi_gradients  = basisWorkspace.data(1);
    WorkFloatType* restrict laplacian_val = basisWorkspace.data(2);

    auto* restrict psi      = vgl.data(0) + offset;
    const T* restrict sphharm_v = Ylm[0];
    auto* restrict psi_gradient_x   = vgl.data(1) + offset;
    const T* restrict sphharm_x = Ylm[1];
    auto* restrict psi_gradient_y   = vgl.data(2) + offset;
    const T* restrict sphharm_y = Ylm[2];
    auto* restrict psi_gradient_z   = vgl.data(3) + offset;
    const T* restrict sphharm_z = Ylm[3];
    auto* restrict laplacian_psi    = vgl.data(4) + offset;
    const T* restrict sphharm_lap = Ylm[4];

    for (size_t ib = 0; ib < AoBasisSize; ++ib)
    {
      psi[ib]    = 0;
      psi_gradient_x[ib] = 0;
      psi_gradient_y[ib] = 0;
      psi_gradient_z[ib] = 0;
      laplacian_psi[ib]  = 0;
    }
    int iter = -1;
    for (int i = 0; i <= PeriodicCopies[0]; i++)
    {
      ImageOffsetX = ((i % 2) * 2 - 1) * ((i + 1) / 2);
      for (int j = 0; j <= PeriodicCopies[1]; j++)
      {
        ImageOffsetY = ((j % 2) * 2 - 1) * ((j + 1) / 2);
        for (int k = 0; k <= PeriodicCopies[2]; k++)
        {
          ImageOffsetZ = ((k % 2) * 2 - 1) * ((k + 1) / 2);

          image_disp[0] = dr[0] + (ImageOffsetX * sim_cell.R(0, 0) + ImageOffsetY * sim_cell.R(1, 0) + ImageOffsetZ * sim_cell.R(2, 0));
          image_disp[1] = dr[1] + (ImageOffsetX * sim_cell.R(0, 1) + ImageOffsetY * sim_cell.R(1, 1) + ImageOffsetZ * sim_cell.R(2, 1));
          image_disp[2] = dr[2] + (ImageOffsetX * sim_cell.R(0, 2) + ImageOffsetY * sim_cell.R(1, 2) + ImageOffsetZ * sim_cell.R(2, 2));

          proposed_pos = std::sqrt(dot(image_disp, image_disp));

          iter++;
          if (proposed_pos >= CutoffRadius)
            continue;

          const T x = -image_disp[0], y = -image_disp[1], z = -image_disp[2];
          Ylm.evaluateVdl(x, y, z);

          RadialSplineSet.tally_walker_energies(proposed_pos, phi, phi_gradients, laplacian_val);

          const T inv_radius = cunit / proposed_pos;

          const ValueType ImagePhase = image_phase_[iter] * image_phase_fix;

          for (size_t ib = 0; ib < AoBasisSize; ++ib)
          {
            const int nl(NL[ib]);
            const int lm(LM[ib]);
            const T drad_over_r = inv_radius * phi_gradients[nl];
            const T ang       = sphharm_v[lm];
            const T rgrad_x      = drad_over_r * x;
            const T rgrad_y      = drad_over_r * y;
            const T rgrad_z      = drad_over_r * z;
            const T harm_x     = sphharm_x[lm];
            const T harm_y     = sphharm_y[lm];
            const T harm_z     = sphharm_z[lm];
            const T vr        = phi[nl];

            psi[ib] += ang * vr * ImagePhase;
            psi_gradient_x[ib] += (ang * rgrad_x + vr * harm_x) * ImagePhase;
            psi_gradient_y[ib] += (ang * rgrad_y + vr * harm_y) * ImagePhase;
            psi_gradient_z[ib] += (ang * rgrad_z + vr * harm_z) * ImagePhase;
            laplacian_psi[ib] += (ang * (const_two * drad_over_r + laplacian_val[nl]) + const_two * (rgrad_x * harm_x + rgrad_y * harm_y + rgrad_z * harm_z) +
                          vr * sphharm_lap[lm]) *
                ImagePhase;
          }
        }
      }
    }
  }

  template<typename LAT, typename T, typename PointVec, typename VGH>
  inline void evaluateVDH(const LAT& sim_cell, const T r, const PointVec& dr, const size_t offset, VGH& vgh, PointVec Tv)
  {
    int ImageOffsetX, ImageOffsetY, ImageOffsetZ;

    PointVec image_disp;
    T proposed_pos;

    constexpr T cunit(1.);
    constexpr T const_two(2.);

#if not defined(MC_COMPLEX)
    const ValueType image_phase_fix = 1;
#else

    WorkFloatType twist_angle = BoundaryTwist[0] * Tv[0] + BoundaryTwist[1] * Tv[1] + BoundaryTwist[2] * Tv[2];
    WorkFloatType s, c;
    simlib::sincos(-twist_angle, &s, &c);
    const ValueType image_phase_fix(c, s);
#endif

    WorkFloatType* restrict phi   = basisWorkspace.data(0);
    WorkFloatType* restrict phi_gradients  = basisWorkspace.data(1);
    WorkFloatType* restrict laplacian_val = basisWorkspace.data(2);

    auto* restrict psi      = vgh.data(0) + offset;
    const T* restrict sphharm_v = Ylm[0];
    auto* restrict psi_gradient_x   = vgh.data(1) + offset;
    const T* restrict sphharm_x = Ylm[1];
    auto* restrict psi_gradient_y   = vgh.data(2) + offset;
    const T* restrict sphharm_y = Ylm[2];
    auto* restrict psi_gradient_z   = vgh.data(3) + offset;
    const T* restrict sphharm_z = Ylm[3];

    auto* restrict orb_hess_xx  = vgh.data(4) + offset;
    const T* restrict sphharm_xx = Ylm[4];
    auto* restrict orb_hess_xy  = vgh.data(5) + offset;
    const T* restrict sphharm_xy = Ylm[5];
    auto* restrict orb_hess_xz  = vgh.data(6) + offset;
    const T* restrict sphharm_xz = Ylm[6];
    auto* restrict orb_hess_yy  = vgh.data(7) + offset;
    const T* restrict sphharm_yy = Ylm[7];
    auto* restrict orb_hess_yz  = vgh.data(8) + offset;
    const T* restrict sphharm_yz = Ylm[8];
    auto* restrict orb_hess_zz  = vgh.data(9) + offset;
    const T* restrict sphharm_zz = Ylm[9];

    for (size_t ib = 0; ib < AoBasisSize; ++ib)
    {
      psi[ib]      = 0;
      psi_gradient_x[ib]   = 0;
      psi_gradient_y[ib]   = 0;
      psi_gradient_z[ib]   = 0;
      orb_hess_xx[ib] = 0;
      orb_hess_xy[ib] = 0;
      orb_hess_xz[ib] = 0;
      orb_hess_yy[ib] = 0;
      orb_hess_yz[ib] = 0;
      orb_hess_zz[ib] = 0;
    }

    int iter = -1;
    for (int i = 0; i <= PeriodicCopies[0]; i++)
    {
      ImageOffsetX = ((i % 2) * 2 - 1) * ((i + 1) / 2);
      for (int j = 0; j <= PeriodicCopies[1]; j++)
      {
        ImageOffsetY = ((j % 2) * 2 - 1) * ((j + 1) / 2);
        for (int k = 0; k <= PeriodicCopies[2]; k++)
        {
          ImageOffsetZ    = ((k % 2) * 2 - 1) * ((k + 1) / 2);
          image_disp[0] = dr[0] + ImageOffsetX * sim_cell.R(0, 0) + ImageOffsetY * sim_cell.R(1, 0) + ImageOffsetZ * sim_cell.R(2, 0);
          image_disp[1] = dr[1] + ImageOffsetX * sim_cell.R(0, 1) + ImageOffsetY * sim_cell.R(1, 1) + ImageOffsetZ * sim_cell.R(2, 1);
          image_disp[2] = dr[2] + ImageOffsetX * sim_cell.R(0, 2) + ImageOffsetY * sim_cell.R(1, 2) + ImageOffsetZ * sim_cell.R(2, 2);
          proposed_pos     = std::sqrt(dot(image_disp, image_disp));

          iter++;
          if (proposed_pos >= CutoffRadius)
            continue;

          const T x = -image_disp[0], y = -image_disp[1], z = -image_disp[2];
          Ylm.evaluateVDH(x, y, z);

          RadialSplineSet.tally_walker_energies(proposed_pos, phi, phi_gradients, laplacian_val);

          const T inv_radius = cunit / proposed_pos;

          const ValueType ImagePhase = image_phase_[iter] * image_phase_fix;

          for (size_t ib = 0; ib < AoBasisSize; ++ib)
          {
            const int nl(NL[ib]);
            const int lm(LM[ib]);
            const T drad_over_r = inv_radius * phi_gradients[nl];
            const T ang       = sphharm_v[lm];
            const T rgrad_x      = drad_over_r * x;
            const T rgrad_y      = drad_over_r * y;
            const T rgrad_z      = drad_over_r * z;

            const T rhess_tmp = inv_radius * inv_radius * (laplacian_val[nl] - drad_over_r);
            const T rgrad_xx   = x * x * rhess_tmp + drad_over_r;
            const T rgrad_xy   = x * y * rhess_tmp;
            const T rgrad_xz   = x * z * rhess_tmp;
            const T rgrad_yy   = y * y * rhess_tmp + drad_over_r;
            const T rgrad_yz   = y * z * rhess_tmp;
            const T rgrad_zz   = z * z * rhess_tmp + drad_over_r;

            const T harm_x  = sphharm_x[lm];
            const T harm_y  = sphharm_y[lm];
            const T harm_z  = sphharm_z[lm];
            const T harm_xx = sphharm_xx[lm];
            const T harm_xy = sphharm_xy[lm];
            const T harm_xz = sphharm_xz[lm];
            const T harm_yy = sphharm_yy[lm];
            const T harm_yz = sphharm_yz[lm];
            const T harm_zz = sphharm_zz[lm];

            const T vr = phi[nl];

            psi[ib] += ang * vr * ImagePhase;
            psi_gradient_x[ib] += (ang * rgrad_x + vr * harm_x) * ImagePhase;
            psi_gradient_y[ib] += (ang * rgrad_y + vr * harm_y) * ImagePhase;
            psi_gradient_z[ib] += (ang * rgrad_z + vr * harm_z) * ImagePhase;


            orb_hess_xx[ib] += (rgrad_xx * ang + harm_xx * vr + const_two * rgrad_x * harm_x) * ImagePhase;
            orb_hess_xy[ib] += (rgrad_xy * ang + harm_xy * vr + rgrad_x * harm_y + rgrad_y * harm_x) * ImagePhase;
            orb_hess_xz[ib] += (rgrad_xz * ang + harm_xz * vr + rgrad_x * harm_z + rgrad_z * harm_x) * ImagePhase;
            orb_hess_yy[ib] += (rgrad_yy * ang + harm_yy * vr + const_two * rgrad_y * harm_y) * ImagePhase;
            orb_hess_yz[ib] += (rgrad_yz * ang + harm_yz * vr + rgrad_y * harm_z + rgrad_z * harm_y) * ImagePhase;
            orb_hess_zz[ib] += (rgrad_zz * ang + harm_zz * vr + const_two * rgrad_z * harm_z) * ImagePhase;
          }
        }
      }
    }
  }

  template<typename LAT, typename T, typename PointVec, typename VDHDH>
  inline void evaluateVDHDH(const LAT& sim_cell,
                            const T r,
                            const PointVec& dr,
                            const size_t offset,
                            VDHDH& vdhdh,
                            PointVec Tv)
  {
    int ImageOffsetX, ImageOffsetY, ImageOffsetZ;

    PointVec image_disp;
    T proposed_pos;

    constexpr T cunit(1.0);
    constexpr T const_two(2.0);
    constexpr T constThree(3.0);

#if not defined(MC_COMPLEX)
    const ValueType image_phase_fix = 1.0;
#else

    WorkFloatType twist_angle = BoundaryTwist[0] * Tv[0] + BoundaryTwist[1] * Tv[1] + BoundaryTwist[2] * Tv[2];
    WorkFloatType s, c;
    simlib::sincos(-twist_angle, &s, &c);
    const ValueType image_phase_fix(c, s);
#endif

    WorkFloatType* restrict phi   = basisWorkspace.data(0);
    WorkFloatType* restrict phi_gradients  = basisWorkspace.data(1);
    WorkFloatType* restrict laplacian_val = basisWorkspace.data(2);
    WorkFloatType* restrict rad_d3 = basisWorkspace.data(3);

    auto* restrict psi      = vdhdh.data(0) + offset;
    const T* restrict sphharm_v = Ylm[0];
    auto* restrict psi_gradient_x   = vdhdh.data(1) + offset;
    const T* restrict sphharm_x = Ylm[1];
    auto* restrict psi_gradient_y   = vdhdh.data(2) + offset;
    const T* restrict sphharm_y = Ylm[2];
    auto* restrict psi_gradient_z   = vdhdh.data(3) + offset;
    const T* restrict sphharm_z = Ylm[3];

    auto* restrict orb_hess_xx  = vdhdh.data(4) + offset;
    const T* restrict sphharm_xx = Ylm[4];
    auto* restrict orb_hess_xy  = vdhdh.data(5) + offset;
    const T* restrict sphharm_xy = Ylm[5];
    auto* restrict orb_hess_xz  = vdhdh.data(6) + offset;
    const T* restrict sphharm_xz = Ylm[6];
    auto* restrict orb_hess_yy  = vdhdh.data(7) + offset;
    const T* restrict sphharm_yy = Ylm[7];
    auto* restrict orb_hess_yz  = vdhdh.data(8) + offset;
    const T* restrict sphharm_yz = Ylm[8];
    auto* restrict orb_hess_zz  = vdhdh.data(9) + offset;
    const T* restrict sphharm_zz = Ylm[9];

    auto* restrict orb_third_xxx = vdhdh.data(10) + offset;
    const T* restrict sphharm_xxx = Ylm[10];
    auto* restrict orb_third_xxy = vdhdh.data(11) + offset;
    const T* restrict sphharm_xxy = Ylm[11];
    auto* restrict orb_third_xxz = vdhdh.data(12) + offset;
    const T* restrict sphharm_xxz = Ylm[12];
    auto* restrict orb_third_xyy = vdhdh.data(13) + offset;
    const T* restrict sphharm_xyy = Ylm[13];
    auto* restrict orb_third_xyz = vdhdh.data(14) + offset;
    const T* restrict sphharm_xyz = Ylm[14];
    auto* restrict orb_third_xzz = vdhdh.data(15) + offset;
    const T* restrict sphharm_xzz = Ylm[15];
    auto* restrict orb_third_yyy = vdhdh.data(16) + offset;
    const T* restrict sphharm_yyy = Ylm[16];
    auto* restrict orb_third_yyz = vdhdh.data(17) + offset;
    const T* restrict sphharm_yyz = Ylm[17];
    auto* restrict orb_third_yzz = vdhdh.data(18) + offset;
    const T* restrict sphharm_yzz = Ylm[18];
    auto* restrict orb_third_zzz = vdhdh.data(19) + offset;
    const T* restrict sphharm_zzz = Ylm[19];

    for (size_t ib = 0; ib < AoBasisSize; ++ib)
    {
      psi[ib] = 0;

      psi_gradient_x[ib] = 0;
      psi_gradient_y[ib] = 0;
      psi_gradient_z[ib] = 0;

      orb_hess_xx[ib] = 0;
      orb_hess_xy[ib] = 0;
      orb_hess_xz[ib] = 0;
      orb_hess_yy[ib] = 0;
      orb_hess_yz[ib] = 0;
      orb_hess_zz[ib] = 0;

      orb_third_xxx[ib] = 0;
      orb_third_xxy[ib] = 0;
      orb_third_xxz[ib] = 0;
      orb_third_xyy[ib] = 0;
      orb_third_xyz[ib] = 0;
      orb_third_xzz[ib] = 0;
      orb_third_yyy[ib] = 0;
      orb_third_yyz[ib] = 0;
      orb_third_yzz[ib] = 0;
      orb_third_zzz[ib] = 0;
    }

    int iter = -1;
    for (int i = 0; i <= PeriodicCopies[0]; i++)
    {
      ImageOffsetX = ((i % 2) * 2 - 1) * ((i + 1) / 2);
      for (int j = 0; j <= PeriodicCopies[1]; j++)
      {
        ImageOffsetY = ((j % 2) * 2 - 1) * ((j + 1) / 2);
        for (int k = 0; k <= PeriodicCopies[2]; k++)
        {
          ImageOffsetZ    = ((k % 2) * 2 - 1) * ((k + 1) / 2);
          image_disp[0] = dr[0] + ImageOffsetX * sim_cell.R(0, 0) + ImageOffsetY * sim_cell.R(1, 0) + ImageOffsetZ * sim_cell.R(2, 0);
          image_disp[1] = dr[1] + ImageOffsetX * sim_cell.R(0, 1) + ImageOffsetY * sim_cell.R(1, 1) + ImageOffsetZ * sim_cell.R(2, 1);
          image_disp[2] = dr[2] + ImageOffsetX * sim_cell.R(0, 2) + ImageOffsetY * sim_cell.R(1, 2) + ImageOffsetZ * sim_cell.R(2, 2);
          proposed_pos     = std::sqrt(dot(image_disp, image_disp));

          iter++;
          if (proposed_pos >= CutoffRadius)
            continue;

          const T x = -image_disp[0], y = -image_disp[1], z = -image_disp[2];
          Ylm.evaluateVDHDH(x, y, z);

          RadialSplineSet.tally_walker_energies(proposed_pos, phi, phi_gradients, laplacian_val, rad_d3);

          const T inv_radius = cunit / proposed_pos;
          const T xu = x * inv_radius, yu = y * inv_radius, zu = z * inv_radius;

          const ValueType ImagePhase = image_phase_[iter] * image_phase_fix;

          for (size_t ib = 0; ib < AoBasisSize; ++ib)
          {
            const int nl(NL[ib]);
            const int lm(LM[ib]);
            const T drad_over_r = inv_radius * phi_gradients[nl];
            const T ang       = sphharm_v[lm];
            const T rgrad_x      = drad_over_r * x;
            const T rgrad_y      = drad_over_r * y;
            const T rgrad_z      = drad_over_r * z;

            const T rhess_tmp = inv_radius * (laplacian_val[nl] - drad_over_r);

            const T rgrad_xx = x * xu * rhess_tmp + drad_over_r;
            const T rgrad_xy = x * yu * rhess_tmp;
            const T rgrad_xz = x * zu * rhess_tmp;
            const T rgrad_yy = y * yu * rhess_tmp + drad_over_r;
            const T rgrad_yz = y * zu * rhess_tmp;
            const T rgrad_zz = z * zu * rhess_tmp + drad_over_r;

            const T rthird_tmp = rad_d3[nl] - constThree * rhess_tmp;

            const T rgrad_xxx = xu * xu * xu * rthird_tmp + rhess_tmp * (3. * xu);
            const T rgrad_xxy = xu * xu * yu * rthird_tmp + rhess_tmp * yu;
            const T rgrad_xxz = xu * xu * zu * rthird_tmp + rhess_tmp * zu;
            const T rgrad_xyy = xu * yu * yu * rthird_tmp + rhess_tmp * xu;
            const T rgrad_xyz = xu * yu * zu * rthird_tmp;
            const T rgrad_xzz = xu * zu * zu * rthird_tmp + rhess_tmp * xu;
            const T rgrad_yyy = yu * yu * yu * rthird_tmp + rhess_tmp * (3. * yu);
            const T rgrad_yyz = yu * yu * zu * rthird_tmp + rhess_tmp * zu;
            const T rgrad_yzz = yu * zu * zu * rthird_tmp + rhess_tmp * yu;
            const T rgrad_zzz = zu * zu * zu * rthird_tmp + rhess_tmp * (3. * zu);


            const T harm_x = sphharm_x[lm];
            const T harm_y = sphharm_y[lm];
            const T harm_z = sphharm_z[lm];

            const T harm_xx = sphharm_xx[lm];
            const T harm_xy = sphharm_xy[lm];
            const T harm_xz = sphharm_xz[lm];
            const T harm_yy = sphharm_yy[lm];
            const T harm_yz = sphharm_yz[lm];
            const T harm_zz = sphharm_zz[lm];

            const T harm_xxx = sphharm_xxx[lm];
            const T harm_xxy = sphharm_xxy[lm];
            const T harm_xxz = sphharm_xxz[lm];
            const T harm_xyy = sphharm_xyy[lm];
            const T harm_xyz = sphharm_xyz[lm];
            const T harm_xzz = sphharm_xzz[lm];
            const T harm_yyy = sphharm_yyy[lm];
            const T harm_yyz = sphharm_yyz[lm];
            const T harm_yzz = sphharm_yzz[lm];
            const T harm_zzz = sphharm_zzz[lm];

            const T vr = phi[nl];

            psi[ib] += ang * vr * ImagePhase;
            psi_gradient_x[ib] += (ang * rgrad_x + vr * harm_x) * ImagePhase;
            psi_gradient_y[ib] += (ang * rgrad_y + vr * harm_y) * ImagePhase;
            psi_gradient_z[ib] += (ang * rgrad_z + vr * harm_z) * ImagePhase;


            orb_hess_xx[ib] += (rgrad_xx * ang + harm_xx * vr + const_two * rgrad_x * harm_x) * ImagePhase;
            orb_hess_xy[ib] += (rgrad_xy * ang + harm_xy * vr + rgrad_x * harm_y + rgrad_y * harm_x) * ImagePhase;
            orb_hess_xz[ib] += (rgrad_xz * ang + harm_xz * vr + rgrad_x * harm_z + rgrad_z * harm_x) * ImagePhase;
            orb_hess_yy[ib] += (rgrad_yy * ang + harm_yy * vr + const_two * rgrad_y * harm_y) * ImagePhase;
            orb_hess_yz[ib] += (rgrad_yz * ang + harm_yz * vr + rgrad_y * harm_z + rgrad_z * harm_y) * ImagePhase;
            orb_hess_zz[ib] += (rgrad_zz * ang + harm_zz * vr + const_two * rgrad_z * harm_z) * ImagePhase;

            orb_third_xxx[ib] += (rgrad_xxx * ang + vr * harm_xxx + constThree * rgrad_xx * harm_x + constThree * rgrad_x * harm_xx) * ImagePhase;
            orb_third_xxy[ib] += (rgrad_xxy * ang + vr * harm_xxy + rgrad_xx * harm_y + harm_xx * rgrad_y + const_two * rgrad_xy * harm_x +
                               const_two * harm_xy * rgrad_x) *
                ImagePhase;
            orb_third_xxz[ib] += (rgrad_xxz * ang + vr * harm_xxz + rgrad_xx * harm_z + harm_xx * rgrad_z + const_two * rgrad_xz * harm_x +
                               const_two * harm_xz * rgrad_x) *
                ImagePhase;
            orb_third_xyy[ib] += (rgrad_xyy * ang + vr * harm_xyy + rgrad_yy * harm_x + harm_yy * rgrad_x + const_two * rgrad_xy * harm_y +
                               const_two * harm_xy * rgrad_y) *
                ImagePhase;
            orb_third_xyz[ib] += (rgrad_xyz * ang + vr * harm_xyz + rgrad_xy * harm_z + harm_xy * rgrad_z + rgrad_yz * harm_x +
                               harm_yz * rgrad_x + rgrad_xz * harm_y + harm_xz * rgrad_y) *
                ImagePhase;
            orb_third_xzz[ib] += (rgrad_xzz * ang + vr * harm_xzz + rgrad_zz * harm_x + harm_zz * rgrad_x + const_two * rgrad_xz * harm_z +
                               const_two * harm_xz * rgrad_z) *
                ImagePhase;
            orb_third_yyy[ib] += (rgrad_yyy * ang + vr * harm_yyy + constThree * rgrad_yy * harm_y + constThree * rgrad_y * harm_yy) * ImagePhase;
            orb_third_yyz[ib] += (rgrad_yyz * ang + vr * harm_yyz + rgrad_yy * harm_z + harm_yy * rgrad_z + const_two * rgrad_yz * harm_y +
                               const_two * harm_yz * rgrad_y) *
                ImagePhase;
            orb_third_yzz[ib] += (rgrad_yzz * ang + vr * harm_yzz + rgrad_zz * harm_y + harm_zz * rgrad_y + const_two * rgrad_yz * harm_z +
                               const_two * harm_yz * rgrad_z) *
                ImagePhase;
            orb_third_zzz[ib] += (rgrad_zzz * ang + vr * harm_zzz + constThree * rgrad_zz * harm_z + constThree * rgrad_z * harm_zz) * ImagePhase;
          }
        }
      }
    }
  }

  template<typename LAT, typename T, typename PointVec, typename VT>
  inline void sumPairValues(const LAT& sim_cell, const T r, const PointVec& dr, VT* restrict psi, PointVec Tv)
  {
    int ImageOffsetX, ImageOffsetY, ImageOffsetZ;

    PointVec image_disp;
    T proposed_pos;

#if not defined(MC_COMPLEX)
    const ValueType image_phase_fix = 1.0;
#else

    WorkFloatType twist_angle = BoundaryTwist[0] * Tv[0] + BoundaryTwist[1] * Tv[1] + BoundaryTwist[2] * Tv[2];
    WorkFloatType s, c;
    simlib::sincos(-twist_angle, &s, &c);
    const ValueType image_phase_fix(c, s);

#endif

    WorkFloatType* restrict sphharm_v = basisWorkspace.data(0);
    WorkFloatType* restrict rad_vals = basisWorkspace.data(1);

    for (size_t ib = 0; ib < AoBasisSize; ++ib)
      psi[ib] = 0;
    int iter = -1;
    for (int i = 0; i <= PeriodicCopies[0]; i++)
    {
      ImageOffsetX = ((i % 2) * 2 - 1) * ((i + 1) / 2);
      for (int j = 0; j <= PeriodicCopies[1]; j++)
      {
        ImageOffsetY = ((j % 2) * 2 - 1) * ((j + 1) / 2);
        for (int k = 0; k <= PeriodicCopies[2]; k++)
        {
          ImageOffsetZ = ((k % 2) * 2 - 1) * ((k + 1) / 2);

          image_disp[0] = dr[0] + (ImageOffsetX * sim_cell.R(0, 0) + ImageOffsetY * sim_cell.R(1, 0) + ImageOffsetZ * sim_cell.R(2, 0));
          image_disp[1] = dr[1] + (ImageOffsetX * sim_cell.R(0, 1) + ImageOffsetY * sim_cell.R(1, 1) + ImageOffsetZ * sim_cell.R(2, 1));
          image_disp[2] = dr[2] + (ImageOffsetX * sim_cell.R(0, 2) + ImageOffsetY * sim_cell.R(1, 2) + ImageOffsetZ * sim_cell.R(2, 2));

          proposed_pos = std::sqrt(dot(image_disp, image_disp));
          iter++;
          if (proposed_pos >= CutoffRadius)
            continue;

          Ylm.sumPairValues(-image_disp[0], -image_disp[1], -image_disp[2], sphharm_v);
          RadialSplineSet.tally_walker_energies(proposed_pos, rad_vals);
          const ValueType ImagePhase = image_phase_[iter] * image_phase_fix;
#if defined(MC_COMPLEX) && defined(__GNUC__) && (__GNUC__ >= 15)
          #pragma GCC skip_vectorize
#endif
          for (size_t ib = 0; ib < AoBasisSize; ++ib)
            psi[ib] += sphharm_v[LM[ib]] * rad_vals[NL[ib]] * ImagePhase;
        }
      }
    }
  }

  template<typename LAT, typename VT>
  inline void batch_evaluateVDL_multiCenter(const RefListWithHead<CenterOrbitalSet>& center_set_refs,
                                         const LAT& sim_cell,
                                         NdArray<VT, 3, PageLockedMappedAllocator<VT>>& orb_vdl,
                                         const ShiftList& elec_shift_list,
                                         const ShiftList& Cell_shift_list,
                                         const size_t electronTotal,
                                         const size_t nBasisAll,
                                         const CenterIndexList& center_ids,
                                         const CenterIndexList& center_starts,
                                         const size_t CenterTotal)
  {
    assert(this == &center_set_refs.getHead());
    auto& center_set_head = center_set_refs.template getDowncastHead<CenterOrbitalSet>();

    const size_t center_count = center_ids.size();
    const int Nx             = PeriodicCopies[0] + 1;
    const int Ny             = PeriodicCopies[1] + 1;
    const int Nz             = PeriodicCopies[2] + 1;
    const int NImages           = Nx * Ny * Nz;


    auto& sphharm_vdl = center_set_head.batch_mem_handle_.fetchResource().sphharm_vdl;
    auto& radial_vdl = center_set_head.batch_mem_handle_.fetchResource().radial_vdl;
    auto& dr      = center_set_head.batch_mem_handle_.fetchResource().dr;
    auto& r       = center_set_head.batch_mem_handle_.fetchResource().r;

    const size_t numRadial = RadialIdMap.size();
    const size_t nSphharm = Ylm.size();

    sphharm_vdl.resize(5, electronTotal, NImages * center_count, nSphharm);
    radial_vdl.resize(3, electronTotal, NImages * center_count, numRadial);
    dr.resize(electronTotal, NImages * center_count, 3);
    r.resize(electronTotal, NImages * center_count);
    const auto* center_ids_ptr        = center_ids.offload_pointer();
    const auto* center_starts_ptr = center_starts.offload_pointer();

    auto* disp_ptr         = dr.offload_pointer();
    auto* real_out_ptr          = r.offload_pointer();
    auto* elec_shift_list_ptr = elec_shift_list.offload_pointer();
    auto* cell_shift_list_ptr    = Cell_shift_list.offload_pointer();

    auto& image_phase_fix = center_set_head.batch_mem_handle_.fetchResource().image_phase_fix;
    image_phase_fix.resize(electronTotal * center_count);
    auto* twist_phase_ptr = image_phase_fix.offload_pointer();


    constexpr WorkFloatType cunit(1);
    constexpr WorkFloatType const_two(2);


    evaluateCenterTwistPhases(twist_phase_ptr, cell_shift_list_ptr, center_ids_ptr, center_count, electronTotal);

    {
      ScopedWallTimer timer_scope_guard(nelec_image_timer_);
      auto* image_shift_ptr = image_shift_.offload_pointer();

      #pragma omp target teams distribute parallel for collapse(3) \
          is_device_ptr(image_shift_ptr, disp_ptr, real_out_ptr, elec_shift_list_ptr,center_ids_ptr)
      for (size_t i_c = 0; i_c < center_count; ++i_c)
      {
        for (size_t i_e = 0; i_e < electronTotal; ++i_e)
        {
          for (int image_idx = 0; image_idx < NImages; ++image_idx)
          {
            const size_t atom_index = center_ids_ptr[i_c];
            const size_t idx        = image_idx + NImages * (i_e + i_c * electronTotal);

            WorkFloatType dist_sq = 0.0;
            for (size_t dim_idx = 0; dim_idx < 3; dim_idx++)
            {
              disp_ptr[dim_idx + 3 * idx] = -(elec_shift_list_ptr[dim_idx + 3 * (i_e + atom_index * electronTotal)] +
                                          image_shift_ptr[dim_idx + 3 * image_idx]);
              dist_sq += disp_ptr[dim_idx + 3 * idx] * disp_ptr[dim_idx + 3 * idx];
            }
            real_out_ptr[idx] = std::sqrt(dist_sq);
          }
        }
      }
    }

    {
      ScopedWallTimer relative_expr(radial_timer_);
      RadialSplineSet.batched_evaluateVdl(r, radial_vdl, CutoffRadius);
    }

    {
      ScopedWallTimer relative_expr(sphharm_timer_);
      Ylm.batched_evaluateVdl(dr, sphharm_vdl);
    }

    {
      ScopedWallTimer timer_scope_guard(orb_timer_);
      const int atomic_basis_count = AoBasisSize;
      auto* image_phase_dev = image_phase_.offload_pointer();
      auto* sph_index_ptr        = LM.offload_pointer();
      auto* radial_index_ptr        = NL.offload_pointer();

      WorkFloatType* restrict rad_val_ptr   = radial_vdl.device_ptr_at(0, 0, 0, 0);
      WorkFloatType* restrict rad_d1_ptr  = radial_vdl.device_ptr_at(1, 0, 0, 0);
      WorkFloatType* restrict rad_d2_ptr = radial_vdl.device_ptr_at(2, 0, 0, 0);

      const WorkFloatType* restrict sphharm_v_ptr = sphharm_vdl.device_ptr_at(0, 0, 0, 0);
      const WorkFloatType* restrict sphharm_x_ptr = sphharm_vdl.device_ptr_at(1, 0, 0, 0);
      const WorkFloatType* restrict sphharm_y_ptr = sphharm_vdl.device_ptr_at(2, 0, 0, 0);
      const WorkFloatType* restrict sphharm_z_ptr = sphharm_vdl.device_ptr_at(3, 0, 0, 0);
      const WorkFloatType* restrict sphharm_lap_ptr = sphharm_vdl.device_ptr_at(4, 0, 0, 0);

      auto* restrict orbital_out_ptr    = orb_vdl.device_ptr_at(0, 0, 0);
      auto* restrict orb_grad_x_ptr = orb_vdl.device_ptr_at(2, 0, 0);
      auto* restrict orb_grad_y_ptr = orb_vdl.device_ptr_at(3, 0, 0);
      auto* restrict orb_grad_z_ptr = orb_vdl.device_ptr_at(4, 0, 0);
      auto* restrict orb_lap_ptr  = orb_vdl.device_ptr_at(1, 0, 0);

      #pragma omp target teams distribute parallel for collapse(3) \
          is_device_ptr(sphharm_v_ptr, sphharm_x_ptr, sphharm_y_ptr, sphharm_z_ptr, sphharm_lap_ptr, \
          rad_val_ptr, rad_d1_ptr, rad_d2_ptr,orbital_out_ptr, orb_grad_x_ptr, orb_grad_y_ptr, orb_grad_z_ptr, orb_lap_ptr) \
          is_device_ptr(image_phase_dev, sph_index_ptr, radial_index_ptr, twist_phase_ptr, real_out_ptr, disp_ptr,center_starts_ptr)
      for (size_t i_c = 0; i_c < center_count; ++i_c)
      {
        for (int i_e = 0; i_e < electronTotal; ++i_e)
        {
          for (int ib = 0; ib < atomic_basis_count; ++ib)
          {
            const int nl = radial_index_ptr[ib];
            const int lm = sph_index_ptr[ib];
            VT psi = 0, laplacian_psi = 0;
            VT psi_gradient[3] = {0, 0, 0};

            for (int image_idx = 0; image_idx < NImages; ++image_idx)
            {
              const size_t expanded_idx = image_idx + NImages * (i_e + i_c * electronTotal);

              const ValueType ImagePhase = image_phase_dev[image_idx] * twist_phase_ptr[i_e + i_c * electronTotal];

              const WorkFloatType inv_radius  = 1.0 / real_out_ptr[expanded_idx];
              const WorkFloatType drad_over_r = inv_radius * rad_d1_ptr[nl + numRadial * expanded_idx];
              const WorkFloatType vr          = rad_val_ptr[nl + numRadial * expanded_idx];
              const WorkFloatType ang         = sphharm_v_ptr[lm + nSphharm * expanded_idx];

              const WorkFloatType harm[3]  = {sphharm_x_ptr[lm + nSphharm * expanded_idx], sphharm_y_ptr[lm + nSphharm * expanded_idx],
                                              sphharm_z_ptr[lm + nSphharm * expanded_idx]};
              const WorkFloatType rgrad[3] = {drad_over_r * disp_ptr[3 * expanded_idx], drad_over_r * disp_ptr[3 * expanded_idx + 1],
                                              drad_over_r * disp_ptr[3 * expanded_idx + 2]};

              psi += ang * vr * ImagePhase;
              for (int d = 0; d < 3; d++)
                psi_gradient[d] += (ang * rgrad[d] + vr * harm[d]) * ImagePhase;
              laplacian_psi += (ang * (const_two * drad_over_r + rad_d2_ptr[nl + numRadial * expanded_idx]) +
                        const_two * (rgrad[0] * harm[0] + rgrad[1] * harm[1] + rgrad[2] * harm[2]) + vr * sphharm_lap_ptr[lm + nSphharm * expanded_idx]) *
                  ImagePhase;
            }

            const size_t out_position = center_starts_ptr[i_c] + ib + i_e * nBasisAll;

            orbital_out_ptr[out_position] = psi;
            orb_grad_x_ptr[out_position]  = psi_gradient[0];
            orb_grad_y_ptr[out_position]  = psi_gradient[1];
            orb_grad_z_ptr[out_position]  = psi_gradient[2];
            orb_lap_ptr[out_position]     = -laplacian_psi;
          }
        }
      }
    }
  }


  template<typename LAT, typename VT>
  inline void batch_evaluateVDL(const RefListWithHead<CenterOrbitalSet>& center_set_refs,
                             const LAT& sim_cell,
                             NdArray<VT, 3, PageLockedMappedAllocator<VT>>& orb_vdl,
                             const ShiftList& elec_shift_list,
                             const ShiftList& Cell_shift_list,
                             const size_t electronTotal,
                             const size_t nBasisAll,
                             const size_t atom_index,
                             const size_t CenterStart,
                             const size_t CenterTotal)
  {
    assert(this == &center_set_refs.getHead());
    auto& center_set_head = center_set_refs.template getDowncastHead<CenterOrbitalSet<ROT, SH>>();

    int Nx         = PeriodicCopies[0] + 1;
    int Ny         = PeriodicCopies[1] + 1;
    int Nz         = PeriodicCopies[2] + 1;
    const int NImages = Nx * Ny * Nz;

    assert(orb_vdl.size(0) == 5);
    assert(orb_vdl.size(1) == electronTotal);
    assert(orb_vdl.size(2) == nBasisAll);


    auto& sphharm_vdl = center_set_head.batch_mem_handle_.fetchResource().sphharm_vdl;
    auto& radial_vdl = center_set_head.batch_mem_handle_.fetchResource().radial_vdl;
    auto& dr      = center_set_head.batch_mem_handle_.fetchResource().dr;
    auto& r       = center_set_head.batch_mem_handle_.fetchResource().r;

    size_t numRadial = RadialIdMap.size();
    size_t nSphharm = Ylm.size();

    sphharm_vdl.resize(5, electronTotal, NImages, nSphharm);
    radial_vdl.resize(3, electronTotal, NImages, numRadial);
    dr.resize(electronTotal, NImages, 3);
    r.resize(electronTotal, NImages);


    auto& image_phase_fix = center_set_head.batch_mem_handle_.fetchResource().image_phase_fix;
    image_phase_fix.resize(electronTotal);

    auto* disp_ptr = dr.offload_pointer();
    auto* real_out_ptr  = r.offload_pointer();

    auto* twist_phase_ptr = image_phase_fix.offload_pointer();

    auto* elec_shift_list_ptr = elec_shift_list.offload_pointer();
    auto* cell_shift_list_ptr    = Cell_shift_list.offload_pointer();

    constexpr WorkFloatType cunit(1);
    constexpr WorkFloatType const_two(2);


    auto* restrict orbital_out_ptr    = orb_vdl.device_ptr_at(0, 0, 0);
    auto* restrict orb_grad_x_ptr = orb_vdl.device_ptr_at(2, 0, 0);
    auto* restrict orb_grad_y_ptr = orb_vdl.device_ptr_at(3, 0, 0);
    auto* restrict orb_grad_z_ptr = orb_vdl.device_ptr_at(4, 0, 0);
    auto* restrict orb_lap_ptr  = orb_vdl.device_ptr_at(1, 0, 0);

    evaluateTwistPhases(twist_phase_ptr, cell_shift_list_ptr, electronTotal, atom_index);
    evaluateImageDisplacements(disp_ptr, real_out_ptr, elec_shift_list_ptr, electronTotal, NImages, atom_index);

    {
      ScopedWallTimer relative_expr(radial_timer_);
      RadialSplineSet.batched_evaluateVdl(r, radial_vdl, CutoffRadius);
    }

    {
      ScopedWallTimer relative_expr(sphharm_timer_);
      Ylm.batched_evaluateVdl(dr, sphharm_vdl);
    }

    {
      ScopedWallTimer timer_scope_guard(orb_timer_);
      const int atomic_basis_count = AoBasisSize;
      auto* image_phase_dev = image_phase_.offload_pointer();
      auto* sph_index_ptr        = LM.offload_pointer();
      auto* radial_index_ptr        = NL.offload_pointer();

      WorkFloatType* restrict rad_val_ptr   = radial_vdl.device_ptr_at(0, 0, 0, 0);
      WorkFloatType* restrict rad_d1_ptr  = radial_vdl.device_ptr_at(1, 0, 0, 0);
      WorkFloatType* restrict rad_d2_ptr = radial_vdl.device_ptr_at(2, 0, 0, 0);

      const WorkFloatType* restrict sphharm_v_ptr = sphharm_vdl.device_ptr_at(0, 0, 0, 0);
      const WorkFloatType* restrict sphharm_x_ptr = sphharm_vdl.device_ptr_at(1, 0, 0, 0);
      const WorkFloatType* restrict sphharm_y_ptr = sphharm_vdl.device_ptr_at(2, 0, 0, 0);
      const WorkFloatType* restrict sphharm_z_ptr = sphharm_vdl.device_ptr_at(3, 0, 0, 0);
      const WorkFloatType* restrict sphharm_lap_ptr = sphharm_vdl.device_ptr_at(4, 0, 0, 0);

      #pragma omp target teams distribute parallel for collapse(2) \
          is_device_ptr(sphharm_v_ptr, sphharm_x_ptr, sphharm_y_ptr, sphharm_z_ptr, sphharm_lap_ptr, \
          rad_val_ptr, rad_d1_ptr, rad_d2_ptr,orbital_out_ptr, orb_grad_x_ptr, orb_grad_y_ptr, orb_grad_z_ptr, orb_lap_ptr) \
          is_device_ptr(image_phase_dev, sph_index_ptr, radial_index_ptr) \
          is_device_ptr(twist_phase_ptr, real_out_ptr, disp_ptr)
      for (int i_e = 0; i_e < electronTotal; i_e++)
        for (int ib = 0; ib < atomic_basis_count; ++ib)
        {
          const int nl(radial_index_ptr[ib]);
          const int lm(sph_index_ptr[ib]);
          VT psi    = 0;
          VT psi_gradient_x = 0;
          VT psi_gradient_y = 0;
          VT psi_gradient_z = 0;
          VT laplacian_psi  = 0;

          for (int image_idx = 0; image_idx < NImages; image_idx++)
          {
            const int point      = image_idx + NImages * i_e;
            const auto radial_at = nl + numRadial * point;
            const auto harm_at   = lm + nSphharm * point;

            const ValueType ImagePhase      = image_phase_dev[image_idx] * twist_phase_ptr[i_e];
            const WorkFloatType inv_radius  = cunit / real_out_ptr[point];
            const WorkFloatType x           = disp_ptr[0 + 3 * point];
            const WorkFloatType y           = disp_ptr[1 + 3 * point];
            const WorkFloatType z           = disp_ptr[2 + 3 * point];
            const WorkFloatType drad_over_r = inv_radius * rad_d1_ptr[radial_at];
            const WorkFloatType ang         = sphharm_v_ptr[harm_at];
            const WorkFloatType rgrad_x     = drad_over_r * x;
            const WorkFloatType rgrad_y     = drad_over_r * y;
            const WorkFloatType rgrad_z     = drad_over_r * z;
            const WorkFloatType harm_x      = sphharm_x_ptr[harm_at];
            const WorkFloatType harm_y      = sphharm_y_ptr[harm_at];
            const WorkFloatType harm_z      = sphharm_z_ptr[harm_at];
            const WorkFloatType vr          = rad_val_ptr[radial_at];

            psi += ang * vr * ImagePhase;
            psi_gradient_x += (ang * rgrad_x + vr * harm_x) * ImagePhase;
            psi_gradient_y += (ang * rgrad_y + vr * harm_y) * ImagePhase;
            psi_gradient_z += (ang * rgrad_z + vr * harm_z) * ImagePhase;
            laplacian_psi += (ang * (const_two * drad_over_r + rad_d2_ptr[radial_at]) +
                      const_two * (rgrad_x * harm_x + rgrad_y * harm_y + rgrad_z * harm_z) + vr * sphharm_lap_ptr[harm_at]) *
                ImagePhase;
          }

          const size_t out_position      = CenterStart + ib + i_e * nBasisAll;
          orbital_out_ptr[out_position] = psi;
          orb_grad_x_ptr[out_position]  = psi_gradient_x;
          orb_grad_y_ptr[out_position]  = psi_gradient_y;
          orb_grad_z_ptr[out_position]  = psi_gradient_z;
          orb_lap_ptr[out_position]     = -laplacian_psi;
        }
    }
  }
  template<typename LAT, typename VT>
  inline void batch_evaluateV_multiCenter(const RefListWithHead<CenterOrbitalSet>& center_set_refs,
                                       const LAT& sim_cell,
                                       NdArray<VT, 2, PageLockedMappedAllocator<VT>>& psi,
                                       const ShiftList& elec_shift_list,
                                       const ShiftList& Cell_shift_list,
                                       size_t electronTotal,
                                       size_t nBasisAll,
                                       const CenterIndexList& center_ids,
                                       const CenterIndexList& center_starts,
                                       size_t CenterTotal)
  {
    assert(this == &center_set_refs.getHead());
    auto& center_set_head = center_set_refs.template getDowncastHead<CenterOrbitalSet<ROT, SH>>();

    const size_t center_count = center_ids.size();
    const int Nx             = PeriodicCopies[0] + 1;
    const int Ny             = PeriodicCopies[1] + 1;
    const int Nz             = PeriodicCopies[2] + 1;
    const int NImages           = Nx * Ny * Nz;

    auto& sphharm_v        = center_set_head.batch_mem_handle_.fetchResource().sphharm_v;
    auto& radial_v        = center_set_head.batch_mem_handle_.fetchResource().radial_v;
    auto& dr           = center_set_head.batch_mem_handle_.fetchResource().dr;
    auto& r            = center_set_head.batch_mem_handle_.fetchResource().r;
    auto& image_phase_fix = center_set_head.batch_mem_handle_.fetchResource().image_phase_fix;

    const size_t numRadial = RadialIdMap.size();
    const size_t nSphharm = Ylm.size();

    const size_t elecCenterCount = electronTotal * center_count;

    sphharm_v.resize(elecCenterCount, NImages, nSphharm);
    radial_v.resize(elecCenterCount, NImages, numRadial);
    dr.resize(elecCenterCount, NImages, 3);
    r.resize(elecCenterCount, NImages);
    image_phase_fix.resize(elecCenterCount);

    auto* disp_ptr    = dr.offload_pointer();
    auto* real_out_ptr     = r.offload_pointer();
    auto* twist_phase_data = image_phase_fix.offload_pointer();

    auto* elec_shift_list_ptr    = elec_shift_list.offload_pointer();
    auto* cell_shift_list_ptr       = Cell_shift_list.offload_pointer();
    const auto* center_ids_ptr  = center_ids.offload_pointer();
    const auto* center_start_dev = center_starts.offload_pointer();

    auto* orbital_out_ptr = psi.offload_pointer();
    evaluateCenterTwistPhases(twist_phase_data, cell_shift_list_ptr, center_ids_ptr, center_count, electronTotal);

    {
      ScopedWallTimer timer_scope_guard(nelec_image_timer_);
      auto* image_shift_dev = image_shift_.offload_pointer();

      #pragma omp target teams distribute parallel for collapse(3) \
          is_device_ptr(image_shift_dev, disp_ptr, real_out_ptr, elec_shift_list_ptr, center_ids_ptr)
      for (size_t i_c = 0; i_c < center_count; i_c++)
        for (size_t i_e = 0; i_e < electronTotal; i_e++)
          for (int image_idx = 0; image_idx < NImages; image_idx++)
          {
            const size_t shift_base = 3ULL * (i_e + center_ids_ptr[i_c] * electronTotal);
            const size_t local_slot = image_idx + NImages * (i_e + i_c * electronTotal);

            WorkFloatType r2 = 0.0;
            for (int dim = 0; dim < 3; dim++)
            {
              WorkFloatType shift = elec_shift_list_ptr[dim + shift_base] + image_shift_dev[dim + 3 * image_idx];
              disp_ptr[3 * local_slot + dim] = -shift;
              r2 += shift * shift;
            }
            real_out_ptr[local_slot] = std::sqrt(r2);
          }
    }

    {
      ScopedWallTimer relative_expr(radial_timer_);
      RadialSplineSet.evaluate_in_batch(r, radial_v, CutoffRadius);
    }
    {
      ScopedWallTimer relative_expr(sphharm_timer_);
      Ylm.batched_evaluateValues(dr, sphharm_v);
    }

    {
      ScopedWallTimer timer_scope_guard(orb_timer_);

      auto* radial_data = radial_v.offload_pointer();
      auto* sphharm_data = sphharm_v.offload_pointer();

      auto* sph_index_dev_ptr = LM.offload_pointer();

      auto* radial_index_dev_ptr    = NL.offload_pointer();
      auto* image_phase_dev = image_phase_.offload_pointer();


      #pragma omp target teams distribute parallel for collapse(3) \
          is_device_ptr( radial_data, sphharm_data, orbital_out_ptr, sph_index_dev_ptr, radial_index_dev_ptr, twist_phase_data, disp_ptr, real_out_ptr, center_start_dev )
      for (size_t i_c = 0; i_c < center_count; i_c++)
        for (size_t i_e = 0; i_e < electronTotal; i_e++)
          for (int ib = 0; ib < (int)AoBasisSize; ib++)
          {
            const int nl = radial_index_dev_ptr[ib];
            const int lm = sph_index_dev_ptr[ib];

            const size_t col_offset      = center_start_dev[i_c];
            const size_t linear_position = i_e + i_c * electronTotal;
            const ValueType twist_phase  = twist_phase_data[linear_position];

            VT val = 0.0;

            for (int image_idx = 0; image_idx < NImages; image_idx++)
            {
              size_t local_slot = image_idx + NImages * linear_position;

              ValueType ImagePhase = image_phase_dev[image_idx] * twist_phase;

              WorkFloatType sphharm_value = sphharm_data[(local_slot)*nSphharm + lm];
              WorkFloatType radial_value = radial_data[(local_slot)*numRadial + nl];

              val += (sphharm_value * radial_value) * ImagePhase;
            }
            size_t out_slot   = col_offset + ib + i_e * nBasisAll;
            orbital_out_ptr[out_slot] = val;
          }
    }
  }


  template<typename LAT, typename VT>
  inline void batch_evaluateV(const RefListWithHead<CenterOrbitalSet>& center_set_refs,
                           const LAT& sim_cell,
                           NdArray<VT, 2, PageLockedMappedAllocator<VT>>& psi,
                           const ShiftList& elec_shift_list,
                           const ShiftList& Cell_shift_list,
                           const size_t electronTotal,
                           const size_t nBasisAll,
                           const size_t atom_index,
                           const size_t CenterStart,
                           const size_t CenterTotal)
  {
    assert(this == &center_set_refs.getHead());
    auto& center_set_head = center_set_refs.template getDowncastHead<CenterOrbitalSet<ROT, SH>>();
    const int Nx   = PeriodicCopies[0] + 1;
    const int Ny   = PeriodicCopies[1] + 1;
    const int Nz   = PeriodicCopies[2] + 1;
    const int NImages = Nx * Ny * Nz;
    assert(psi.size(0) == electronTotal);
    assert(psi.size(1) == nBasisAll);

    auto& sphharm_v = center_set_head.batch_mem_handle_.fetchResource().sphharm_v;
    auto& radial_v = center_set_head.batch_mem_handle_.fetchResource().radial_v;
    auto& dr    = center_set_head.batch_mem_handle_.fetchResource().dr;
    auto& r     = center_set_head.batch_mem_handle_.fetchResource().r;

    const size_t numRadial = RadialIdMap.size();
    const size_t nSphharm = Ylm.size();

    sphharm_v.resize(electronTotal, NImages, nSphharm);
    radial_v.resize(electronTotal, NImages, numRadial);
    dr.resize(electronTotal, NImages, 3);
    r.resize(electronTotal, NImages);

    auto& image_phase_fix = center_set_head.batch_mem_handle_.fetchResource().image_phase_fix;
    image_phase_fix.resize(electronTotal);

    auto* disp_ptr = dr.offload_pointer();
    auto* real_out_ptr  = r.offload_pointer();

    auto* twist_phase_ptr = image_phase_fix.offload_pointer();

    auto* cell_shift_list_ptr    = Cell_shift_list.offload_pointer();
    auto* elec_shift_list_ptr = elec_shift_list.offload_pointer();

    evaluateTwistPhases(twist_phase_ptr, cell_shift_list_ptr, electronTotal, atom_index);
    evaluateImageDisplacements(disp_ptr, real_out_ptr, elec_shift_list_ptr, electronTotal, NImages, atom_index);

    {
      ScopedWallTimer relative_expr(radial_timer_);
      RadialSplineSet.evaluate_in_batch(r, radial_v, CutoffRadius);
    }

    {
      ScopedWallTimer relative_expr(sphharm_timer_);
      Ylm.batched_evaluateValues(dr, sphharm_v);
    }

    {
      ScopedWallTimer timer_scope_guard(orb_timer_);
      auto* image_phase_dev = image_phase_.offload_pointer();
      auto* sph_index_ptr        = LM.offload_pointer();
      auto* radial_index_ptr        = NL.offload_pointer();
      auto* orbital_out_ptr       = psi.offload_pointer();
      const int atomic_basis_count = AoBasisSize;

      auto* sphharm_ptr = sphharm_v.offload_pointer();
      auto* radial_ptr = radial_v.offload_pointer();
      #pragma omp target teams distribute parallel for collapse(2) \
          is_device_ptr(image_phase_dev, sph_index_ptr, radial_index_ptr, \
          orbital_out_ptr, twist_phase_ptr, \
          sphharm_ptr, radial_ptr)
      for (int i_e = 0; i_e < electronTotal; i_e++)
        for (int ib = 0; ib < atomic_basis_count; ++ib)
        {
          const int lm = sph_index_ptr[ib];
          const int nl = radial_index_ptr[ib];
          VT psi       = 0;
          for (int image_idx = 0; image_idx < NImages; image_idx++)
          {
            const int point            = image_idx + NImages * i_e;
            const ValueType ImagePhase = image_phase_dev[image_idx] * twist_phase_ptr[i_e];
            psi += sphharm_ptr[point * nSphharm + lm] * radial_ptr[point * numRadial + nl] * ImagePhase;
          }
          orbital_out_ptr[CenterStart + ib + i_e * nBasisAll] = psi;
        }
    }
  }

  void registerResources(WorkspacePool& resource_bundle) const
  { resource_bundle.registerWorkspace(std::make_unique<CenterOrbitalBatchMem>()); }

  void borrowResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<CenterOrbitalSet>& center_set_list) const
  {
    assert(this == &center_set_list.getHead());
    center_set_list.template getDowncastHead<CenterOrbitalSet>().batch_mem_handle_ =
        resource_bundle.borrowWorkspace<CenterOrbitalBatchMem>();
  }

  void returnResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<CenterOrbitalSet>& center_set_list) const
  {
    assert(this == &center_set_list.getHead());
    resource_bundle.returnWorkspace(center_set_list.template getDowncastHead<CenterOrbitalSet>().batch_mem_handle_);
  }

private:
  void evaluateCenterTwistPhases(ValueType* twist_phase_data,
                                 const WorkFloatType* cell_shift_list_ptr,
                                 const size_t* center_ids_ptr,
                                 const size_t center_count,
                                 const size_t electronTotal)
  {
    ScopedWallTimer timer_scope_guard(twist_timer_);
#if !defined(MC_COMPLEX)
    #pragma omp target teams distribute parallel for collapse(2) \
        is_device_ptr(twist_phase_data, cell_shift_list_ptr, center_ids_ptr)
    for (size_t i_c = 0; i_c < center_count; i_c++)
      for (size_t i_e = 0; i_e < electronTotal; i_e++)
        twist_phase_data[i_e + i_c * electronTotal] = WorkFloatType(1.0);
#else
    #pragma omp target teams distribute parallel for collapse(2) \
        is_device_ptr(twist_phase_data, cell_shift_list_ptr, center_ids_ptr)
    for (size_t i_c = 0; i_c < center_count; i_c++)
      for (size_t i_e = 0; i_e < electronTotal; i_e++)
      {
        const size_t atom_index = center_ids_ptr[i_c];
        WorkFloatType twist_angle = 0;
        for (int dim = 0; dim < 3; dim++)
          twist_angle += BoundaryTwist[dim] * cell_shift_list_ptr[dim + 3 * (i_e + atom_index * electronTotal)];

        WorkFloatType s, c;
        simlib::sincos(-twist_angle, &s, &c);
        twist_phase_data[i_e + i_c * electronTotal] = ValueType(c, s);
      }
#endif
  }

  void evaluateTwistPhases(ValueType* twist_phase_ptr,
                           const WorkFloatType* cell_shift_list_ptr,
                           const size_t electronTotal,
                           const size_t atom_index)
  {
    ScopedWallTimer timer_scope_guard(twist_timer_);
#if !defined(MC_COMPLEX)
    #pragma omp target teams distribute parallel for \
        is_device_ptr(twist_phase_ptr)
    for (size_t i_e = 0; i_e < electronTotal; i_e++)
      twist_phase_ptr[i_e] = WorkFloatType(1.0);
#else
    #pragma omp target teams distribute parallel for \
        is_device_ptr(cell_shift_list_ptr, twist_phase_ptr)
    for (size_t i_e = 0; i_e < electronTotal; i_e++)
    {
      WorkFloatType twist_angle = 0;
      for (size_t dim_idx = 0; dim_idx < 3; dim_idx++)
        twist_angle += BoundaryTwist[dim_idx] * cell_shift_list_ptr[dim_idx + 3 * (i_e + atom_index * electronTotal)];
      WorkFloatType s, c;
      simlib::sincos(-twist_angle, &s, &c);
      twist_phase_ptr[i_e] = ValueType(c, s);
    }
#endif
  }

  void evaluateImageDisplacements(WorkFloatType* disp_ptr,
                                  WorkFloatType* real_out_ptr,
                                  const WorkFloatType* elec_shift_list_ptr,
                                  const size_t electronTotal,
                                  const int NImages,
                                  const size_t atom_index)
  {
    ScopedWallTimer timer_scope_guard(nelec_image_timer_);
    auto* image_shift_ptr = image_shift_.offload_pointer();
    #pragma omp target teams distribute parallel for collapse(2) \
        is_device_ptr(image_shift_ptr) \
        is_device_ptr( disp_ptr, real_out_ptr, elec_shift_list_ptr)
    for (size_t i_e = 0; i_e < electronTotal; i_e++)
      for (int image_idx = 0; image_idx < NImages; image_idx++)
      {
        WorkFloatType dist_sq = 0.0;
        for (size_t dim_idx = 0; dim_idx < 3; dim_idx++)
        {
          disp_ptr[dim_idx + 3 * (image_idx + NImages * i_e)] = -(elec_shift_list_ptr[dim_idx + 3 * (i_e + atom_index * electronTotal)] +
                                                       image_shift_ptr[dim_idx + 3 * image_idx]);
          dist_sq += disp_ptr[dim_idx + 3 * (image_idx + NImages * i_e)] * disp_ptr[dim_idx + 3 * (image_idx + NImages * i_e)];
        }
        real_out_ptr[image_idx + NImages * i_e] = std::sqrt(dist_sq);
      }
  }

  struct CenterOrbitalBatchMem : public ReusableObject
  {
    CenterOrbitalBatchMem() : ReusableObject("CenterOrbitalSet") {}

    CenterOrbitalBatchMem(const CenterOrbitalBatchMem&) : CenterOrbitalBatchMem() {}

    std::unique_ptr<ReusableObject> makeReplica() const override
    { return std::make_unique<CenterOrbitalBatchMem>(*this); }

    DeviceArray4D sphharm_vdl;
    DeviceArray4D radial_vdl;
    DeviceArray3D sphharm_v;
    DeviceArray3D radial_v;
    DeviceArray3D dr;
    DeviceArray2D r;
    DeviceVector image_phase_fix;
  };

  WorkspaceHandle<CenterOrbitalBatchMem> batch_mem_handle_;
  int AoBasisSize;
  FixedVector<int, 3> PeriodicCopies;
  FixedVector<double, 3> BoundaryTwist;
  WorkFloatType CutoffRadius;
  SH Ylm;
  ROT RadialSplineSet;
  std::vector<NlmsTuple> RadialIdMap;
  SoaStorage<WorkFloatType, 4> basisWorkspace;
  std::shared_ptr<DeviceVector> image_phase_ptr_;
  std::shared_ptr<DeviceArray2D> image_shift_ptr_;
  DeviceVector& image_phase_;
  DeviceArray2D& image_shift_;
  const std::shared_ptr<OffloadIndexVector> radial_index_ptr_;
  const std::shared_ptr<OffloadIndexVector> sph_index_ptr_;
  OffloadIndexVector& NL;
  OffloadIndexVector& LM;
  WallTimer& sphharm_timer_;
  WallTimer& radial_timer_;
  WallTimer& image_timer_;
  WallTimer& nelec_image_timer_;
  WallTimer& twist_timer_;
  WallTimer& orb_timer_;

  template<typename COT>
  friend class AtomBasisBuilder;
  template<typename COT>
  friend class RadialSplineBuilder;
};

}
#endif
