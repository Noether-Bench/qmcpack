

#include "HermiteSet.h"
#include "MiscTools/text_helpers.h"

namespace simlib
{
HermiteSet::HermiteSet(const std::string& buffer_label, WorkFloatType l, PointVec c, const std::vector<HermiteState*>& hermite_states)
    : ORBITALSet(buffer_label, hermite_states.size()), length(l), trap_center(c)
{
  sho_state_records.resize(hermite_states.size());
  for (int s = 0; s < hermite_states.size(); ++s)
    sho_state_records[s] = *hermite_states[s];
  initialize();
}


HermiteSet::~HermiteSet() {}


std::unique_ptr<ORBITALSet> HermiteSet::makeReplica() const { return std::make_unique<HermiteSet>(*this); }


void HermiteSet::initialize()
{
  using std::sqrt;

  quantum_extent = -1;
  for (int s = 0; s < sho_state_records.size(); ++s)
    for (int d = 0; d < DIM; ++d)
      quantum_extent[d] = std::max(quantum_extent[d], sho_state_records[s].level_indices[d]);
  quantum_extent += 1;

  upper_index = -1;
  for (int d = 0; d < DIM; ++d)
    upper_index = std::max(upper_index, quantum_extent[d]);

  norm_factors.resize(upper_index);
  hermite.resize(DIM, upper_index);
  weighted_vals.resize(DIM, upper_index);


  if (upper_index > 0)
  {
    norm_factors[0] = 1.0 / (sqrt(sqrt(M_PI) * length));
    for (int n = 1; n < upper_index; ++n)
      norm_factors[n] = norm_factors[n - 1] / sqrt(2. * n);
  }
}


void HermiteSet::print_report(const std::string& pad) const
{
  run_log() << pad << "HermiteSet summary" << std::endl;
  run_log() << pad << "  length    = " << length << std::endl;
  run_log() << pad << "  trap_center    = " << trap_center << std::endl;
  run_log() << pad << "  upper_index      = " << upper_index << std::endl;
  run_log() << pad << "  quantum_extent    = " << quantum_extent << std::endl;
  run_log() << pad << "  # orbital_info_store  = " << sho_state_records.size() << std::endl;
  run_log() << pad << "  orbital_info_store" << std::endl;
  for (int s = 0; s < sho_state_records.size(); ++s)
    sho_state_records[s].describe_state(pad + "    " + int_to_text(s) + " ");
  run_log() << pad << "end HermiteSet summary" << std::endl;
  run_log().flush();
}


void HermiteSet::evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi)
{
  const PointVec& r(P.effectivePos(iat));
  OrbitalValues p(&psi[0], size());
  evaluate_value(r, p);
}


void HermiteSet::evaluateVdl(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi)
{
  const PointVec& r(P.effectivePos(iat));
  OrbitalValues p(&psi[0], size());
  OrbitalGradients dp(&grad_psi[0], size());
  OrbitalValues d2p(&laplacian_psi[0], size());
  evaluate_vdl(r, p, dp, d2p);
}


void HermiteSet::evaluate_by_particle(const ParticleSystem& P,
                                  int first,
                                  int last,
                                  OrbitalValueTable& log_slater_value,
                                  OrbitalGradTable& grad_logdet,
                                  OrbitalValueTable& laplacian_logdet)
{
  for (int iat = first, i = 0; iat < last; ++iat, ++i)
  {
    OrbitalValues p(log_slater_value[i], size());
    OrbitalGradients dp(grad_logdet[i], size());
    OrbitalValues d2p(laplacian_logdet[i], size());
    evaluate_vdl(P.R[iat], p, dp, d2p);
  }
}


void HermiteSet::evaluate_value(PointVec r, OrbitalValues& psi)
{
  PointVec x = (r - trap_center) / length;
  fill_polynomial_table(x);
  evaluate_order0(x, psi);
}


void HermiteSet::evaluate_vdl(PointVec r, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi)
{
  PointVec x = (r - trap_center) / length;
  fill_polynomial_table(x);
  evaluate_order0(x, psi);
  evaluate_order1(x, psi, grad_psi);
  evaluate_order2(x, psi, laplacian_psi);
}


void HermiteSet::evaluate_order0(const PointVec& scaled_pos, OrbitalValues& psi)
{
  using std::exp;
  for (int d = 0; d < DIM; ++d)
  {
    WorkFloatType x = scaled_pos[d];
    WorkFloatType g = exp(-.5 * x * x);
    for (int n = 0; n < quantum_extent[d]; ++n)
    {
      weighted_vals(d, n) = norm_factors[n] * g * hermite(d, n);
    }
  }
  for (int s = 0; s < sho_state_records.size(); ++s)
  {
    const HermiteState& state = sho_state_records[s];
    WorkFloatType phi          = 1.0;
    for (int d = 0; d < DIM; ++d)
      phi *= weighted_vals(d, state.level_indices[d]);
    psi[s] = phi;
  }
}


void HermiteSet::evaluate_order1(const PointVec& scaled_pos, OrbitalValues& psi, OrbitalGradients& grad_psi)
{
  WorkFloatType ol = 1.0 / length;
  for (int d = 0; d < DIM; ++d)
  {
    WorkFloatType x    = scaled_pos[d];
    WorkFloatType hermite_prev = 0.0;
    for (int n = 0; n < quantum_extent[d]; ++n)
    {
      WorkFloatType Hn   = hermite(d, n);
      weighted_vals(d, n) = (-x + 2 * n * hermite_prev / Hn) * ol;
      hermite_prev          = Hn;
    }
  }
  for (int s = 0; s < sho_state_records.size(); ++s)
  {
    const HermiteState& state = sho_state_records[s];
    FixedVector<ValueType, DIM> phi_gradients;
    for (int d = 0; d < DIM; ++d)
      phi_gradients[d] = weighted_vals(d, state.level_indices[d]);
    phi_gradients *= psi[s];
    grad_psi[s] = phi_gradients;
  }
}


void HermiteSet::evaluate_order2(const PointVec& scaled_pos, OrbitalValues& psi, OrbitalValues& laplacian_psi)
{
  WorkFloatType ol2 = 1.0 / (length * length);
  for (int d = 0; d < DIM; ++d)
  {
    WorkFloatType x  = scaled_pos[d];
    WorkFloatType x2 = x * x;
    for (int n = 0; n < quantum_extent[d]; ++n)
    {
      weighted_vals(d, n) = (-1.0 + x2 - 2 * n) * ol2;
    }
  }
  for (int s = 0; s < sho_state_records.size(); ++s)
  {
    const HermiteState& state = sho_state_records[s];
    ValueType laplacian_val       = 0.0;
    for (int d = 0; d < DIM; ++d)
      laplacian_val += weighted_vals(d, state.level_indices[d]);
    laplacian_val *= psi[s];
    laplacian_psi[s] = laplacian_val;
  }
}


void HermiteSet::evaluate_reference(PointVec r, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi)
{
  using std::exp;
  using std::sqrt;

  evaluate_vdl(r, psi, grad_psi, laplacian_psi);

  const int N = 6;
  WorkFloatType H[N], dH[N], d2H[N], pre[N];
  WorkFloatType p[N], dp[N], d2p[N];

  pre[0] = 1.0 / (sqrt(sqrt(M_PI) * length));
  for (int n = 1; n < N; ++n)
    pre[n] = pre[n - 1] / sqrt(2. * n);

  for (int d = 0; d < DIM; ++d)
  {
    WorkFloatType x  = (r[d] - trap_center[d]) / length;
    WorkFloatType x2 = x * x, x3 = x * x * x, x4 = x * x * x * x, x5 = x * x * x * x * x;
    H[0]       = 1;
    dH[0]      = 0;
    d2H[0]     = 0;
    H[1]       = 2 * x;
    dH[1]      = 2;
    d2H[1]     = 0;
    H[2]       = 4 * x2 - 2;
    dH[2]      = 8 * x;
    d2H[2]     = 8;
    H[3]       = 8 * x3 - 12 * x;
    dH[3]      = 24 * x2 - 12;
    d2H[3]     = 48 * x;
    H[4]       = 16 * x4 - 48 * x2 + 12;
    dH[4]      = 64 * x3 - 96 * x;
    d2H[4]     = 192 * x2 - 96;
    H[5]       = 32 * x5 - 160 * x3 + 120 * x;
    dH[5]      = 160 * x4 - 480 * x2 + 120;
    d2H[5]     = 640 * x3 - 960 * x;
    WorkFloatType g = exp(-x2 / 2);
    for (int n = 0; n < N; ++n)
    {
      p[n]   = pre[n] * g * H[n];
      dp[n]  = pre[n] * g * (-x * H[n] + dH[n]);
      d2p[n] = pre[n] * g * ((x2 - 1) * H[n] - 2 * x * dH[n] + d2H[n]);
    }
    run_log() << "eval check dim = " << d << "  x = " << x << std::endl;
    run_log() << "  hermite check" << std::endl;
    for (int n = 0; n < quantum_extent[d]; ++n)
    {
      run_log() << "    " << n << " " << H[n] << std::endl;
      run_log() << "    " << n << " " << hermite(d, n) << std::endl;
    }
    run_log() << "  phi d0 check" << std::endl;
    for (int n = 0; n < quantum_extent[d]; ++n)
    {
      run_log() << "    " << n << " " << p[n] << std::endl;
      run_log() << "    " << n << " " << order0_values(d, n) << std::endl;
    }
    run_log() << "  phi d1 check" << std::endl;
    for (int n = 0; n < quantum_extent[d]; ++n)
    {
      run_log() << "    " << n << " " << dp[n] / p[n] << std::endl;
      run_log() << "    " << n << " " << order1_values(d, n) << std::endl;
    }
    run_log() << "  phi d2 check" << std::endl;
    for (int n = 0; n < quantum_extent[d]; ++n)
    {
      run_log() << "    " << n << " " << d2p[n] / p[n] << std::endl;
      run_log() << "    " << n << " " << order2_values(d, n) << std::endl;
    }
  }
}


void HermiteSet::evaluateThirdOrderLogdet(const ParticleSystem& P, int first, int last, TripleDerivMatrix& third_logdet)
{ abort_unimplemented("evaluateThirdOrderLogdet(P,first,last,third_deriv_logdet)"); }


void HermiteSet::evaluate_by_particle(const ParticleSystem& P,
                                  int first,
                                  int last,
                                  OrbitalValueTable& log_slater_value,
                                  OrbitalGradTable& grad_logdet,
                                  SecondDerivMatrix& hess_logdet)
{ abort_unimplemented("evaluate_by_particle(P,first,last,log_slater_value,grad_logdet,second_deriv_logdet)"); }


void HermiteSet::evaluate_by_particle(const ParticleSystem& P,
                                  int first,
                                  int last,
                                  OrbitalValueTable& log_slater_value,
                                  OrbitalGradTable& grad_logdet,
                                  SecondDerivMatrix& hess_logdet,
                                  TripleDerivMatrix& third_logdet)
{ abort_unimplemented("evaluate_by_particle(P,first,last,log_slater_value,grad_logdet,second_deriv_logdet,third_deriv_logdet)"); }


void HermiteSet::check_derivatives()
{
  int n       = 3;
  PointVec c   = 5.123;
  PointVec L   = 1.0;
  PointVec drg = L / n;
  PointVec dr  = L / 1000;
  int basis_count    = sho_state_records.size();

  PointVec half_inv_step, inv_step_sq;

  OrbitalValues psi_storage, psi_shifted_storage;
  OrbitalGradients dpsi_storage, numeric_grad_storage;
  OrbitalValues d2psi_storage, numeric_lapl_storage;


  psi_storage.resize(basis_count);
  dpsi_storage.resize(basis_count);
  d2psi_storage.resize(basis_count);

  psi_shifted_storage.resize(basis_count);
  numeric_grad_storage.resize(basis_count);
  numeric_lapl_storage.resize(basis_count);


  OrbitalValues psi(&psi_storage[0], size());
  OrbitalGradients grad_psi(&dpsi_storage[0], size());
  OrbitalValues laplacian_psi(&d2psi_storage[0], size());

  OrbitalValues psi_shifted(&psi_shifted_storage[0], size());
  OrbitalGradients psi_gradient_view(&numeric_grad_storage[0], size());
  OrbitalValues numeric_lapl(&numeric_lapl_storage[0], size());


  run_log() << " loading dr" << std::endl;

  WorkFloatType inv_step_sq_sum = 0.0;
  for (int d = 0; d < DIM; ++d)
  {
    WorkFloatType odr = 1.0 / dr[d];
    half_inv_step[d]      = .5 * odr;
    inv_step_sq[d]      = odr * odr;
    inv_step_sq_sum += inv_step_sq[d];
  }

  run_log() << "HermiteSet::check_derivatives" << std::endl;

  const CellGeometry cell_spec;
  ParticleSystem Ps(cell_spec);

  int p = 0;
  PointVec r, shifted_pos;
  for (int i = 0; i < n; ++i)
  {
    r[0] = c[0] + i * drg[0];
    for (int j = 0; j < n; ++j)
    {
      r[1] = c[1] + j * drg[1];
      for (int k = 0; k < n; ++k)
      {
        r[2] = c[2] + k * drg[2];


        evaluate_vdl(r, psi, grad_psi, laplacian_psi);

        for (int m = 0; m < basis_count; ++m)
          numeric_lapl[m] = -2 * inv_step_sq_sum * psi[m];
        for (int d = 0; d < DIM; ++d)
        {
          shifted_pos = r;
          shifted_pos[d] += dr[d];
          evaluate_value(shifted_pos, psi_shifted);
          for (int m = 0; m < basis_count; ++m)
          {
            ValueType phi = psi_shifted[m];
            psi_gradient_view[m][d]   = phi * half_inv_step[d];
            numeric_lapl[m] += phi * inv_step_sq[d];
          }
          shifted_pos = r;
          shifted_pos[d] -= dr[d];
          evaluate_value(shifted_pos, psi_shifted);
          for (int m = 0; m < basis_count; ++m)
          {
            ValueType phi = psi_shifted[m];
            psi_gradient_view[m][d] -= phi * half_inv_step[d];
            numeric_lapl[m] += phi * inv_step_sq[d];
          }
        }

        WorkFloatType grad_max_error  = 0.0;
        WorkFloatType lapl_max_error = 0.0;
        for (int m = 0; m < basis_count; ++m)
          for (int d = 0; d < DIM; ++d)
            grad_max_error = std::max<WorkFloatType>(grad_max_error, std::abs(grad_psi[m][d] - psi_gradient_view[m][d]) / std::abs(psi_gradient_view[m][d]));
        for (int m = 0; m < basis_count; ++m)
          lapl_max_error = std::max<WorkFloatType>(lapl_max_error, std::abs(laplacian_psi[m] - numeric_lapl[m]) / std::abs(numeric_lapl[m]));
        run_log() << "  " << p << " " << grad_max_error << " " << lapl_max_error << std::endl;
        run_log() << "    derivatives" << std::endl;
        for (int m = 0; m < basis_count; ++m)
        {
          std::string qn = "";
          for (int d = 0; d < DIM; ++d)
            qn += int_to_text(sho_state_records[m].level_indices[d]) + " ";
          run_log() << "    " << qn;
          for (int d = 0; d < DIM; ++d)
            run_log() << std::real(grad_psi[m][d]) << " ";
          run_log() << std::endl;
          run_log() << "    " << qn;
          for (int d = 0; d < DIM; ++d)
            run_log() << std::real(psi_gradient_view[m][d]) << " ";
          run_log() << std::endl;
        }
        run_log() << "    comp_laplacian" << std::endl;
        PointVec x = r / length;
        for (int m = 0; m < basis_count; ++m)
        {
          std::string qn = "";
          for (int d = 0; d < DIM; ++d)
            qn += int_to_text(sho_state_records[m].level_indices[d]) + " ";
          run_log() << "    " << qn << std::real(laplacian_psi[m] / psi[m]) << std::endl;
          run_log() << "    " << qn << std::real(numeric_lapl[m] / psi[m]) << std::endl;
        }
        p++;
      }
    }
  }

  run_log() << "end HermiteSet::check_derivatives" << std::endl;
}


void HermiteSet::evaluateSourceDerivatives(const ParticleSystem& P,
                                int first,
                                int last,
                                const ParticleSystem& emitter,
                                int source_atom_index,
                                OrbitalGradTable& orbital_grad_vec)
{ abort_unimplemented("evaluateSourceDerivatives(P,first,last,emitter,iat,phi_gradients)"); }


void HermiteSet::evaluateSourceDerivatives(const ParticleSystem& P,
                                int first,
                                int last,
                                const ParticleSystem& emitter,
                                int source_atom_index,
                                OrbitalGradTable& src_grads,
                                SecondDerivMatrix& src_hessians,
                                OrbitalGradTable& src_lapl_grads)
{ abort_unimplemented("evaluateSourceDerivatives(P,first,last,emitter,iat,phi_gradients,phi_hessian_out,dd2phi)"); }


void HermiteSet::fill_polynomial_table(const PointVec& scaled_pos)
{
  for (int d = 0; d < DIM; ++d)
  {
    int nh = quantum_extent[d];
    if (nh > 0)
    {
      WorkFloatType x    = scaled_pos[d];
      hermite(d, 0) = 1.0;
      WorkFloatType hermite_prev_prev = 0.0;
      WorkFloatType hermite_prev = 1.0;
      for (int n = 1; n < nh; ++n)
      {
        WorkFloatType Hn   = 2 * (x * hermite_prev - (n - 1) * hermite_prev_prev);
        hermite(d, n) = Hn;
        hermite_prev_prev          = hermite_prev;
        hermite_prev          = Hn;
      }
    }
  }
}


void HermiteSet::check_overlap()
{
  run_log() << "HermiteSet::check_overlap" << std::endl;


  int d = 0;

  run_log() << "  length = " << length << std::endl;
  run_log() << "  norm_factors" << std::endl;
  for (int n = 0; n < quantum_extent[d]; ++n)
    run_log() << "    " << n << " " << norm_factors[n] << std::endl;

  run_log() << "  1d overlap" << std::endl;

  OrbitalValues psi_storage;
  psi_storage.resize(size());
  OrbitalValues psi(&psi_storage[0], size());

  double src_extent = 4.0;
  double dx   = .1;
  double dr   = length * dx;

  int basis_count = quantum_extent[d];
  NdArray<double, 2> overlap_matrix;
  overlap_matrix.resize(basis_count, basis_count);
  for (int i = 0; i < basis_count; ++i)
    for (int j = 0; j < basis_count; ++j)
      overlap_matrix(i, j) = 0.0;

  PointVec xp = 0.0;
  for (double x = -src_extent; x < src_extent; x += dx)
  {
    xp[d] = x;
    fill_polynomial_table(xp);
    evaluate_order0(xp, psi);

    for (int i = 0; i < basis_count; ++i)
      for (int j = 0; j < basis_count; ++j)
        overlap_matrix(i, j) += weighted_vals(d, i) * weighted_vals(d, j) * dr;
  }

  for (int i = 0; i < basis_count; ++i)
  {
    run_log() << std::endl;
    for (int j = 0; j < basis_count; ++j)
      run_log() << overlap_matrix(i, j) << " ";
  }
  run_log() << std::endl;


  run_log() << "  3d overlap" << std::endl;
  double dV = dr * dr * dr;
  basis_count      = size();
  overlap_matrix.resize(basis_count, basis_count);
  for (int i = 0; i < basis_count; ++i)
    for (int j = 0; j < basis_count; ++j)
      overlap_matrix(i, j) = 0.0;
  for (double x = -src_extent; x < src_extent; x += dx)
    for (double y = -src_extent; y < src_extent; y += dx)
      for (double z = -src_extent; z < src_extent; z += dx)
      {
        xp[0] = x;
        xp[1] = y;
        xp[2] = z;
        fill_polynomial_table(xp);
        evaluate_order0(xp, psi);

        for (int i = 0; i < basis_count; ++i)
          for (int j = 0; j < basis_count; ++j)
            overlap_matrix(i, j) += std::abs(psi[i] * psi[j]) * dV;
      }
  for (int i = 0; i < basis_count; ++i)
  {
    run_log() << std::endl;
    for (int j = 0; j < basis_count; ++j)
      run_log() << overlap_matrix(i, j) << " ";
  }
  run_log() << std::endl;


  run_log() << "end HermiteSet::check_overlap" << std::endl;
}

}
