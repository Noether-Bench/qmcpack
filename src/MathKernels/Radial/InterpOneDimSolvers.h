

#ifndef INTERP_ONEDIM_SOLVERS
#define INTERP_ONEDIM_SOLVERS
#include <vector>
#include <complex>
template<typename T>
struct PeriodicSplineSolver1D
{};

template<typename T>
inline void GenericPeriodicSplineSolver1D(const std::vector<T>& data, std::vector<T>& p)
{
  const T ratio = 0.25;
  int N         = data.size();
  std::vector<T> d(N), gamma(N), mu(N);
  for (int i = 0; i < N; i++)
    d[i] = 1.5 * data[i];
  gamma[0]     = ratio;
  mu[0]        = ratio;
  mu[N - 1]    = ratio;
  gamma[N - 1] = 1.0;
  for (int row = 1; row < (N - 1); row++)
  {
    double diag    = 1.0 - mu[row - 1] * ratio;
    double invDiagPivot = 1.0 / diag;
    gamma[row]     = -ratio * gamma[row - 1] * invDiagPivot;
    mu[row]        = invDiagPivot * ratio;
    d[row]         = invDiagPivot * (d[row] - ratio * d[row - 1]);
    d[N - 1] -= mu[N - 1] * d[row - 1];
    gamma[N - 1] -= mu[N - 1] * gamma[row - 1];
    mu[N - 1] = -mu[N - 1] * mu[row - 1];
  }
  mu[N - 1] += ratio;
  gamma[N - 1] -= mu[N - 1] * (mu[N - 2] + gamma[N - 2]);
  d[N - 1] -= mu[N - 1] * d[N - 2];
  p[N - 1] = d[N - 1] / gamma[N - 1];
  for (int row = N - 2; row >= 0; row--)
    p[row] = d[row] - mu[row] * p[row + 1] - gamma[row] * p[N - 1];
}

template<>
struct PeriodicSplineSolver1D<double>
{
  static inline void apply(const std::vector<double>& data, std::vector<double>& p)
  {
    GenericPeriodicSplineSolver1D(data, p);
  }

  template<typename CT>
  static inline void apply(const CT& data, CT& p, int N)
  {
    const double ratio = 0.25;
    CT d(N), gamma(N), mu(N);
    for (int i = 0; i < N; i++)
      d[i] = 1.5 * data[i];
    gamma[0]     = ratio;
    mu[0]        = ratio;
    mu[N - 1]    = ratio;
    gamma[N - 1] = 1.0;
    for (int row = 1; row < (N - 1); row++)
    {
      double diag    = 1.0 - mu[row - 1] * ratio;
      double invDiagPivot = 1.0 / diag;
      gamma[row]     = -ratio * gamma[row - 1] * invDiagPivot;
      mu[row]        = invDiagPivot * ratio;
      d[row]         = invDiagPivot * (d[row] - ratio * d[row - 1]);
      d[N - 1] -= mu[N - 1] * d[row - 1];
      gamma[N - 1] -= mu[N - 1] * gamma[row - 1];
      mu[N - 1] = -mu[N - 1] * mu[row - 1];
    }
    mu[N - 1] += ratio;
    gamma[N - 1] -= mu[N - 1] * (mu[N - 2] + gamma[N - 2]);
    d[N - 1] -= mu[N - 1] * d[N - 2];
    p[N] = d[N - 1] / gamma[N - 1];
    for (int row = N - 2; row >= 0; row--)
      p[row + 1] = d[row] - mu[row] * p[row + 2] - gamma[row] * p[N];
  }
};

template<>
struct PeriodicSplineSolver1D<std::complex<double>>
{
  using value_type = std::complex<double>;
  using component_type  = double;

  static inline void apply(const std::vector<value_type>& data, std::vector<value_type>& p)
  {
    int N = data.size();
    std::vector<component_type> inputReal(N), inputImag(N), solutionReal(N), solutionImag(N);
    for (int i = 0; i < N; i++)
    {
      inputReal[i] = data[i].real();
      inputImag[i] = data[i].imag();
    }
    PeriodicSplineSolver1D<double>::apply(inputReal, solutionReal);
    PeriodicSplineSolver1D<double>::apply(inputImag, solutionImag);
    for (int i = 0; i < N; i++)
      p[i] = value_type(solutionReal[i], solutionImag[i]);
  }
};


template<typename T>
struct FirstDerivSplineSolver1D
{};

template<>
struct FirstDerivSplineSolver1D<double>
{
  template<class CT>
  static inline void apply(const CT& data, CT& p, int N, double* lowerBoundaryVals, double* upperBoundaryVals)
  {
    const double ratio = 0.25;
    CT d(N + 2), mu(N + 2, ratio);
    for (int i = 1; i <= N; i++)
      d[i] = 1.5 * data[i - 1];
    double al = 0.25 * lowerBoundaryVals[0];
    double bl = 0.25 * lowerBoundaryVals[1];
    double cl = 0.25 * lowerBoundaryVals[2];
    double dl = 1.5 * lowerBoundaryVals[3];
    double ar = 0.25 * upperBoundaryVals[0];
    double br = 0.25 * upperBoundaryVals[1];
    double cr = 0.25 * upperBoundaryVals[2];
    double dr = 1.5 * upperBoundaryVals[3];
    double invLowerPivot = 1.0 / al;
    bl *= invLowerPivot;
    cl *= invLowerPivot;
    dl *= invLowerPivot;
    d[0]  = dl;
    mu[0] = bl;
    mu[1] = ratio - ratio * cl;
    for (int row = 1; row <= N; row++)
    {
      double diag    = 1.0 - mu[row - 1] * ratio;
      double invDiagPivot = 1.0 / diag;
      mu[row] *= invDiagPivot;
      d[row] = invDiagPivot * (d[row] - ratio * d[row - 1]);
    }
    br -= ar * mu[N - 1];
    dr -= ar * d[N - 1];
    cr -= br * mu[N];
    dr -= br * d[N];
    p[N + 1] = dr / cr;
    for (int row = N; row >= 1; row--)
      p[row] = d[row] - mu[row] * p[row + 1];
    p[0] = dl - bl * p[1] - cl * p[2];
  }
};

template<>
struct FirstDerivSplineSolver1D<std::complex<double>>
{
  using value_type = std::complex<double>;
  using component_type  = double;

  template<class CT>
  static inline void apply(const CT& data, CT& p, int N, double* lowerBoundaryVals, double* upperBoundaryVals)
  {
    std::vector<component_type> inputReal(N), inputImag(N), solutionReal(N), solutionImag(N);
    for (int i = 0; i < N; i++)
    {
      inputReal[i] = data[i].real();
      inputImag[i] = data[i].imag();
    }
    FirstDerivSplineSolver1D<double>::apply(inputReal, solutionReal, N, lowerBoundaryVals, upperBoundaryVals);
    FirstDerivSplineSolver1D<double>::apply(inputImag, solutionImag, N, lowerBoundaryVals, upperBoundaryVals);
    for (int i = 0; i < N; i++)
      p[i] = value_type(solutionReal[i], solutionImag[i]);
  }
};

template<>
struct FirstDerivSplineSolver1D<float>
{
  template<class CT>
  static inline void apply(const CT& data, CT& p, int N, float* lowerBoundaryVals, float* upperBoundaryVals)
  {
    std::vector<double> input_d(N), p_d(N);
    std::copy(data.begin(), data.end(), input_d.begin());
    double lowerBoundaryVals_d[4];
    double upperBoundaryVals_d[4];
    std::copy(lowerBoundaryVals, lowerBoundaryVals + 4, lowerBoundaryVals_d);
    std::copy(upperBoundaryVals, upperBoundaryVals + 4, upperBoundaryVals_d);

    FirstDerivSplineSolver1D<double>::apply(input_d, p_d, N, lowerBoundaryVals_d, upperBoundaryVals_d);

    std::copy(p_d.begin(), p_d.end(), p.begin());
  }
};

template<>
struct FirstDerivSplineSolver1D<std::complex<float>>
{
  using value_type = std::complex<float>;
  using component_type  = float;

  template<class CT>
  static inline void apply(const CT& data, CT& p, int N, float* lowerBoundaryVals, float* upperBoundaryVals)
  {
    std::vector<double> inputReal(N), inputImag(N), solutionReal(N), solutionImag(N);
    for (int i = 0; i < N; i++)
    {
      inputReal[i] = data[i].real();
      inputImag[i] = data[i].imag();
    }

    double lowerBoundaryVals_d[4];
    double upperBoundaryVals_d[4];
    std::copy(lowerBoundaryVals, lowerBoundaryVals + 4, lowerBoundaryVals_d);
    std::copy(upperBoundaryVals, upperBoundaryVals + 4, upperBoundaryVals_d);
    FirstDerivSplineSolver1D<double>::apply(inputReal, solutionReal, N, lowerBoundaryVals_d, upperBoundaryVals_d);
    FirstDerivSplineSolver1D<double>::apply(inputImag, solutionImag, N, lowerBoundaryVals_d, upperBoundaryVals_d);

    for (int i = 0; i < N; i++)
      p[i] = value_type(static_cast<float>(solutionReal[i]), static_cast<float>(solutionImag[i]));
  }
};
#endif
