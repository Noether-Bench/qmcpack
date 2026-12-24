

#ifndef SIMLIB_SPLINEFITTING_H
#define SIMLIB_SPLINEFITTING_H

#include<vector>



template<typename T>
void CubicSecondDerivs(T const* x, T const* y, int n, T yp0, T ypn, T* y2)
{
  std::vector<T> u(n);
  T start_diag_coef = ((yp0 < 9.9000000000000002e+29) ? (2 * x[0] - 2 * x[1]) : (1));
  T start_upper_coef = ((yp0 < 9.9000000000000002e+29) ? (x[0] - x[1]) : (0));
  T end_lower_coef   = ((ypn < 9.9000000000000002e+29) ? (x[n - 1] - x[n - 2]) : (0));
  T end_diag_coef   = ((ypn < 9.9000000000000002e+29) ? (2 * x[n - 1] - 2 * x[n - 2]) : (1));
  T start_forcing =
      ((yp0 < 9.9000000000000002e+29) ? (6 * yp0 + 6 * y[0] / (-x[0] + x[1]) - 6 * y[1] / (-x[0] + x[1])) : (0));
  T end_forcing = ((ypn < 9.9000000000000002e+29)
                   ? (6 * ypn - 6 * y[n - 1] / (x[n - 1] - x[n - 2]) + 6 * y[n - 2] / (x[n - 1] - x[n - 2]))
                   : (0));
  y2[0]     = start_upper_coef / start_diag_coef;
  u[0]      = start_forcing / start_diag_coef;
  for (auto i = 1; i < n - 1; i += 1)
  {
    T z0 = -x[i];
    T z1 = z0 + x[i + 1];
    T z2 = z0 + x[i - 1];
    T z3 = 2 * x[i + 1];
    T z4 = 2 * x[i - 1];
    T z5 = z2 * y2[i - 1];
    T z6 = -y[i];
    u[i] = (z1 * z2 * z2 * u[i - 1] - 6 * z1 * (z6 + y[i - 1]) + 6 * z2 * (z6 + y[i + 1])) / (z1 * z2 * (z3 - z4 + z5));
    y2[i] = (-x[i + 1] + x[i]) / (-z3 + z4 - z5);
  };
  y2[n - 1] = (-end_lower_coef * u[n - 2] + end_forcing) / (-end_lower_coef * y2[n - 2] + end_diag_coef);
  for (auto i = n - 2; i >= 0; i += -1)
  {
    y2[i] = u[i] - y2[i + 1] * y2[i];
  };
};


#include <climits>

template<typename Tg, typename T>
inline void QuinticCoeffSolve(int N, const Tg* X, T* Y, T* B, T* C, T* D, T* E, T* F)
{
  int M;
  T eps = 1.0e-9;
  T Q, R, Q2, Q3, R2, QR, P, P2, PQ, PR, SPACING_PRODUCT, B1, V, TT, S, U, P3;
  M    = N - 2;
  Q    = X[1] - X[0];
  R    = X[2] - X[1];
  Q2   = Q * Q;
  R2   = R * R;
  QR   = Q + R;
  D[0] = E[0] = D[1] = 0.0;
  if (std::abs(Q) > eps)
    D[1] = 6.0 * Q * Q2 / (QR * QR);
  for (int i = 1; i < M; i++)
  {
    P  = Q;
    Q  = R;
    R  = X[i + 2] - X[i + 1];
    P2 = Q2;
    Q2 = R2;
    R2 = R * R;
    PQ = QR;
    QR = Q + R;
    if (std::abs(Q) <= eps)
    {
      D[i + 1] = E[i] = F[i - 1] = 0.0;
    }
    else
    {
      Q3       = Q2 * Q;
      PR       = P * R;
      SPACING_PRODUCT     = PQ * QR;
      D[i + 1] = 6.0 * Q3 / (QR * QR);
      D[i] += 2.0 * Q *
          (15.0 * PR * PR + (P + R) * Q * (20.0 * PR + 7.0 * Q2) + Q2 * (8.0 * (P2 + R2) + 21.0 * PR + 2.0 * Q2)) /
          (SPACING_PRODUCT * SPACING_PRODUCT);
      D[i - 1] += 6.0 * Q3 / (PQ * PQ);
      E[i] = Q2 * (P * QR + 3.0 * PQ * (QR + 2.0 * R)) / (SPACING_PRODUCT * QR);
      E[i - 1] += Q2 * (R * PQ + 3.0 * QR * (PQ + 2.0 * P)) / (SPACING_PRODUCT * PQ);
      F[i - 1] = Q3 / SPACING_PRODUCT;
    }
  }
  if (std::abs(R) > eps)
    D[N - 3] += 6.0 * R * R2 / (QR * QR);
  for (int i = 1; i < N; i++)
  {
    if (std::abs(X[i] - X[i - 1]) < eps)
    {
      B[i] = Y[i];
      Y[i] = Y[i - 1];
    }
    else
    {
      B[i] = (Y[i] - Y[i - 1]) / (X[i] - X[i - 1]);
    }
  }
  for (int i = 2; i < N; i++)
  {
    if (std::abs(X[i] - X[i - 2]) < eps)
    {
      C[i] = B[i] * 0.5;
      B[i] = B[i - 1];
    }
    else
    {
      C[i] = (B[i] - B[i - 1]) / (X[i] - X[i - 2]);
    }
  }
  P = C[0] = E[N - 3] = F[0] = F[N - 4] = F[N - 3] = 0.0;
  C[1]                                             = C[3] - C[2];
  D[1]                                             = 1.0 / D[1];
  for (int i = 2; i < M; i++)
  {
    Q    = D[i - 1] * E[i - 1];
    D[i] = 1.0 / (D[i] - P * F[i - 2] - Q * E[i - 1]);
    E[i] -= Q * F[i - 1];
    C[i] = C[i + 2] - C[i + 1] - P * C[i - 2] - Q * C[i - 1];
    P    = D[i - 1] * F[i - 1];
  }
  C[N - 2] = 0.0;
  C[N - 1] = 0.0;
  for (int i = N - 3; i > 0; i--)
    C[i] = (C[i] - E[i] * C[i + 1] - F[i] * C[i + 2]) * D[i];
  M  = N - 1;
  Q  = X[1] - X[0];
  R  = X[2] - X[1];
  B1 = B[1];
  Q3 = Q * Q * Q;
  QR = Q + R;
  if (std::abs(QR) < eps)
  {
    V = TT = 0.0;
  }
  else
  {
    V  = C[1] / QR;
    TT = V;
  }
  F[0] = 0.0;
  if (std::abs(Q) > eps)
    F[0] = V / Q;
  for (int i = 1; i < M; i++)
  {
    P = Q;
    Q = R;
    R = 0.0;
    if (i != (M - 1))
      R = X[i + 2] - X[i + 1];
    P3 = Q3;
    Q3 = Q * Q * Q;
    PQ = QR;
    QR = Q + R;
    S  = TT;
    TT = 0;
    if (std::abs(QR) > eps)
      TT = (C[i + 1] - C[i]) / QR;
    U = V;
    V = TT - S;
    if (std::abs(PQ) < eps)
    {
      C[i] = C[i - 1];
      D[i] = E[i] = F[i] = 0.0;
    }
    else
    {
      F[i] = F[i - 1];
      if (std::abs(Q) > eps)
        F[i] = V / Q;
      E[i] = 5.0 * S;
      D[i] = 10.0 * (C[i] - Q * S);
      C[i] = D[i] * (P - Q) + (B[i + 1] - B[i] + (U - E[i]) * P3 - (V + E[i]) * Q3) / PQ;
      B[i] = (P * (B[i + 1] - V * Q3) + Q * (B[i] - U * P3)) / PQ - P * Q * (D[i] + E[i] * (Q - P));
    }
  }
  P    = X[1] - X[0];
  S    = F[0] * P * P * P;
  E[0] = D[0] = E[N - 1] = D[N - 1] = 0.0;
  C[0]                              = C[1] - 10.0 * S;
  B[0]                              = B1 - (C[0] + S) * P;
  Q                                 = X[N - 1] - X[N - 2];
  TT                                = F[N - 2] * Q * Q * Q;
  C[N - 1]                          = C[N - 2] + 10.0 * TT;
  B[N - 1]                          = B[N - 1] + (C[N - 1] - TT) * Q;
}


#endif
