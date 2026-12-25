

#include "BLAS.hpp"
#include "FortranDecls.h"
#include <algorithm>
#include <cassert>

namespace BLAS
{
  void scale_in_place(int n, float alpha, float* x, int incx) { sscal(n, alpha, x, incx); }

  void scale_in_place(int n, std::complex<float> alpha, std::complex<float>* x, int incx) { cscal(n, alpha, x, incx); }

  void scale_in_place(int n, double alpha, double* x, int incx) { dscal(n, alpha, x, incx); }

  void scale_in_place(int n, std::complex<double> alpha, std::complex<double>* x, int incx) { zscal(n, alpha, x, incx); }

  void scale_in_place(int n, double alpha, std::complex<double>* x, int incx) { zdscal(n, alpha, x, incx); }

  void scale_in_place(int n, float alpha, std::complex<float>* x, int incx) { csscal(n, alpha, x, incx); }

  float euclidean_norm(int n, const float* a, int incx) { return snrm2(n, a, incx); }

  float euclidean_norm(int n, const std::complex<float>* a, int incx) { return scnrm2(n, a, incx); }

  double euclidean_norm(int n, const double* a, int incx) { return dnrm2(n, a, incx); }

  double euclidean_norm(int n, const std::complex<double>* a, int incx) { return dznrm2(n, a, incx); }

  void add_scaled(int n, double x, const double* a, double* b) { daxpy(n, x, a, UNIT_STRIDE_X, b, UNIT_STRIDE_Y); }

  void add_scaled(int n, double x, const double* a, int incx, double* b, int incy) { daxpy(n, x, a, incx, b, incy); }

  void add_scaled(int n, const double* a, double* b) { daxpy(n, dunit, a, UNIT_STRIDE_X, b, UNIT_STRIDE_Y); }

  void add_scaled(int n, float x, const float* a, int incx, float* b, int incy) { saxpy(n, x, a, incx, b, incy); }

  void add_scaled(int n, float x, const float* a, float* b) { saxpy(n, x, a, UNIT_STRIDE_X, b, UNIT_STRIDE_Y); }

  void add_scaled(int n,
            const std::complex<float> x,
            const std::complex<float>* a,
            int incx,
            std::complex<float>* b,
            int incy)
  {
    caxpy(n, x, a, incx, b, incy);
  }

  void add_scaled(int n,
            const std::complex<double> x,
            const std::complex<double>* a,
            int incx,
            std::complex<double>* b,
            int incy)
  {
    zaxpy(n, x, a, incx, b, incy);
  }

  void mat_vec_mul(int n, int m, const double* restrict matrix_in, const double* restrict x, double* restrict y)
  {
    dgemv(CHAR_NO_TRANSPOSE, m, n, dunit, matrix_in, m, x, UNIT_STRIDE_X, dnil, y, UNIT_STRIDE_Y);
  }

  void mat_vec_mul(int n, int m, const float* restrict matrix_in, const float* restrict x, float* restrict y)
  {
    sgemv(CHAR_NO_TRANSPOSE, m, n, dunit, matrix_in, m, x, UNIT_STRIDE_X, dnil, y, UNIT_STRIDE_Y);
  }

  void mat_vec_mul(int n,
            int m,
            const std::complex<double>* restrict matrix_in,
            const std::complex<double>* restrict x,
            std::complex<double>* restrict y)
  {
    zgemv(CHAR_NO_TRANSPOSE, m, n, zunit, matrix_in, m, x, UNIT_STRIDE_X, znil, y, UNIT_STRIDE_Y);
  }

  void mat_vec_mul(int n,
            int m,
            const std::complex<float>* restrict matrix_in,
            const std::complex<float>* restrict x,
            std::complex<float>* restrict y)
  {
    cgemv(CHAR_NO_TRANSPOSE, m, n, cunit, matrix_in, m, x, UNIT_STRIDE_X, cnil, y, UNIT_STRIDE_Y);
  }

  void mat_vec_mul(char transpose_flag,
            int n,
            int m,
            double alpha,
            const double* restrict matrix_in,
            int lda,
            const double* x,
            int incx,
            double beta,
            double* y,
            int incy)
  {
    assert(lda >= std::max(1, n));
    dgemv(transpose_flag, n, m, alpha, matrix_in, lda, x, incx, beta, y, incy);
  }

  void mat_vec_mul(char transpose_flag,
            int n,
            int m,
            float alpha,
            const float* restrict matrix_in,
            int lda,
            const float* x,
            int incx,
            float beta,
            float* y,
            int incy)
  {
    assert(lda >= std::max(1, n));
    sgemv(transpose_flag, n, m, alpha, matrix_in, lda, x, incx, beta, y, incy);
  }

  void mat_vec_mul(char transpose_flag,
            int n,
            int m,
            const std::complex<double>& alpha,
            const std::complex<double>* restrict matrix_in,
            int lda,
            const std::complex<double>* restrict x,
            int incx,
            const std::complex<double>& beta,
            std::complex<double>* y,
            int incy)
  {
    assert(lda >= std::max(1, n));
    zgemv(transpose_flag, n, m, alpha, matrix_in, lda, x, incx, beta, y, incy);
  }

  void mat_vec_mul(char transpose_flag,
            int n,
            int m,
            const std::complex<float>& alpha,
            const std::complex<float>* restrict matrix_in,
            int lda,
            const std::complex<float>* restrict x,
            int incx,
            const std::complex<float>& beta,
            std::complex<float>* y,
            int incy)
  {
    assert(lda >= std::max(1, n));
    cgemv(transpose_flag, n, m, alpha, matrix_in, lda, x, incx, beta, y, incy);
  }

  void mat_vec_mul_transposed(int n, int m, const double* restrict matrix_in, const double* restrict x, double* restrict y)
  {
    dgemv(CHAR_TRANSPOSE, m, n, dunit, matrix_in, m, x, UNIT_STRIDE_X, dnil, y, UNIT_STRIDE_Y);
  }

  void mat_vec_mul_transposed(int n, int m, const float* restrict matrix_in, const float* restrict x, float* restrict y)
  {
    sgemv(CHAR_TRANSPOSE, m, n, dunit, matrix_in, m, x, UNIT_STRIDE_X, dnil, y, UNIT_STRIDE_Y);
  }

  void mat_vec_mul_transposed(int n,
                  int m,
                  const std::complex<double>* restrict matrix_in,
                  const std::complex<double>* restrict x,
                  std::complex<double>* restrict y)
  {
    zgemv(CHAR_TRANSPOSE, m, n, dunit, matrix_in, m, x, UNIT_STRIDE_X, dnil, y, UNIT_STRIDE_Y);
  }

  void mat_vec_mul_transposed(int n,
                  int m,
                  const std::complex<float>* restrict matrix_in,
                  const std::complex<float>* restrict x,
                  std::complex<float>* restrict y)
  {
    cgemv(CHAR_TRANSPOSE, m, n, dunit, matrix_in, m, x, UNIT_STRIDE_X, dnil, y, UNIT_STRIDE_Y);
  }

  void ger(int m, int n, double alpha, const double* x, int incx, const double* y, int incy, double* a, int lda)
  {
    assert(lda >= std::max(1, m));
    dger(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
  }

  void ger(int m, int n, float alpha, const float* x, int incx, const float* y, int incy, float* a, int lda)
  {
    assert(lda >= std::max(1, m));
    sger(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
  }

  void ger(int m,
           int n,
           const std::complex<double>& alpha,
           const std::complex<double>* x,
           int incx,
           const std::complex<double>* y,
           int incy,
           std::complex<double>* a,
           int lda)
  {
    assert(lda >= std::max(1, m));
    zgeru(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
  }

  void ger(int m,
           int n,
           const std::complex<float>& alpha,
           const std::complex<float>* x,
           int incx,
           const std::complex<float>* y,
           int incy,
           std::complex<float>* a,
           int lda)
  {
    assert(lda >= std::max(1, m));
    cgeru(&m, &n, &alpha, x, &incx, y, &incy, a, &lda);
  }

  void mat_mat_mul(char TransposeA,
            char TransposeB,
            int M,
            int N,
            int K,
            double alpha,
            const double* A,
            int lda,
            const double* restrict B,
            int ldb,
            double beta,
            double* restrict C,
            int ldc)
  {
    assert(lda >= std::max(1, (TransposeA == 'N' || TransposeA == 'n') ? M : K));
    assert(ldb >= std::max(1, (TransposeB == 'N' || TransposeB == 'n') ? K : N));
    assert(ldc >= std::max(1, M));
    dgemm(TransposeA, TransposeB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
  }

  void mat_mat_mul(char TransposeA,
            char TransposeB,
            int M,
            int N,
            int K,
            float alpha,
            const float* A,
            int lda,
            const float* restrict B,
            int ldb,
            float beta,
            float* restrict C,
            int ldc)
  {
    assert(lda >= std::max(1, (TransposeA == 'N' || TransposeA == 'n') ? M : K));
    assert(ldb >= std::max(1, (TransposeB == 'N' || TransposeB == 'n') ? K : N));
    assert(ldc >= std::max(1, M));
    sgemm(TransposeA, TransposeB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
  }

  void mat_mat_mul(char TransposeA,
            char TransposeB,
            int M,
            int N,
            int K,
            std::complex<double> alpha,
            const std::complex<double>* A,
            int lda,
            const std::complex<double>* restrict B,
            int ldb,
            std::complex<double> beta,
            std::complex<double>* restrict C,
            int ldc)
  {
    assert(lda >= std::max(1, (TransposeA == 'N' || TransposeA == 'n') ? M : K));
    assert(ldb >= std::max(1, (TransposeB == 'N' || TransposeB == 'n') ? K : N));
    assert(ldc >= std::max(1, M));
    zgemm(TransposeA, TransposeB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
  }

  void mat_mat_mul(char TransposeA,
            char TransposeB,
            int M,
            int N,
            int K,
            std::complex<float> alpha,
            const std::complex<float>* A,
            int lda,
            const std::complex<float>* restrict B,
            int ldb,
            std::complex<float> beta,
            std::complex<float>* restrict C,
            int ldc)
  {
    assert(lda >= std::max(1, (TransposeA == 'N' || TransposeA == 'n') ? M : K));
    assert(ldb >= std::max(1, (TransposeB == 'N' || TransposeB == 'n') ? K : N));
    assert(ldc >= std::max(1, M));
    cgemm(TransposeA, TransposeB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
  }
}

void LAPACK::lu_factor(const int& n, const int& m, double* a, const int& n0, int* piv, int& st)
{
  dgetrf(n, m, a, n0, piv, st);
}

void LAPACK::lu_factor(const int& n, const int& m, float* a, const int& n0, int* piv, int& st)
{
  sgetrf(n, m, a, n0, piv, st);
}

void LAPACK::lu_factor(const int& n, const int& m, std::complex<double>* a, const int& n0, int* piv, int& st)
{
  zgetrf(n, m, a, n0, piv, st);
}

void LAPACK::lu_factor(const int& n, const int& m, std::complex<float>* a, const int& n0, int* piv, int& st)
{
  cgetrf(n, m, a, n0, piv, st);
}

void LAPACK::lu_inverse(int n,
                   float* restrict a,
                   int n0,
                   int const* restrict piv,
                   float* restrict work,
                   int const& n1,
                   int& status)
{
  sgetri(n, a, n0, piv, work, n1, status);
}

void LAPACK::lu_inverse(int n,
                   double* restrict a,
                   int n0,
                   int const* restrict piv,
                   double* restrict work,
                   int const& n1,
                   int& status)
{
  dgetri(n, a, n0, piv, work, n1, status);
}

void LAPACK::lu_inverse(int n,
                   std::complex<float>* restrict a,
                   int n0,
                   int const* restrict piv,
                   std::complex<float>* restrict work,
                   int const& n1,
                   int& status)
{
  cgetri(n, a, n0, piv, work, n1, status);
}

void LAPACK::lu_inverse(int n,
                   std::complex<double>* restrict a,
                   int n0,
                   int const* restrict piv,
                   std::complex<double>* restrict work,
                   int const& n1,
                   int& status)
{
  zgetri(n, a, n0, piv, work, n1, status);
}

void LAPACK::chol_factor(const char& TRIANGLE_PART, const int& N, float* A, const int& LDA, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, N));
  spotrf(TRIANGLE_PART, N, A, LDA, SVD_STATUS);
}

void LAPACK::chol_factor(const char& TRIANGLE_PART, const int& N, double* A, const int& LDA, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, N));
  dpotrf(TRIANGLE_PART, N, A, LDA, SVD_STATUS);
}

void LAPACK::chol_factor(const char& TRIANGLE_PART, const int& N, std::complex<float>* A, const int& LDA, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, N));
  cpotrf(TRIANGLE_PART, N, A, LDA, SVD_STATUS);
}

void LAPACK::chol_factor(const char& TRIANGLE_PART, const int& N, std::complex<double>* A, const int& LDA, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, N));
  zpotrf(TRIANGLE_PART, N, A, LDA, SVD_STATUS);
}

void LAPACK::lq_factor(int M,
                   int N,
                   std::complex<double>* A,
                   const int LDA,
                   std::complex<double>* TAU,
                   std::complex<double>* SCRATCH,
                   int WORK_SIZE,
                   int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  zgelqf(M, N, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::lq_factor(int M, int N, double* A, const int LDA, double* TAU, double* SCRATCH, int WORK_SIZE, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  dgelqf(M, N, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::lq_factor(int M,
                   int N,
                   std::complex<float>* A,
                   const int LDA,
                   std::complex<float>* TAU,
                   std::complex<float>* SCRATCH,
                   int WORK_SIZE,
                   int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  cgelqf(M, N, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::lq_factor(int M, int N, float* A, const int LDA, float* TAU, float* SCRATCH, int WORK_SIZE, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  sgelqf(M, N, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::glq(int M,
                 int N,
                 int K,
                 std::complex<double>* A,
                 const int LDA,
                 std::complex<double>* TAU,
                 std::complex<double>* SCRATCH,
                 int WORK_SIZE,
                 int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  zunglq(M, N, K, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::glq(int M, int N, int K, double* A, const int LDA, double* TAU, double* SCRATCH, int WORK_SIZE, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  dorglq(M, N, K, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::glq(int M,
                 int N,
                 int K,
                 std::complex<float>* A,
                 const int LDA,
                 std::complex<float>* TAU,
                 std::complex<float>* SCRATCH,
                 int WORK_SIZE,
                 int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  cunglq(M, N, K, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::glq(int M, int N, int K, float* A, const int LDA, float* TAU, float* SCRATCH, int const WORK_SIZE, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  sorglq(M, N, K, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::qr_factor(int M,
                   int N,
                   std::complex<double>* A,
                   const int LDA,
                   std::complex<double>* TAU,
                   std::complex<double>* SCRATCH,
                   int WORK_SIZE,
                   int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  zgeqrf(M, N, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::qr_factor(int M, int N, double* A, const int LDA, double* TAU, double* SCRATCH, int WORK_SIZE, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  dgeqrf(M, N, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::qr_factor(int M,
                   int N,
                   std::complex<float>* A,
                   const int LDA,
                   std::complex<float>* TAU,
                   std::complex<float>* SCRATCH,
                   int WORK_SIZE,
                   int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  cgeqrf(M, N, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::qr_factor(int M, int N, float* A, const int LDA, float* TAU, float* SCRATCH, int WORK_SIZE, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  sgeqrf(M, N, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::gqr(int M,
                 int N,
                 int K,
                 std::complex<double>* A,
                 const int LDA,
                 std::complex<double>* TAU,
                 std::complex<double>* SCRATCH,
                 int WORK_SIZE,
                 int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  zungqr(M, N, K, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::gqr(int M, int N, int K, double* A, const int LDA, double* TAU, double* SCRATCH, int WORK_SIZE, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  dorgqr(M, N, K, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::gqr(int M,
                 int N,
                 int K,
                 std::complex<float>* A,
                 const int LDA,
                 std::complex<float>* TAU,
                 std::complex<float>* SCRATCH,
                 int WORK_SIZE,
                 int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  cungqr(M, N, K, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::gqr(int M, int N, int K, float* A, const int LDA, float* TAU, float* SCRATCH, int WORK_SIZE, int& SVD_STATUS)
{
  assert(LDA >= std::max(1, M));
  sorgqr(M, N, K, A, LDA, TAU, SCRATCH, WORK_SIZE, SVD_STATUS);
}

void LAPACK::eig_hermitian(char& vector_mode,
                  char& uplo,
                  int& n,
                  std::complex<float>* a,
                  int& lda,
                  float* w,
                  std::complex<float>* work,
                  int& scratch_size,
                  float* real_scratch,
                  int& info)
{
  assert(lda >= std::max(1, n));
  cheev(vector_mode, uplo, n, a, lda, w, work, scratch_size, real_scratch, info);
}

void LAPACK::eig_hermitian(char& vector_mode,
                  char& uplo,
                  int& n,
                  std::complex<double>* a,
                  int& lda,
                  double* w,
                  std::complex<double>* work,
                  int& scratch_size,
                  double* real_scratch,
                  int& info)
{
  assert(lda >= std::max(1, n));
  zheev(vector_mode, uplo, n, a, lda, w, work, scratch_size, real_scratch, info);
}

void LAPACK::eig_hermitian_range(char& VECTOR_MODE,
                  char& EIG_RANGE,
                  char& TRIANGLE_PART,
                  int& N,
                  float* A,
                  int& LDA,
                  float& VL,
                  float& VU,
                  int& IL,
                  int& IU,
                  float& EIG_TOLERANCE,
                  int& M,
                  float* W,
                  float* Z,
                  int& LDZ,
                  int* EIG_SUPPORT,
                  float* SCRATCH,
                  int& WORK_SIZE,
                  float* REAL_SCRATCH,
                  int& REAL_SCRATCH_SIZE,
                  int* INT_SCRATCH,
                  int& INT_SCRATCH_SIZE,
                  int& SVD_STATUS)
{
  assert(LDA >= std::max(1, N));
  if (SCRATCH)
    SCRATCH[0] = 0;
  ssyevr(VECTOR_MODE, EIG_RANGE, TRIANGLE_PART, N, A, LDA, VL, VU, IL, IU, EIG_TOLERANCE, M, W, Z, LDZ, EIG_SUPPORT, REAL_SCRATCH, REAL_SCRATCH_SIZE, INT_SCRATCH, INT_SCRATCH_SIZE,
         SVD_STATUS);
}

void LAPACK::eig_hermitian_range(char& VECTOR_MODE,
                  char& EIG_RANGE,
                  char& TRIANGLE_PART,
                  int& N,
                  double* A,
                  int& LDA,
                  double& VL,
                  double& VU,
                  int& IL,
                  int& IU,
                  double& EIG_TOLERANCE,
                  int& M,
                  double* W,
                  double* Z,
                  int& LDZ,
                  int* EIG_SUPPORT,
                  double* SCRATCH,
                  int& WORK_SIZE,
                  double* REAL_SCRATCH,
                  int& REAL_SCRATCH_SIZE,
                  int* INT_SCRATCH,
                  int& INT_SCRATCH_SIZE,
                  int& SVD_STATUS)
{
  assert(LDA >= std::max(1, N));
  if (SCRATCH)
    SCRATCH[0] = 0;
  dsyevr(VECTOR_MODE, EIG_RANGE, TRIANGLE_PART, N, A, LDA, VL, VU, IL, IU, EIG_TOLERANCE, M, W, Z, LDZ, EIG_SUPPORT, REAL_SCRATCH, REAL_SCRATCH_SIZE, INT_SCRATCH, INT_SCRATCH_SIZE,
         SVD_STATUS);
}

void LAPACK::eig_hermitian_range(char& VECTOR_MODE,
                  char& EIG_RANGE,
                  char& TRIANGLE_PART,
                  int& N,
                  std::complex<float>* A,
                  int& LDA,
                  float& VL,
                  float& VU,
                  int& IL,
                  int& IU,
                  float& EIG_TOLERANCE,
                  int& M,
                  float* W,
                  std::complex<float>* Z,
                  int& LDZ,
                  int* EIG_SUPPORT,
                  std::complex<float>* SCRATCH,
                  int& WORK_SIZE,
                  float* REAL_SCRATCH,
                  int& REAL_SCRATCH_SIZE,
                  int* INT_SCRATCH,
                  int& INT_SCRATCH_SIZE,
                  int& SVD_STATUS)
{
  assert(LDA >= std::max(1, N));
  cheevr(VECTOR_MODE, EIG_RANGE, TRIANGLE_PART, N, A, LDA, VL, VU, IL, IU, EIG_TOLERANCE, M, W, Z, LDZ, EIG_SUPPORT, SCRATCH, WORK_SIZE, REAL_SCRATCH, REAL_SCRATCH_SIZE,
         INT_SCRATCH, INT_SCRATCH_SIZE, SVD_STATUS);
}

void LAPACK::eig_hermitian_range(char& VECTOR_MODE,
                  char& EIG_RANGE,
                  char& TRIANGLE_PART,
                  int& N,
                  std::complex<double>* A,
                  int& LDA,
                  double& VL,
                  double& VU,
                  int& IL,
                  int& IU,
                  double& EIG_TOLERANCE,
                  int& M,
                  double* W,
                  std::complex<double>* Z,
                  int& LDZ,
                  int* EIG_SUPPORT,
                  std::complex<double>* SCRATCH,
                  int& WORK_SIZE,
                  double* REAL_SCRATCH,
                  int& REAL_SCRATCH_SIZE,
                  int* INT_SCRATCH,
                  int& INT_SCRATCH_SIZE,
                  int& SVD_STATUS)
{
  assert(LDA >= std::max(1, N));
  zheevr(VECTOR_MODE, EIG_RANGE, TRIANGLE_PART, N, A, LDA, VL, VU, IL, IU, EIG_TOLERANCE, M, W, Z, LDZ, EIG_SUPPORT, SCRATCH, WORK_SIZE, REAL_SCRATCH, REAL_SCRATCH_SIZE,
         INT_SCRATCH, INT_SCRATCH_SIZE, SVD_STATUS);
}

void LAPACK::eig_general(char* left_eig_mode,
                  char* right_eig_mode,
                  int* n,
                  double* a,
                  int* lda,
                  double* real_eig,
                  double* imag_eig,
                  double* vl,
                  int* left_eig_lead_dim,
                  double* vr,
                  int* right_eig_lead_dim,
                  double* work,
                  int* scratch_size,
                  int* info)
{
  assert(*lda >= std::max(1, *n));
  dgeev(left_eig_mode, right_eig_mode, n, a, lda, real_eig, imag_eig, vl, left_eig_lead_dim, vr, right_eig_lead_dim, work, scratch_size, info);
}

void LAPACK::eig_general(char* left_eig_mode,
                  char* right_eig_mode,
                  int* n,
                  float* a,
                  int* lda,
                  float* real_eig,
                  float* imag_eig,
                  float* vl,
                  int* left_eig_lead_dim,
                  float* vr,
                  int* right_eig_lead_dim,
                  float* work,
                  int* scratch_size,
                  int* info)
{
  assert(*lda >= std::max(1, *n));
  sgeev(left_eig_mode, right_eig_mode, n, a, lda, real_eig, imag_eig, vl, left_eig_lead_dim, vr, right_eig_lead_dim, work, scratch_size, info);
}

void LAPACK::eig_general(char* left_eig_mode,
                  char* right_eig_mode,
                  int* n,
                  std::complex<double>* a,
                  int* lda,
                  std::complex<double>* alpha,
                  std::complex<double>* vl,
                  int* left_eig_lead_dim,
                  std::complex<double>* vr,
                  int* right_eig_lead_dim,
                  std::complex<double>* work,
                  int* scratch_size,
                  double* real_scratch,
                  int* info)
{
  assert(*lda >= std::max(1, *n));
  zgeev(left_eig_mode, right_eig_mode, n, a, lda, alpha, vl, left_eig_lead_dim, vr, right_eig_lead_dim, work, scratch_size, real_scratch, info);
}

void LAPACK::eig_general(char* left_eig_mode,
                  char* right_eig_mode,
                  int* n,
                  std::complex<float>* a,
                  int* lda,
                  std::complex<float>* alpha,
                  std::complex<float>* vl,
                  int* left_eig_lead_dim,
                  std::complex<float>* vr,
                  int* right_eig_lead_dim,
                  std::complex<float>* work,
                  int* scratch_size,
                  float* real_scratch,
                  int* info)
{
  assert(*lda >= std::max(1, *n));
  cgeev(left_eig_mode, right_eig_mode, n, a, lda, alpha, vl, left_eig_lead_dim, vr, right_eig_lead_dim, work, scratch_size, real_scratch, info);
}

void LAPACK::eig_generalized(char* left_eig_mode,
                  char* right_eig_mode,
                  int* n,
                  double* a,
                  int* lda,
                  double* b,
                  int* ldb,
                  double* real_eig,
                  double* imag_eig,
                  double* beta,
                  double* vl,
                  int* left_eig_lead_dim,
                  double* vr,
                  int* right_eig_lead_dim,
                  double* work,
                  int* scratch_size,
                  int* info)
{
  assert(*lda >= std::max(1, *n));
  assert(*ldb >= std::max(1, *n));
  dggev(left_eig_mode, right_eig_mode, n, a, lda, b, ldb, real_eig, imag_eig, beta, vl, left_eig_lead_dim, vr, right_eig_lead_dim, work, scratch_size, info);
}

void LAPACK::eig_generalized(char* left_eig_mode,
                  char* right_eig_mode,
                  int* n,
                  float* a,
                  int* lda,
                  float* b,
                  int* ldb,
                  float* real_eig,
                  float* imag_eig,
                  float* beta,
                  float* vl,
                  int* left_eig_lead_dim,
                  float* vr,
                  int* right_eig_lead_dim,
                  float* work,
                  int* scratch_size,
                  int* info)
{
  assert(*lda >= std::max(1, *n));
  assert(*ldb >= std::max(1, *n));
  sggev(left_eig_mode, right_eig_mode, n, a, lda, b, ldb, real_eig, imag_eig, beta, vl, left_eig_lead_dim, vr, right_eig_lead_dim, work, scratch_size, info);
}

void LAPACK::svd_decompose(const char& left_svd_mode,
                   const char& right_svd_mode,
                   const int& m,
                   const int& n,
                   float* a,
                   const int& lda,
                   float* s,
                   float* u,
                   const int& ldu,
                   float* vt,
                   const int& right_svd_lead_dim,
                   float* work,
                   const int& scratch_size,
                   int& info)
{
  assert(lda >= std::max(1, m));
  sgesvd(left_svd_mode, right_svd_mode, m, n, a, lda, s, u, ldu, vt, right_svd_lead_dim, work, scratch_size, info);
}

void LAPACK::svd_decompose(const char& left_svd_mode,
                   const char& right_svd_mode,
                   const int& m,
                   const int& n,
                   double* a,
                   const int& lda,
                   double* s,
                   double* u,
                   const int& ldu,
                   double* vt,
                   const int& right_svd_lead_dim,
                   double* work,
                   const int& scratch_size,
                   int& info)
{
  assert(lda >= std::max(1, m));
  dgesvd(left_svd_mode, right_svd_mode, m, n, a, lda, s, u, ldu, vt, right_svd_lead_dim, work, scratch_size, info);
}

void LAPACK::svd_decompose(const char& left_svd_mode,
                   const char& right_svd_mode,
                   const int& m,
                   const int& n,
                   std::complex<float>* a,
                   const int& lda,
                   float* s,
                   std::complex<float>* u,
                   const int& ldu,
                   std::complex<float>* vt,
                   const int& right_svd_lead_dim,
                   std::complex<float>* work,
                   const int& scratch_size,
                   float* real_scratch,
                   int& info)
{
  assert(lda >= std::max(1, m));
  cgesvd(left_svd_mode, right_svd_mode, m, n, a, lda, s, u, ldu, vt, right_svd_lead_dim, work, scratch_size, real_scratch, info);
}

void LAPACK::svd_decompose(const char& left_svd_mode,
                   const char& right_svd_mode,
                   const int& m,
                   const int& n,
                   std::complex<double>* a,
                   const int& lda,
                   double* s,
                   std::complex<double>* u,
                   const int& ldu,
                   std::complex<double>* vt,
                   const int& right_svd_lead_dim,
                   std::complex<double>* work,
                   const int& scratch_size,
                   double* real_scratch,
                   int& info)
{
  assert(lda >= std::max(1, m));
  zgesvd(left_svd_mode, right_svd_mode, m, n, a, lda, s, u, ldu, vt, right_svd_lead_dim, work, scratch_size, real_scratch, info);
}
