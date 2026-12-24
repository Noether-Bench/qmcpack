

#ifndef SIMLIB_NUMERIC_BLAS_H
#define SIMLIB_NUMERIC_BLAS_H

#include <complex>
#include <cstring>

namespace BLAS
{
  constexpr int UNIT_STRIDE_X     = 1;
  constexpr int UNIT_STRIDE_Y     = 1;
  constexpr char TRIANGLE_PART    = 'L';
  constexpr char CHAR_TRANSPOSE   = 'T';
  constexpr char CHAR_NO_TRANSPOSE = 'N';

  constexpr float sunit                 = 1.0e0;
  constexpr float snil                = 0.0e0;
  constexpr double dunit                = 1.0e0;
  constexpr double dnil               = 0.0e0;
  constexpr std::complex<float> cunit   = 1.0e0;
  constexpr std::complex<float> cnil  = 0.0e0;
  constexpr std::complex<double> zunit  = 1.0e0;
  constexpr std::complex<double> znil = 0.0e0;

  void add_scaled(int n, double x, const double* a, double* b);

  void add_scaled(int n, double x, const double* a, int incx, double* b, int incy);

  void add_scaled(int n, const double* a, double* b);

  void add_scaled(int n, float x, const float* a, int incx, float* b, int incy);

  void add_scaled(int n, float x, const float* a, float* b);

  void add_scaled(int n,
            const std::complex<float> x,
            const std::complex<float>* a,
            int incx,
            std::complex<float>* b,
            int incy);

  void add_scaled(int n,
            const std::complex<double> x,
            const std::complex<double>* a,
            int incx,
            std::complex<double>* b,
            int incy);

  float euclidean_norm(int n, const float* a, int incx = 1);

  float euclidean_norm(int n, const std::complex<float>* a, int incx = 1);

  double euclidean_norm(int n, const double* a, int incx = 1);

  double euclidean_norm(int n, const std::complex<double>* a, int incx = 1);

  void scale_in_place(int n, float alpha, float* x, int incx = 1);

  void scale_in_place(int n, std::complex<float> alpha, std::complex<float>* x, int incx = 1);

  void scale_in_place(int n, double alpha, double* x, int incx = 1);

  void scale_in_place(int n, std::complex<double> alpha, std::complex<double>* x, int incx = 1);

  void scale_in_place(int n, double alpha, std::complex<double>* x, int incx = 1);

  void scale_in_place(int n, float alpha, std::complex<float>* x, int incx = 1);

  void mat_vec_mul(int n, int m, const double* restrict matrix_in, const double* restrict x, double* restrict y);

  void mat_vec_mul(int n, int m, const float* restrict matrix_in, const float* restrict x, float* restrict y);

  void mat_vec_mul(int n,
            int m,
            const std::complex<double>* restrict matrix_in,
            const std::complex<double>* restrict x,
            std::complex<double>* restrict y);

  void mat_vec_mul(int n,
            int m,
            const std::complex<float>* restrict matrix_in,
            const std::complex<float>* restrict x,
            std::complex<float>* restrict y);

  void mat_vec_mul_transposed(int n, int m, const double* restrict matrix_in, const double* restrict x, double* restrict y);

  void mat_vec_mul_transposed(int n, int m, const float* restrict matrix_in, const float* restrict x, float* restrict y);

  void mat_vec_mul_transposed(int n,
                  int m,
                  const std::complex<double>* restrict matrix_in,
                  const std::complex<double>* restrict x,
                  std::complex<double>* restrict y);

  void mat_vec_mul_transposed(int n,
                  int m,
                  const std::complex<float>* restrict matrix_in,
                  const std::complex<float>* restrict x,
                  std::complex<float>* restrict y);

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
            int incy);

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
            int incy);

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
            int incy);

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
            int incy);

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
            int ldc);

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
            int ldc);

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
            int ldc);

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
            int ldc);

  template<typename T>
  inline static void copy(int n, const T* restrict a, T* restrict b)
  {
    memcpy(b, a, sizeof(T) * n);
  }

  template<typename T>
  inline static void copy(T* restrict target, const T* restrict emitter, int n)
  {
    memcpy(target, emitter, sizeof(T) * n);
  }

  template<typename T>
  inline static void copy(int n, const std::complex<T>* restrict a, T* restrict b)
  {
    for (int i = 0; i < n; ++i)
      b[i] = a[i].real();
  }

  template<typename T>
  inline static void copy(int n, const T* restrict a, std::complex<T>* restrict b)
  {
    for (int i = 0; i < n; ++i)
      b[i] = a[i];
  }

  template<typename T>
  inline static void copy(int n, const T* restrict x, int incx, T* restrict y, int incy)
  {
    const int src_extent = incx * n;
    for (int ic = 0, jc = 0; ic < src_extent; ic += incx, jc += incy)
      y[jc] = x[ic];
  }

  template<typename T>
  inline static T dot(int n, const T* restrict a, const T* restrict b)
  {
    T res = T(0);
    for (int i = 0; i < n; ++i)
      res += a[i] * b[i];
    return res;
  }

  template<typename T>
  inline static std::complex<T> dot(int n, const std::complex<T>* restrict a, const T* restrict b)
  {
    std::complex<T> res = T(0);
    for (int i = 0; i < n; ++i)
      res += a[i] * b[i];
    return res;
  }

  template<typename T>
  inline static std::complex<T> dot(int n, const std::complex<T>* restrict a, const std::complex<T>* restrict b)
  {
    std::complex<T> res = 0.0;
    for (int i = 0; i < n; ++i)
      res += a[i] * b[i];
    return res;
  }

  template<typename T>
  inline static std::complex<T> dot(int n, const T* restrict a, const std::complex<T>* restrict b)
  {
    std::complex<T> res = 0.0;
    for (int i = 0; i < n; ++i)
      res += a[i] * b[i];
    return res;
  }

  template<typename T>
  inline static T dot(int n, const T* restrict a, int incx, const T* restrict b, int incy)
  {
    T res = T(0);
    for (int i = 0, ia = 0, ib = 0; i < n; ++i, ia += incx, ib += incy)
      res += a[ia] * b[ib];
    return res;
  }

  template<typename T>
  inline static std::complex<T> dot(int n, const std::complex<T>* restrict a, int incx, const T* restrict b, int incy)
  {
    std::complex<T> res = T(0);
    for (int i = 0, ia = 0, ib = 0; i < n; ++i, ia += incx, ib += incy)
      res += a[ia] * b[ib];
    return res;
  }

  template<typename T>
  inline static std::complex<T> dot(int n, const T* restrict a, int incx, const std::complex<T>* restrict b, int incy)
  {
    std::complex<T> res = T(0);
    for (int i = 0, ia = 0, ib = 0; i < n; ++i, ia += incx, ib += incy)
      res += a[ia] * b[ib];
    return res;
  }

  template<typename T>
  inline static std::complex<T> dot(int n,
                                    const std::complex<T>* restrict a,
                                    int incx,
                                    const std::complex<T>* restrict b,
                                    int incy)
  {
    std::complex<T> res = T(0);
    for (int i = 0, ia = 0, ib = 0; i < n; ++i, ia += incx, ib += incy)
      res += a[ia] * b[ib];
    return res;
  }


  void ger(int m, int n, double alpha, const double* x, int incx, const double* y, int incy, double* a, int lda);

  void ger(int m, int n, float alpha, const float* x, int incx, const float* y, int incy, float* a, int lda);

  void ger(int m,
           int n,
           const std::complex<double>& alpha,
           const std::complex<double>* x,
           int incx,
           const std::complex<double>* y,
           int incy,
           std::complex<double>* a,
           int lda);

  void ger(int m,
           int n,
           const std::complex<float>& alpha,
           const std::complex<float>* x,
           int incx,
           const std::complex<float>* y,
           int incy,
           std::complex<float>* a,
           int lda);
};

struct LAPACK
{
  static void eig_hermitian(char& vector_mode,
                   char& uplo,
                   int& n,
                   std::complex<float>* a,
                   int& lda,
                   float* w,
                   std::complex<float>* work,
                   int& scratch_size,
                   float* real_scratch,
                   int& info);

  static void eig_hermitian(char& vector_mode,
                   char& uplo,
                   int& n,
                   std::complex<double>* a,
                   int& lda,
                   double* w,
                   std::complex<double>* work,
                   int& scratch_size,
                   double* real_scratch,
                   int& info);

  static void svd_decompose(const char& left_svd_mode,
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
                    int& info);

  static void svd_decompose(const char& left_svd_mode,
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
                    int& info);

  static void svd_decompose(const char& left_svd_mode,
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
                    int& info);

  static void svd_decompose(const char& left_svd_mode,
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
                    int& info);

  static void eig_general(char* left_eig_mode,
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
                   int* info);

  static void eig_general(char* left_eig_mode,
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
                   int* info);

  static void eig_general(char* left_eig_mode,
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
                   int* info);

  static void eig_general(char* left_eig_mode,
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
                   int* info);

  static void eig_generalized(char* left_eig_mode,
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
                   int* info);

  static void eig_generalized(char* left_eig_mode,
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
                   int* info);

  static void eig_hermitian_range(char& VECTOR_MODE,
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
                   int& SVD_STATUS);

  static void eig_hermitian_range(char& VECTOR_MODE,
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
                   int& SVD_STATUS);

  static void eig_hermitian_range(char& VECTOR_MODE,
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
                   int& SVD_STATUS);

  static void eig_hermitian_range(char& VECTOR_MODE,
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
                   int& SVD_STATUS);

  static void lu_factor(const int& n, const int& m, double* a, const int& n0, int* piv, int& st);

  static void lu_factor(const int& n, const int& m, float* a, const int& n0, int* piv, int& st);

  static void lu_factor(const int& n, const int& m, std::complex<double>* a, const int& n0, int* piv, int& st);

  static void lu_factor(const int& n, const int& m, std::complex<float>* a, const int& n0, int* piv, int& st);

  static void lu_inverse(int n,
                    float* restrict a,
                    int n0,
                    int const* restrict piv,
                    float* restrict work,
                    int const& n1,
                    int& status);

  static void lu_inverse(int n,
                    double* restrict a,
                    int n0,
                    int const* restrict piv,
                    double* restrict work,
                    int const& n1,
                    int& status);

  static void lu_inverse(int n,
                    std::complex<float>* restrict a,
                    int n0,
                    int const* restrict piv,
                    std::complex<float>* restrict work,
                    int const& n1,
                    int& status);

  static void lu_inverse(int n,
                    std::complex<double>* restrict a,
                    int n0,
                    int const* restrict piv,
                    std::complex<double>* restrict work,
                    int const& n1,
                    int& status);

  static void qr_factor(int M,
                    int N,
                    std::complex<double>* A,
                    const int LDA,
                    std::complex<double>* TAU,
                    std::complex<double>* SCRATCH,
                    int WORK_SIZE,
                    int& SVD_STATUS);

  static void qr_factor(int M, int N, double* A, const int LDA, double* TAU, double* SCRATCH, int WORK_SIZE, int& SVD_STATUS);

  static void qr_factor(int M,
                    int N,
                    std::complex<float>* A,
                    const int LDA,
                    std::complex<float>* TAU,
                    std::complex<float>* SCRATCH,
                    int WORK_SIZE,
                    int& SVD_STATUS);

  static void qr_factor(int M, int N, float* A, const int LDA, float* TAU, float* SCRATCH, int WORK_SIZE, int& SVD_STATUS);

  static void lq_factor(int M,
                    int N,
                    std::complex<double>* A,
                    const int LDA,
                    std::complex<double>* TAU,
                    std::complex<double>* SCRATCH,
                    int WORK_SIZE,
                    int& SVD_STATUS);

  static void lq_factor(int M, int N, double* A, const int LDA, double* TAU, double* SCRATCH, int WORK_SIZE, int& SVD_STATUS);

  static void lq_factor(int M,
                    int N,
                    std::complex<float>* A,
                    const int LDA,
                    std::complex<float>* TAU,
                    std::complex<float>* SCRATCH,
                    int WORK_SIZE,
                    int& SVD_STATUS);

  static void lq_factor(int M, int N, float* A, const int LDA, float* TAU, float* SCRATCH, int WORK_SIZE, int& SVD_STATUS);

  static void gqr(int M,
                  int N,
                  int K,
                  std::complex<double>* A,
                  const int LDA,
                  std::complex<double>* TAU,
                  std::complex<double>* SCRATCH,
                  int WORK_SIZE,
                  int& SVD_STATUS);

  static void gqr(int M, int N, int K, double* A, const int LDA, double* TAU, double* SCRATCH, int WORK_SIZE, int& SVD_STATUS);

  static void gqr(int M,
                  int N,
                  int K,
                  std::complex<float>* A,
                  const int LDA,
                  std::complex<float>* TAU,
                  std::complex<float>* SCRATCH,
                  int WORK_SIZE,
                  int& SVD_STATUS);

  static void gqr(int M, int N, int K, float* A, const int LDA, float* TAU, float* SCRATCH, int WORK_SIZE, int& SVD_STATUS);

  static void glq(int M,
                  int N,
                  int K,
                  std::complex<double>* A,
                  const int LDA,
                  std::complex<double>* TAU,
                  std::complex<double>* SCRATCH,
                  int WORK_SIZE,
                  int& SVD_STATUS);

  static void glq(int M, int N, int K, double* A, const int LDA, double* TAU, double* SCRATCH, int WORK_SIZE, int& SVD_STATUS);

  static void glq(int M,
                  int N,
                  int K,
                  std::complex<float>* A,
                  const int LDA,
                  std::complex<float>* TAU,
                  std::complex<float>* SCRATCH,
                  int WORK_SIZE,
                  int& SVD_STATUS);

  static void glq(int M, int N, int K, float* A, const int LDA, float* TAU, float* SCRATCH, int const WORK_SIZE, int& SVD_STATUS);

  static void chol_factor(const char& TRIANGLE_PART, const int& N, float* A, const int& LDA, int& SVD_STATUS);

  static void chol_factor(const char& TRIANGLE_PART, const int& N, double* A, const int& LDA, int& SVD_STATUS);

  static void chol_factor(const char& TRIANGLE_PART, const int& N, std::complex<float>* A, const int& LDA, int& SVD_STATUS);

  static void chol_factor(const char& TRIANGLE_PART, const int& N, std::complex<double>* A, const int& LDA, int& SVD_STATUS);
};


#endif
