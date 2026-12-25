

#ifndef CORE_FORTRAN_DECLS_H
#define CORE_FORTRAN_DECLS_H

#include <complex>
#include <cstring>

#ifdef ADD_
#define saxpy saxpy_
#define daxpy daxpy_
#define caxpy caxpy_
#define zaxpy zaxpy_
#define cscal cscal_
#define dcopy dcopy_
#define zcopy zcopy_
#define sgeev sgeev_
#define dgeev dgeev_
#define cgeev cgeev_
#define zgeev zgeev_
#define sgelqf sgelqf_
#define dgelqf dgelqf_
#define cgelqf cgelqf_
#define zgelqf zgelqf_
#define sgemm sgemm_
#define dgemm dgemm_
#define cgemm cgemm_
#define zgemm zgemm_
#define sgemv sgemv_
#define dgemv dgemv_
#define cgemv cgemv_
#define zgemv zgemv_
#define sgeqrf sgeqrf_
#define dgeqrf dgeqrf_
#define cgeqrf cgeqrf_
#define zgeqrf zgeqrf_
#define sger sger_
#define dger dger_
#define cgeru cgeru_
#define zgeru zgeru_
#define sgesvd sgesvd_
#define dgesvd dgesvd_
#define cgesvd cgesvd_
#define zgesvd zgesvd_
#define sgetrf sgetrf_
#define dgetrf dgetrf_
#define cgetrf cgetrf_
#define zgetrf zgetrf_
#define sgetri sgetri_
#define dgetri dgetri_
#define cgetri cgetri_
#define zgetri zgetri_
#define sggev sggev_
#define dggev dggev_
#define dgghrd dgghrd_
#define cheev cheev_
#define zheev zheev_
#define cheevr cheevr_
#define zheevr zheevr_
#define zhegvx zhegvx_
#define dhgeqz dhgeqz_
#define scnrm2 scnrm2_
#define snrm2 snrm2_
#define dnrm2 dnrm2_
#define dznrm2 dznrm2_
#define sorglq sorglq_
#define dorglq dorglq_
#define sorgqr sorgqr_
#define dorgqr dorgqr_
#define dormqr dormqr_
#define spotrf spotrf_
#define dpotrf dpotrf_
#define cpotrf cpotrf_
#define zpotrf zpotrf_
#define sscal sscal_
#define dscal dscal_
#define csscal csscal_
#define zdscal zdscal_
#define zscal zscal_
#define ssyevr ssyevr_
#define dsyevr dsyevr_
#define dsymm dsymm_
#define ssymv ssymv_
#define dsymv dsymv_
#define zsymv zsymv_
#define dsyr2k dsyr2k_
#define dsyrk dsyrk_
#define dtgevc dtgevc_
#define dtgexc dtgexc_
#define cunglq cunglq_
#define zunglq zunglq_
#define cungqr cungqr_
#define zungqr zungqr_
#define csymv csymv_
#endif

extern "C"
{
  void saxpy(const int& n, const float& da, const float* dx, const int& incx, float* dy, const int& incy);

  void caxpy(const int& n,
             const std::complex<float>& da,
             const std::complex<float>* dx,
             const int& incx,
             std::complex<float>* dy,
             const int& incy);

  void daxpy(const int& n, const double& da, const double* dx, const int& incx, double* dy, const int& incy);

  void zaxpy(const int& n,
             const std::complex<double>& da,
             const std::complex<double>* dx,
             const int& incx,
             std::complex<double>* dy,
             const int& incy);


  float snrm2(const int& n, const float* dx, const int& incx);
  float scnrm2(const int& n, const std::complex<float>* dx, const int& incx);
  double dnrm2(const int& n, const double* dx, const int& incx);
  double dznrm2(const int& n, const std::complex<double>* dx, const int& incx);


  void sscal(const int& n, const float&, float* x, const int&);
  void cscal(const int& n, const std::complex<float>&, std::complex<float>* x, const int&);
  void dscal(const int& n, const double&, double* x, const int&);
  void zscal(const int& n, const std::complex<double>&, std::complex<double>* x, const int&);
  void csscal(const int& n, const float&, std::complex<float>* x, const int&);
  void zdscal(const int& n, const double&, std::complex<double>* x, const int&);

  void dsymv(const char& uplo,
             const int& n,
             const double& alpha,
             const double& a,
             const int& lda,
             const double* x,
             const int& incx,
             const double& beta,
             double* y,
             const int& incy);

  void ssymv(const char& uplo,
             const int& n,
             const float& alpha,
             const float& a,
             const int& lda,
             const float* x,
             const int& incx,
             const float& beta,
             float* y,
             const int& incy);

  void zsymv(const char& uplo,
             const int& n,
             const std::complex<double>& alpha,
             std::complex<double>* a,
             const int& lda,
             std::complex<double>* x,
             const int& incx,
             const std::complex<double>& beta,
             std::complex<double>* y,
             const int& incy);

  void csymv(const char& uplo,
             const int& n,
             const std::complex<float>& alpha,
             std::complex<float>* a,
             const int& lda,
             std::complex<float>* x,
             const int& incx,
             const std::complex<float>& beta,
             std::complex<float>* y,
             const int& incy);

  void zcopy(const int& n, const std::complex<double>* x, const int& incx, std::complex<double>* y, const int& incy);
  void dcopy(const int& n, const double*, const int&, double*, const int&);


  void dsyr2k(const char&,
              const char&,
              const int&,
              const int&,
              const double&,
              const double*,
              const int&,
              const double*,
              const int&,
              const double&,
              double*,
              const int&);

  void dsymm(const char&,
             const char&,
             const int&,
             const int&,
             const double&,
             const double* A,
             const int& lda,
             const double* B,
             const int& ldb,
             const double& beta,
             double* C,
             const int& ldc);

  void dgemm(const char&,
             const char&,
             const int&,
             const int&,
             const int&,
             const double&,
             const double*,
             const int&,
             const double*,
             const int&,
             const double&,
             double*,
             const int&);

  void sgemm(const char&,
             const char&,
             const int&,
             const int&,
             const int&,
             const float&,
             const float*,
             const int&,
             const float*,
             const int&,
             const float&,
             float*,
             const int&);

  void zgemm(const char&,
             const char&,
             const int&,
             const int&,
             const int&,
             const std::complex<double>&,
             const std::complex<double>*,
             const int&,
             const std::complex<double>*,
             const int&,
             const std::complex<double>&,
             std::complex<double>*,
             const int&);

  void cgemm(const char&,
             const char&,
             const int&,
             const int&,
             const int&,
             const std::complex<float>&,
             const std::complex<float>*,
             const int&,
             const std::complex<float>*,
             const int&,
             const std::complex<float>&,
             std::complex<float>*,
             const int&);

  void dgemv(const char& trans,
             const int& nr,
             const int& nc,
             const double& alpha,
             const double* matrix_in,
             const int& lda,
             const double* bv,
             const int& incx,
             const double& beta,
             double* cv,
             const int& incy);

  void sgemv(const char& trans,
             const int& nr,
             const int& nc,
             const float& alpha,
             const float* matrix_in,
             const int& lda,
             const float* bv,
             const int& incx,
             const float& beta,
             float* cv,
             const int& incy);

  void zgemv(const char& trans,
             const int& nr,
             const int& nc,
             const std::complex<double>& alpha,
             const std::complex<double>* matrix_in,
             const int& lda,
             const std::complex<double>* bv,
             const int& incx,
             const std::complex<double>& beta,
             std::complex<double>* cv,
             const int& incy);

  void cgemv(const char& trans,
             const int& nr,
             const int& nc,
             const std::complex<float>& alpha,
             const std::complex<float>* matrix_in,
             const int& lda,
             const std::complex<float>* bv,
             const int& incx,
             const std::complex<float>& beta,
             std::complex<float>* cv,
             const int& incy);

  void dsyrk(const char&,
             const char&,
             const int&,
             const int&,
             const double&,
             const double*,
             const int&,
             const double&,
             double*,
             const int&);

  void dgetrf(const int& n, const int& m, double* a, const int& n0, int* piv, int& st);

  void sgetrf(const int& n, const int& m, float* a, const int& n0, int* piv, int& st);

  void zgetrf(const int& n, const int& m, std::complex<double>* a, const int& n0, int* piv, int& st);

  void cgetrf(const int& n, const int& m, std::complex<float>* a, const int& n0, int* piv, int& st);

  void dgetri(const int& n, double* a, const int& n0, int const* piv, double* work, const int&, int& st);

  void sgetri(const int& n, float* a, const int& n0, int const* piv, float* work, const int&, int& st);

  void zgetri(const int& n,
              std::complex<double>* a,
              const int& n0,
              int const* piv,
              std::complex<double>* work,
              const int&,
              int& st);

  void cgetri(const int& n,
              std::complex<float>* a,
              const int& n0,
              int const* piv,
              std::complex<float>* work,
              const int&,
              int& st);

  void dgesvd(const char& LEFT_MODE,
              const char& RIGHT_MODE,
              const int& M,
              const int& N,
              double* A,
              const int& LDA,
              double* S,
              double* U,
              const int& LDU,
              double* VT,
              const int& RIGHT_LEAD_DIM,
              double* work,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void sgesvd(const char& LEFT_MODE,
              const char& RIGHT_MODE,
              const int& M,
              const int& N,
              float* A,
              const int& LDA,
              float* S,
              float* U,
              const int& LDU,
              float* VT,
              const int& RIGHT_LEAD_DIM,
              float* work,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void zgesvd(const char& LEFT_MODE,
              const char& RIGHT_MODE,
              const int& M,
              const int& N,
              std::complex<double>* A,
              const int& LDA,
              double* S,
              std::complex<double>* U,
              const int& LDU,
              std::complex<double>* VT,
              const int& RIGHT_LEAD_DIM,
              std::complex<double>* work,
              const int& WORK_SIZE,
              double* REAL_SCRATCH,
              int& SVD_STATUS);

  void cgesvd(const char& LEFT_MODE,
              const char& RIGHT_MODE,
              const int& M,
              const int& N,
              std::complex<float>* A,
              const int& LDA,
              float* S,
              std::complex<float>* U,
              const int& LDU,
              std::complex<float>* VT,
              const int& RIGHT_LEAD_DIM,
              std::complex<float>* work,
              const int& WORK_SIZE,
              float* REAL_SCRATCH,
              int& SVD_STATUS);

  void dgeev(char* LEFT_EIGVEC_FLAG,
             char* RIGHT_EIGVEC_FLAG,
             int* N,
             double* A,
             int* LDA,
             double* EIG_NUMER_REAL,
             double* EIG_NUMER_IMAG,
             double* VL,
             int* LEFT_EIGVEC_LD,
             double* VR,
             int* RIGHT_EIGVEC_LD,
             double* SCRATCH,
             int* WORK_SIZE,
             int* SVD_STATUS);

  void sgeev(char* LEFT_EIGVEC_FLAG,
             char* RIGHT_EIGVEC_FLAG,
             int* N,
             float* A,
             int* LDA,
             float* EIG_NUMER_REAL,
             float* EIG_NUMER_IMAG,
             float* VL,
             int* LEFT_EIGVEC_LD,
             float* VR,
             int* RIGHT_EIGVEC_LD,
             float* SCRATCH,
             int* WORK_SIZE,
             int* SVD_STATUS);

  void zgeev(char* LEFT_EIGVEC_FLAG,
             char* RIGHT_EIGVEC_FLAG,
             int* N,
             std::complex<double>* A,
             int* LDA,
             std::complex<double>* EIG_NUMER_CPLX,
             std::complex<double>* VL,
             int* LEFT_EIGVEC_LD,
             std::complex<double>* VR,
             int* RIGHT_EIGVEC_LD,
             std::complex<double>* SCRATCH,
             int* WORK_SIZE,
             double* REAL_SCRATCH,
             int* SVD_STATUS);

  void cgeev(char* LEFT_EIGVEC_FLAG,
             char* RIGHT_EIGVEC_FLAG,
             int* N,
             std::complex<float>* A,
             int* LDA,
             std::complex<float>* EIG_NUMER_CPLX,
             std::complex<float>* VL,
             int* LEFT_EIGVEC_LD,
             std::complex<float>* VR,
             int* RIGHT_EIGVEC_LD,
             std::complex<float>* SCRATCH,
             int* WORK_SIZE,
             float* REAL_SCRATCH,
             int* SVD_STATUS);

  void dggev(char* LEFT_EIGVEC_FLAG,
             char* RIGHT_EIGVEC_FLAG,
             int* N,
             double* A,
             int* LDA,
             double* B,
             int* LDB,
             double* EIG_NUMER_REAL,
             double* EIG_NUMER_IMAG,
             double* EIG_DENOM,
             double* VL,
             int* LEFT_EIGVEC_LD,
             double* VR,
             int* RIGHT_EIGVEC_LD,
             double* SCRATCH,
             int* WORK_SIZE,
             int* SVD_STATUS);

  void sggev(char* LEFT_EIGVEC_FLAG,
             char* RIGHT_EIGVEC_FLAG,
             int* N,
             float* A,
             int* LDA,
             float* B,
             int* LDB,
             float* EIG_NUMER_REAL,
             float* EIG_NUMER_IMAG,
             float* EIG_DENOM,
             float* VL,
             int* LEFT_EIGVEC_LD,
             float* VR,
             int* RIGHT_EIGVEC_LD,
             float* SCRATCH,
             int* WORK_SIZE,
             int* SVD_STATUS);

  void ssyevr(char& VECTOR_MODE,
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
              int* INT_SCRATCH,
              int& INT_SCRATCH_SIZE,
              int& SVD_STATUS);

  void cheevr(char& VECTOR_MODE,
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

  void dsyevr(char& VECTOR_MODE,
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
              int* INT_SCRATCH,
              int& INT_SCRATCH_SIZE,
              int& SVD_STATUS);

  void cheev(char& VECTOR_MODE,
             char& TRIANGLE_PART,
             int& N,
             std::complex<float>* A,
             int& LDA,
             float* W,
             std::complex<float>* SCRATCH,
             int& WORK_SIZE,
             float* REAL_SCRATCH,
             int& SVD_STATUS);

  void zheev(char& VECTOR_MODE,
             char& TRIANGLE_PART,
             int& N,
             std::complex<double>* A,
             int& LDA,
             double* W,
             std::complex<double>* SCRATCH,
             int& WORK_SIZE,
             double* REAL_SCRATCH,
             int& SVD_STATUS);

  void zheevr(char& VECTOR_MODE,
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

  void zhegvx(int&,
              char& VECTOR_MODE,
              char& EIG_RANGE,
              char& TRIANGLE_PART,
              int& N,
              std::complex<double>* A,
              int& LDA,
              std::complex<double>* B,
              int& LDB,
              double& VL,
              double& VU,
              int& IL,
              int& IU,
              double& EIG_TOLERANCE,
              int& M,
              double* W,
              std::complex<double>* Z,
              int& LDZ,
              std::complex<double>* SCRATCH,
              int& WORK_SIZE,
              double* REAL_SCRATCH,
              int* INT_SCRATCH,
              int* FAILED_EIGVEC_IDX,
              int& SVD_STATUS);

  void zgeqrf(const int& M,
              const int& N,
              std::complex<double>* A,
              const int& LDA,
              std::complex<double>* TAU,
              std::complex<double>* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void cgeqrf(const int& M,
              const int& N,
              std::complex<float>* A,
              const int& LDA,
              std::complex<float>* TAU,
              std::complex<float>* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void dgeqrf(const int& M,
              const int& N,
              double* A,
              const int& LDA,
              double* TAU,
              double* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void sgeqrf(const int& M,
              const int& N,
              float* A,
              const int& LDA,
              float* TAU,
              float* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);


  void zungqr(const int& M,
              const int& N,
              const int& K,
              std::complex<double>* A,
              const int& LDA,
              std::complex<double>* TAU,
              std::complex<double>* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void cungqr(const int& M,
              const int& N,
              const int& K,
              std::complex<float>* A,
              const int& LDA,
              std::complex<float>* TAU,
              std::complex<float>* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void dorgqr(const int& M,
              const int& N,
              const int& K,
              double* A,
              const int& LDA,
              double* TAU,
              double* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void sorgqr(const int& M,
              const int& N,
              const int& K,
              float* A,
              const int& LDA,
              float* TAU,
              float* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void zgelqf(const int& M,
              const int& N,
              std::complex<double>* A,
              const int& LDA,
              std::complex<double>* TAU,
              std::complex<double>* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void cgelqf(const int& M,
              const int& N,
              std::complex<float>* A,
              const int& LDA,
              std::complex<float>* TAU,
              std::complex<float>* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void dgelqf(const int& M,
              const int& N,
              double* A,
              const int& LDA,
              double* TAU,
              double* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void sgelqf(const int& M,
              const int& N,
              float* A,
              const int& LDA,
              float* TAU,
              float* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);


  void zunglq(const int& M,
              const int& N,
              const int& K,
              std::complex<double>* A,
              const int& LDA,
              std::complex<double>* TAU,
              std::complex<double>* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void cunglq(const int& M,
              const int& N,
              const int& K,
              std::complex<float>* A,
              const int& LDA,
              std::complex<float>* TAU,
              std::complex<float>* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void dorglq(const int& M,
              const int& N,
              const int& K,
              double* A,
              const int& LDA,
              double* TAU,
              double* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);

  void sorglq(const int& M,
              const int& N,
              const int& K,
              float* A,
              const int& LDA,
              float* TAU,
              float* SCRATCH,
              const int& WORK_SIZE,
              int& SVD_STATUS);


  void dger(const int* m,
            const int* n,
            const double* alpha,
            const double* x,
            const int* incx,
            const double* y,
            const int* incy,
            double* a,
            const int* lda);

  void sger(const int* m,
            const int* n,
            const float* alpha,
            const float* x,
            const int* incx,
            const float* y,
            const int* incy,
            float* a,
            const int* lda);

  void zgeru(const int* m,
             const int* n,
             const std::complex<double>* alpha,
             const std::complex<double>* x,
             const int* incx,
             const std::complex<double>* y,
             const int* incy,
             std::complex<double>* a,
             const int* lda);

  void cgeru(const int* m,
             const int* n,
             const std::complex<float>* alpha,
             const std::complex<float>* x,
             const int* incx,
             const std::complex<float>* y,
             const int* incy,
             std::complex<float>* a,
             const int* lda);

  void dormqr(const char* APPLY_SIDE,
              const char* CHAR_TRANSPOSE,
              const int* M,
              const int* N,
              const int* K,
              const double* A,
              const int* LDA,
              const double* TAU,
              double* C,
              const int* LDC,
              double* SCRATCH,
              int* WORK_SIZE,
              int* SVD_STATUS);

  void dgghrd(const char* LEFT_TRANSFORM_MODE,
              const char* RIGHT_TRANSFORM_MODE,
              const int* N,
              const int* ILO,
              const int* IHI,
              double* A,
              const int* LDA,
              double* B,
              const int* LDB,
              double* Q,
              const int* LDQ,
              double* Z,
              const int* LDZ,
              int* SVD_STATUS);

  void dhgeqz(const char* JOB,
              const char* LEFT_TRANSFORM_MODE,
              const char* RIGHT_TRANSFORM_MODE,
              const int* N,
              const int* ILO,
              const int* IHI,
              double* H,
              const int* LDH,
              double* T,
              const int* LDT,
              double* EIG_NUMER_REAL,
              double* EIG_NUMER_IMAG,
              double* EIG_DENOM,
              double* Q,
              const int* LDQ,
              double* Z,
              const int* LDZ,
              double* SCRATCH,
              int* WORK_SIZE,
              int* SVD_STATUS);

  void dtgexc(const bool* UPDATE_LEFT_FLAG,
              const bool* UPDATE_RIGHT_FLAG,
              const int* N,
              double* A,
              const int* LDA,
              double* B,
              const int* LDB,
              double* Q,
              const int* LDQ,
              double* Z,
              const int* LDZ,
              int* SRC_BLOCK_POS,
              int* DST_BLOCK_POS,
              double* SCRATCH,
              int* WORK_SIZE,
              int* SVD_STATUS);

  void dtgevc(const char* APPLY_SIDE,
              const char* EIGVEC_SELECT_MODE,
              const bool* EIGVEC_MASK,
              const int* N,
              double* S,
              const int* LDS,
              double* P,
              const int* LDP,
              double* VL,
              const int* LEFT_EIGVEC_LD,
              double* VR,
              const int* RIGHT_EIGVEC_LD,
              const int* MM,
              int* M,
              double* SCRATCH,
              int* SVD_STATUS);

  void spotrf(const char& TRIANGLE_PART, const int& N, float* A, const int& LDA, int& SVD_STATUS);
  void dpotrf(const char& TRIANGLE_PART, const int& N, double* A, const int& LDA, int& SVD_STATUS);
  void cpotrf(const char& TRIANGLE_PART, const int& N, std::complex<float>* A, const int& LDA, int& SVD_STATUS);
  void zpotrf(const char& TRIANGLE_PART, const int& N, std::complex<double>* A, const int& LDA, int& SVD_STATUS);
}
#endif
