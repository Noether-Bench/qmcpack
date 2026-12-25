
#include "config.h"


#include <cstdlib>



void init_simd_data()
{
}




const float basis_mat_f[16] = 
  { -1.0/6.0,  3.0/6.0, -3.0/6.0, 1.0/6.0,
     3.0/6.0, -6.0/6.0,  0.0/6.0, 4.0/6.0,
    -3.0/6.0,  3.0/6.0,  3.0/6.0, 1.0/6.0,
     1.0/6.0,  0.0/6.0,  0.0/6.0, 0.0/6.0 };
const float* restrict Af = basis_mat_f;

const float basis_deriv1_f[16] =
  {  0.0, -0.5,  1.0, -0.5,
     0.0,  1.5, -2.0,  0.0,
     0.0, -1.5,  1.0,  0.5,
     0.0,  0.5,  0.0,  0.0 };
const float* restrict dAf = basis_deriv1_f;

const float basis_deriv2_f[16] = 
  {  0.0, 0.0, -1.0,  1.0,
     0.0, 0.0,  3.0, -2.0,
     0.0, 0.0, -3.0,  1.0,
     0.0, 0.0,  1.0,  0.0 };
const float* restrict basis_deriv2_ptr_f = basis_deriv2_f;

const float basis_deriv3_f[16] =
  {  0.0, 0.0,  0.0, -1.0,
     0.0, 0.0,  0.0,  3.0,
     0.0, 0.0,  0.0, -3.0,
     0.0, 0.0,  0.0,  1.0};
const float* restrict basis_deriv3_ptr_f = basis_deriv3_f;

const double basis_mat_d[16] = 
  { -1.0/6.0,  3.0/6.0, -3.0/6.0, 1.0/6.0,
     3.0/6.0, -6.0/6.0,  0.0/6.0, 4.0/6.0,
    -3.0/6.0,  3.0/6.0,  3.0/6.0, 1.0/6.0,
     1.0/6.0,  0.0/6.0,  0.0/6.0, 0.0/6.0 };
const double* restrict Ad = basis_mat_d;

const double basis_deriv1_d[16] =
  {  0.0, -0.5,  1.0, -0.5,
     0.0,  1.5, -2.0,  0.0,
     0.0, -1.5,  1.0,  0.5,
     0.0,  0.5,  0.0,  0.0 };
const double* restrict dAd = basis_deriv1_d;

const double basis_deriv2_d[16] = 
  {  0.0, 0.0, -1.0,  1.0,
     0.0, 0.0,  3.0, -2.0,
     0.0, 0.0, -3.0,  1.0,
     0.0, 0.0,  1.0,  0.0 };
const double* restrict basis_deriv2_ptr_d = basis_deriv2_d;

const double basis_deriv3_d[16] =
  {  0.0, 0.0,  0.0, -1.0,
     0.0, 0.0,  0.0,  3.0,
     0.0, 0.0,  0.0, -3.0,
     0.0, 0.0,  0.0,  1.0};
const double* restrict basis_deriv3_ptr_d = basis_deriv3_d;
