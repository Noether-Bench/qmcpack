#ifndef BOUNDEDMATRIX_H
#define BOUNDEDMATRIX_H

#include <vector>
#include <sstream>
#include <exception>

#include "CoreContainers/CoreMatrix.h"

namespace simlib
{
template<class T, typename MEMPOOL = std::allocator<T>>
class BoundedMatrix
{
public:
  BoundedMatrix(size_t m, size_t n, size_t max_rows, size_t max_cols, T val = T())
      : m_(m), n_(n), max_rows_(max_rows), max_cols_(max_cols), max_elems_(max_cols * max_rows), storage_(max_cols * max_rows, val)
  {
    if (max_cols <= 0 || n > max_cols || max_rows <= 0 || m > max_rows)
      throw std::runtime_error("Cannot construct BoundedMatrix with an invalid size");
  }

  BoundedMatrix(const BoundedMatrix& csm)
      : m_(csm.m_), n_(csm.n_), max_rows_(csm.max_rows_), max_cols_(csm.max_cols_), max_elems_(csm.max_elems_), storage_(csm.max_elems_)
  {
    storage_.assign(csm.begin(), csm.end());
  }

  BoundedMatrix& operator=(const BoundedMatrix& rhs)
  {
    if (this->storage_.capacity() < rhs.size())
      throw std::runtime_error("BoundedMatrix cannot take assignment of larger than max size");
    if (&rhs != this)
    {
      if (rhs.max_cols_ == max_cols_)
        storage_.assign(rhs.storage_.begin(), rhs.storage_.end());
      else
        throw std::runtime_error("ConstnatSizedMatrix assignment for mismatched max_cols not yet supported.");
    }
    return *this;
  }

  template<template<typename, class> class RHS,
           typename TP,
           class MEMPOLICYP,
           typename = IsHostAccessible<MEMPOOL>,
           typename = IsHostAccessible<MEMPOLICYP>>
  BoundedMatrix<T, MEMPOOL>& operator=(const RHS<TP, MEMPOLICYP>& rhs)
  {
    if (this->storage_.capacity() < rhs.size())
      throw std::runtime_error("BoundedMatrix cannot be assigned a matrix larger than itself.");
    storage_.assign(rhs.begin(), rhs.end());
    return *this;
  }

  template<class TP, class MEMPOLICYP, typename = IsHostAccessible<MEMPOOL>, typename = IsHostAccessible<MEMPOLICYP>>
  BoundedMatrix<T, MEMPOOL>& operator=(const Table2D<TP, MEMPOLICYP>& rhs)
  {
    if (this->storage_.capacity() < rhs.size())
    {
      std::basic_ostringstream<char> error;
      error << "BoundedMatrix cannot take assignment of larger than max size (" << max_cols_ << " by " << max_rows_
            << ") \n";
      throw std::runtime_error(error.str());
    }
    if (this->max_cols_ < rhs.cols())
    {
      std::basic_ostringstream<char> error;
      error << "BoundedMatrix cannot be assigned a matrix dimension larger than max_cols (" << max_cols_ << ")\n";
      throw std::runtime_error(error.str());
    }
    n_ = rhs.cols();
    m_ = rhs.rows();
    for (size_t row = 0; row < rhs.rows(); ++row)
      std::copy(rhs[row], rhs[row] + n_, (*this)[row]);
    return *this;
  }

  void resize(size_t m, size_t n)
  {
    if (n * m > capacity())
    {
      std::ostringstream error;
      error << "You cannot resize a constant size matrix beyond its initial max dimensions ( " << m << "," << n << " > "
            << max_rows_ << "," << max_cols_ << " )\n";
      throw std::domain_error(error.str());
    }

    if (n > max_cols_)
    {
      max_cols_ = n;
      max_rows_ = capacity() / max_cols_;
    }

    if (m > max_rows_)
    {
      max_rows_ = m;
      max_cols_ = capacity() / max_rows_;
    }

    n_ = n;
    m_ = m;
  }

  template<class RHS, typename allocator = MEMPOOL, typename = IsHostAccessible<allocator>>
  void copy(const RHS& rhs)
  {
    if (this->storage_.capacity() < rhs.size())
      throw std::runtime_error("Constant size vector cannot fit matrix to be copied.");
    storage_.assign(rhs.begin(), rhs.end());
  }

  void copy(const BoundedMatrix& rhs)
  {
    if (this->storage_.capacity() < rhs.size())
      throw std::runtime_error("Constant size vector cannot fit matrix to be copied.");
    if (&rhs == this)
      throw std::runtime_error("BoundedMatrix.copy(BoundedMatrix& rhs) &rhs == this");
    storage_.assign(rhs.storage_.begin(), rhs.storage_.end());
  }

  const T* operator[](size_t i) const { return storage_.data() + i * max_cols_; }

  T* operator[](size_t i) { return storage_.data() + i * max_cols_; }

  template<typename Allocator = MEMPOOL, typename = IsHostAccessible<Allocator>>
  T& operator()(size_t i)
  {
    if (n_ <= i)
      throw std::runtime_error("BoundedMatrix doesn't support access to second row values through operator()");
    return storage_[i];
  }

  template<typename Allocator = MEMPOOL, typename = IsHostAccessible<Allocator>>
  T operator()(size_t i) const
  {
    if (n_ <= i)
      throw std::runtime_error("BoundedMatrix doesn't support access to second row values through operator()");
    return storage_[i];
  }

  template<typename Allocator = MEMPOOL, typename = IsHostAccessible<Allocator>>
  T& operator()(size_t i, size_t j)
  {
    return storage_[i * max_cols_ + j];
  }

  template<typename Allocator = MEMPOOL, typename = IsHostAccessible<Allocator>>
  const T& operator()(size_t i, size_t j) const
  {
    return storage_[i * max_cols_ + j];
  }

  T* data() { return storage_.data(); }

  const T* data() const { return storage_.data(); }

  size_t capacity() { return max_elems_; }

  size_t column_limit() { return max_cols_; }

  size_t size() const { return n_ * m_; }

  size_t cols() const { return n_; }

  size_t rows() const { return m_; }

  auto begin() { return storage_.begin(); }
  auto end() { return storage_.end(); }
  auto begin() const { return storage_.begin(); }
  auto end() const { return storage_.end(); }

private:
  size_t m_;
  size_t n_;
  size_t max_rows_;
  size_t max_cols_;
  size_t max_elems_;
  std::vector<T, MEMPOOL> storage_;
};

extern template class BoundedMatrix<float>;
extern template class BoundedMatrix<double>;

}


#endif
