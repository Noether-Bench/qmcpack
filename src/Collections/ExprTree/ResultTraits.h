
#ifndef EXPR_RESULT_TRAITS_H
#define EXPR_RESULT_TRAITS_H

namespace simlib
{

template<class T, class Op>
struct UnaryResult
{
  using Elem_t = T;
};



template<class T1, class T2>
struct CommonArithType
{
  using Elem_t = T1;
};


template<>
struct CommonArithType<bool, bool>
{
  using Elem_t = bool;
};

template<>
struct CommonArithType<bool, char>
{
  using Elem_t = char;
};

template<>
struct CommonArithType<bool, short>
{
  using Elem_t = short;
};

template<>
struct CommonArithType<bool, int>
{
  using Elem_t = int;
};

template<>
struct CommonArithType<bool, long>
{
  using Elem_t = long;
};

template<>
struct CommonArithType<bool, float>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<bool, double>
{
  using Elem_t = double;
};


template<>
struct CommonArithType<char, bool>
{
  using Elem_t = char;
};

template<>
struct CommonArithType<char, char>
{
  using Elem_t = char;
};

template<>
struct CommonArithType<char, short>
{
  using Elem_t = short;
};

template<>
struct CommonArithType<char, int>
{
  using Elem_t = int;
};

template<>
struct CommonArithType<char, long>
{
  using Elem_t = long;
};

template<>
struct CommonArithType<char, float>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<char, double>
{
  using Elem_t = double;
};


template<>
struct CommonArithType<short, bool>
{
  using Elem_t = short;
};

template<>
struct CommonArithType<short, char>
{
  using Elem_t = short;
};

template<>
struct CommonArithType<short, short>
{
  using Elem_t = short;
};

template<>
struct CommonArithType<short, int>
{
  using Elem_t = int;
};

template<>
struct CommonArithType<short, long>
{
  using Elem_t = long;
};

template<>
struct CommonArithType<short, float>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<short, double>
{
  using Elem_t = double;
};


template<>
struct CommonArithType<int, bool>
{
  using Elem_t = int;
};

template<>
struct CommonArithType<int, char>
{
  using Elem_t = int;
};

template<>
struct CommonArithType<int, short>
{
  using Elem_t = int;
};

template<>
struct CommonArithType<int, int>
{
  using Elem_t = int;
};

template<>
struct CommonArithType<int, long>
{
  using Elem_t = long;
};

template<>
struct CommonArithType<int, float>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<int, double>
{
  using Elem_t = double;
};


template<>
struct CommonArithType<long, bool>
{
  using Elem_t = long;
};

template<>
struct CommonArithType<long, char>
{
  using Elem_t = long;
};

template<>
struct CommonArithType<long, short>
{
  using Elem_t = long;
};

template<>
struct CommonArithType<long, int>
{
  using Elem_t = long;
};

template<>
struct CommonArithType<long, long>
{
  using Elem_t = long;
};

template<>
struct CommonArithType<long, float>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<long, double>
{
  using Elem_t = double;
};


template<>
struct CommonArithType<float, bool>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<float, char>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<float, short>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<float, int>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<float, long>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<float, float>
{
  using Elem_t = float;
};

template<>
struct CommonArithType<float, double>
{
  using Elem_t = double;
};


template<>
struct CommonArithType<double, bool>
{
  using Elem_t = double;
};

template<>
struct CommonArithType<double, char>
{
  using Elem_t = double;
};

template<>
struct CommonArithType<double, short>
{
  using Elem_t = double;
};

template<>
struct CommonArithType<double, int>
{
  using Elem_t = double;
};

template<>
struct CommonArithType<double, long>
{
  using Elem_t = double;
};

template<>
struct CommonArithType<double, float>
{
  using Elem_t = double;
};

template<>
struct CommonArithType<double, double>
{
  using Elem_t = double;
};


template<class T1, class T2, class Op>
struct BinaryResult
{
  using Elem_t = typename CommonArithType<T1, T2>::Elem_t;
};



template<class T1, class T2, class T3, class Op>
struct TrinaryResult
{
  using Elem_t = typename BinaryResult<T2, T3, Op>::Elem_t;
};

}

#endif

