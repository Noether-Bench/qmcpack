
#ifndef EXPRTREE_CREATELEAF_H
#define EXPRTREE_CREATELEAF_H

namespace simlib
{

#ifdef EXPRTREE_USER_HANDLE

template<class T>
class ExprHandle;

#else

template<class T>
class ExprHandle
{
public:

  using ExprHandle_t = T;


  ExprHandle(const T& expr) : node_m(expr) {}


  const ExprHandle_t& expression() const { return node_m; }

private:

  T node_m;
};

#endif



template<class T>
struct TermFactory
{
  using Term_t = ConstantLeaf<T>;

  inline static Term_t to_leaf(const T& a) { return ConstantLeaf<T>(a); }
};

#ifndef EXPRTREE_USER_HANDLE


template<class T>
struct TermFactory<ExprHandle<T>>
{
  using Term_t = typename ExprHandle<T>::ExprHandle_t;

  inline static const Term_t& to_leaf(const ExprHandle<T>& a) { return a.expression(); }
};

#endif


template<class T>
struct HandleFactory
{
  using ExprHandle_t = ExprHandle<T>;
  inline static ExprHandle_t to_leaf(const T& a) { return ExprHandle_t(a); }
};

}

#endif

