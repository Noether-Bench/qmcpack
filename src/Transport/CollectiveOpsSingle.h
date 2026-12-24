

#ifndef CORE_COLLECTIVE_OPS_SINGLE_H
#define CORE_COLLECTIVE_OPS_SINGLE_H



template<typename T>
inline void MpiContext::gatherToAll(T& sb, T& rb)
{ rb = sb; }

template<typename T>
inline void MpiContext::gatherToAll(const T* sb, T* rb, int count)
{
  for (int i = 0; i < count; ++i)
    rb[i] = sb[i];
}

template<typename T>
inline void MpiContext::reduce_across_ranks(T&)
{}

template<typename T>
inline void MpiContext::reduce(T&, int)
{}

template<typename T>
inline void MpiContext::reduce(const T* sb, T* rb, int n, int dest)
{
  if (d_this_rank == dest)
    std::copy_n(sb, n, rb);
}

template<typename T>
inline void MpiContext::reduceToRootInPlace(T* res, int n, int)
{}

template<typename T>
inline void MpiContext::broadcastFromRoot(T&, int)
{}

template<typename T>
inline void MpiContext::broadcastFromRoot(T*, int, int)
{}

template<typename T>
inline void MpiContext::collectToRoot(T& sb, T& rb, int dest)
{ rb = sb; }

template<typename T>
inline void MpiContext::distributeFromRoot(T& sb, T& rb, int dest)
{ rb = sb; }

template<typename T, typename IT>
inline void MpiContext::collectVarToRoot(T& sb, T& rb, IT&, IT&, int dest)
{ rb = sb; }

template<typename T, typename IT>
inline void MpiContext::distributeVarFromRoot(T& sb, T& rb, IT&, IT&, int emitter)
{ rb = sb; }

template<typename T, typename IT>
inline void MpiContext::collectVarToRoot(T* sb, T* rb, int n, IT& per_rank_sizes, IT& pair_displacements, int dest)
{
  for (int i = 0; i < n; ++i)
    rb[i] = sb[i];
}

template<typename T, typename MSG_DTYPE, typename IT>
inline void MpiContext::collectVarInPlace(T* buf, const MSG_DTYPE& elem_type, IT& per_rank_sizes, IT& pair_displacements, int dest)
{}


#endif
