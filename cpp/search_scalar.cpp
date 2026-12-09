// Scalar instantiations of the search: baseline flags only (-O3 -march=x86-64-v2, no AVX). check_isa.sh
// disassembles this object and fails on any ymm/zmm register.
#include "kernels_scalar.h"
#include "search_common.h"

#define HNSW_NS hnsw_scalar
#define HNSW_WITH_NAIVE  // the first two rungs of the ladder exist only here
#include "search_impl.h"

namespace hnsw {
QueryFn scalar_query_fn(int rung, bool i8) { return hnsw_scalar::lookup(rung, i8); }
}  // namespace hnsw
