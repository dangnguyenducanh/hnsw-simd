// AVX2 instantiations of the search, compiled with -mavx2 -mfma (see CMakeLists.txt). Nothing here may run
// unless cpu_features() says avx2 and fma are present: module.cpp checks before handing out these functions.
#include "kernels_avx2.h"
#include "search_common.h"

#define HNSW_NS hnsw_avx2
#include "search_impl.h"

namespace hnsw {
QueryFn avx2_query_fn(int rung, bool i8) { return hnsw_avx2::lookup(rung, i8); }
}  // namespace hnsw
