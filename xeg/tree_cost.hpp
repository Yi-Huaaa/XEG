#pragma once

#include <limits>

namespace xeg {
constexpr double tree_cost_limit = std::numeric_limits<double>::max();

// Tree costs are nonnegative. Infinity means a missing witness and must
// propagate even if another child has already brought the sum to the limit.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double add_tree_cost(double a, double b) {
  // Check the operands first. GCC 13 can optimize away a check for
  // overflow after the addition inside the bounded relaxation loop.
  if (!(a <= tree_cost_limit) || !(b <= tree_cost_limit)) return a + b;
  const double sum = a + b;
  return sum < tree_cost_limit ? sum : tree_cost_limit;
}
} // namespace xeg
