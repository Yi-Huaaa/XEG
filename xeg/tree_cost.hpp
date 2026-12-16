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
  const double sum = a + b;
  if (sum > tree_cost_limit && a <= tree_cost_limit && b <= tree_cost_limit)
    return tree_cost_limit;
  return sum;
}
} // namespace xeg
