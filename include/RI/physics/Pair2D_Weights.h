#pragma once

#include "Pair2D_Grid.h"
#include <algorithm>
#include <climits>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace RI {
namespace pair2d_weight_detail {

// LPT accumulates size_t weights. Keep small integer costs in their original
// units and rescale very large totals before conversion. A unit floor lets the
// allocator spread even an entirely inactive set of atoms among the ranks.
inline std::vector<std::size_t> integer_weights(const std::vector<long double>& costs) {
    const long double total = std::accumulate(costs.begin(), costs.end(), 0.0L);
    const long double budget = std::numeric_limits<std::size_t>::max() / 4;
    const long double scale = total > budget ? budget / total : 1.0L;
    std::vector<std::size_t> weights;
    weights.reserve(costs.size());
    for (long double cost : costs)
        weights.push_back(static_cast<std::size_t>(std::max(1.0L, cost * scale)));
    return weights;
}

inline void global_sum(MPI_Comm comm, std::vector<long double>& values) {
    for (std::size_t pos = 0; pos < values.size();) {
        const int count = static_cast<int>(std::min<std::size_t>(INT_MAX, values.size() - pos));
        MPI_Allreduce(MPI_IN_PLACE, values.data() + pos, count, MPI_LONG_DOUBLE, MPI_SUM, comm);
        pos += count;
    }
}

template<class Visit>
void visit_keys(const Pair2D_Grid::Map& blocks, bool transpose, Visit visit) {
    for (const auto& block : blocks) {
        const auto& key = block.first;
        if (transpose) visit(key.second, key.first);
        else visit(key.first, key.second);
    }
}

// Every rank must interpret the same keys with the same dimensions and
// orientations. Check the small replicated metadata before any rank uses at().
inline void validate_connectivity_inputs(
    const Pair2D_Grid& grid, const Pair2D_Grid::Map& a, bool ta,
    const Pair2D_Grid::Map& b, bool tb, const std::map<int,std::size_t>& rows,
    const std::map<int,std::size_t>& inner, const std::map<int,std::size_t>& cols) {
    const auto& atoms = grid.atoms();
    bool invalid = false;
    std::vector<unsigned long long> signature{static_cast<unsigned>(ta) + 2u * tb};
    for (const auto* widths : {&rows, &inner, &cols}) {
        invalid = invalid || widths->size() != atoms.size();
        for (int atom : atoms) {
            const auto entry = widths->find(atom);
            const auto width = entry == widths->end() ? 0 : entry->second;
            invalid = invalid || !width;
            signature.push_back(width);
        }
    }
    auto reference = signature;
    for (std::size_t pos = 0; pos < reference.size();) {
        const int count = static_cast<int>(std::min<std::size_t>(INT_MAX, reference.size() - pos));
        MPI_Bcast(reference.data() + pos, count, MPI_UNSIGNED_LONG_LONG, 0, grid.comm());
        pos += count;
    }
    invalid = invalid || signature != reference;
    for (const auto* operand : {&a, &b}) {
        if (invalid) break;
        for (const auto& block : *operand) {
            const auto& key = block.first;
            if (!rows.count(key.first) || !rows.count(key.second) ||
                grid.owner(key.first, key.second) != grid.rank()) {
                invalid = true;
                break;
            }
        }
    }
    int failed = invalid;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, grid.comm());
    if (failed)
        throw std::invalid_argument("Pair2D weights require consistent widths, orientations and owned keys");
}

} // namespace pair2d_weight_detail

// With row and column basis widths m_i and n_i, the dense product's combined
// marginal weight is m_i sum_j n_j + n_i sum_j m_j. The common inner width
// cancels for partitioning. Widths may include same-center composite indices.
inline std::vector<std::size_t> pair2d_basis_weights(
    const std::vector<int>& atoms, const std::map<int,std::size_t>& rows,
    const std::map<int,std::size_t>& cols) {
    long double total_rows = 0.0L, total_cols = 0.0L;
    for (int atom : atoms) {
        total_rows += rows.at(atom);
        total_cols += cols.at(atom);
    }
    std::vector<long double> costs;
    costs.reserve(atoms.size());
    for (int atom : atoms)
        costs.push_back(rows.at(atom) * total_cols + cols.at(atom) * total_rows);
    return pair2d_weight_detail::integer_weights(costs);
}

// Sum row and column MAC marginals for op(A) op(B). Each surviving path
// (i,k,j) contributes m_i d_k n_j to both outer atoms. Summing neighboring
// widths at k first avoids materializing all paths. All ranks supply the same
// basis widths and their uniquely owned, screened blocks. Only keys are read.
// The result follows grid.atoms() order, independent of the current owners.
inline std::vector<std::size_t> pair2d_connectivity_weights(
    const Pair2D_Grid& grid, const Pair2D_Grid::Map& a, bool transpose_a,
    const Pair2D_Grid::Map& b, bool transpose_b, const std::map<int,std::size_t>& rows,
    const std::map<int,std::size_t>& inner, const std::map<int,std::size_t>& cols) {
    pair2d_weight_detail::validate_connectivity_inputs(grid, a, transpose_a, b, transpose_b, rows, inner, cols);
    const auto& atoms = grid.atoms();
    std::map<int,std::size_t> index;
    for (std::size_t i = 0; i < atoms.size(); ++i) index.emplace(atoms[i], i);

    // For each k collect the surviving left row widths and right column widths.
    const std::size_t count = atoms.size();
    std::vector<long double> neighbor_widths(2 * count);
    using pair2d_weight_detail::visit_keys;
    visit_keys(a, transpose_a, [&](int i, int k) {
        neighbor_widths[index.at(k)] += rows.at(i);
    });
    visit_keys(b, transpose_b, [&](int k, int j) {
        neighbor_widths[count + index.at(k)] += cols.at(j);
    });
    pair2d_weight_detail::global_sum(grid.comm(), neighbor_widths);

    std::vector<long double> costs(count);
    visit_keys(a, transpose_a, [&](int i, int k) {
        costs[index.at(i)] += neighbor_widths[count + index.at(k)] * inner.at(k) * rows.at(i);
    });
    visit_keys(b, transpose_b, [&](int k, int j) {
        costs[index.at(j)] += neighbor_widths[index.at(k)] * inner.at(k) * cols.at(j);
    });
    pair2d_weight_detail::global_sum(grid.comm(), costs);
    return pair2d_weight_detail::integer_weights(costs);
}

} // namespace RI
