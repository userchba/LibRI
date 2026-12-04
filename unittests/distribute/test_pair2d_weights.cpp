#include <RI/physics/Pair2D_Weights.h>
#include <iostream>
#include <stdexcept>

using Grid = RI::Pair2D_Grid;
using Weights = std::vector<std::size_t>;

Grid::Map owned_blocks(const Grid& grid, std::vector<Grid::Key> keys, bool transpose) {
    Grid::Map blocks;
    for (auto key : keys) {
        if (transpose) std::swap(key.first, key.second);
        if (grid.owner(key.first, key.second) == grid.rank())
            blocks.emplace(key, RI::Tensor<double>({1,1}));
    }
    return blocks;
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Operation>
void require_collective_rejection(const Grid& grid, Operation operation) {
    int rejected = 0;
    try { operation(); }
    catch (const std::invalid_argument&) { rejected = 1; }
    MPI_Allreduce(MPI_IN_PLACE, &rejected, 1, MPI_INT, MPI_SUM, grid.comm());
    require(rejected == grid.size(), "Ranks did not all reject invalid weight inputs");
}

void test(const Grid& grid) {
    const std::map<int,std::size_t> m{{-5,4}, {0,1}, {19,7}, {83,1}};
    const std::map<int,std::size_t> d{{-5,1}, {0,3}, {19,4}, {83,2}};
    const std::map<int,std::size_t> n{{-5,6}, {0,2}, {19,3}, {83,4}};
    require(RI::pair2d_basis_weights(grid.atoms(), m, n) == Weights{138,41,144,67},
            "Incorrect static basis weights");
    const Grid::Atoms order{83,-5,19,0};
    const Weights weights{67,138,144,41};
    Grid by_id(grid.comm(), order, weights);
    Grid as_given(grid.comm(), order, weights, Grid::AtomOrder::AsGiven);
    require(as_given.atoms() == order && by_id.atoms() == grid.atoms(),
            "Weighted ownership changed the requested panel traversal order");
    // Distinct weights give the same heavy-first assignment in both orders.
    for (int i : order) for (int j : order)
        require(as_given.owner(i,j) == by_id.owner(i,j), "Weights lost their physical atom IDs");
    require_collective_rejection(grid, [&] {
        Grid duplicate(grid.comm(), {83,-5,83,0}, Grid::AtomOrder::AsGiven);
    });
    for (bool ta : {false,true}) for (bool tb : {false,true}) {
        const auto a = owned_blocks(grid, {{0,19},{0,0},{-5,19},{19,0}}, ta);
        const auto b = owned_blocks(grid, {{19,-5},{19,19},{0,0}}, tb);
        // Inner atoms 0 and 19 supply 48 and 180 MACs respectively. Each
        // contribution is counted on its row and column atom. Atom 83 is idle.
        const auto weights = RI::pair2d_connectivity_weights(grid, a, ta, b, tb, m, d, n);
        require(weights == Weights{264,90,102,1}, "Incorrect connectivity weights");
        const auto empty = RI::pair2d_connectivity_weights(grid, a, ta, {}, tb, m, d, n);
        require(empty == Weights(4,1), "Incorrect weights for an empty product");
    }

    auto invalid = owned_blocks(grid, {{-5,0}}, false);
    if (!grid.rank()) invalid[{83,42}] = RI::Tensor<double>({1,1});
    require_collective_rejection(grid, [&] {
        RI::pair2d_connectivity_weights(grid, invalid, false, {}, false, m, d, n);
    });
    auto incomplete = m;
    if (!grid.rank()) incomplete.erase(-5);
    require_collective_rejection(grid, [&] {
        RI::pair2d_connectivity_weights(grid, {}, false, {}, false, incomplete, d, n);
    });
    if (grid.size() > 1) {
        require_collective_rejection(grid, [&] {
            RI::pair2d_connectivity_weights(grid, {}, grid.rank() == 1, {}, false, m, d, n);
        });
        auto inconsistent = n;
        if (grid.rank() == 1) ++inconsistent.at(19);
        require_collective_rejection(grid, [&] {
            RI::pair2d_connectivity_weights(grid, {}, false, {}, false, m, d, inconsistent);
        });
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    try {
        Grid grid(MPI_COMM_WORLD, {83,-5,19,0});
        test(grid);
        if (!grid.rank()) std::cout << "Pair2D weight models passed on " << grid.size() << " ranks\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}
