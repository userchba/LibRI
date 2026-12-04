#pragma once

#include "Exx.h"
#include "Loop3_2D.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <memory>
#include <optional>
#include <typeinfo>

#define RI_HAS_EXX_ATOM_PAIRS 1

namespace RI {

enum class ExxAtomPairMode { Cyclic, Basis, Connectivity };

namespace exx_pair_detail {
using Exchange = Exx<int,int,3,double>;
using Grid = Pair2D_Grid;
using Sizes = Pair2D::Sizes;
using Field = Grid::Map;
using Native = decltype(Exchange::Hs);

inline void require_all(MPI_Comm comm, bool valid, const char* message) {
    int flag = valid;
    MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_MIN, comm);
    if (!flag) throw std::invalid_argument(message);
}

inline void require_unrestricted(const Exchange& exx) {
    require_all(exx.mpi_comm, exx.lri.filter_atom &&
                typeid(*exx.lri.filter_atom) == typeid(Filter_Atom<int,Exchange::TAC>),
                "Atom-pair EXX requires unrestricted real-space output sectors");
}

inline std::vector<int> offsets(MPI_Comm comm, const std::vector<int>& counts) {
    std::vector<int> result(counts.size() + 1);
    bool valid = true;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        if (counts[i] > INT_MAX - result[i]) { valid = false; break; }
        result[i + 1] = result[i] + counts[i];
    }
    require_all(comm, valid, "Too many EXX atom-pair replica keys in one MPI exchange");
    return result;
}

// A legacy data_pool field is already folded, summed and screened. Several
// ranks can hold the same complete tile. Exchange sparse keys first and elect
// one sender per pair (prefer its destination), then route only that copy.
inline Field unique_field(const Grid& grid, const Native& replicas) {
    Field local;
    bool valid = true;
    const auto& atoms = grid.atoms();
    for (const auto& row : replicas) for (const auto& block : row.second) {
        const auto& key = block.first;
        if (key.second != Exchange::TC{} ||
            !std::binary_search(atoms.begin(),atoms.end(),row.first) ||
            !std::binary_search(atoms.begin(),atoms.end(),key.first)) {
            valid = false;
        } else {
            local.emplace(Grid::Key{row.first,key.first},block.second);
        }
    }
    require_all(grid.comm(), valid && local.size() <= INT_MAX, "Invalid folded EXX atom-pair keys");
    if (grid.size() == 1) return local;

    std::vector<int> send_count(grid.size()), recv_count(grid.size());
    for (const auto& item : local) ++send_count[grid.owner(item.first.first,item.first.second)];
    MPI_Alltoall(send_count.data(),1,MPI_INT,recv_count.data(),1,MPI_INT,grid.comm());
    const auto send_off = offsets(grid.comm(),send_count), recv_off = offsets(grid.comm(),recv_count);
    auto cursor = send_off;
    std::vector<std::uint64_t> send_keys(send_off.back()), recv_keys(recv_off.back());
    std::vector<Field::const_iterator> entries(local.size());
    for (auto it = local.begin(); it != local.end(); ++it) {
        const auto [i,j] = it->first;
        const int slot = cursor[grid.owner(i,j)]++;
        send_keys[slot] = (std::uint64_t(std::uint32_t(i)) << 32) | std::uint32_t(j);
        entries[slot] = it;
    }
    MPI_Alltoallv(send_keys.data(),send_count.data(),send_off.data(),MPI_UINT64_T,
                  recv_keys.data(),recv_count.data(),recv_off.data(),MPI_UINT64_T,grid.comm());
    std::map<std::uint64_t,int> chosen;
    for (int slot = recv_off[grid.rank()]; slot < recv_off[grid.rank()+1]; ++slot)
        chosen.emplace(recv_keys[slot],slot);
    for (int slot = 0; slot < recv_off.back(); ++slot) chosen.emplace(recv_keys[slot],slot);
    std::vector<unsigned char> request(recv_keys.size()), send_tile(entries.size());
    for (const auto& item : chosen) request[item.second] = 1;
    MPI_Alltoallv(request.data(),recv_count.data(),recv_off.data(),MPI_UNSIGNED_CHAR,
                  send_tile.data(),send_count.data(),send_off.data(),MPI_UNSIGNED_CHAR,grid.comm());
    Field sources;
    for (std::size_t slot = 0; slot < entries.size(); ++slot)
        if (send_tile[slot]) sources.insert(*entries[slot]);
    return grid.redistribute(sources);
}

inline const Native& field(const Exchange& exx, Label::ab label) {
    const auto& pool = exx.lri.data_pool;
    const auto it = pool.find(exx.lri.data_ab_name.at(label));
    require_all(exx.mpi_comm, it != pool.end(), "Missing EXX field for the 2D atom-pair contraction");
    return it->second.Ds_ab;
}

class Hamiltonian {
public:
    Hamiltonian(const Exchange& exx, ExxAtomPairMode mode, const Sizes& ao, const Sizes& aux) {
        require_all(exx.mpi_comm, exx.period == Exchange::TC{1,1,1},
                    "Atom-pair EXX requires a real Gamma-point grid with period {1,1,1}");
        require_unrestricted(exx);
        const auto atoms = Global_Func::map_key_to_vec(exx.atoms_pos);
        const auto select_grid = [&](const std::vector<std::size_t>& weights) {
            return std::make_unique<Grid>(exx.mpi_comm, atoms, weights);
        };
        grid = select_grid({});
        Pair2D::detail::check_basis(*grid, ao, aux);
        const auto compound = Loop3::detail::compound(aux,ao);
        if (mode == ExxAtomPairMode::Basis)
            grid = select_grid(pair2d_basis_weights(atoms,compound,ao));
        coefficients = unique_field(*grid,field(exx,Label::ab::a));
        if (mode == ExxAtomPairMode::Connectivity) {
            // Plan with the full accepted density even if this call is a delta update.
            const auto& full = field_by_density_name(exx);
            auto density = unique_field(*grid,full);
            auto weighted = select_grid(pair2d_connectivity_weights(*grid,coefficients,false,density,false,
                                                                     compound,ao,ao));
            coefficients = weighted->redistribute(coefficients);
            if (!exx.flag_finish.Ds_delta) first_density = weighted->redistribute(density);
            grid = std::move(weighted);
        }
        coulomb = unique_field(*grid,field(exx,Label::ab::a0b0));
        const Loop3::Dims dims{aux,ao,ao};
        bool gpu = false;
#ifdef __GPU_RI
        gpu = exx.lri.cal_mode == LRI_Cal_Mode::GPU;
#endif
        solver = std::make_unique<Loop3::Contractions>(*grid,dims,dims,0,gpu);
    }

    // Output owner shards are additive in exactly the same native H map as
    // the four legacy loop3 terms. Exx::cal_Hs computes the common energy.
    void add(Exchange& exx) {
        require_unrestricted(exx);
        Field density;
        if (first_density) {
            density = std::move(*first_density);
            first_density.reset();
        } else {
            density = unique_field(*grid,field(exx,Label::ab::a1b1));
        }
        for (auto label : {Label::ab_ab::a0b0_a1b1, Label::ab_ab::a0b0_a1b2,
                           Label::ab_ab::a0b0_a2b1, Label::ab_ab::a0b0_a2b2}) {
            auto term = solver->cal_loop3(label,coefficients,coefficients,coulomb,density);
            for (auto& entry : term)
                LRI_Cal_Aux::add_Ds(std::move(entry.second),exx.Hs[entry.first.first][{entry.first.second,{}}]);
        }
    }

private:
    static const Native& field_by_density_name(const Exchange& exx) {
        if (!exx.flag_finish.Ds_delta) return field(exx,Label::ab::a1b1);
        const auto& delta_name = exx.lri.data_ab_name.at(Label::ab::a1b1);
        const auto full = exx.lri.data_pool.find("Ds_" + delta_name.substr(std::string("Ds_delta_").size()));
        require_all(exx.mpi_comm, full != exx.lri.data_pool.end(), "Missing full EXX density for load balancing");
        return full->second.Ds_ab;
    }
    std::unique_ptr<Grid> grid;
    std::unique_ptr<Loop3::Contractions> solver;
    Field coefficients, coulomb;
    std::optional<Field> first_density;
};
} // namespace exx_pair_detail

// Opt in before cal_Hs on all ranks. The grid and its screened C,V shards are
// reused across SCF iterations. Existing density, force and stress setters
// retain their normal legacy storage and support spin-specific field names.
inline void use_exx_atom_pairs(Exx<int,int,3,double>& exx, ExxAtomPairMode mode,
                               Pair2D::Sizes ao, Pair2D::Sizes aux) {
    exx.set_Hs_contraction([mode,ao=std::move(ao),aux=std::move(aux)](const exx_pair_detail::Exchange& input) {
        int low = static_cast<int>(mode), high = low;
        MPI_Allreduce(MPI_IN_PLACE,&low,1,MPI_INT,MPI_MIN,input.mpi_comm);
        MPI_Allreduce(MPI_IN_PLACE,&high,1,MPI_INT,MPI_MAX,input.mpi_comm);
        if (low != high || low < static_cast<int>(ExxAtomPairMode::Cyclic) ||
            high > static_cast<int>(ExxAtomPairMode::Connectivity))
            throw std::invalid_argument("Inconsistent EXX atom-pair distribution");
        auto h = std::make_shared<exx_pair_detail::Hamiltonian>(input,mode,ao,aux);
        return [h](exx_pair_detail::Exchange& target) { h->add(target); };
    });
}
} // namespace RI
