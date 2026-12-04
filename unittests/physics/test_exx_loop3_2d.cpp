#include <RI/physics/Exx_Loop3_2D.h>
#include <cmath>
#include <iostream>

using Exx = RI::Exx<int,int,3,double>;
using Native = decltype(Exx::Hs);
const RI::Pair2D::Sizes ao{{2,2},{5,3},{11,1}};
const RI::Pair2D::Sizes aux{{2,3},{5,2},{11,2}};

// The same folded key receives additive input pieces on multiple ranks.
Native input(char kind,int iteration,int rank,int size) {
    Native data;
    for (const auto& i : ao) for (const auto& j : ao) for (int image : {-1,0,1}) {
        if ((i.first + j.first + image + 1) % size != rank) continue;
        if (kind == 'V' && i.first == 5 && j.first == 11) continue;
        const auto m = kind == 'D' ? i.second : aux.at(i.first);
        const auto n = kind == 'V' ? aux.at(j.first) : j.second;
        const auto shape = kind == 'C' ? RI::Shape_Vector{m,i.second,n} : RI::Shape_Vector{m,n};
        RI::Tensor<double> t(shape);
        for (std::size_t x=0; x<t.data->size(); ++x) {
            const int value = (13*i.first+7*j.first+5*int(x)+image+3*kind)%31 - 15;
            t.ptr()[x] = .035 * value + iteration*.003 * ((x+i.first+j.first)%5);
        }
        // Vary native key presence with the electron density between calls.
        if (kind != 'D' || (i.first + 2*j.first + image + iteration)%8)
            data[i.first][{j.first,{image,0,0}}] = std::move(t);
    }
    return data;
}

void check(Exx& reference,Exx& candidate,const std::string& suffix) {
    reference.cal_Hs({"","",suffix});
    candidate.cal_Hs({"","",suffix});
    const auto expected = reference.post_2D.set_tensors_map2(reference.Hs);
    const auto actual = candidate.post_2D.set_tensors_map2(candidate.Hs);
    double error = std::abs(reference.energy-candidate.energy);
    for (const auto& i : ao) for (const auto& j : ao) {
        const Exx::TAC key{j.first,{}};
        const auto find = [&](const Native& data) -> const RI::Tensor<double>* {
            const auto row = data.find(i.first);
            if (row == data.end()) return nullptr;
            const auto block = row->second.find(key);
            return block == row->second.end() ? nullptr : &block->second;
        };
        const auto a = find(expected), b = find(actual);
        if (!a && !b) continue;
        if (!a || !b || a->shape.size() != b->shape.size() || !std::equal(a->shape.begin(),a->shape.end(),b->shape.begin())) throw std::runtime_error("Different EXX H block keys or shapes");
        for (std::size_t k=0;k<a->data->size();++k) {
            if (!std::isfinite(a->ptr()[k]) || !std::isfinite(b->ptr()[k])) throw std::runtime_error("Nonfinite EXX H");
            error = std::max(error, std::abs(a->ptr()[k]-b->ptr()[k]));
        }
    }
    MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_DOUBLE,MPI_MAX,reference.mpi_comm);
    if (!(error < 5e-11)) throw std::runtime_error("EXX Hamiltonian or energy mismatch: " + std::to_string(error));
}

void run(RI::ExxAtomPairMode mode,bool gpu) {
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    Exx reference, candidate;
    RI::use_exx_atom_pairs(candidate,mode,ao,aux);
#ifdef __GPU_RI
    if (gpu) candidate.lri.cal_mode = RI::LRI_Cal_Mode::GPU;
#else
    if (gpu) throw std::invalid_argument("Use a GPU build for --gpu");
#endif
    for (auto* exx : {&reference,&candidate}) {
        std::map<int,Exx::Tatom_pos> positions{{2,{0,0,0}},{5,{0.5,0,0}},{11,{0,0.5,0}}};
        std::array<Exx::Tatom_pos,3> lattice{{{1,0,0},{0,1,0},{0,0,1}}};
        exx->set_parallel(MPI_COMM_WORLD,positions,lattice,{1,1,1});
        exx->set_Cs(input('C',0,rank,ranks),.12);
        exx->set_Vs(input('V',0,rank,ranks),.05);
        exx->set_Ds(input('D',0,rank,ranks),.07,"spin");
    }
    check(reference,candidate,"spin");
    for (auto* exx : {&reference,&candidate}) exx->set_Ds_delta(input('D',1,rank,ranks),.04,"spin");
    check(reference,candidate,"spin");
    for (auto* exx : {&reference,&candidate}) {
        exx->free_Ds_delta("spin");
        exx->set_Cs(input('C',2,rank,ranks),.1);
        exx->set_Ds(input('D',2,rank,ranks),.07);
    }
    check(reference,candidate,"");
    if (mode == RI::ExxAtomPairMode::Basis && !gpu) {
        // Both algorithms keep the native field data used in derivative calls.
        for (auto* exx : {&reference,&candidate}) {
            std::array<Native,3> dc,dv;
            std::array<std::array<Native,3>,3> dcr,dvr;
            for (int p=0; p<3; ++p) {
                dc[p] = input('C',p+2,rank,ranks);
                dv[p] = input('V',p+1,rank,ranks);
                for (int q=0;q<3;++q) {
                    dcr[p][q] = input('C',p+q+2,rank,ranks);
                    dvr[p][q] = input('V',p+2*q+1,rank,ranks);
                }
            }
            exx->set_dCs(dc,.1); exx->set_dVs(dv,.05);
            exx->set_dCRs(dcr,.1); exx->set_dVRs(dvr,.05);
            exx->cal_force(); exx->cal_stress();
        }
        for (int p=0;p<3;++p) {
            for (const auto& atom : ao)
                if (!(std::abs(reference.force[p].at(atom.first)-candidate.force[p].at(atom.first)) < 5e-11))
                    throw std::runtime_error("EXX force mismatch");
            for (int q=0;q<3;++q)
                if (!(std::abs(reference.stress(p,q)-candidate.stress(p,q)) < 5e-11))
                    throw std::runtime_error("EXX stress mismatch");
        }
        // Copies prepare their own workspace following a geometry field change.
        Exx copied = candidate, other_reference = reference;
        for (auto* exx : {&copied,&other_reference}) exx->set_Vs(input('V',4,rank,ranks),.06);
        check(other_reference,copied,"");
        check(reference,candidate,"");
    }
    candidate.set_symmetry(true,{});
    bool rejected = false;
    try { candidate.cal_Hs(); } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("Symmetry-reduced EXX was accepted");
}

int main(int argc,char** argv) {
    int level;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_MULTIPLE,&level);
    try {
        if (level < MPI_THREAD_MULTIPLE) throw std::runtime_error("MPI_THREAD_MULTIPLE is required by LibComm");
        const bool gpu = argc>1 && std::string(argv[1])=="--gpu";
        for (auto mode : {RI::ExxAtomPairMode::Cyclic,RI::ExxAtomPairMode::Basis,RI::ExxAtomPairMode::Connectivity})
            run(mode,gpu);
        int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
        if (!rank) std::cout << "All three EXX atom-pair Hamiltonians, energies and delta updates passed\n";
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n'; MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
}
