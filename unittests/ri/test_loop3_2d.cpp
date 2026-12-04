#include <RI/physics/Loop3_2D.h>
#include <RI/ri/LRI.h>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sys/resource.h>
#include <numeric>
#include <cmath>

// Standalone MPI correctness/benchmark harness. Native inputs are initially
// sharded once across ranks. Each method runs in a separate MPI process group.
using namespace RI;
using namespace RI::Loop3;
using Native=std::map<int,std::map<std::pair<int,std::array<int,3>>,Tile>>;
int main(int argc,char** argv) {
    int provided;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_MULTIPLE,&provided);
    if (provided<MPI_THREAD_MULTIPLE) MPI_Abort(MPI_COMM_WORLD,3);
    try {
        if (argc<5) throw std::invalid_argument("METHOD ATOMS BASIS REPEATS [dump-prefix]");
        std::string method=argv[1];
        const bool gpu = method.size() >= 4 && method.compare(method.size()-4,4,"-gpu") == 0;
        if (gpu) method.resize(method.size()-4);
        if (method != "pair" && method != "block" && method != "basis" && method != "connectivity"
            && (method != "original" || gpu)) throw std::invalid_argument("unknown layout");
        int count=std::stoi(argv[2]),scale=std::stoi(argv[3]),repeat=std::stoi(argv[4]);
        int rank,nproc; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&nproc);
        Atoms atoms(count); std::iota(atoms.begin(),atoms.end(),0);
        Grid grid(MPI_COMM_WORLD,atoms);
        std::unique_ptr<Grid> weighted_grid;
        Dims l,r;
        std::map<int,std::array<double,3>> positions;
        for (int i:atoms) {
            positions[i]={double(i),0.,0.};
            for (int k=0;k<3;++k) {
                l[k][i]=scale+((i+k)%3);
                r[k][i]=scale+((i+2*k+1)%4);
            }
        }
        std::array<std::array<double,3>,3> lattice{{{double(count),0.,0.},{0.,1.,0.},{0.,0.,1.}}};
        std::vector<Pattern> labels(Label::array_ab_ab.begin(),Label::array_ab_ab.end());
        std::map<Link,Map> fields;
        LRI<int,int,3,double> reference;
        const bool original = method == "original";
        std::unique_ptr<Contractions> candidate;
        MPI_Barrier(grid.comm()); const auto begin=MPI_Wtime();
        if (original) {
            reference.set_parallel(grid.comm(),positions,lattice,{1,1,1},labels);
        }
        // The representative product is C * G of a0b0_a2b2. Basis weights are
        // already available before the native input is screened and distributed.
        if (method == "basis") {
            const auto compound = Loop3::detail::compound(l[0], l[1]);
            weighted_grid = std::make_unique<Grid>(grid.comm(), atoms, pair2d_basis_weights(atoms, compound, r[2]));
        }
        const Grid& input_grid = weighted_grid ? *weighted_grid : grid;
        for (auto field:Label::array_ab) {
            Native local;
            for (int i:atoms) for (int j:atoms) {
                if ((i*count+j)%nproc!=rank) continue;
                const auto f=int(field);
                // Both channels have signed nonsymmetric values; omit a
                // deterministic set of pairs, different for each input field.
                if ((7*i+3*j+f)%11==0) continue;
                Shape_Vector shape;
                if (f<2) {
                    const auto& d=f==0?l:r;
                    shape={d[0].at(i),d[1].at(i),d[2].at(j)};
                } else shape={l[Label_Tools::get_a(field)].at(i),r[Label_Tools::get_b(field)].at(j)};
                Tile tile(shape);
                for (std::size_t k=0;k<tile.data->size();++k)
                    tile.ptr()[k]=(int((17*i+23*j+11*f+7*k+3*i*j+k*f)%79)-39)/41.;
                local[i][{j,{0,0,0}}]=std::move(tile);
            }
            if (original) reference.set_tensors_map2(local,{field});
            else fields[field]=input_grid.distribute(local,0.);
        }
        if (method == "connectivity") {
            const auto compound = Loop3::detail::compound(l[0], l[1]);
            const auto weights = pair2d_connectivity_weights(grid, fields.at(Link::a), false,
                fields.at(Link::a2b2), false, compound, l[2], r[2]);
            weighted_grid = std::make_unique<Grid>(grid.comm(),grid.atoms(),weights);
            for (auto& field : fields) field.second = weighted_grid->redistribute(field.second);
        }
        const Grid& output_grid = weighted_grid ? *weighted_grid : grid;
        if (!original) candidate = std::make_unique<Contractions>(output_grid,l,r,method == "block" ? 32 : 0,gpu);
        MPI_Barrier(grid.comm()); const double setup=MPI_Wtime()-begin;
        if (rank==0) std::cout<<"SETUP "<<setup<<std::endl;
        for (int rep=0;rep<repeat;++rep) {
            double total=0;
            for (auto label:labels) {
                Native out; Map owned;
                auto e=links(label);
                MPI_Barrier(grid.comm()); const auto t=MPI_Wtime();
                if (original) reference.cal_loop3({label},out);
                else owned=candidate->cal_loop3(label,fields.at(Link::a),fields.at(Link::b),fields.at(e[0]),fields.at(e[1]));
                MPI_Barrier(grid.comm()); const double elapsed=MPI_Wtime()-t;
                total+=elapsed;
                if (original) for (auto& row:out) for (auto& col:row.second)
                    owned.emplace(std::make_pair(row.first,col.first.first),std::move(col.second));
                double checksum=0;
                std::ofstream stream;
                if (argc>5 && rep==0) {
                    stream.open(std::string(argv[5])+"-"+std::to_string(int(label))+"-"+std::to_string(rank),std::ios::binary);
                    if (!stream) throw std::runtime_error("Cannot open Loop3 output dump");
                }
                for (auto& item:owned) {
                    int hdr[4]={item.first.first,item.first.second,int(item.second.shape[0]),int(item.second.shape[1])};
                    if (!original && output_grid.owner(hdr[0], hdr[1]) != rank)
                        throw std::runtime_error("Loop3 output tile has the wrong owner");
                    if (stream.is_open()) stream.write(reinterpret_cast<char*>(hdr),sizeof(hdr));
                    const auto& data=*item.second.data;
                    if (stream.is_open()) stream.write(reinterpret_cast<const char*>(item.second.ptr()),data.size()*sizeof(double));
                    for (std::size_t k=0;k<data.size();++k)
                        checksum+=data[k]*(1+((hdr[0]*31+hdr[1]*13+k*3)%71));
                }
                MPI_Allreduce(MPI_IN_PLACE,&checksum,1,MPI_DOUBLE,MPI_SUM,grid.comm());
                if (!std::isfinite(checksum)) throw std::runtime_error("non-finite label result");
                if (!rank) std::cout<<std::setprecision(15)<<"LABEL "<<rep<<" "<<int(label)<<" "<<elapsed<<" "<<checksum<<std::endl;
            }
            if (!rank) std::cout<<"SWEEP "<<rep<<" "<<total<<std::endl;
        }
        struct rusage usage{}; getrusage(RUSAGE_SELF,&usage);
        long memory=usage.ru_maxrss;
        MPI_Allreduce(MPI_IN_PLACE,&memory,1,MPI_LONG,MPI_MAX,grid.comm());
        if (!rank) std::cout<<"MAXRANK "<<memory<<std::endl;
    } catch (const std::exception& ex) { std::cerr<<ex.what()<<std::endl; MPI_Abort(MPI_COMM_WORLD,2); }
    MPI_Finalize();
}
