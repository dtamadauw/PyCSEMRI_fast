#include "graphCutIterations.h"
#include "createExpansionGraphVARPRO_fast.h"
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/boykov_kolmogorov_max_flow.hpp>


#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <string>
#include <random>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <unsupported/Eigen/CXX11/Tensor>



// --- Forward declaration to fix linker error ---
struct IntermediateResults;
void findLocalMinima_cpp(
    const double* residual_data, int L, int sx, int sy, double threshold, const bool* input_mask_data,
    bool* masksignal_out_data,
    std::vector<double>& resLocalMinima_out_vec,
    long& resLocalMinima_rows,
    double* numMinimaPerVoxel_out_data,
    bool debug,
    IntermediateResults* intermediates
);
// --- End of fix ---

using MatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatrixXb = Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using VectorXd = Eigen::VectorXd;
using Tensor3d = Eigen::Tensor<double, 3, Eigen::RowMajor>;

// This function replicates Python's `some_matrix.flatten(order='F')`
template <typename Derived>
auto flatten_F_style(const Eigen::MatrixBase<Derived>& mat) {
    using Scalar = typename Derived::Scalar;
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> vec(mat.size());
    int k = 0;
    for (int j = 0; j < mat.cols(); ++j) {
        for (int i = 0; i < mat.rows(); ++i) {
            vec(k++) = mat(i, j);
        }
    }
    return vec;
}

template <typename Derived>
auto reshape_to_F_style_2D(const Eigen::MatrixBase<Derived>& vec, int rows, int cols) {
    using Scalar = typename Derived::Scalar;
    
    // Ensure the input vector has the correct number of elements
    if (vec.size() != rows * cols) {
        throw std::invalid_argument("Input vector size does not match output matrix dimensions.");
    }

    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> mat(rows, cols);

    int k = 0; // Linear index for the 1D input vector
    for (int j = 0; j < cols; ++j) {     // Iterate through columns first
        for (int i = 0; i < rows; ++i) { // Then iterate through rows
            mat(i, j) = vec(k++);
        }
    }
    
    return mat;
}

template<typename T>
void write_debug_data(const std::string& path, const T& data) {
    std::ofstream file(path);
    if (file.is_open()) {
        file << std::fixed << std::setprecision(10);
        file << data;
        file.close();
    } else {
        std::cerr << "Could not open file for writing: " << path << std::endl;
    }
}
void write_debug_data_bool(const std::string& path, const MatrixXb& data) {
    std::ofstream file(path);
    if (file.is_open()) {
        file << data.template cast<int>();
        file.close();
    } else {
        std::cerr << "Could not open file for writing: " << path << std::endl;
    }
}
template<typename T>
void write_debug_data_vec(const std::string& path, const std::vector<T>& data) {
    std::ofstream file(path);
    if (file.is_open()) {
        for(const auto& val : data) {
            file << val << "\n";
        }
        file.close();
    } else {
         std::cerr << "Could not open file for writing: " << path << std::endl;
    }
}
void write_debug_tensor(const std::string& path, const Tensor3d& data) {
    std::ofstream file(path);
     if (file.is_open()) {
        file << std::fixed << std::setprecision(10);
        for(int i=0; i < data.dimension(0); ++i)
            for(int j=0; j < data.dimension(1); ++j)
                for(int k=0; k < data.dimension(2); ++k)
                    file << data(i,j,k) << "\n";
        file.close();
    } else {
         std::cerr << "Could not open file for writing: " << path << std::endl;
    }
}


void graphCutIterations_cpp(
    int sx, int sy, int num_acqs, int nTE,
    const std::vector<std::complex<double>>& images,
    const std::vector<double>& TE,
    double fieldStrength,
    const std::vector<double>& fat_frequencies_in,
    double lambda_val,
    const std::vector<double>& range_fm,
    int num_fms,
    int num_iters,
    int size_clique,
    const double* residual_data,
    const double* lmap_data,
    const double* cur_ind_data_in,
    double** fm_out,
    bool** masksignal_out,
    const char* output_dir_c) {

    std::string output_dir(output_dir_c);
    std::mt19937 gen(0); 
    std::uniform_real_distribution<> dis(0.0, 1.0);
    std::normal_distribution<> normal_dis(0.0, 1.0);

    constexpr bool STARTBIG = true;
    constexpr int dkg = 15;
    constexpr bool SMOOTH_NOSIGNAL = true;
    constexpr double gyro = 42.58;
    
    VectorXd deltaF(fat_frequencies_in.size() + 1);
    deltaF(0) = 0.0;
    for (size_t i = 0; i < fat_frequencies_in.size(); ++i) deltaF(i + 1) = gyro * fat_frequencies_in[i] * fieldStrength;
    
    double dt = TE[1] - TE[0];
    double period = 1.0 / dt;
    VectorXd fms = VectorXd::LinSpaced(num_fms, range_fm[0], range_fm[1]);
    double dfm = fms(1) - fms(0);

    Eigen::Map<const MatrixXd> lmap(lmap_data, sx, sy);
    MatrixXd cur_ind = Eigen::Map<const MatrixXd>(cur_ind_data_in, sx, sy);
    
    bool* masksignal_data = new bool[sx * sy];
    std::vector<double> resLocalMinima_vec;
    long resLocalMinima_rows = 0;
    double* numMinimaPerVoxel_data = new double[sx * sy];

    findLocalMinima_cpp(residual_data, num_fms, sx, sy, 0.06, nullptr,
                        masksignal_data, resLocalMinima_vec, resLocalMinima_rows, numMinimaPerVoxel_data, false, nullptr);
    
    Eigen::Map<MatrixXb> masksignal(masksignal_data, sx, sy);
    Eigen::TensorMap<const Tensor3d> resLocalMinima_tensor(resLocalMinima_vec.data(), resLocalMinima_rows, sx, sy);
    Eigen::Map<MatrixXd> numMinimaPerVoxel(numMinimaPerVoxel_data, sx, sy);
    long numLocalMin = resLocalMinima_rows;

    MatrixXd fm = MatrixXd::Zero(sx, sy);
    MatrixXd lambdamap = lmap;

#ifdef DEBUG_GC
    std::string initial_prefix = output_dir + "/cpp_initial";
    Eigen::TensorMap<const Tensor3d> residual_tensor_map(residual_data, sx, sy, num_fms);
    write_debug_tensor(initial_prefix + "_residual_data.txt", residual_tensor_map);
    write_debug_data(initial_prefix + "_dfm.txt", VectorXd::Constant(1, dfm));
    write_debug_data(initial_prefix + "_sx.txt", VectorXd::Constant(1, sx));
    write_debug_data(initial_prefix + "_sy.txt", VectorXd::Constant(1, sy));
    write_debug_data(initial_prefix + "_num_fms.txt", VectorXd::Constant(1, num_fms));
    write_debug_data_bool(initial_prefix + "_masksignal.txt", masksignal);
    write_debug_tensor(initial_prefix + "_resLocalMinima.txt", resLocalMinima_tensor);
    write_debug_data(initial_prefix + "_numMinimaPerVoxel.txt", numMinimaPerVoxel);
    write_debug_data(initial_prefix + "_numLocalMin.txt", VectorXd::Constant(1, numLocalMin));
    write_debug_data(initial_prefix + "_dfm.txt", VectorXd::Constant(1, dfm));
    write_debug_data(initial_prefix + "_deltaF.txt", deltaF);
    write_debug_data(initial_prefix + "_period.txt", VectorXd::Constant(1, period));
    write_debug_data(initial_prefix + "_dt.txt", VectorXd::Constant(1, dt));
    write_debug_data_vec(initial_prefix + "_TE.txt", TE);
#endif

    VectorXd offset(sx * sy);
    for(int i = 0; i < sx * sy; ++i) offset(i) = i * num_fms;

    Eigen::TensorMap<const Eigen::Tensor<double, 3, Eigen::RowMajor>> residual_tensor_pre(residual_data, num_fms, sx, sy);
    VectorXd residual1D(num_fms * sx * sy);
    int k_res = 0;
    for (int j = 0; j < sy; ++j) {
        for (int i = 0; i < sx; ++i) {
            for (int l = 0; l < num_fms; ++l) {
                residual1D(k_res++) = residual_tensor_pre(l, i, j);
            }
        }
    }

    // Define types for the Boost Graph
    typedef boost::adjacency_list_traits<boost::vecS, boost::vecS, boost::directedS> traits;

    typedef boost::adjacency_list<boost::vecS, boost::vecS, boost::directedS,
        // Vertex properties bundle (no unused vertex_name_t std::string)
        boost::property<boost::vertex_index_t, long,
            boost::property<boost::vertex_color_t, boost::default_color_type,
            boost::property<boost::vertex_distance_t, long,
                boost::property<boost::vertex_predecessor_t, traits::edge_descriptor> > > >,

        // Edge properties bundle
        boost::property<boost::edge_capacity_t, long long,
        boost::property<boost::edge_residual_capacity_t, long long,
            boost::property<boost::edge_reverse_t, traits::edge_descriptor> > >
    > GraphType;

    int num_pixel_nodes = sx * sy;
    GraphType g(num_pixel_nodes + 2);
    auto source = boost::vertex(num_pixel_nodes, g);
    auto sink = boost::vertex(num_pixel_nodes + 1, g);

    boost::property_map<GraphType, boost::edge_capacity_t>::type capacity = boost::get(boost::edge_capacity, g);
    boost::property_map<GraphType, boost::edge_reverse_t>::type rev = boost::get(boost::edge_reverse, g);

    // Pre-create source edges
    std::vector<traits::edge_descriptor> source_edges(num_pixel_nodes);
    for (int i = 0; i < num_pixel_nodes; ++i) {
        auto u = source;
        auto v = boost::vertex(i, g);
        auto e1 = boost::add_edge(u, v, g);
        auto e2 = boost::add_edge(v, u, g);
        capacity[e1.first] = 0;
        capacity[e2.first] = 0;
        rev[e1.first] = e2.first;
        rev[e2.first] = e1.first;
        source_edges[i] = e1.first;
    }

    // Pre-create sink edges
    std::vector<traits::edge_descriptor> sink_edges(num_pixel_nodes);
    for (int i = 0; i < num_pixel_nodes; ++i) {
        auto u = boost::vertex(i, g);
        auto v = sink;
        auto e1 = boost::add_edge(u, v, g);
        auto e2 = boost::add_edge(v, u, g);
        capacity[e1.first] = 0;
        capacity[e2.first] = 0;
        rev[e1.first] = e2.first;
        rev[e2.first] = e1.first;
        sink_edges[i] = e1.first;
    }

    // Pre-create cross edges (half stencil: each undirected neighbor pair gets one edge pair with both capacities)
    struct PreCrossEdge {
        int ki;
        int kj;
        double dist_inv;
        traits::edge_descriptor edge_fwd;
        traits::edge_descriptor edge_rev;
    };
    std::vector<PreCrossEdge> cross_edges;
    for (int dx = -size_clique; dx <= size_clique; ++dx) {
        for (int dy = -size_clique; dy <= size_clique; ++dy) {
            if (dx < 0 || (dx == 0 && dy <= 0)) continue;
            double dist_sq = static_cast<double>(dx * dx + dy * dy);
            double dist_inv = 1.0 / std::sqrt(dist_sq);
            for (int c = 0; c < sy; ++c) {
                int c_prime = c + dy;
                if (c_prime < 0 || c_prime >= sy) continue;
                for (int r = 0; r < sx; ++r) {
                    int r_prime = r + dx;
                    if (r_prime < 0 || r_prime >= sx) continue;
                    int ki = c * sx + r;
                    int kj = c_prime * sx + r_prime;
                    auto u = boost::vertex(ki, g);
                    auto v = boost::vertex(kj, g);
                    auto e1 = boost::add_edge(u, v, g);
                    auto e2 = boost::add_edge(v, u, g);
                    capacity[e1.first] = 0;
                    capacity[e2.first] = 0;
                    rev[e1.first] = e2.first;
                    rev[e2.first] = e1.first;
                    cross_edges.push_back({ki, kj, dist_inv, e1.first, e2.first});
                }
            }
        }
    }

    double prob_bigJump = 1.0;
    const double dfm_sq = dfm * dfm;
    MatrixXd cur_step(sx, sy);
    VectorXd cur_step1d(num_pixel_nodes);
    VectorXd cur_ind1d(num_pixel_nodes);
    VectorXd factor1d(num_pixel_nodes);
    VectorXd step_ind1d(num_pixel_nodes);
    VectorXd temp0(num_pixel_nodes);
    VectorXd temp1(num_pixel_nodes);
    VectorXd valsh = VectorXd::Zero(num_pixel_nodes);
    VectorXd valsv = VectorXd::Zero(num_pixel_nodes);
    std::vector<double> cross_vals(cross_edges.size());

    // Initialize cached factor1d from initial lambdamap
    for (int c = 0; c < sy; ++c) {
        for (int r = 0; r < sx; ++r) {
            factor1d(c * sx + r) = lambdamap(r, c) * dfm_sq;
        }
    }

    for (int kg = 1; kg <= num_iters; ++kg) {
        if (kg == 1 && STARTBIG) {
            lambdamap = lambda_val * lmap;
            for (int c = 0; c < sy; ++c) {
                for (int r = 0; r < sx; ++r) {
                    factor1d(c * sx + r) = lambdamap(r, c) * dfm_sq;
                }
            }
            prob_bigJump = 1.0;
        } else if ((kg == dkg && SMOOTH_NOSIGNAL) || !STARTBIG) {
            lambdamap = lambda_val * lmap;
            for (int c = 0; c < sy; ++c) {
                for (int r = 0; r < sx; ++r) {
                    factor1d(c * sx + r) = lambdamap(r, c) * dfm_sq;
                }
            }
            prob_bigJump = 0.5;
        }

        int cur_sign = (kg % 2 == 0) ? 1 : -1;

        double rn = dis(gen);
        if (rn < prob_bigJump) {
            double nosignal_jump = (dis(gen) < 0.5) ? cur_sign * round(abs(deltaF(1)) / dfm) : cur_sign * abs(round((period - abs(deltaF(1))) / dfm));
            for (int c = 0; c < sy; ++c) {
                for (int r = 0; r < sx; ++r) {
                    if (!masksignal(r, c)) {
                        cur_step(r, c) = nosignal_jump;
                        continue;
                    }
                    double cur_val = cur_ind(r, c);
                    int cnt = 0;
                    int num_min = static_cast<int>(numMinimaPerVoxel(r, c));
                    for (int l = 0; l < num_min; ++l) {
                        double m = resLocalMinima_tensor(l, r, c);
                        if (m > 0.0) {
                            if (cur_sign > 0 && (cur_val + 20.0 / dfm >= m)) {
                                cnt++;
                            } else if (cur_sign < 0 && (cur_val - 20.0 / dfm > m)) {
                                cnt++;
                            }
                        }
                    }
                    int loc = (cur_sign > 0) ? (cnt + 1) : cnt;
                    bool valid = (cur_sign > 0) ? (loc <= num_min) : (loc >= 1);
                    if (valid) {
                        double next_val = resLocalMinima_tensor(loc - 1, r, c);
                        cur_step(r, c) = next_val - cur_val;
                    } else {
                        cur_step(r, c) = nosignal_jump;
                    }
                }
            }
        } else {
            double rnd_numf = std::ceil(std::abs(normal_dis(gen) * 3.0));
            double all_jump = cur_sign * rnd_numf;
            for (int r = 0; r < sx; ++r) {
                for (int c = 0; c < sy; ++c) {
                    double step = all_jump;
                    double next_v = cur_ind(r, c) + step;
                    if (cur_sign > 0 && next_v > num_fms) step = num_fms - cur_ind(r, c);
                    else if (cur_sign < 0 && next_v < 1) step = 1 - cur_ind(r, c);
                    cur_step(r, c) = step;
                }
            }
        }

        // Fill pre-allocated column-major 1D buffers without heap allocation
        for (int c = 0; c < sy; ++c) {
            int base = c * sx;
            for (int r = 0; r < sx; ++r) {
                int idx = base + r;
                double cs = cur_step(r, c);
                double ci = cur_ind(r, c);
                cur_step1d(idx) = cs;
                cur_ind1d(idx) = ci;
                step_ind1d(idx) = ci + cs;
            }
        }

        valsh.setZero();
        valsv.setZero();
        double max_cross = 0.0;

        for (size_t m = 0; m < cross_edges.size(); ++m) {
            const auto& ce = cross_edges[m];
            double curfactor = std::min(factor1d(ce.ki), factor1d(ce.kj)) * ce.dist_inv;
            double diff_cur = cur_ind1d(ce.ki) - cur_ind1d(ce.kj);
            double diff_b = cur_ind1d(ce.ki) - step_ind1d(ce.kj);
            double diff_c = step_ind1d(ce.ki) - cur_ind1d(ce.kj);
            double diff_step = step_ind1d(ce.ki) - step_ind1d(ce.kj);

            double a = curfactor * (diff_cur * diff_cur);
            double b = curfactor * (diff_b * diff_b);
            double c_val = curfactor * (diff_c * diff_c);
            double d = curfactor * (diff_step * diff_step);

            // Directed pair (ki, kj)
            valsh(ce.ki) += std::max(0.0, c_val - a);
            valsv(ce.ki) += std::max(0.0, a - c_val);
            valsh(ce.kj) += std::max(0.0, d - c_val);
            valsv(ce.kj) += std::max(0.0, c_val - d);

            // Symmetric directed pair (kj, ki): (a, b, c, d) -> (a, c, b, d)
            valsh(ce.kj) += std::max(0.0, b - a);
            valsv(ce.kj) += std::max(0.0, a - b);
            valsh(ce.ki) += std::max(0.0, d - b);
            valsv(ce.ki) += std::max(0.0, b - d);

            double temp_cross = b + c_val - a - d;
            cross_vals[m] = temp_cross;
            if (temp_cross > max_cross) max_cross = temp_cross;
        }

        for(int i = 0; i < num_pixel_nodes; ++i) {
            temp0(i) = residual1D(static_cast<int>(cur_ind1d(i) + offset(i) - 1));
        }

        double curmaxA_val = temp0.maxCoeff();
        if (valsh.size() > 0) curmaxA_val = std::max(curmaxA_val, valsh.maxCoeff());
        if (valsv.size() > 0) curmaxA_val = std::max(curmaxA_val, valsv.maxCoeff());
        curmaxA_val = std::max(curmaxA_val, max_cross);

        double infty = curmaxA_val > 0 ? curmaxA_val : 1e6;
        for(int i = 0; i < num_pixel_nodes; ++i) {
            if(step_ind1d(i) >= 1 && step_ind1d(i) <= num_fms) {
                temp1(i) = residual1D(static_cast<int>(step_ind1d(i) + offset(i) - 1));
            } else {
                temp1(i) = infty;
            }
        }

        double scale_factor = curmaxA_val > 0 ? 1e6 / curmaxA_val : 1.0;

        double sum_A_cut1b = 0.0;
        for (int i = 0; i < num_pixel_nodes; ++i) {
            double v_src = valsh(i) + std::max(0.0, temp1(i) - temp0(i));
            long long cap_src = static_cast<long long>(std::round(v_src * scale_factor));
            capacity[source_edges[i]] = cap_src > 0 ? cap_src : 0;

            double v_sink = valsv(i) + std::max(0.0, temp0(i) - temp1(i));
            long long cap_sink = static_cast<long long>(std::round(v_sink * scale_factor));
            capacity[sink_edges[i]] = cap_sink > 0 ? cap_sink : 0;
            if (cap_sink > 0) sum_A_cut1b += static_cast<double>(cap_sink);
        }

        for (size_t m = 0; m < cross_edges.size(); ++m) {
            long long cap = static_cast<long long>(std::round(cross_vals[m] * scale_factor));
            cap = cap > 0 ? cap : 0;
            capacity[cross_edges[m].edge_fwd] = cap;
            capacity[cross_edges[m].edge_rev] = cap;
        }

        long long sum_A_cut1 = boost::boykov_kolmogorov_max_flow(g, source, sink);

        if (sum_A_cut1b > static_cast<double>(sum_A_cut1)) {
            boost::property_map<GraphType, boost::vertex_color_t>::type color = boost::get(boost::vertex_color, g);
            for (int i = 0; i < num_pixel_nodes; ++i) {
                if (color[boost::vertex(i, g)] == color[sink]) {
                    cur_ind(i % sx, i / sx) += cur_step(i % sx, i / sx);
                }
            }
        }

        cur_ind = cur_ind.cwiseMax(1.0).cwiseMin(static_cast<double>(num_fms));
        for(int i = 0; i < sx; ++i) for(int j = 0; j < sy; ++j) {
            int index = static_cast<int>(round(cur_ind(i, j))) - 1;
            if (index >= 0 && index < fms.size()) fm(i, j) = fms(index);
        }
    }


    *fm_out = new double[sx * sy];
    memcpy(*fm_out, fm.data(), sx * sy * sizeof(double));
    *masksignal_out = new bool[sx * sy];
    memcpy(*masksignal_out, masksignal.data(), sx * sy * sizeof(bool));
    
    delete[] masksignal_data;
    delete[] numMinimaPerVoxel_data;
}

extern "C" {
    void graphCutIterations_c_wrapper(
        int sx, int sy, int num_acqs, int nTE,
        const std::complex<double>* images_in,
        const double* TE_in,
        double fieldStrength,
        const double* fat_frequencies_in, int num_fat_frequencies,
        double lambda_val,
        const double* range_fm_in,
        int num_fms,
        int num_iters,
        int size_clique,
        const double* residual_data,
        const double* lmap_data,
        const double* cur_ind_data,
        double** fm_out,
        bool** masksignal_out,
        const char* output_dir) {
        std::vector<std::complex<double>> images; // Unused in graphCutIterations_cpp, avoid copying
        std::vector<double> TE(TE_in, TE_in + nTE);
        std::vector<double> fat_frequencies(fat_frequencies_in, fat_frequencies_in + num_fat_frequencies);
        std::vector<double> range_fm(range_fm_in, range_fm_in + 2);

        graphCutIterations_cpp(
            sx, sy, num_acqs, nTE, images, TE, fieldStrength,
            fat_frequencies, lambda_val, range_fm, num_fms, num_iters, size_clique,
            residual_data, lmap_data, cur_ind_data,
            fm_out, masksignal_out, output_dir
        );
    }

    void free_memory_cpp(void* ptr) {
        delete[] static_cast<char*>(ptr);
    }
}
