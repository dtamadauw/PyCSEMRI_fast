#include "createExpansionGraphVARPRO_fast.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <fstream>
#include <iomanip>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/Core>
#include <unsupported/Eigen/CXX11/Tensor>


using MatrixXXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowVectorXd = Eigen::Matrix<double, 1, Eigen::Dynamic, Eigen::RowMajor>;
using VectorXd = Eigen::VectorXd;

struct SortPair {
    double ind;
    double val;
};

bool comparePairs(const SortPair& a, const SortPair& b) {
    return a.ind < b.ind;
}

// Helper function to flatten a matrix in Fortran (column-major) order
VectorXd flatten_F(const MatrixXXd& mat, int rows, int cols) {
    VectorXd vec(rows * cols);
    int k = 0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            vec(k++) = mat(i, j);
        }
    }
    return vec;
}

void save_double_array_to_binary(const std::string& filename, const double* data, size_t num_elements) {
    std::ofstream output_file(filename, std::ios::binary);

    if (!output_file.is_open()) {
        std::cerr << "Error: Could not open file for writing: " << filename << std::endl;
        return;
    }
    size_t total_bytes = num_elements * sizeof(double);
    output_file.write(reinterpret_cast<const char*>(data), total_bytes);
    output_file.close();
}

#ifdef DEBUG_OUTPUT
template<typename T>
void write_debug_matrix(std::ofstream& file, const std::string& name, const T& matrix) {
    file << name << "\n";
    file << matrix.rows() << " " << matrix.cols() << "\n";
    file << std::fixed << std::setprecision(10);
    for (int i = 0; i < matrix.rows(); ++i) {
        for (int j = 0; j < matrix.cols(); ++j) {
            file << matrix(i, j) << "\n";
        }
    }
}

template<typename T>
void write_debug_vector(std::ofstream& file, const std::string& name, const std::vector<T>& vec) {
    file << name << "\n";
    file << vec.size() << " " << 1 << "\n";
    file << std::fixed << std::setprecision(10);
    for(const auto& val : vec) {
        file << val << "\n";
    }
}
#endif

// Standalone helper function to replicate Python's C-order ravel_multi_index
// It now correctly mimics Python's behavior of not adjusting for 1-based indexing.
double ravel_c_style(long long r_one, long long c_one, long long num_cols) {
    return (r_one) * num_cols + (c_one);
}

void createExpansionGraphVARPRO_fast_cpp(
    const double* residual_data, int L, int sx, int sy,
    double dfm_val,
    const double* lambdamap_data,
    int size_clique,
    const double* cur_ind_data,
    const double* step_data,
    std::vector<double>& final_values,
    std::vector<int>& final_rows,
    std::vector<int>& final_cols
) {
    long long s = static_cast<long long>(sx) * sy;
    long long num_nodes = s + 2;
    double maxA = 1e6;

    Eigen::Map<const MatrixXXd> cur_ind_map(cur_ind_data, sx, sy);
    Eigen::Map<const MatrixXXd> step_map(step_data, sx, sy);
    Eigen::Map<const MatrixXXd> lambdamap(lambdamap_data, sx, sy);
    
    MatrixXXd step_ind_mat = cur_ind_map.array() + step_map.array();
    
    // Use helper function for robust Fortran-style flattening
    VectorXd cur_ind1d = flatten_F(cur_ind_map, sx, sy);
    VectorXd step_ind1d = flatten_F(step_ind_mat, sx, sy);
    
    MatrixXXd factor = lambdamap.array() * (dfm_val * dfm_val);

#ifdef DEBUG_OUTPUT
    save_double_array_to_binary("GC_residual_data.bin", residual_data, L*sx*sy);
    save_double_array_to_binary("GC_lambdamap_data.bin", lambdamap_data, sx*sy);
    save_double_array_to_binary("GC_cur_ind_data.bin", cur_ind_data, sx*sy);
    save_double_array_to_binary("GC_step_data.bin", step_data, sx*sy);
#endif
    // Corrected, manual Fortran-style flattening based on user feedback
    VectorXd factor1d = flatten_F(factor, sx, sy);
    /*
    VectorXd factor1d(s);
    int k = 0;
    for (int j = 0; j < sy; ++j) { // Iterate over columns first
        for (int i = 0; i < sx; ++i) {
            factor1d(k++) = factor(j, i);
        }
    }
    */
#ifdef DEBUG_OUTPUT
    std::ofstream loop_debug_file("cpp_loop_debug.txt");
#endif
    // --------------------------------------------------------------------
    //  Main Loop: Calculate Pairwise Clique Costs directly
    // --------------------------------------------------------------------
    VectorXd valsh = VectorXd::Zero(s);
    VectorXd valsv = VectorXd::Zero(s);

    struct CrossEntry {
        int u;
        int v;
        double val;
    };
    std::vector<CrossEntry> cross_entries;
    cross_entries.reserve(s * ((2 * size_clique + 1) * (2 * size_clique + 1) - 1));

    double max_cross = 0.0;

    for (int dx = -size_clique; dx <= size_clique; ++dx) {
        for (int dy = -size_clique; dy <= size_clique; ++dy) {
            double dist_sq = static_cast<double>(dx * dx + dy * dy);
            if (dist_sq == 0) continue;
            double dist_inv = 1.0 / std::sqrt(dist_sq);

            for (int c = 0; c < sy; ++c) {
                int c_prime = c + dy;
                if (c_prime < 0 || c_prime >= sy) continue;
                for (int r = 0; r < sx; ++r) {
                    int r_prime = r + dx;
                    if (r_prime < 0 || r_prime >= sx) continue;
                    int ki = c * sx + r;
                    int kj = c_prime * sx + r_prime;

                    double curfactor = std::min(factor1d(ki), factor1d(kj));
                    double diff_cur = cur_ind1d(ki) - cur_ind1d(kj);
                    double diff_b = cur_ind1d(ki) - step_ind1d(kj);
                    double diff_c = step_ind1d(ki) - cur_ind1d(kj);
                    double diff_step = step_ind1d(ki) - step_ind1d(kj);

                    double a = curfactor * dist_inv * (diff_cur * diff_cur);
                    double b = curfactor * dist_inv * (diff_b * diff_b);
                    double c_val = curfactor * dist_inv * (diff_c * diff_c);
                    double d = curfactor * dist_inv * (diff_step * diff_step);

                    valsh(ki) += std::max(0.0, c_val - a);
                    valsv(ki) += std::max(0.0, a - c_val);
                    valsh(kj) += std::max(0.0, d - c_val);
                    valsv(kj) += std::max(0.0, c_val - d);

                    double temp_cross = b + c_val - a - d;
                    cross_entries.push_back({ki + 1, kj + 1, temp_cross});
                    if (temp_cross > max_cross) max_cross = temp_cross;
                }
            }
        }
    }

    VectorXd offset(s);
    for(int i=0; i<s; ++i) offset(i) = i * L;

    Eigen::TensorMap<const Eigen::Tensor<double, 3, Eigen::RowMajor>> residual_tensor(residual_data, L, sx, sy);
    VectorXd residual1D(L*s);
    int k = 0;
    for (int j = 0; j < sy; ++j) {
        for (int i = 0; i < sx; ++i) {
            for (int l = 0; l < L; ++l) {
                residual1D(k++) = residual_tensor(l, i, j);
            }
        }
    }

    VectorXd temp0(s);
    for(int i=0; i<s; ++i) temp0(i) = residual1D(static_cast<int>(cur_ind1d(i) + offset(i)));

    double curmaxA_val = temp0.maxCoeff();
    if (valsh.size() > 0) curmaxA_val = std::max(curmaxA_val, valsh.maxCoeff());
    if (valsv.size() > 0) curmaxA_val = std::max(curmaxA_val, valsv.maxCoeff());
    curmaxA_val = std::max(curmaxA_val, max_cross);

    double infty = curmaxA_val > 0 ? curmaxA_val : 1e6;
    VectorXd temp1(s);
    for(int i=0; i<s; ++i){
        if(step_ind1d(i) >= 1 && step_ind1d(i) <= L){
            temp1(i) = residual1D(static_cast<int>(step_ind1d(i) + offset(i) - 1));
        } else {
            temp1(i) = infty;
        }
    }

    double scale_factor = curmaxA_val > 0 ? maxA / curmaxA_val : 1.0;

    final_values.clear();
    final_rows.clear();
    final_cols.clear();
    final_values.reserve(2 * s + cross_entries.size());
    final_rows.reserve(2 * s + cross_entries.size());
    final_cols.reserve(2 * s + cross_entries.size());

    // Source links: row 0, col i+1
    for (int i = 0; i < s; ++i) {
        double v = valsh(i) + std::max(0.0, temp1(i) - temp0(i));
        double scaled_val = std::round(v * scale_factor);
        if (scaled_val > 0) {
            final_values.push_back(scaled_val);
            final_rows.push_back(0);
            final_cols.push_back(i + 1);
        }
    }

    // Sink links: row i+1, col num_nodes - 1
    for (int i = 0; i < s; ++i) {
        double v = valsv(i) + std::max(0.0, temp0(i) - temp1(i));
        double scaled_val = std::round(v * scale_factor);
        if (scaled_val > 0) {
            final_values.push_back(scaled_val);
            final_rows.push_back(i + 1);
            final_cols.push_back(static_cast<int>(num_nodes - 1));
        }
    }

    // Cross links:
    for (const auto& ce : cross_entries) {
        double scaled_val = std::round(ce.val * scale_factor);
        if (scaled_val > 0) {
            final_values.push_back(scaled_val);
            final_rows.push_back(ce.u);
            final_cols.push_back(ce.v);
        }
    }



    #ifdef DEBUG_OUTPUT
    std::ofstream debug_file("cpp_debug_intermediates.txt");
    write_debug_matrix(debug_file, "cpp_cur_ind1d", cur_ind1d);
    write_debug_matrix(debug_file, "cpp_step_ind1d", step_ind1d);
    write_debug_matrix(debug_file, "cpp_factor1d", factor1d);
    write_debug_matrix(debug_file, "cpp_valsh", valsh);
    write_debug_matrix(debug_file, "cpp_valsv", valsv);
    write_debug_vector(debug_file, "cpp_allIndCross", allIndCross);
    write_debug_vector(debug_file, "cpp_allValsCross", allValsCross);
    write_debug_matrix(debug_file, "cpp_temp0", temp0);
    write_debug_matrix(debug_file, "cpp_temp1", temp1);
    debug_file << "cpp_curmaxA\n1 1\n" << curmaxA_val << "\n";
    write_debug_vector(debug_file, "cpp_indAll", indAll);
    write_debug_vector(debug_file, "cpp_valuesAll", valuesAll);
    // Add specific variables for unravel debugging
    write_debug_vector(debug_file, "cpp_indAllSort", cpp_indAllSort);
    write_debug_vector(debug_file, "cpp_xind", cpp_xind);
    write_debug_vector(debug_file, "cpp_yind", cpp_yind);
    write_debug_vector(debug_file, "cpp_p_val", cpp_p_val);
    write_debug_vector(debug_file, "cpp_final_values", final_values);
    write_debug_vector(debug_file, "cpp_final_rows", final_rows);
    write_debug_vector(debug_file, "cpp_final_cols", final_cols);
    debug_file.close();
#endif


}


void createExpansionGraphVARPRO_fast_c_wrapper(
    const double* residual_data, int L, int sx, int sy,
    double dfm_val,
    const double* lambdamap_data,
    int size_clique,
    const double* cur_ind_data,
    const double* step_data,
    double** out_values, int** out_rows, int** out_cols, int* out_size
) {
    std::vector<double> values;
    std::vector<int> rows;
    std::vector<int> cols;

    createExpansionGraphVARPRO_fast_cpp(
        residual_data, L, sx, sy, dfm_val, lambdamap_data, size_clique, cur_ind_data, step_data,
        values, rows, cols
    );

    *out_size = values.size();
    *out_values = new double[*out_size];
    *out_rows = new int[*out_size];
    *out_cols = new int[*out_size];
    
    std::copy(values.begin(), values.end(), *out_values);
    std::copy(rows.begin(), rows.end(), *out_rows);
    std::copy(cols.begin(), cols.end(), *out_cols);
}

void free_memory_c_wrapper(double* p1, int* p2, int* p3) {
    delete[] p1;
    delete[] p2;
    delete[] p3;
}
