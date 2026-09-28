#include <complex>
#include <cmath>
#include <vector>
#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

void estimateR2star_cpp(
    const double* images2_real,
    const double* images2_imag,
    const double* Q_real,
    const double* Q_imag,
    int num_pixels,
    int num_channels,
    int NUM_R2STARS,
    int N,
    int32_t* best_indices,
    double* min_residuals,
    double* residual_out
) {
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < num_pixels; ++p) {
        // Check if all channels have zero signal at this pixel (air/background)
        double total_norm_sq = 0.0;
        for (int c = 0; c < num_channels; ++c) {
            int base = (p * num_channels + c) * N;
            for (int i = 0; i < N; ++i) {
                double r = images2_real[base + i];
                double im = images2_imag[base + i];
                total_norm_sq += r * r + im * im;
            }
        }

        if (total_norm_sq == 0.0) {
            best_indices[p] = 0;
            if (min_residuals) min_residuals[p] = 0.0;
            if (residual_out) {
                for (int k = 0; k < NUM_R2STARS; ++k) {
                    residual_out[p * NUM_R2STARS + k] = 0.0;
                }
            }
            continue;
        }

        double min_res = 1e30;
        int best_k = 0;

        for (int k = 0; k < NUM_R2STARS; ++k) {
            const int q_offset = k * N * N;
            double res_k = 0.0;

            for (int c = 0; c < num_channels; ++c) {
                const int y_base = (p * num_channels + c) * N;

                for (int i = 0; i < N; ++i) {
                    const double yi_r = images2_real[y_base + i];
                    const double yi_im = images2_imag[y_base + i];

                    // Diagonal term: Q_ii is real
                    const double q_ii_real = Q_real[q_offset + i * N + i];
                    res_k += q_ii_real * (yi_r * yi_r + yi_im * yi_im);

                    // Off-diagonal terms: 2 * Re(yi^* * sum_{j > i} Q_ij * yj)
                    double off_real = 0.0;
                    double off_imag = 0.0;

                    for (int j = i + 1; j < N; ++j) {
                        const double yj_r = images2_real[y_base + j];
                        const double yj_im = images2_imag[y_base + j];
                        const double q_ij_r = Q_real[q_offset + i * N + j];
                        const double q_ij_im = Q_imag[q_offset + i * N + j];

                        off_real += (q_ij_r * yj_r - q_ij_im * yj_im);
                        off_imag += (q_ij_r * yj_im + q_ij_im * yj_r);
                    }

                    res_k += 2.0 * (yi_r * off_real + yi_im * off_imag);
                }
            }

            if (residual_out) {
                residual_out[p * NUM_R2STARS + k] = res_k;
            }

            if (res_k < min_res) {
                min_res = res_k;
                best_k = k;
            }
        }

        best_indices[p] = best_k;
        if (min_residuals) {
            min_residuals[p] = min_res;
        }
    }
}

} // extern "C"
