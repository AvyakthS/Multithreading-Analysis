#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h> // For filenames
#include <math.h> // For fmin, fmax

// STB Implementation: Tell the compiler to include the *code* for the libraries
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// 5x5 Gaussian kernel
double kernel[5][5] = {
    {1, 4, 7, 4, 1}, {4, 16, 26, 16, 4}, {7, 26, 41, 26, 7},
    {4, 16, 26, 16, 4}, {1, 4, 7, 4, 1}
};
double kernel_sum = 273.0;

// Helper function to clamp values between 0 and 255
unsigned char clamp_to_byte(double val) {
    if (val < 0.0) return 0;
    if (val > 255.0) return 255;
    return (unsigned char)val;
}

// --- Serial Blur Function (for baseline) ---
void blur_serial(int height, int width, int channels, double *img_in, double *img_out) {
    for (int i = 2; i < height - 2; i++) {
        for (int j = 2; j < width - 2; j++) {
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            for (int x = -2; x <= 2; x++) {
                for (int y = -2; y <= 2; y++) {
                    size_t n_idx = ((i + x) * width + (j + y)) * channels;
                    double k_val = kernel[x + 2][y + 2];
                    sum_r += img_in[n_idx + 0] * k_val;
                    sum_g += img_in[n_idx + 1] * k_val;
                    sum_b += img_in[n_idx + 2] * k_val;
                }
            }
            size_t o_idx = (i * width + j) * channels;
            img_out[o_idx + 0] = sum_r / kernel_sum;
            img_out[o_idx + 1] = sum_g / kernel_sum;
            img_out[o_idx + 2] = sum_b / kernel_sum;
            if (channels == 4) {
                img_out[o_idx + 3] = img_in[o_idx + 3];
            }
        }
    }
}

// --- Parallel Blur Function ---
void blur_parallel(int height, int width, int channels, double *img_in, double *img_out, int threads) {
    omp_set_num_threads(threads);
    
    // We parallelize the outer loop (image rows)
    #pragma omp parallel for
    for (int i = 2; i < height - 2; i++) {
        // Inner loops remain serial *per thread*
        for (int j = 2; j < width - 2; j++) {
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            for (int x = -2; x <= 2; x++) {
                for (int y = -2; y <= 2; y++) {
                    size_t n_idx = ((i + x) * width + (j + y)) * channels;
                    double k_val = kernel[x + 2][y + 2];
                    sum_r += img_in[n_idx + 0] * k_val;
                    sum_g += img_in[n_idx + 1] * k_val;
                    sum_b += img_in[n_idx + 2] * k_val;
                }
            }
            size_t o_idx = (i * width + j) * channels;
            img_out[o_idx + 0] = sum_r / kernel_sum;
            img_out[o_idx + 1] = sum_g / kernel_sum;
            img_out[o_idx + 2] = sum_b / kernel_sum;
            if (channels == 4) {
                img_out[o_idx + 3] = img_in[o_idx + 3];
            }
        }
    }
}


int main(int argc, char *argv[]) {
    if (argc != 2) {
        printf("Usage: ./parallel_gaussian_image_bin <input_image.png>\n");
        return 1;
    }

    // --- 1. Load Image ---
    int width, height, channels;
    unsigned char *img_in_char = stbi_load(argv[1], &width, &height, &channels, 0);
    if (img_in_char == NULL) { /* ... error handling ... */ return 1; }
    if (channels < 3) { /* ... error handling ... */ return 1; }
    
    printf("Loaded image: %d x %d with %d channels.\n", width, height, channels);
    size_t img_size = width * height * channels;

    // --- 2. Allocate Buffers ---
    double *img_double = malloc(img_size * sizeof(double));
    double *res_double = malloc(img_size * sizeof(double));
    unsigned char *img_out_char = malloc(img_size);
    
    if (img_double == NULL || res_double == NULL || img_out_char == NULL) {
        printf("Error allocating memory.\n"); return 1;
    }

    // Convert input to double
    for (size_t i = 0; i < img_size; i++) {
        img_double[i] = (double)img_in_char[i];
    }
    
    // --- 3. Run Performance Test ---
    FILE *fp = fopen("gaussian_image_performance.csv", "w");
    fprintf(fp, "Threads,Time(ms),Speedup,Efficiency\n");
    printf("\n--- Performance Results ---\n");
    printf("%-7s  %10s   %7s   %10s\n", "Threads", "Time(ms)", "Speedup", "Efficiency");
    printf("---------------------------------------------------\n");

    // --- Serial Baseline (1 Thread) ---
    double start_serial = omp_get_wtime();
    blur_serial(height, width, channels, img_double, res_double);
    double end_serial = omp_get_wtime();
    double serial_time_ms = (end_serial - start_serial) * 1000.0;
    
    printf("%-7d  %10.2f   %7.2fx   %9.2f%%\n", 1, serial_time_ms, 1.0, 100.0);
    fprintf(fp, "1,%.2f,1.00,1.00\n", serial_time_ms);

    // --- Parallel Tests (2 to 128 Threads) ---
    for (int threads = 2; threads <= 128; threads++) {
        double start = omp_get_wtime();
        blur_parallel(height, width, channels, img_double, res_double, threads);
        double end = omp_get_wtime();
        
        double parallel_time_ms = (end - start) * 1000.0;
        double speedup = serial_time_ms / parallel_time_ms;
        double efficiency = speedup / threads;

        printf("%-7d  %10.2f   %7.2fx   %9.2f%%\n", 
               threads, parallel_time_ms, speedup, efficiency * 100);
        fprintf(fp, "%d,%.2f,%.2f,%.2f\n", 
                threads, parallel_time_ms, speedup, efficiency);
    }
    fclose(fp);
    printf("\nData saved to gaussian_image_performance.csv\n");

    // --- 4. Convert Back and Save ---
    // (res_double now holds the result from the 128-thread run)
    for (size_t i = 0; i < img_size; i++) {
        img_out_char[i] = clamp_to_byte(res_double[i]);
    }

    // Generate output filename
    char out_name[256];
    char *dot = strrchr(argv[1], '.');
    if (dot) *dot = '\0';
    snprintf(out_name, 256, "%s_gaussianblur.png", argv[1]);
    if (dot) *dot = '.';

    printf("Saving blurred image (from 128-thread run) to '%s'...\n", out_name);
    stbi_write_png(out_name, width, height, channels, img_out_char, width * channels);

    // --- 5. Clean Up ---
    stbi_image_free(img_in_char);
    free(img_double);
    free(res_double);
    free(img_out_char);
    return 0;
}