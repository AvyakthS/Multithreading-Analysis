#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h>
#include <math.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// The 1D separable kernel
double kernel_1d[] = {1.0, 4.0, 6.0, 4.0, 1.0};
double kernel_sum_1d = 16.0;
int kernel_radius = 2; // (5-1) / 2

unsigned char clamp_to_byte(double val) {
    if (val < 0.0) return 0;
    if (val > 255.0) return 255;
    return (unsigned char)val;
}

// --- Serial Blur Function (for baseline) ---
void blur_serial_separable(int height, int width, int channels, double *img_in, double *res_out) {
    size_t img_size = height * width * channels;
    double *temp_buffer = (double*)malloc(img_size * sizeof(double));
    if (temp_buffer == NULL) { printf("Serial malloc failed!\n"); return; }

    // --- PASS 1: Horizontal --- (Read img_in, Write temp_buffer)
    for (int i = 0; i < height; i++) {
        for (int j = kernel_radius; j < width - kernel_radius; j++) {
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            for (int k = -kernel_radius; k <= kernel_radius; k++) {
                size_t n_idx = (i * width + (j + k)) * channels;
                double k_val = kernel_1d[k + kernel_radius];
                sum_r += img_in[n_idx + 0] * k_val;
                sum_g += img_in[n_idx + 1] * k_val;
                sum_b += img_in[n_idx + 2] * k_val;
            }
            size_t o_idx = (i * width + j) * channels;
            temp_buffer[o_idx + 0] = sum_r / kernel_sum_1d;
            temp_buffer[o_idx + 1] = sum_g / kernel_sum_1d;
            temp_buffer[o_idx + 2] = sum_b / kernel_sum_1d;
            if (channels == 4) temp_buffer[o_idx + 3] = img_in[o_idx + 3];
        }
    }

    // --- PASS 2: Vertical --- (Read temp_buffer, Write res_out)
    for (int i = kernel_radius; i < height - kernel_radius; i++) {
        for (int j = 0; j < width; j++) {
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            for (int k = -kernel_radius; k <= kernel_radius; k++) {
                size_t n_idx = ((i + k) * width + j) * channels;
                double k_val = kernel_1d[k + kernel_radius];
                sum_r += temp_buffer[n_idx + 0] * k_val;
                sum_g += temp_buffer[n_idx + 1] * k_val;
                sum_b += temp_buffer[n_idx + 2] * k_val;
            }
            size_t o_idx = (i * width + j) * channels;
            res_out[o_idx + 0] = sum_r / kernel_sum_1d;
            res_out[o_idx + 1] = sum_g / kernel_sum_1d;
            res_out[o_idx + 2] = sum_b / kernel_sum_1d;
            if (channels == 4) res_out[o_idx + 3] = temp_buffer[o_idx + 3];
        }
    }
    
    free(temp_buffer);
}

// --- Parallel Blur Function ---
void blur_parallel_separable(int height, int width, int channels, double *img_in, double *res_out, int threads) {
    size_t img_size = height * width * channels;
    double *temp_buffer = (double*)malloc(img_size * sizeof(double));
    if (temp_buffer == NULL) { printf("Parallel malloc failed!\n"); return; }
    
    omp_set_num_threads(threads);

    // --- PASS 1: Horizontal --- (Read img_in, Write temp_buffer)
    #pragma omp parallel for
    for (int i = 0; i < height; i++) {
        for (int j = kernel_radius; j < width - kernel_radius; j++) {
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            for (int k = -kernel_radius; k <= kernel_radius; k++) {
                size_t n_idx = (i * width + (j + k)) * channels;
                double k_val = kernel_1d[k + kernel_radius];
                sum_r += img_in[n_idx + 0] * k_val;
                sum_g += img_in[n_idx + 1] * k_val;
                sum_b += img_in[n_idx + 2] * k_val;
            }
            size_t o_idx = (i * width + j) * channels;
            temp_buffer[o_idx + 0] = sum_r / kernel_sum_1d;
            temp_buffer[o_idx + 1] = sum_g / kernel_sum_1d;
            temp_buffer[o_idx + 2] = sum_b / kernel_sum_1d;
            if (channels == 4) temp_buffer[o_idx + 3] = img_in[o_idx + 3];
        }
    }

    // --- Implicit Barrier ---
    // All threads must finish Pass 1 before any thread can start Pass 2.
    // The next '#pragma omp parallel for' automatically enforces this.

    // --- PASS 2: Vertical --- (Read temp_buffer, Write res_out)
    #pragma omp parallel for
    for (int i = kernel_radius; i < height - kernel_radius; i++) {
        for (int j = 0; j < width; j++) {
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            for (int k = -kernel_radius; k <= kernel_radius; k++) {
                size_t n_idx = ((i + k) * width + j) * channels;
                double k_val = kernel_1d[k + kernel_radius];
                sum_r += temp_buffer[n_idx + 0] * k_val;
                sum_g += temp_buffer[n_idx + 1] * k_val;
                sum_b += temp_buffer[n_idx + 2] * k_val;
            }
            size_t o_idx = (i * width + j) * channels;
            res_out[o_idx + 0] = sum_r / kernel_sum_1d;
            res_out[o_idx + 1] = sum_g / kernel_sum_1d;
            res_out[o_idx + 2] = sum_b / kernel_sum_1d;
            if (channels == 4) res_out[o_idx + 3] = temp_buffer[o_idx + 3];
        }
    }
    
    free(temp_buffer);
}


int main(int argc, char *argv[]) {
    if (argc != 2) {
        printf("Usage: ./parallel_gaussian_separable_bin <input.png>\n");
        return 1;
    }

    // --- 1. Load Image ---
    int width, height, channels;
    unsigned char *img_in_char = stbi_load(argv[1], &width, &height, &channels, 0);
    if (img_in_char == NULL || channels < 3) { /* ... error ... */ return 1; }
    printf("Loaded image: %d x %d with %d channels.\n", width, height, channels);
    size_t img_size = width * height * channels;

    // --- 2. Allocate Buffers ---
    double *img_double = (double*)malloc(img_size * sizeof(double));
    double *res_double = (double*)malloc(img_size * sizeof(double));
    unsigned char *img_out_char = (unsigned char*)malloc(img_size);
    if (!img_double || !res_double || !img_out_char) { /* ... error ... */ return 1; }

    for (size_t i = 0; i < img_size; i++) {
        img_double[i] = (double)img_in_char[i];
    }
    
    // --- 3. Run Performance Test ---
    FILE *fp = fopen("gaussian_separable_performance.csv", "w");
    fprintf(fp, "Threads,Time(ms),Speedup,Efficiency\n");
    printf("\n--- Separable Filter Performance Results ---\n");
    printf("%-7s  %10s   %7s   %10s\n", "Threads", "Time(ms)", "Speedup", "Efficiency");
    printf("---------------------------------------------------\n");

    // --- Serial Baseline (1 Thread) ---
    double start_serial = omp_get_wtime();
    blur_serial_separable(height, width, channels, img_double, res_double);
    double end_serial = omp_get_wtime();
    double serial_time_ms = (end_serial - start_serial) * 1000.0;
    
    printf("%-7d  %10.2f   %7.2fx   %9.2f%%\n", 1, serial_time_ms, 1.0, 100.0);
    fprintf(fp, "1,%.2f,1.00,1.00\n", serial_time_ms);

    // --- Parallel Tests (2 to 128 Threads) ---
    for (int threads = 2; threads <= 128; threads++) {
        double start = omp_get_wtime();
        blur_parallel_separable(height, width, channels, img_double, res_double, threads);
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
    printf("\nData saved to gaussian_separable_performance.csv\n");

    // --- 4. Convert Back and Save ---
    for (size_t i = 0; i < img_size; i++) {
        img_out_char[i] = clamp_to_byte(res_double[i]);
    }
    
    // Generate output filename
    char out_name[256];
    char *dot = strrchr(argv[1], '.');
    if (dot) *dot = '\0';
    snprintf(out_name, 256, "%s_gaussianblur_sep.png", argv[1]);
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