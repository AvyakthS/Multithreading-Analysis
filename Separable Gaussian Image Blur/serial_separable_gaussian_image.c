#include <stdio.h>
#include <stdlib.h>
#include <omp.h> // For timer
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

int main(int argc, char *argv[]) {
    if (argc != 2) {
        printf("Usage: ./serial_gaussian_separable_bin <input.png>\n");
        return 1;
    }

    // --- 1. Load Image ---
    int width, height, channels;
    unsigned char *img_in_char = stbi_load(argv[1], &width, &height, &channels, 0);
    if (img_in_char == NULL || channels < 3) {
        printf("Error loading image or image is not RGB/RGBA.\n");
        return 1;
    }
    printf("Loaded image: %d x %d with %d channels.\n", width, height, channels);
    size_t img_size = width * height * channels;

    // --- 2. Allocate Buffers ---
    double *img_double = (double*)malloc(img_size * sizeof(double));
    double *temp_double = (double*)malloc(img_size * sizeof(double)); // <-- The new buffer
    double *res_double = (double*)malloc(img_size * sizeof(double));
    unsigned char *img_out_char = (unsigned char*)malloc(img_size);

    if (!img_double || !temp_double || !res_double || !img_out_char) {
        printf("Error allocating memory.\n"); return 1;
    }

    // Convert input to double
    for (size_t i = 0; i < img_size; i++) {
        img_double[i] = (double)img_in_char[i];
    }
    
    // --- 3. Run Serial Separable Blur ---
    printf("Running serial 5x5 separable Gaussian blur...\n");
    double start = omp_get_wtime();

    // --- PASS 1: Horizontal ---
    // Read from img_double, Write to temp_double
    // (We process all rows, but skip left/right borders)
    for (int i = 0; i < height; i++) {
        for (int j = kernel_radius; j < width - kernel_radius; j++) {
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            for (int k = -kernel_radius; k <= kernel_radius; k++) {
                // Get index of (i, j+k)
                size_t n_idx = (i * width + (j + k)) * channels;
                double k_val = kernel_1d[k + kernel_radius];
                sum_r += img_double[n_idx + 0] * k_val;
                sum_g += img_double[n_idx + 1] * k_val;
                sum_b += img_double[n_idx + 2] * k_val;
            }
            size_t o_idx = (i * width + j) * channels;
            temp_double[o_idx + 0] = sum_r / kernel_sum_1d;
            temp_double[o_idx + 1] = sum_g / kernel_sum_1d;
            temp_double[o_idx + 2] = sum_b / kernel_sum_1d;
            if (channels == 4) temp_double[o_idx + 3] = img_double[o_idx + 3]; // Copy alpha
        }
    }

    // --- PASS 2: Vertical ---
    // Read from temp_double, Write to res_double
    // (We process all columns, but skip top/bottom borders)
    for (int i = kernel_radius; i < height - kernel_radius; i++) {
        for (int j = 0; j < width; j++) {
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            for (int k = -kernel_radius; k <= kernel_radius; k++) {
                // Get index of (i+k, j)
                size_t n_idx = ((i + k) * width + j) * channels;
                double k_val = kernel_1d[k + kernel_radius];
                sum_r += temp_double[n_idx + 0] * k_val;
                sum_g += temp_double[n_idx + 1] * k_val;
                sum_b += temp_double[n_idx + 2] * k_val;
            }
            size_t o_idx = (i * width + j) * channels;
            res_double[o_idx + 0] = sum_r / kernel_sum_1d;
            res_double[o_idx + 1] = sum_g / kernel_sum_1d;
            res_double[o_idx + 2] = sum_b / kernel_sum_1d;
            if (channels == 4) res_double[o_idx + 3] = temp_double[o_idx + 3]; // Copy alpha
        }
    }
    
    double end = omp_get_wtime();
    printf("Serial Separable Execution Time: %.2f ms\n", (end - start) * 1000.0);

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

    printf("Saving blurred image to '%s'...\n", out_name);
    stbi_write_png(out_name, width, height, channels, img_out_char, width * channels);

    // --- 5. Clean Up ---
    stbi_image_free(img_in_char);
    free(img_double);
    free(temp_double);
    free(res_double);
    free(img_out_char);
    return 0;
}