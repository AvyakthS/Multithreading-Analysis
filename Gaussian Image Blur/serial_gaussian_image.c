#include <stdio.h>
#include <stdlib.h>
#include <omp.h> // For timer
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

int main(int argc, char *argv[]) {
    if (argc != 2) {
        printf("Usage: ./serial_gaussian_image_bin <input_image.png>\n");
        return 1;
    }

    // --- 1. Load Image ---
    int width, height, channels;
    unsigned char *img_in = stbi_load(argv[1], &width, &height, &channels, 0);
    if (img_in == NULL) {
        printf("Error loading image '%s'.\n", argv[1]);
        return 1;
    }
    if (channels < 3) {
        printf("Image must be RGB or RGBA.\n");
        stbi_image_free(img_in);
        return 1;
    }
    
    printf("Loaded image: %d x %d with %d channels.\n", width, height, channels);
    size_t img_size = width * height * channels;

    // --- 2. Allocate Buffers ---
    // We use doubles for intermediate math
    double *img_double = malloc(img_size * sizeof(double));
    double *res_double = malloc(img_size * sizeof(double));
    // Final output buffer
    unsigned char *img_out = malloc(img_size);

    if (img_double == NULL || res_double == NULL || img_out == NULL) {
        printf("Error allocating memory.\n");
        return 1;
    }

    // Convert input to double
    for (size_t i = 0; i < img_size; i++) {
        img_double[i] = (double)img_in[i];
    }
    
    // --- 3. Run Serial Blur ---
    printf("Running serial 5x5 Gaussian blur...\n");
    double start = omp_get_wtime();

    // Iterate over each pixel (skip 2-pixel border)
    for (int i = 2; i < height - 2; i++) {
        for (int j = 2; j < width - 2; j++) {
            
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;

            // Apply kernel
            for (int x = -2; x <= 2; x++) {
                for (int y = -2; y <= 2; y++) {
                    // Get index of neighbor pixel
                    size_t n_idx = ((i + x) * width + (j + y)) * channels;
                    double k_val = kernel[x + 2][y + 2];
                    
                    sum_r += img_double[n_idx + 0] * k_val;
                    sum_g += img_double[n_idx + 1] * k_val;
                    sum_b += img_double[n_idx + 2] * k_val;
                }
            }

            // Get index of current output pixel
            size_t o_idx = (i * width + j) * channels;
            res_double[o_idx + 0] = sum_r / kernel_sum;
            res_double[o_idx + 1] = sum_g / kernel_sum;
            res_double[o_idx + 2] = sum_b / kernel_sum;
            
            // Copy Alpha channel if it exists
            if (channels == 4) {
                res_double[o_idx + 3] = img_double[o_idx + 3];
            }
        }
    }
    double end = omp_get_wtime();
    printf("Serial Execution Time: %.2f ms\n", (end - start) * 1000.0);

    // --- 4. Convert Back and Save ---
    // Convert double result back to unsigned char
    for (size_t i = 0; i < img_size; i++) {
        img_out[i] = clamp_to_byte(res_double[i]);
    }
    // (Note: This simple loop doesn't blur the border. A real app would
    // copy the border pixels, but this is fine for a perf test.)

    // Generate output filename
    char out_name[256];
    char *dot = strrchr(argv[1], '.');
    if (dot) *dot = '\0'; // Temporarily cut string at '.'
    snprintf(out_name, 256, "%s_gaussianblur.png", argv[1]);
    if (dot) *dot = '.'; // Restore original string

    printf("Saving blurred image to '%s'...\n", out_name);
    stbi_write_png(out_name, width, height, channels, img_out, width * channels);

    // --- 5. Clean Up ---
    stbi_image_free(img_in);
    free(img_double);
    free(res_double);
    free(img_out);

    return 0;
}