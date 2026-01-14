#include <stdio.h>
#include <stdlib.h>
#include <string.h> // For filenames
#include <math.h> // For fmin, fmax
#include <omp.h> // For OpenMP and the CPU timer

// STB Implementation
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// --- HOST (CPU) KERNEL DATA ---
double kernel[5][5] = {
    {1, 4, 7, 4, 1}, {4, 16, 26, 16, 4}, {7, 26, 41, 26, 7},
    {4, 16, 26, 16, 4}, {1, 4, 7, 4, 1}
};
double kernel_sum = 273.0;
int kernel_radius = 2; // (5-1) / 2


// --- DEVICE (GPU) KERNEL DATA ---
__constant__
double d_kernel[5][5] = {
    {1, 4, 7, 4, 1}, {4, 16, 26, 16, 4}, {7, 26, 41, 26, 7},
    {4, 16, 26, 16, 4}, {1, 4, 7, 4, 1}
};
__constant__
double d_kernel_sum = 273.0;
__constant__
int d_kernel_radius = 2;


// Helper function
unsigned char clamp_to_byte(double val) {
    if (val < 0.0) return 0;
    if (val > 255.0) return 255;
    return (unsigned char)val;
}

// -----------------------------------------------------------------
// --- 1. SERIAL CPU IMPLEMENTATION ---
// -----------------------------------------------------------------
void blur_serial_cpu(int height, int width, int channels, double *img_in, double *img_out) {
    for (int i = kernel_radius; i < height - kernel_radius; i++) {
        for (int j = kernel_radius; j < width - kernel_radius; j++) {
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            for (int x = -kernel_radius; x <= kernel_radius; x++) {
                for (int y = -kernel_radius; y <= kernel_radius; y++) {
                    size_t n_idx = ((i + x) * width + (j + y)) * channels;
                    double k_val = kernel[x + kernel_radius][y + kernel_radius];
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

// -----------------------------------------------------------------
// --- 2. PARALLEL CPU (OpenMP) IMPLEMENTATION ---
// -----------------------------------------------------------------
void blur_parallel_cpu(int height, int width, int channels, double *img_in, double *img_out, int threads) {
    omp_set_num_threads(threads);
    
    #pragma omp parallel for
    for (int i = kernel_radius; i < height - kernel_radius; i++) {
        for (int j = kernel_radius; j < width - kernel_radius; j++) {
            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            for (int x = -kernel_radius; x <= kernel_radius; x++) {
                for (int y = -kernel_radius; y <= kernel_radius; y++) {
                    size_t n_idx = ((i + x) * width + (j + y)) * channels;
                    double k_val = kernel[x + kernel_radius][y + kernel_radius];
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

// -----------------------------------------------------------------
// --- 3. PARALLEL GPU (CUDA) KERNEL ---
// -----------------------------------------------------------------
__global__
void gaussian_blur_kernel(int height, int width, int channels, double *d_img_in, double *d_img_out) {
    
    int j = blockDim.x * blockIdx.x + threadIdx.x; // Column
    int i = blockDim.y * blockIdx.y + threadIdx.y; // Row

    if (i >= d_kernel_radius && i < height - d_kernel_radius && 
        j >= d_kernel_radius && j < width - d_kernel_radius) {
        
        double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
        for (int x = -d_kernel_radius; x <= d_kernel_radius; x++) {
            for (int y = -d_kernel_radius; y <= d_kernel_radius; y++) {
                size_t n_idx = ((i + x) * width + (j + y)) * channels;
                double k_val = d_kernel[x + d_kernel_radius][y + d_kernel_radius];
                sum_r += d_img_in[n_idx + 0] * k_val;
                sum_g += d_img_in[n_idx + 1] * k_val;
                sum_b += d_img_in[n_idx + 2] * k_val;
            }
        }
        size_t o_idx = (i * width + j) * channels;
        d_img_out[o_idx + 0] = sum_r / d_kernel_sum;
        d_img_out[o_idx + 1] = sum_g / d_kernel_sum;
        d_img_out[o_idx + 2] = sum_b / d_kernel_sum;
        if (channels == 4) {
            d_img_out[o_idx + 3] = d_img_in[o_idx + 3];
        }
    }
}

// -----------------------------------------------------------------
// --- 4. GPU WRAPPER FUNCTION (Times and runs the blur) ---
// -----------------------------------------------------------------
// Returns 0 on success, 1 on failure
int run_gpu_blur(int height, int width, int channels, double *h_img_in, double *h_img_out, 
                  int block_dim, double* total_time_ms, double* kernel_time_ms) 
{
    
    size_t img_size_bytes = width * height * channels * sizeof(double);
    
    cudaEvent_t start_total, stop_total;
    cudaEvent_t start_kernel, stop_kernel;
    
    cudaError_t err;

    // --- Create events ---
    err = cudaEventCreate(&start_total); if (err != cudaSuccess) { printf("Error: cudaEventCreate (start_total): %s\n", cudaGetErrorString(err)); return 1; }
    err = cudaEventCreate(&stop_total);  if (err != cudaSuccess) { printf("Error: cudaEventCreate (stop_total): %s\n", cudaGetErrorString(err)); return 1; }
    err = cudaEventCreate(&start_kernel); if (err != cudaSuccess) { printf("Error: cudaEventCreate (start_kernel): %s\n", cudaGetErrorString(err)); return 1; }
    err = cudaEventCreate(&stop_kernel);  if (err != cudaSuccess) { printf("Error: cudaEventCreate (stop_kernel): %s\n", cudaGetErrorString(err)); return 1; }

    // --- Allocate memory ---
    double *d_img_in = NULL, *d_img_out = NULL;
    err = cudaMalloc((void**)&d_img_in, img_size_bytes); if (err != cudaSuccess) { printf("Error: cudaMalloc (d_img_in): %s\n", cudaGetErrorString(err)); return 1; }
    err = cudaMalloc((void**)&d_img_out, img_size_bytes); if (err != cudaSuccess) { printf("Error: cudaMalloc (d_img_out): %s\n", cudaGetErrorString(err)); return 1; }

    // --- Record TOTAL Start ---
    err = cudaEventRecord(start_total); if (err != cudaSuccess) { printf("Error: cudaEventRecord (start_total): %s\n", cudaGetErrorString(err)); return 1; }

    // --- Copy Host-to-Device ---
    err = cudaMemcpy(d_img_in, h_img_in, img_size_bytes, cudaMemcpyHostToDevice); if (err != cudaSuccess) { printf("Error: cudaMemcpy (HtoD): %s\n", cudaGetErrorString(err)); return 1; }

    // --- Kernel Launch ---
    dim3 threadsPerBlock(block_dim, block_dim); 
    dim3 numBlocks((width + threadsPerBlock.x - 1) / threadsPerBlock.x, 
                   (height + threadsPerBlock.y - 1) / threadsPerBlock.y);
    
    // --- Record KERNEL Start ---
    err = cudaEventRecord(start_kernel); if (err != cudaSuccess) { printf("Error: cudaEventRecord (start_kernel): %s\n", cudaGetErrorString(err)); return 1; }
    
    gaussian_blur_kernel<<<numBlocks, threadsPerBlock>>>(height, width, channels, d_img_in, d_img_out);
    
    // Check for kernel launch errors
    err = cudaGetLastError(); if (err != cudaSuccess) { printf("Error: Kernel Launch Failed: %s\n", cudaGetErrorString(err)); return 1; }

    // --- Record KERNEL Stop ---
    err = cudaEventRecord(stop_kernel); if (err != cudaSuccess) { printf("Error: cudaEventRecord (stop_kernel): %s\n", cudaGetErrorString(err)); return 1; }

    // --- Copy Device-to-Host ---
    err = cudaMemcpy(h_img_out, h_img_out, img_size_bytes, cudaMemcpyDeviceToHost); if (err != cudaSuccess) { printf("Error: cudaMemcpy (DtoH): %s\n", cudaGetErrorString(err)); return 1; }
    
    // --- Record TOTAL Stop ---
    err = cudaEventRecord(stop_total); if (err != cudaSuccess) { printf("Error: cudaEventRecord (stop_total): %s\n", cudaGetErrorString(err)); return 1; }
    
    // Synchronize on the *last* event to make sure all are finished
    err = cudaEventSynchronize(stop_total); if (err != cudaSuccess) { printf("Error: cudaEventSynchronize: %s\n", cudaGetErrorString(err)); return 1; }

    // --- Use floats for the API call, then promote to double ---
    float temp_total, temp_kernel;
    err = cudaEventElapsedTime(&temp_total, start_total, stop_total);   if (err != cudaSuccess) { printf("Error: cudaEventElapsedTime (total): %s\n", cudaGetErrorString(err)); return 1; }
    err = cudaEventElapsedTime(&temp_kernel, start_kernel, stop_kernel); if (err != cudaSuccess) { printf("Error: cudaEventElapsedTime (kernel): %s\n", cudaGetErrorString(err)); return 1; }

    *total_time_ms = (double)temp_total;
    *kernel_time_ms = (double)temp_kernel;

    // Clean up
    cudaFree(d_img_in);
    cudaFree(d_img_out);
    cudaEventDestroy(start_total);
    cudaEventDestroy(stop_total);
    cudaEventDestroy(start_kernel);
    cudaEventDestroy(stop_kernel);

    return 0; // Success
}


// -----------------------------------------------------------------
// --- 5. MAIN FUNCTION ---
// -----------------------------------------------------------------
int main(int argc, char *argv[]) {
    if (argc != 2) {
        printf("Usage: ./cuda_gaussian_image_bin <input_image.png>\n");
        return 1;
    }

    // --- THIS IS THE FIX ---
    // Explicitly initialize the CUDA runtime context *before*
    // any other CUDA calls are made. cudaFree(0) is a standard
    // lightweight way to do this.
    cudaError_t err = cudaFree(0);
    if (err != cudaSuccess) {
        printf("FATAL ERROR: Failed to initialize CUDA context: %s\n", cudaGetErrorString(err));
        return 1;
    }
    printf("CUDA context initialized successfully.\n");
    // --- END FIX ---


    // --- 1. Load Image (Host) ---
    int width, height, channels;
    unsigned char *h_img_in_char = stbi_load(argv[1], &width, &height, &channels, 0);
    if (h_img_in_char == NULL || channels < 3) {
        printf("Error loading image.\n"); return 1;
    }
    printf("Loaded image: %d x %d with %d channels.\n", width, height, channels);
    size_t img_size = width * height * channels;
    size_t img_size_bytes = img_size * sizeof(double);

    // --- 2. Allocate Host (CPU) Buffers ---
    double *h_img_in_double = (double*)malloc(img_size_bytes);
    double *h_res_serial = (double*)malloc(img_size_bytes);
    double *h_res_parallel = (double*)malloc(img_size_bytes);
    double *h_res_gpu = (double*)malloc(img_size_bytes);
    unsigned char *h_img_out_char = (unsigned char*)malloc(img_size_bytes);

    if (!h_img_in_double || !h_res_serial || !h_res_parallel || !h_res_gpu || !h_img_out_char) {
        printf("Error: Failed to allocate host memory.\n"); return 1;
    }

    for (size_t i = 0; i < img_size; i++) {
        h_img_in_double[i] = (double)h_img_in_char[i];
    }
    
    // --- 3. Open CSV and Print Headers ---
    FILE *fp = fopen("cuda_gaussian_image_performance.csv", "w");
    if (fp == NULL) {
        printf("Error: Could not open CSV file for writing.\n"); return 1;
    }
    
    // Print CPU-related headers
    fprintf(fp, "Threads,Time_Serial_CPU(ms),Time_Parallel_CPU(ms),Speedup_CPU,Efficiency_CPU");
    
    // Print GPU-related headers
    int block_dims[] = {1, 2, 4, 8, 16, 32};
    int num_block_sizes = 6;
    for (int i = 0; i < num_block_sizes; i++) {
        fprintf(fp, ",Time_GPU_Total_%dx%d(ms),Time_GPU_Kernel_%dx%d(ms),Speedup_GPU_Total_%dx%d,Speedup_GPU_Kernel_%dx%d",
                block_dims[i], block_dims[i], block_dims[i], block_dims[i], 
                block_dims[i], block_dims[i], block_dims[i], block_dims[i]);
    }
    fprintf(fp, "\n");


    // --- 4. Run Baselines (Serial CPU & All GPU variants) ---
    
    printf("\n--- ACT 1: RUNNING BASELINES ---\n");
    printf("Running Serial CPU baseline...\n");
    double cpu_start = omp_get_wtime();
    blur_serial_cpu(height, width, channels, h_img_in_double, h_res_serial);
    double cpu_end = omp_get_wtime();
    double serial_time_ms = (cpu_end - cpu_start) * 1000.0;
    printf("  > Serial CPU Time: %.3f ms\n", serial_time_ms);

    // Arrays to store all our GPU results (NOW DOUBLES)
    double gpu_total_times[6], gpu_kernel_times[6];
    double gpu_total_speedups[6], gpu_kernel_speedups[6];
    
    // This "volatile" variable will be used to "touch" the GPU
    // result buffer, forcing the compiler to *not* optimize it away.
    volatile double dummy_read = 0.0;

    printf("Running Parallel GPU baseline (all block sizes)...\n");
    printf("\n--- GPU Performance Analysis ---\n");
    printf("%-10s  %-18s   %-18s   %-15s   %-15s   %-10s\n", 
           "Block Size", "Total Time (ms)", "Kernel Time (ms)", "Total Speedup", "Kernel Speedup", "Status");
    printf("---------------------------------------------------------------------------------------------\n");

    for (int i = 0; i < num_block_sizes; i++) {
        int dim = block_dims[i];
        
        // We MUST initialize times to a "fail" value.
        gpu_total_times[i] = -1.0;
        gpu_kernel_times[i] = -1.0;
        
        // Run the test
        int status = run_gpu_blur(height, width, channels, h_img_in_double, h_res_gpu, 
                                  dim, &gpu_total_times[i], &gpu_kernel_times[i]);
        
        const char* status_str = (status == 0) ? "OK" : "FAIL";

        // "Touch" the result buffer to prevent optimization
        if (status == 0) {
            dummy_read = h_res_gpu[0]; 
        }

        // Calculate speedups (check for zero/negative)
        gpu_total_speedups[i] = (gpu_total_times[i] > 0) ? serial_time_ms / gpu_total_times[i] : 0.0;
        gpu_kernel_speedups[i] = (gpu_kernel_times[i] > 0) ? serial_time_ms / gpu_kernel_times[i] : 0.0;

        // Print to console
        char block_name[10];
        snprintf(block_name, 10, "%dx%d", dim, dim);
        printf("%-10s  %-18.3f   %-18.3f   %-15.2fx   %-15.2fx   %-10s\n",
               block_name, gpu_total_times[i], gpu_kernel_times[i], 
               gpu_total_speedups[i], gpu_kernel_speedups[i], status_str);
    }
    
    // We print the dummy variable at the end so the compiler
    // thinks all those reads were important.
    printf("\n(Optimizer-prevention dummy read: %.3f)\n", dummy_read);


    // --- 5. Run Parallel CPU Loop (1 to 128 Threads) ---
    printf("\n--- ACT 2: RUNNING CPU SCALABILITY TEST (1-128 THREADS) ---\n");
    printf("%-7s  %-18s   %-18s   %-10s   %-10s\n", 
           "Threads", "Serial CPU(ms)", "Parallel CPU(ms)", "CPU Speedup", "CPU Effic.");
    printf("---------------------------------------------------------------------------\n");

    // --- Log Baseline (1 Thread) ---
    double baseline_speedup = 1.0;
    double baseline_efficiency = 100.0;
    
    printf("%-7d  %-18.3f   %-18.3f   %-10.2fx   %-9.2f%%\n",
           1, serial_time_ms, serial_time_ms, baseline_speedup, baseline_efficiency);
           
    // Log to CSV (Row 1)
    fprintf(fp, "%d,%.3f,%.3f,%.2f,%.2f",
            1, serial_time_ms, serial_time_ms, baseline_speedup, baseline_efficiency);
    for (int i = 0; i < num_block_sizes; i++) {
        fprintf(fp, ",%.3f,%.3f,%.2f,%.2f", 
                gpu_total_times[i], gpu_kernel_times[i], 
                gpu_total_speedups[i], gpu_kernel_speedups[i]);
    }
    fprintf(fp, "\n");

    // --- Run Loop (2 to 128 Threads) ---
    for (int threads = 2; threads <= 128; threads++) {
        double p_cpu_start = omp_get_wtime();
        blur_parallel_cpu(height, width, channels, h_img_in_double, h_res_parallel, threads);
        double p_cpu_end = omp_get_wtime();
        
        double parallel_cpu_time_ms = (p_cpu_end - p_cpu_start) * 1000.0; 
        double cpu_speedup = (parallel_cpu_time_ms > 0) ? serial_time_ms / parallel_cpu_time_ms : 0.0;
        double cpu_efficiency = cpu_speedup / threads;

        // Print to console
        printf("%-7d  %-18.3f   %-18.3f   %-10.2fx   %-9.2f%%\n",
               threads, serial_time_ms, parallel_cpu_time_ms, cpu_speedup, cpu_efficiency * 100);
               
        // Log to CSV (The rest of the rows)
        fprintf(fp, "%d,%.3f,%.3f,%.2f,%.2f",
                threads, serial_time_ms, parallel_cpu_time_ms, cpu_speedup, cpu_efficiency * 100);
        // Add the (static) GPU data to every single row for easy comparison
        for (int i = 0; i < num_block_sizes; i++) {
            fprintf(fp, ",%.3f,%.3f,%.2f,%.2f", 
                    gpu_total_times[i], gpu_kernel_times[i], 
                    gpu_total_speedups[i], gpu_kernel_speedups[i]);
        }
        fprintf(fp, "\n");
    }

    // --- 6. Clean Up & Save ---
    fclose(fp);
    printf("\nData saved to cuda_gaussian_image_performance.csv\n");

    // Save the GPU's result (from the 32x32 run, which is the last in the array)
    for (size_t i = 0; i < img_size; i++) {
        h_img_out_char[i] = clamp_to_byte(h_res_gpu[i]);
    }
    
    char out_name[256];
    char *dot = strrchr(argv[1], '.');
    if (dot) *dot = '\0';
    snprintf(out_name, 256, "%s_gaussianblur_cuda.png", argv[1]);
    if (dot) *dot = '.';

    printf("Saving GPU-blurred image (from 32x32 run) to '%s'...\n", out_name);
    stbi_write_png(out_name, width, height, channels, h_img_out_char, width * channels);

    // Final Host memory cleanup
    stbi_image_free(h_img_in_char);
    free(h_img_in_double);
    free(h_res_serial);
    free(h_res_parallel);
    free(h_res_gpu);
    free(h_img_out_char);

    return 0;
}