#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define N 2000

double image[N][N], result[N][N];

// A 5x5 Gaussian kernel (sigma=1)
double kernel[5][5] = {
    {1,  4,  7,  4,  1},
    {4, 16, 26, 16,  4},
    {7, 26, 41, 26,  7},
    {4, 16, 26, 16,  4},
    {1,  4,  7,  4,  1}
};
double kernel_sum = 273.0;

// SERIAL version to get a baseline time
void blur_serial_gaussian() {
    for (int i = 2; i < N - 2; i++) {
        for (int j = 2; j < N - 2; j++) {
            double sum = 0.0;
            for (int x = -2; x <= 2; x++) {
                for (int y = -2; y <= 2; y++) {
                    sum += image[i + x][j + y] * kernel[x + 2][y + 2];
                }
            }
            result[i][j] = sum / kernel_sum;
        }
    }
}

// PARALLEL version
void blur_parallel_gaussian(int threads) {
    omp_set_num_threads(threads);

    #pragma omp parallel for collapse(2)
    for (int i = 2; i < N - 2; i++) {
        for (int j = 2; j < N - 2; j++) {
            
            double sum = 0.0; 
            
            for (int x = -2; x <= 2; x++) {
                for (int y = -2; y <= 2; y++) {
                    sum += image[i + x][j + y] * kernel[x + 2][y + 2];
                }
            }
            result[i][j] = sum / kernel_sum;
        }
    }
}

int main() {
    // Initialize image with random data
    srand(0);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            image[i][j] = rand() % 256;
    
    FILE *fp = fopen("gaussian_performance.csv", "w");
    // Updated CSV header
    fprintf(fp, "Threads,Time(ms),Speedup,Efficiency\n");

    // --- Step 1: Run Serial Baseline ---
    printf("Running serial baseline (1 thread)...\n");
    double start_serial = omp_get_wtime();
    blur_serial_gaussian();
    double end_serial = omp_get_wtime();
    
    double serial_time_ms = (end_serial - start_serial) * 1000.0;
    double baseline_speedup = 1.0;
    double baseline_efficiency = 1.0;

    // --- ADDED: Readable console header ---
    printf("\n--- Performance Results ---\n");
    printf("%-7s  %10s   %7s   %10s\n", "Threads", "Time(ms)", "Speedup", "Efficiency");
    printf("---------------------------------------------------\n");

    // Updated console output (aligned)
    printf("%-7d  %10.2f   %7.2fx   %9.2f%%\n", 
           1, serial_time_ms, baseline_speedup, baseline_efficiency * 100);
           
    // Updated CSV output (time in ms)
    fprintf(fp, "1,%.2f,%.2f,%.2f\n", 
            serial_time_ms, baseline_speedup, baseline_efficiency);

    // --- Step 2: Run Parallel Tests ---
    // (Start from 2 threads, since we already did 1)
    for (int threads = 2; threads <= 128; threads++) {
        
        double start = omp_get_wtime();
        blur_parallel_gaussian(threads);
        double end = omp_get_wtime();
        
        double parallel_time_ms = (end - start) * 1000.0;
        // Use the original 'serial_time_ms' for speedup calculation
        double speedup = serial_time_ms / parallel_time_ms; 
        double efficiency = speedup / threads;

        // Updated console output (aligned)
        printf("%-7d  %10.2f   %7.2fx   %9.2f%%\n", 
               threads, parallel_time_ms, speedup, efficiency * 100);
               
        // Updated CSV output (time in ms)
        fprintf(fp, "%d,%.2f,%.2f,%.2f\n", 
                threads, parallel_time_ms, speedup, efficiency);
    }

    fclose(fp);
    printf("\nData saved to gaussian_performance.csv\n");
    return 0;
}