#include <stdio.h>
#include <stdlib.h>
#include <omp.h> // Included just for the wtime() timer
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

void blur_serial_gaussian() {
    // We start from 2 and end at N-2 to leave a 2-pixel border
    // for the 5x5 kernel (radius of 2)
    for (int i = 2; i < N - 2; i++) {
        for (int j = 2; j < N - 2; j++) {
            
            double sum = 0.0;
            
            // Apply the 5x5 kernel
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
    
    printf("Running serial 5x5 Gaussian blur...\n");
    
    double start = omp_get_wtime();
    blur_serial_gaussian();
    double end = omp_get_wtime();
    
    double elapsed = (end - start) * 1000.0; // Convert to ms
    printf("Serial Execution Time: %.2f ms\n", elapsed); // Format to 2 decimal places
    
    // Write its own result to the CSV for reference
    FILE *fp = fopen("gaussian_performance.csv", "w");
    fprintf(fp, "Threads,Time(ms),Speedup,Efficiency\n"); // Updated CSV header
    fprintf(fp, "1,%.2f,1.00,1.00\n", elapsed); // Write time in ms
    fclose(fp);

    return 0;
}