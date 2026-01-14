#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define N 2000

double image[N][N], result[N][N];

void blur_parallel(int threads) {
    omp_set_num_threads(threads);
#pragma omp parallel for
    for (int i = 1; i < N - 1; i++) {
        for (int j = 1; j < N - 1; j++) {
            result[i][j] = (
                image[i][j] +
                image[i-1][j] + image[i+1][j] +
                image[i][j-1] + image[i][j+1]
            ) / 5.0;
        }
    }
}

int main() {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            image[i][j] = rand() % 256;
        }
    }
    FILE *fp = fopen("performance_boxblur.csv", "w");
    fprintf(fp, "Threads,Time\n");
    for (int threads = 1; threads <= 128; threads++) { 
        double start = omp_get_wtime();
        blur_parallel(threads);
        double end = omp_get_wtime();
        double elapsed = end - start;
        printf("Threads=%d, Time=%.3f s\n", threads, elapsed);
        fprintf(fp, "%d,%.3f\n", threads, elapsed);
    }
    fclose(fp);
    return 0;
}