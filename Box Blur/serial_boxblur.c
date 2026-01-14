#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define N 2000

double image[N][N], result[N][N];

void blur_serial() {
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
    srand(0);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            image[i][j] = rand() % 256;
    double start = omp_get_wtime();
    blur_serial();
    double end = omp_get_wtime();
    printf("Serial Execution Time: %.3f s\n", (end - start));
    return 0;
}