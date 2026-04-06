/*
 * matrix_multiply.c
 *
 * Demonstrates matrix multiplication with and without OpenMP.
 * Measures execution time for both versions.
 *
 * Compile:
 *   gcc -fopenmp matrix_multiply.c -o matrix_multiply
 *
 * Run:
 *   ./matrix_multiply
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

#define N 500   // Matrix size (NxN). Adjust for testing.

/* Function to initialize matrix with random values */
void initialize_matrix(double matrix[N][N]) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            matrix[i][j] = rand() % 10;  // values between 0–9
        }
    }
}

/* Serial matrix multiplication */
void multiply_serial(double A[N][N], double B[N][N], double C[N][N]) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            C[i][j] = 0;
            for (int k = 0; k < N; k++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

/* Parallel matrix multiplication using OpenMP */
void multiply_parallel(double A[N][N], double B[N][N], double C[N][N]) {

    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            C[i][j] = 0;
            for (int k = 0; k < N; k++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

int main() {
    static double A[N][N], B[N][N], C[N][N];

    srand(time(NULL));

    /* Initialize matrices */
    initialize_matrix(A);
    initialize_matrix(B);

    double start, end;

    /* ---- Serial Execution ---- */
    start = omp_get_wtime();
    multiply_serial(A, B, C);
    end = omp_get_wtime();

    double serial_time = end - start;
    printf("Serial Execution Time: %f seconds\n", serial_time);

    /* ---- Parallel Execution ---- */
    start = omp_get_wtime();
    multiply_parallel(A, B, C);
    end = omp_get_wtime();

    double parallel_time = end - start;
    printf("Parallel Execution Time: %f seconds\n", parallel_time);

    /* ---- Speedup ---- */
    printf("Speedup: %f\n", serial_time / parallel_time);

    return 0;
}
