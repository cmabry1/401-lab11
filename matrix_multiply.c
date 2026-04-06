/*
 * matrix_multiply.c
 *
 * This program demonstrates matrix multiplication using:
 * 1. A serial (single-threaded) approach
 * 2. A parallel approach using OpenMP
 *
 * It measures and compares execution time for both methods.
 *
 * Compile:
 *   gcc -fopenmp matrix_multiply.c -o matrix_multiply
 *
 * Run:
 *   ./matrix_multiply
 */

#include <stdio.h>    // For input/output functions
#include <stdlib.h>   // For rand() and srand()
#include <time.h>     // For seeding random numbers
#include <omp.h>      // For OpenMP functions

#define N 500   // Define matrix size (NxN)

/*
 * Function: initialize_matrix
 * --------------------------------
 * Fills a matrix with random integer values between 0 and 9.
 *
 * Parameters:
 *   matrix - 2D array to initialize
 */
void initialize_matrix(double matrix[N][N]) {
    for (int i = 0; i < N; i++) {           // Loop through rows
        for (int j = 0; j < N; j++) {       // Loop through columns
            matrix[i][j] = rand() % 10;     // Assign random value (0–9)
        }
    }
}

/*
 * Function: multiply_serial
 * --------------------------------
 * Performs matrix multiplication using a standard
 * triple nested loop (single-threaded).
 *
 * Formula:
 *   C[i][j] = sum(A[i][k] * B[k][j])
 *
 * Parameters:
 *   A, B - input matrices
 *   C    - result matrix
 */
void multiply_serial(double A[N][N], double B[N][N], double C[N][N]) {
    for (int i = 0; i < N; i++) {           // Iterate over rows of A
        for (int j = 0; j < N; j++) {       // Iterate over columns of B
            C[i][j] = 0;                   // Initialize result cell

            for (int k = 0; k < N; k++) {   // Perform dot product
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

/*
 * Function: multiply_parallel
 * --------------------------------
 * Performs matrix multiplication using OpenMP parallelization.
 *
 * The outer loop is divided among multiple threads using:
 *   #pragma omp parallel for
 *
 * Each thread computes different rows of matrix C.
 *
 * Parameters:
 *   A, B - input matrices
 *   C    - result matrix
 */
void multiply_parallel(double A[N][N], double B[N][N], double C[N][N]) {

    // Parallelize the outer loop (rows of matrix C)
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {

        for (int j = 0; j < N; j++) {
            C[i][j] = 0;                   // Initialize result cell

            for (int k = 0; k < N; k++) {   // Perform dot product
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

/*
 * Function: main
 * --------------------------------
 * Entry point of the program.
 * - Initializes matrices
 * - Runs both serial and parallel multiplication
 * - Measures execution time
 * - Displays performance comparison
 */
int main() {

    // Declare matrices (static to avoid stack overflow for large N)
    static double A[N][N], B[N][N], C[N][N];

    // Seed random number generator with current time
    srand(time(NULL));

    // Initialize matrices A and B with random values
    initialize_matrix(A);
    initialize_matrix(B);

    double start, end;   // Variables to store timing

    /* -------- Serial Execution -------- */

    // Record start time
    start = omp_get_wtime();

    // Perform serial matrix multiplication
    multiply_serial(A, B, C);

    // Record end time
    end = omp_get_wtime();

    double serial_time = end - start;

    // Print serial execution time
    printf("Serial Execution Time: %f seconds\n", serial_time);

    /* -------- Parallel Execution -------- */

    // Record start time
    start = omp_get_wtime();

    // Perform parallel matrix multiplication
    multiply_parallel(A, B, C);

    // Record end time
    end = omp_get_wtime();

    double parallel_time = end - start;

    // Print parallel execution time
    printf("Parallel Execution Time: %f seconds\n", parallel_time);

    /* -------- Performance Comparison -------- */

    // Calculate and print speedup
    printf("Speedup: %f\n", serial_time / parallel_time);

    return 0;   // End of program
}
