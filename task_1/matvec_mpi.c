#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>

#define DEFAULT_REPEATS 5

static void stop_mpi(const char *message, int rank, MPI_Comm comm) {
    if (rank == 0) {
        fprintf(stderr, "%s\n", message);
    }
    MPI_Abort(comm, 1);
}

static void *get_memory(size_t count, size_t item_size, int rank, MPI_Comm comm) {
    void *ptr;
    if (count == 0) {
        count = 1;
    }
    ptr = malloc(count * item_size);
    if (ptr == NULL) {
        stop_mpi("Memory allocation failed.", rank, comm);
    }
    return ptr;
}

static void split_range(int n, int parts, int *counts, int *offsets) {
    int i;
    int pos = 0;
    for (i = 0; i < parts; ++i) {
        counts[i] = n / parts;
        if (i < n % parts) {
            ++counts[i];
        }
        offsets[i] = pos;
        pos += counts[i];
    }
}

static void make_data(double *a, double *x, int n) {
    int i, j;
    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            long long value = (i * 17LL + j * 13LL + (i * 1LL * j) % 97) % 1000;
            a[(size_t)i * n + j] = (double)value / 1000.0 - 0.5;
        }
    }
    for (j = 0; j < n; ++j) {
        x[j] = (double)((j * 31LL + 7) % 1000) / 1000.0 - 0.5;
    }
}

static void serial_matvec(const double *a, const double *x, double *y, int n) {
    int i, j;
    for (i = 0; i < n; ++i) {
        double sum = 0.0;
        for (j = 0; j < n; ++j) {
            sum += a[(size_t)i * n + j] * x[j];
        }
        y[i] = sum;
    }
}

static void rows_matvec(const double *a, double *x, double *y, int n, int rank, int size, MPI_Comm comm) {
    int i, j;
    int local_rows;
    int *row_counts = get_memory((size_t)size, sizeof(int), rank, comm);
    int *row_offsets = get_memory((size_t)size, sizeof(int), rank, comm);
    int *a_counts = get_memory((size_t)size, sizeof(int), rank, comm);
    int *a_offsets = get_memory((size_t)size, sizeof(int), rank, comm);
    double *local_a;
    double *local_y;
    split_range(n, size, row_counts, row_offsets);
    for (i = 0; i < size; ++i) {
        a_counts[i] = row_counts[i] * n;
        a_offsets[i] = row_offsets[i] * n;
    }
    local_rows = row_counts[rank];
    local_a = get_memory((size_t)local_rows * n, sizeof(double), rank, comm);
    local_y = get_memory((size_t)local_rows, sizeof(double), rank, comm);
    MPI_Scatterv(a, a_counts, a_offsets, MPI_DOUBLE, local_a, a_counts[rank], MPI_DOUBLE, 0, comm);
    MPI_Bcast(x, n, MPI_DOUBLE, 0, comm);
    for (i = 0; i < local_rows; ++i) {
        double sum = 0.0;
        for (j = 0; j < n; ++j) {
            sum += local_a[(size_t)i * n + j] * x[j];
        }
        local_y[i] = sum;
    }
    MPI_Gatherv(local_y, local_rows, MPI_DOUBLE, y, row_counts, row_offsets, MPI_DOUBLE, 0, comm);
    free(local_a);
    free(local_y);
    free(row_counts);
    free(row_offsets);
    free(a_counts);
    free(a_offsets);
}

static void columns_matvec(const double *a, double *x, double *y, int n, int rank, int size, MPI_Comm comm) {
    int i, j, p;
    int local_cols;
    int *col_counts = get_memory((size_t)size, sizeof(int), rank, comm);
    int *col_offsets = get_memory((size_t)size, sizeof(int), rank, comm);
    int *a_counts = get_memory((size_t)size, sizeof(int), rank, comm);
    int *a_offsets = get_memory((size_t)size, sizeof(int), rank, comm);
    double *packed_a = NULL;
    double *local_a;
    double *local_x;
    double *part_y;
    split_range(n, size, col_counts, col_offsets);
    for (p = 0; p < size; ++p) {
        a_counts[p] = n * col_counts[p];
    }
    if (rank == 0) {
        int pos = 0;
        packed_a = get_memory((size_t)n * n, sizeof(double), rank, comm);
        for (p = 0; p < size; ++p) {
            a_offsets[p] = pos;
            for (i = 0; i < n; ++i) {
                for (j = 0; j < col_counts[p]; ++j) {
                    packed_a[pos++] = a[(size_t)i * n + col_offsets[p] + j];
                }
            }
        }
    }
    local_cols = col_counts[rank];
    local_a = get_memory((size_t)n * local_cols, sizeof(double), rank, comm);
    local_x = get_memory((size_t)local_cols, sizeof(double), rank, comm);
    part_y = get_memory((size_t)n, sizeof(double), rank, comm);
    MPI_Scatterv(packed_a, a_counts, a_offsets, MPI_DOUBLE, local_a, a_counts[rank], MPI_DOUBLE, 0, comm);
    MPI_Scatterv(x, col_counts, col_offsets, MPI_DOUBLE, local_x, local_cols, MPI_DOUBLE, 0, comm);
    for (i = 0; i < n; ++i) {
        double sum = 0.0;
        for (j = 0; j < local_cols; ++j) {
            sum += local_a[(size_t)i * local_cols + j] * local_x[j];
        }
        part_y[i] = sum;
    }
    MPI_Reduce(part_y, y, n, MPI_DOUBLE, MPI_SUM, 0, comm);
    free(packed_a);
    free(local_a);
    free(local_x);
    free(part_y);
    free(col_counts);
    free(col_offsets);
    free(a_counts);
    free(a_offsets);
}

static void blocks_matvec(const double *a, double *x, double *y, int n, int rank, int size, MPI_Comm comm) {
    int dims[2] = {0, 0};
    int process_row, process_col;
    int process_rows, process_cols;
    int i, j, r, c;
    int local_rows, local_cols;
    int *row_counts, *row_offsets;
    int *col_counts, *col_offsets;
    int *a_counts, *a_offsets;
    double *packed_a = NULL;
    double *local_a, *local_x, *part_y, *block_y;
    MPI_Comm row_comm, col_comm;
    MPI_Dims_create(size, 2, dims);
    process_rows = dims[0];
    process_cols = dims[1];
    process_row = rank / process_cols;
    process_col = rank % process_cols;
    MPI_Comm_split(comm, process_row, process_col, &row_comm);
    MPI_Comm_split(comm, process_col, process_row, &col_comm);
    row_counts = get_memory((size_t)process_rows, sizeof(int), rank, comm);
    row_offsets = get_memory((size_t)process_rows, sizeof(int), rank, comm);
    col_counts = get_memory((size_t)process_cols, sizeof(int), rank, comm);
    col_offsets = get_memory((size_t)process_cols, sizeof(int), rank, comm);
    a_counts = get_memory((size_t)size, sizeof(int), rank, comm);
    a_offsets = get_memory((size_t)size, sizeof(int), rank, comm);
    split_range(n, process_rows, row_counts, row_offsets);
    split_range(n, process_cols, col_counts, col_offsets);
    if (rank == 0) {
        int pos = 0;
        packed_a = get_memory((size_t)n * n, sizeof(double), rank, comm);
        for (r = 0; r < process_rows; ++r) {
            for (c = 0; c < process_cols; ++c) {
                int p = r * process_cols + c;
                a_counts[p] = row_counts[r] * col_counts[c];
                a_offsets[p] = pos;
                for (i = 0; i < row_counts[r]; ++i) {
                    for (j = 0; j < col_counts[c]; ++j) {
                        packed_a[pos++] = a[(size_t)(row_offsets[r] + i) * n
                                            + col_offsets[c] + j];
                    }
                }
            }
        }
    } 
    else {
        for (r = 0; r < process_rows; ++r) {
            for (c = 0; c < process_cols; ++c) {
                int p = r * process_cols + c;
                a_counts[p] = row_counts[r] * col_counts[c];
                a_offsets[p] = 0;
            }
        }
    }
    local_rows = row_counts[process_row];
    local_cols = col_counts[process_col];
    local_a = get_memory((size_t)local_rows * local_cols, sizeof(double), rank, comm);
    local_x = get_memory((size_t)local_cols, sizeof(double), rank, comm);
    part_y = get_memory((size_t)local_rows, sizeof(double), rank, comm);
    block_y = get_memory((size_t)local_rows, sizeof(double), rank, comm);
    MPI_Scatterv(packed_a, a_counts, a_offsets, MPI_DOUBLE, local_a, local_rows * local_cols, MPI_DOUBLE, 0, comm);
    if (process_row == 0) {
        MPI_Scatterv(x, col_counts, col_offsets, MPI_DOUBLE, local_x, local_cols, MPI_DOUBLE, 0, row_comm);
    }
    MPI_Bcast(local_x, local_cols, MPI_DOUBLE, 0, col_comm);
    for (i = 0; i < local_rows; ++i) {
        double sum = 0.0;
        for (j = 0; j < local_cols; ++j) {
            sum += local_a[(size_t)i * local_cols + j] * local_x[j];
        }
        part_y[i] = sum;
    }
    MPI_Reduce(part_y, block_y, local_rows, MPI_DOUBLE, MPI_SUM, 0, row_comm);
    if (process_col == 0) {
        MPI_Gatherv(block_y, local_rows, MPI_DOUBLE,
                    y, row_counts, row_offsets, MPI_DOUBLE, 0, col_comm);
    }
    free(packed_a);
    free(local_a);
    free(local_x);
    free(part_y);
    free(block_y);
    free(row_counts);
    free(row_offsets);
    free(col_counts);
    free(col_offsets);
    free(a_counts);
    free(a_offsets);
    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&col_comm);
}

typedef void (*matvec_method)(const double *, double *, double *, int, int, int, MPI_Comm);

static double measure_method(matvec_method method, const double *a, double *x, double *y, int n, int repeats, int rank, int size) {
    int rep;
    double total = 0.0;
    for (rep = 0; rep < repeats; ++rep) {
        double start, local_time, longest = 0.0;
        MPI_Barrier(MPI_COMM_WORLD);
        start = MPI_Wtime();
        method(a, x, y, n, rank, size, MPI_COMM_WORLD);
        local_time = MPI_Wtime() - start;
        MPI_Reduce(&local_time, &longest, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            total += longest;
        }
    }
    return rank == 0 ? total / repeats : 0.0;
}

static double measure_serial(const double *a, const double *x, double *y, int n, int repeats, int rank) {
    int rep;
    double seconds = 0.0;
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        double start = MPI_Wtime();
        for (rep = 0; rep < repeats; ++rep) {
            serial_matvec(a, x, y, n);
        }
        seconds = (MPI_Wtime() - start) / repeats;
    }
    MPI_Bcast(&seconds, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    return seconds;
}

static double max_error(const double *actual, const double *expected, int n) {
    int i;
    double result = 0.0;
    for (i = 0; i < n; ++i) {
        double diff = fabs(actual[i] - expected[i]);
        if (diff > result) {
            result = diff;
        }
    }
    return result;
}

static int parse_positive(const char *s, int *value) {
    char *end;
    long parsed = strtol(s, &end, 10);
    if (*s == '\0' || *end != '\0' || parsed <= 0 || parsed > INT_MAX) {
        return 0;
    }
    *value = (int)parsed;
    return 1;
}

static FILE *open_results(const char *file_name) {
    FILE *file = fopen(file_name, "a+");
    long length;
    if (file == NULL) {
        return NULL;
    }
    fseek(file, 0, SEEK_END);
    length = ftell(file);
    if (length == 0) {
        fprintf(file, "n,processes,algorithm,serial_sec,parallel_sec,speedup,efficiency,max_error\n");
    }
    return file;
}

int main(int argc, char **argv) {
    int rank, size;
    int repeats = DEFAULT_REPEATS;
    int *sizes = NULL;
    int size_count = 0;
    int capacity = 0;
    int i, arg;
    const char *output_name = "result.csv";
    FILE *results = NULL;
    int default_sizes[] = {256, 512, 1024};
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (arg = 1; arg < argc; ++arg) {
        if (strcmp(argv[arg], "-r") == 0 || strcmp(argv[arg], "--repeats") == 0) {
            if (++arg >= argc || !parse_positive(argv[arg], &repeats)) {
                stop_mpi("A positive number of repetitions must follow -r.", rank, MPI_COMM_WORLD);
            }
        } 
        else if (strcmp(argv[arg], "-o") == 0 || strcmp(argv[arg], "--output") == 0) {
            if (++arg >= argc) {
                stop_mpi("A CSV file name must follow -o.", rank, MPI_COMM_WORLD);
            }
            output_name = argv[arg];
        } 
        else if (strcmp(argv[arg], "-h") == 0 || strcmp(argv[arg], "--help") == 0) {
            if (rank == 0) {
                printf("Usage: mpiexec -n P matvec_mpi.exe [-r repeats] [-o file.csv] N1 N2 ...\n");
                printf("Default settings: matrix sizes 256, 512, 1024; repetitions: %d; output file: result.csv.\n", DEFAULT_REPEATS);
            }
            MPI_Finalize();
            return 0;
        } 
        else {
            int n = 0;
            if (!parse_positive(argv[arg], &n)) {
                stop_mpi("Matrix size must be a positive integer.", rank, MPI_COMM_WORLD);
            }
            if (size_count == capacity) {
                int new_capacity = capacity == 0 ? 8 : capacity * 2;
                int *new_sizes = realloc(sizes, (size_t)new_capacity * sizeof(int));
                if (new_sizes == NULL) {
                    stop_mpi("Failed to allocate memory for the matrix size list.", rank, MPI_COMM_WORLD);
                }
                sizes = new_sizes;
                capacity = new_capacity;
            }
            sizes[size_count++] = n;
        }
    }
    if (size_count == 0) {
        size_count = (int)(sizeof(default_sizes) / sizeof(default_sizes[0]));
        sizes = get_memory((size_t)size_count, sizeof(int), rank, MPI_COMM_WORLD);
        memcpy(sizes, default_sizes, sizeof(default_sizes));
    }
    if (rank == 0) {
        results = open_results(output_name);
        if (results == NULL) {
            stop_mpi("Failed to open the results file.", rank, MPI_COMM_WORLD);
        }
    }
    for (i = 0; i < size_count; ++i) {
        int n = sizes[i];
        size_t matrix_elements;
        double *a = NULL;
        double *x;
        double *y = NULL;
        double *reference = NULL;
        double serial_seconds;
        double parallel_seconds;
        double error;
        double speedup, efficiency;
        int algo;
        const char *names[] = {"rows", "columns", "blocks"};
        matvec_method methods[] = {rows_matvec, columns_matvec, blocks_matvec};
        if ((long long)n * n > INT_MAX) {
            stop_mpi("Matrix is too large: the number of elements must fit into an int for MPI.",
                     rank, MPI_COMM_WORLD);
        }
        matrix_elements = (size_t)n * (size_t)n;
        x = get_memory((size_t)n, sizeof(double), rank, MPI_COMM_WORLD);
        if (rank == 0) {
            a = get_memory(matrix_elements, sizeof(double), rank, MPI_COMM_WORLD);
            y = get_memory((size_t)n, sizeof(double), rank, MPI_COMM_WORLD);
            reference = get_memory((size_t)n, sizeof(double), rank, MPI_COMM_WORLD);
            make_data(a, x, n);
        }
        serial_seconds = measure_serial(a, x, reference, n, repeats, rank);
        for (algo = 0; algo < 3; ++algo) {
            parallel_seconds = measure_method(methods[algo], a, x, y, n, repeats, rank, size);
            if (rank == 0) {
                error = max_error(y, reference, n);
                speedup = parallel_seconds > 0.0 ? serial_seconds / parallel_seconds : 0.0;
                efficiency = speedup / size;
                fprintf(results, "%d,%d,%s,%.9f,%.9f,%.6f,%.6f,%.12g\n", n, size, names[algo], serial_seconds, parallel_seconds, speedup, efficiency, error);
                fflush(results);
                printf("N=%d, processes=%d, %-7s: time %.6f s, speedup %.3f, max_error %.3g\n", n, size, names[algo], parallel_seconds, speedup, error);
            }
        }
        free(a);
        free(x);
        free(y);
        free(reference);
    }
    if (rank == 0) {
        fclose(results);
        printf("Results saved to %s\n", output_name);
    }
    free(sizes);
    MPI_Finalize();
    return 0;
}