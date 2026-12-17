#include <mpi.h>

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _MSC_VER
#define restrict __restrict
#endif

enum { ROW, COLUMN };
enum { A_TAG, B_TAG };
enum { SIZE, REPEATS, CHECK, OPTION_COUNT };

typedef struct {
    double *a;
    double *b;
    double *c;
} Matrices;

typedef struct {
    MPI_Comm comm;
    int side;
    int coords[2];
    int block_side;
    int block_elements;
} Grid;

static int positive_int(const char *text)
{
    char *end;
    errno = 0;
    const long value = strtol(text, &end, 10);
    if (errno || end == text || *end != '\0' || value < 1 || value > INT_MAX) {
        return 0;
    }
    return (int)value;
}

static int parse_options(int argc, char *argv[], int options[OPTION_COUNT])
{
    if (argc < 2) {
        return 0;
    }
    options[SIZE] = positive_int(argv[1]);
    options[REPEATS] = 1;
    int next_arg = 2;
    if (next_arg < argc && strcmp(argv[next_arg], "--check") != 0) {
        options[REPEATS] = positive_int(argv[next_arg++]);
    }
    if (next_arg < argc && strcmp(argv[next_arg], "--check") == 0) {
        options[CHECK] = 1;
        ++next_arg;
    }
    return next_arg == argc && options[SIZE] && options[REPEATS];
}

static void *allocate_array(size_t count, size_t element_size, MPI_Comm comm)
{
    void *data = count <= SIZE_MAX / element_size ? malloc(count * element_size) : NULL;
    if (data == NULL) {
        int rank;
        MPI_Comm_rank(comm, &rank);
        fprintf(stderr, "Rank %d: cannot allocate %zu elements of %zu bytes.\n",
                rank, count, element_size);
        MPI_Abort(comm, EXIT_FAILURE);
        exit(EXIT_FAILURE);
    }
    return data;
}

static Matrices allocate_matrices(size_t elements, MPI_Comm comm)
{
    Matrices matrices = {
        allocate_array(elements, sizeof(double), comm),
        allocate_array(elements, sizeof(double), comm),
        allocate_array(elements, sizeof(double), comm)
    };
    return matrices;
}

static void free_matrices(Matrices matrices)
{
    free(matrices.a);
    free(matrices.b);
    free(matrices.c);
}

static void fill_matrix(double *matrix, int size, int stride, uint32_t seed)
{
    memset(matrix, 0, (size_t)stride * stride * sizeof(*matrix));
    for (int row = 0; row < size; ++row) {
        double *matrix_row = matrix + (size_t)row * stride;
        for (int col = 0; col < size; ++col) {
            seed = seed * UINT32_C(1664525) + UINT32_C(1013904223);
            matrix_row[col] = (int)(seed % 17) - 8;
        }
    }
}

static MPI_Datatype create_block_type(int block_side, int matrix_side)
{
    MPI_Datatype strided_block, block;
    MPI_Type_vector(block_side, block_side, matrix_side, MPI_DOUBLE, &strided_block);
    /* One displacement unit moves the start of the block by one block width. */
    MPI_Type_create_resized(strided_block, 0, (MPI_Aint)block_side * sizeof(double), &block);
    MPI_Type_commit(&block);
    MPI_Type_free(&strided_block);
    return block;
}

static void shift_block(double *block, const Grid *grid, int direction, int offset, int tag)
{
    if (offset == 0) {
        return;
    }
    int source, destination;
    MPI_Cart_shift(grid->comm, direction, offset, &source, &destination);
    MPI_Sendrecv_replace(block, grid->block_elements, MPI_DOUBLE, destination, tag,
                         source, tag, grid->comm, MPI_STATUS_IGNORE);
}

static void multiply_add(const double *restrict a, const double *restrict b,
                         double *restrict c, int side)
{
    for (int row = 0; row < side; ++row) {
        const double *a_row = a + (size_t)row * side;
        double *c_row = c + (size_t)row * side;
        for (int k = 0; k < side; ++k) {
            const double *b_row = b + (size_t)k * side;
            const double factor = a_row[k];
            for (int col = 0; col < side; ++col) {
                c_row[col] += factor * b_row[col];
            }
        }
    }
}

static void cannon_multiply(Matrices local, const Grid *grid)
{
    shift_block(local.a, grid, COLUMN, -grid->coords[ROW], A_TAG);
    shift_block(local.b, grid, ROW, -grid->coords[COLUMN], B_TAG);

    for (int step = 0; step < grid->side; ++step) {
        multiply_add(local.a, local.b, local.c, grid->block_side);
        if (step + 1 < grid->side) {
            shift_block(local.a, grid, COLUMN, -1, A_TAG);
            shift_block(local.b, grid, ROW, -1, B_TAG);
        }
    }
}

static double measure(const Grid *grid, Matrices global, Matrices local,
                      MPI_Datatype block, const int *counts, const int *displacements)
{
    memset(local.c, 0, (size_t)grid->block_elements * sizeof(*local.c));
    MPI_Barrier(grid->comm);
    const double start = MPI_Wtime();

    MPI_Scatterv(global.a, counts, displacements, block, local.a,
                 grid->block_elements, MPI_DOUBLE, 0, grid->comm);
    MPI_Scatterv(global.b, counts, displacements, block, local.b,
                 grid->block_elements, MPI_DOUBLE, 0, grid->comm);
    cannon_multiply(local, grid);
    MPI_Gatherv(local.c, grid->block_elements, MPI_DOUBLE, global.c,
                counts, displacements, block, 0, grid->comm);

    const double elapsed = MPI_Wtime() - start;
    double max_elapsed = 0.0;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, grid->comm);
    return max_elapsed;
}

static int verify_product(Matrices global, int size, int stride, MPI_Comm comm)
{
    double *b_transposed = allocate_array((size_t)size * size, sizeof(double), comm);
    for (int row = 0; row < size; ++row) {
        for (int col = 0; col < size; ++col) {
            b_transposed[(size_t)col * size + row] = global.b[(size_t)row * stride + col];
        }
    }

    for (int row = 0; row < stride; ++row) {
        const double *a_row = global.a + (size_t)row * stride;
        const double *c_row = global.c + (size_t)row * stride;
        for (int col = 0; col < stride; ++col) {
            double expected = 0.0;
            if (row < size && col < size) {
                const double *b_col = b_transposed + (size_t)col * size;
                for (int k = 0; k < size; ++k) {
                    expected += a_row[k] * b_col[k];
                }
            }
            /* Products and partial sums of the generated integers are exact in double. */
            if (c_row[col] != expected) {
                fprintf(stderr, "C[%d,%d]: expected %.0f, got %.17g.\n",
                        row, col, expected, c_row[col]);
                free(b_transposed);
                return 0;
            }
        }
    }
    free(b_transposed);
    return 1;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    int options[OPTION_COUNT] = {0};
    if (rank == 0 && !parse_options(argc, argv, options)) {
        fprintf(stderr, "Usage: %s N [repeats] [--check]\n", argv[0]);
        options[SIZE] = 0;
    }
    MPI_Bcast(options, OPTION_COUNT, MPI_INT, 0, MPI_COMM_WORLD);

    int dims[2] = {0, 0};
    MPI_Dims_create(processes, 2, dims);
    if (!options[SIZE] || dims[ROW] != dims[COLUMN]) {
        if (rank == 0 && options[SIZE]) {
            fprintf(stderr, "The process count must be a perfect square (got %d).\n", processes);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    Grid grid = {.side = dims[ROW]};
    const int size = options[SIZE];
    grid.block_side = size / grid.side + (size % grid.side != 0);
    const int64_t padded = (int64_t)grid.block_side * grid.side;
    if (padded > INT_MAX / padded) {
        if (rank == 0) {
            fprintf(stderr, "The padded matrix is too large for MPI int counts.\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    const int matrix_side = (int)padded;
    grid.block_elements = grid.block_side * grid.block_side;

    int periods[2] = {1, 1};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &grid.comm);
    MPI_Comm_rank(grid.comm, &rank);
    MPI_Cart_coords(grid.comm, rank, 2, grid.coords);

    const Matrices local = allocate_matrices(grid.block_elements, grid.comm);
    MPI_Datatype block = create_block_type(grid.block_side, matrix_side);
    Matrices global = {0};
    int *counts = NULL;
    int *displacements = NULL;
    double *times = NULL;
    const int repeats = options[REPEATS];
    if (rank == 0) {
        global = allocate_matrices((size_t)matrix_side * matrix_side, grid.comm);
        fill_matrix(global.a, size, matrix_side, UINT32_C(20261217));
        fill_matrix(global.b, size, matrix_side, UINT32_C(1034298127));
        counts = allocate_array(processes, sizeof(*counts), grid.comm);
        displacements = allocate_array(processes, sizeof(*displacements), grid.comm);
        times = allocate_array(repeats, sizeof(*times), grid.comm);
        for (int peer = 0; peer < processes; ++peer) {
            int coords[2];
            MPI_Cart_coords(grid.comm, peer, 2, coords);
            counts[peer] = 1;
            displacements[peer] = coords[ROW] * matrix_side + coords[COLUMN];
        }
    }

    measure(&grid, global, local, block, counts, displacements); /* Warm-up. */
    for (int repeat = 0; repeat < repeats; ++repeat) {
        const double elapsed = measure(&grid, global, local, block, counts, displacements);
        if (rank == 0) {
            times[repeat] = elapsed;
        }
    }

    int success = 1;
    if (rank == 0) {
        if (options[CHECK]) {
            success = verify_product(global, size, matrix_side, grid.comm);
        }
        if (success) {
            puts("size,padded_size,processes,repeat,seconds");
            for (int repeat = 0; repeat < repeats; ++repeat) {
                printf("%d,%d,%d,%d,%.12f\n", size, matrix_side, processes, repeat + 1, times[repeat]);
            }
        }
    }
    MPI_Bcast(&success, 1, MPI_INT, 0, grid.comm);

    free(times);
    free(displacements);
    free(counts);
    free_matrices(global);
    free_matrices(local);
    MPI_Type_free(&block);
    MPI_Comm_free(&grid.comm);
    MPI_Finalize();
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
