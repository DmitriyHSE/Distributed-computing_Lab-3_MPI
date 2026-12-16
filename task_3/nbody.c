#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<string.h>
#include<mpi.h>

const double t_step = 3600.0; //= 1 hour (in seconds)
const double G = 6.67430e-11; // m^3 / (kg * s^2)

typedef struct {
    double m; // mass
    double x, y; // position
    double vx, vy; // velosities
} Body; 

typedef struct {
    double fx, fy; 
} Force;

void Build_mpi_type_body(double *m, double *x, double *y, double *vx, double *vy, MPI_Datatype *mpi_derived_datatype){
    int array_of_block_lenghts[5] = {1,1,1,1,1};
    MPI_Aint m_ad, x_ad, y_ad, vx_ad, vy_ad;
    MPI_Get_address(m, &m_ad);
    MPI_Get_address(x, &x_ad);
    MPI_Get_address(y, &y_ad);
    MPI_Get_address(vx, &vx_ad);
    MPI_Get_address(vy, &vy_ad);
    MPI_Aint array_of_displacements[5] = {0, x_ad - m_ad, y_ad - m_ad, vx_ad - m_ad, vy_ad - m_ad};
    MPI_Datatype array_of_types[5] = {MPI_DOUBLE, MPI_DOUBLE,MPI_DOUBLE, MPI_DOUBLE, MPI_DOUBLE};
    MPI_Type_create_struct(5, array_of_block_lenghts, array_of_displacements, array_of_types, mpi_derived_datatype);
    MPI_Type_commit(mpi_derived_datatype);

}

void Build_mpi_type_force(double *fx, double *fy, MPI_Datatype *mpi_derived_datatype){
    int array_of_block_lenghts[2] = {1,1};
    MPI_Aint fx_ad, fy_ad;
    MPI_Get_address(fx, &fx_ad);
    MPI_Get_address(fy, &fy_ad);
    MPI_Aint array_of_displacements[2] = {0, fy_ad - fx_ad};
    MPI_Datatype array_of_types[2] = {MPI_DOUBLE, MPI_DOUBLE};
    MPI_Type_create_struct(2, array_of_block_lenghts, array_of_displacements, array_of_types, mpi_derived_datatype);
    MPI_Type_commit(mpi_derived_datatype);
}

void force_sum(void *invec, void *inoutvec, int *len, MPI_Datatype *datatype){
    Force *in = invec;
    Force *inout = inoutvec;

    for (int i = 0; i < *len; i++){
        inout[i].fx = inout[i].fx + in[i].fx;
        inout[i].fy = inout[i].fy + in[i].fy;
    }
}

int main(int argc, char** argv){

    double t_end;
    int n;
    double t_curr = 0.0;
    FILE *input = NULL;
    FILE *output = NULL;

    int comm_sz;
    int my_rank;

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz); // num of processes
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank); 

    if (my_rank == 0){
         // check correct cmd launch
        if (argc != 3) {
            fprintf(stderr, "Correct usage: %s input.txt t_end\n", argv[0]);
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        // try to open file
        input = fopen(argv[1], "r");
        if (input == NULL){
            perror("Cannot open input");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        // read t_end parameter
        char *end;
        t_end = strtod(argv[2], &end);
        if (end == argv[2] || *end != '\0' || !isfinite(t_end) || t_end < 0){
            fprintf(stderr, "Invalide end time\n");
            fclose(input);
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        MPI_Bcast(&t_end, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        // read first line of the file
        
        if (fscanf(input, "%d", &n) != 1 || n <= 0){
            fprintf(stderr, "Invalid number of bodies\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    else {
        MPI_Bcast(&t_end, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    
    Body *bodies = malloc(n * sizeof(*bodies));
    if (bodies == NULL) {
        fprintf(stderr, "Cannot allocate memory\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Datatype body_struct;

    if (my_rank == 0){
        // read n bodies from the file and broadcast them to the the processes
        for (int i=0; i<n; ++i){

            int counter = fscanf(input, "%lf %lf %lf %*lf %lf %lf %*lf",
                &bodies[i].m,
                &bodies[i].x,
                &bodies[i].y,
                &bodies[i].vx,
                &bodies[i].vy
            );
            if (counter != 5){
                fprintf(stderr, "Invalid body %d\n", i+1);
                free(bodies);
                fclose(input);
                MPI_Abort(MPI_COMM_WORLD, 1);
                return 1;
            }
        }
        fclose(input);
    }
    // each process has a copy of all bodies
    Build_mpi_type_body(&bodies[0].m, &bodies[0].x, &bodies[0].y, &bodies[0].vx, &bodies[0].vy, &body_struct);
    MPI_Bcast(bodies, n, body_struct, 0, MPI_COMM_WORLD);

    if (my_rank == 0){
        // Prepare output file for writing coordinates
        output = fopen("output_coordinates.csv", "w");
        if (output == NULL){
            perror("Error opening output file");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        // starting coordinates
        fprintf(output, "%lf", t_curr);
        for(int i = 0; i < n; ++i)
            fprintf(output, ";%lf;%lf", bodies[i].x, bodies[i].y);
        fprintf(output, "\n");
    }

    // create main array of forces for each body
    Force *main_forces = calloc(n, sizeof(*main_forces)); // all forces equal zero
    if (main_forces == NULL) {
        fprintf(stderr, "Cannot allocate forces\n");
        free(bodies);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    Force *local_forces = calloc(n, sizeof(*local_forces));
        if (local_forces == NULL) {
        fprintf(stderr, "Cannot allocate forces\n");
        free(bodies);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    MPI_Datatype force_struct;
    Build_mpi_type_force(&main_forces[0].fx, &main_forces[0].fy, &force_struct);

    MPI_Op force_sum_op;
    MPI_Op_create(force_sum, 1, &force_sum_op);
        
    while(t_curr < t_end){
        double h = fmin(t_step, t_end - t_curr);
        
        memset(local_forces, 0, n * sizeof(*local_forces)); 
        for (int i = my_rank; i < n; i+=comm_sz){
            for (int j = i+1; j < n; ++j){
                double dx = bodies[j].x - bodies[i].x;
                double dy = bodies[j].y - bodies[i].y;
                double r = sqrt(dx*dx + dy*dy);
                if (r == 0){
                    fprintf(stderr, "Division by zero");
                    MPI_Abort(MPI_COMM_WORLD, 1);
                    return 1;}
                double force_x, force_y;
                // Global gravitation law (with 3rd Newton's law)
                force_x = G * bodies[i].m * bodies[j].m * dx / (r*r*r);  
                force_y = G * bodies[i].m * bodies[j].m * dy / (r*r*r);
                local_forces[i].fx += force_x;
                local_forces[i].fy += force_y;
                local_forces[j].fx -= force_x;
                local_forces[j].fy -= force_y;  
            }
        }

        MPI_Allreduce(local_forces, main_forces, n, force_struct, force_sum_op, MPI_COMM_WORLD);

        for (int i = 0; i < n; i++){
            bodies[i].x += bodies[i].vx * h;
            bodies[i].y += bodies[i].vy * h;
        
            bodies[i].vx += main_forces[i].fx * h / bodies[i].m;
            bodies[i].vy += main_forces[i].fy * h / bodies[i].m; 
        }

        t_curr += h; // next time step

        if (my_rank == 0){
            // write new coordinates to output file
            fprintf(output, "%lf", t_curr);
            for(int i = 0; i < n; ++i)
                fprintf(output, ";%lf;%lf", bodies[i].x, bodies[i].y);
            fprintf(output, "\n");
        }
    }
    if (my_rank == 0)
    fclose(output);

    MPI_Op_free(&force_sum_op);
    MPI_Type_free(&force_struct);
    MPI_Type_free(&body_struct);
    free(main_forces);
    free(local_forces);
    free(bodies);
    MPI_Finalize();

    return 0;
}