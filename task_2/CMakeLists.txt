cmake_minimum_required(VERSION 3.16)
project(cannon_mpi LANGUAGES C)

find_package(MPI REQUIRED COMPONENTS C)

add_executable(cannon cannon.c)
set_target_properties(cannon PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
target_link_libraries(cannon PRIVATE MPI::MPI_C)

if(MSVC)
    target_compile_options(cannon PRIVATE /W4)
else()
    target_compile_options(cannon PRIVATE -Wall -Wextra -Wpedantic)
endif()
