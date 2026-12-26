cmake_minimum_required(VERSION 3.24)
project(sim_benchmarks LANGUAGES CXX)

find_package(sim CONFIG REQUIRED)
add_executable(sim_rollout rollout.cpp)
set_target_properties(sim_rollout PROPERTIES CXX_EXTENSIONS OFF)
target_compile_options(sim_rollout PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_include_directories(sim_rollout PRIVATE ../../tests)
target_link_libraries(sim_rollout PRIVATE sim::sim)
if(TARGET sim::cuda)
  target_compile_definitions(sim_rollout PRIVATE SIM_BENCH_CUDA)
  target_link_libraries(sim_rollout PRIVATE sim::cuda)
endif()

enable_testing()
add_test(NAME pressure_control COMMAND sim_rollout cpu 2 4 1 16)
add_test(NAME pressure_counterflow COMMAND sim_rollout cpu 2 24 1 8)
set_tests_properties(pressure_control pressure_counterflow PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
string(CONCAT equal_fields
  "first_material_tick=0 max_material_differences=0 max_pressure_delta_pa=0 "
  "max_velocity_delta_m_s=0 max_exchange_delta_m_s=0[\r\n]")
set_tests_properties(pressure_control PROPERTIES PASS_REGULAR_EXPRESSION "${equal_fields}")
set_tests_properties(pressure_counterflow PROPERTIES PASS_REGULAR_EXPRESSION
  "max_exchange_delta_m_s=([1-9]|0[.][0-9]*[1-9])")
