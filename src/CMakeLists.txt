add_library(sim STATIC simulation/simulation.cpp worlds/worlds.cpp agents/environment.cpp agents/buffers.cpp)
target_sources(sim PRIVATE
  worlds/generation.cpp worlds/generation/canvas.cpp worlds/generation/placement.cpp
  worlds/generation/biomes.cpp worlds/generation/ecosystem.cpp worlds/generation/patchwork.cpp
  worlds/generation/habitat.cpp worlds/generation/habitat_terrain.cpp
  worlds/generation/rooms.cpp worlds/generation/sandbox.cpp worlds/generation/scripted.cpp)
add_library(sim::sim ALIAS sim)
target_compile_features(sim PUBLIC cxx_std_20)
target_sources(sim PUBLIC FILE_SET HEADERS FILES
  worlds/worlds.h worlds/state.h worlds/generation.h simulation/simulation.h catalog/tables.inc
  agents/types.h agents/body_config.inc agents/environment.h catalog/body_tables.inc)
target_compile_options(sim PRIVATE ${SIM_WARNINGS} -ffp-contract=off)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sim PRIVATE OpenMP::OpenMP_CXX)
endif()

if(SIM_ENABLE_CUDA)
  # CUDA is already enabled. Search the selected toolkit without probing every entry in the host PATH.
  set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH OFF)
  find_package(CUDAToolkit REQUIRED)
  add_library(sim_cuda STATIC simulation/simulation.cu worlds/device_worlds.cu movement/movement.cu agents/environment.cu)
  add_library(sim::cuda ALIAS sim_cuda)
  set_target_properties(sim_cuda PROPERTIES EXPORT_NAME cuda)
  target_sources(sim_cuda PUBLIC FILE_SET HEADERS FILES
    worlds/device_worlds.cuh simulation/simulation.cuh agents/environment.cuh)
  target_compile_features(sim_cuda PRIVATE cuda_std_20)
  target_compile_options(sim_cuda PRIVATE --extended-lambda --fmad=false)
  target_link_libraries(sim_cuda PUBLIC sim CUDA::cudart_static)
  if(SIM_CUDA_SANITIZERS)
    target_compile_options(sim_cuda PRIVATE -lineinfo)
  endif()
endif()

if(PROJECT_IS_TOP_LEVEL)
  include(GNUInstallDirs)
  set(libraries sim)
  if(SIM_ENABLE_CUDA)
    list(APPEND libraries sim_cuda)
  endif()
  set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/sim")
  install(TARGETS ${libraries} EXPORT sim-targets FILE_SET HEADERS DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/sim")
  install(EXPORT sim-targets NAMESPACE sim:: DESTINATION "${config_dir}")
  configure_file(sim-config.cmake.in sim-config.cmake @ONLY)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/sim-config.cmake" DESTINATION "${config_dir}")
endif()
