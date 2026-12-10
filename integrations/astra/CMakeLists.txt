cmake_minimum_required(VERSION 3.22)
project(DeepStackAstraMesh LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(ASTRA_SOURCE "${CMAKE_CURRENT_LIST_DIR}/../../.cache/astra-source" CACHE PATH "Pinned ASTRA source")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(NETWORK_BACKEND_BUILD_AS_LIBRARY ON)
set(BUILDTARGET congestion_aware CACHE STRING "Network build target" FORCE)
add_subdirectory("${ASTRA_SOURCE}" upstream-astra)
add_subdirectory("${ASTRA_SOURCE}/extern/network_backend/analytical" upstream-network)
set(FRONTEND "${ASTRA_SOURCE}/astra-sim/network_frontend/analytical")
file(GLOB FRONTEND_COMMON "${FRONTEND}/common/*.cc")
add_executable(deepstack_astra_mesh main.cc MeshTopology.cc ActivityRecorder.cc ${FRONTEND_COMMON}
    "${FRONTEND}/congestion_aware/CongestionAwareNetworkApi.cc")
target_include_directories(deepstack_astra_mesh PRIVATE
    "${FRONTEND}/include" "${ASTRA_SOURCE}/extern" "${ASTRA_SOURCE}/extern/helper")
target_link_libraries(deepstack_astra_mesh PRIVATE AstraSim Analytical_Congestion_Aware)

# Keep the pinned upstream example runnable as an independent baseline.
add_executable(astra_upstream_analytical ${FRONTEND_COMMON}
    "${FRONTEND}/congestion_aware/main.cc"
    "${FRONTEND}/congestion_aware/CongestionAwareNetworkApi.cc")
target_include_directories(astra_upstream_analytical PRIVATE
    "${FRONTEND}/include" "${ASTRA_SOURCE}/extern" "${ASTRA_SOURCE}/extern/helper")
target_link_libraries(astra_upstream_analytical PRIVATE AstraSim Analytical_Congestion_Aware)

enable_testing()
add_executable(mesh_network_test test_mesh.cc MeshTopology.cc)
target_link_libraries(mesh_network_test PRIVATE Analytical_Congestion_Aware)
add_test(NAME mesh_network COMMAND mesh_network_test)
add_executable(activity_stats_test test_activity_stats.cc)
add_test(NAME activity_stats COMMAND activity_stats_test)
