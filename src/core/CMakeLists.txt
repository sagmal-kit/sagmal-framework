# The module core. It uses only the C++ standard library, not Kokkos
# (docs/architecture.md, section 3, rule 1). A static library is safe,
# because no object of the core registers itself (section 6).
add_library(sagmal_core STATIC
  errors.cpp text.cpp names.cpp hash.cpp random.cpp
  csr_matrix.cpp normal_form.cpp graph.cpp log.cpp input.cpp
  graph_source.cpp defaults.cpp clock.cpp timer.cpp
  matrix_market.cpp csrbin.cpp generators.cpp weights.cpp
  graph_reader.cpp reference_data.cpp csv.cpp
  verdict.cpp fingerprint.cpp vector_file.cpp result_files.cpp build_info.cpp
  "${SAGMAL_BUILD_INFO_SOURCE}")
add_library(sagmal::core ALIAS sagmal_core)
# The build data are written at each build (docs/architecture.md, 13.12).
set_source_files_properties("${SAGMAL_BUILD_INFO_SOURCE}" PROPERTIES GENERATED TRUE)
add_dependencies(sagmal_core sagmal_build_info)
target_include_directories(sagmal_core PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>")
target_compile_features(sagmal_core PUBLIC cxx_std_20)
sagmal_apply_build_options(sagmal_core)
