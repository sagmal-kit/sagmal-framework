# The module device: the start and stop of Kokkos and the list of backends
# (docs/architecture.md, 13.1). The device matrix, the transfers and the
# device timers are header templates.
add_library(sagmal_device STATIC session.cpp)
add_library(sagmal::device ALIAS sagmal_device)
target_link_libraries(sagmal_device PUBLIC sagmal::core sagmal::kokkos)
sagmal_apply_build_options(sagmal_device)

# The one LeakSanitizer suppression of the runners and of the Kokkos test
# programs (ADR-011). An OBJECT library: each program compiles the object
# directly, because a linker drops an unused member of a static library.
add_library(sagmal_lsan OBJECT lsan_suppressions.cpp)
sagmal_apply_build_options(sagmal_lsan)
