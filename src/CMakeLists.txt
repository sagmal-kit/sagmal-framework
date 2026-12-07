# The libraries of the framework: one static library for each module of
# docs/architecture.md, section 3, and one check library for each of
# kernels and problems. A check library links only the core, so the linker
# enforces rule 2 of section 3 (checks use the core only). Each folder has
# its own CMakeLists.txt.

add_subdirectory(core)
add_subdirectory(registry)
add_subdirectory(device)
add_subdirectory(kernels)
add_subdirectory(problems)
add_subdirectory(runner)
