// The one LeakSanitizer suppression of the runner programs and of the Kokkos
// test programs (ADR-011; docs/architecture.md, 13.8). The OBJECT library
// sagmal_lsan holds it. Each such program compiles the object directly,
// because no code refers to the hook, so a linker would drop it from a static
// library.

#include <cstddef>

// True in a build with the address sanitizer (preset host-sanitize). GCC
// defines __SANITIZE_ADDRESS__. Clang has __has_feature.
#if defined(__SANITIZE_ADDRESS__)
#define SAGMAL_ADDRESS_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SAGMAL_ADDRESS_SANITIZER 1
#endif
#endif

#ifdef SAGMAL_ADDRESS_SANITIZER
// The OpenMP runtime of LLVM (libomp) allocates one block in its first
// parallel region and never frees it. Kokkos starts that region, and
// LeakSanitizer reports the block as a leak. The suppression matches only
// blocks from the allocator of libomp (___kmp_allocate). A leak in the code
// of the framework stays visible, also inside a parallel region.
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp): sanitizer hook
extern "C" const char* __lsan_default_suppressions() { return "leak:___kmp_allocate\n"; }
#endif

namespace sagmal::detail {
// A declaration, so the file is never an empty translation unit.
inline constexpr std::size_t lsan_suppression_count = 1;
}  // namespace sagmal::detail
