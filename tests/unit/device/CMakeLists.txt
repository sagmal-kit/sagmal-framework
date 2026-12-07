# The unit tests of the module device (docs/architecture.md, 13.1 and 13.2).

# The device matrix, the transfers, the device timers and for_backend. The
# main of the program starts Kokkos (flag KOKKOS), so no test makes a
# KokkosSession.
sagmal_add_test(device_test
  LABEL unit
  SOURCES device_test.cpp
  LIBRARIES sagmal::device sagmal::core sagmal_test_support
  KOKKOS)

# The session. Only one test starts Kokkos, so the program also passes when
# it runs all its tests in one process. The program gets the LeakSanitizer
# suppression, because it starts the OpenMP backend.
sagmal_add_test(device_session_test
  LABEL unit
  SOURCES session_test.cpp $<TARGET_OBJECTS:sagmal_lsan>
  LIBRARIES sagmal::device sagmal::core)
