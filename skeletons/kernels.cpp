// The registration of the kernels of the student. Each kernel header is
// included once, and each kernel is registered once.

#include "spgemm.hpp"
#include "spmv.hpp"

SAGMAL_REGISTER_SPMV(MySpmv);
SAGMAL_REGISTER_SPGEMM(MySpgemm);
