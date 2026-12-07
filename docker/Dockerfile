# The course image of SAGMAL for bwJupyter (docs/decisions.md, ADR-007,
# point 6). bwJupyter accepts only images that are public. Thus this image
# contains no hidden material and no access data. The build context gets only
# three files of this repository (docker/Dockerfile.dockerignore).
#
# Build it from the root of the repository:
#
#   docker build --file docker/Dockerfile --tag sagmal-course .
#
# The image contains:
# - GCC 12, CUDA 12.2, CMake and Ninja (ADR-007, point 2). CUDA 12.2 is the
#   minimum of ADR-007. GCC 12 is the newest host compiler that CUDA 12.2
#   supports. Step 8 of docs/plan.md checks that the GPU driver of bwJupyter
#   runs CUDA 12.2;
# - Kokkos 5.2.2 (ADR-001) two times: with the backends Serial and OpenMP for
#   the CPU, and with Serial, OpenMP and Cuda for the GPU. A program with the
#   backend Cuda does not start on a machine without a GPU driver. Thus the
#   build for the CPU needs its own Kokkos;
# - Kokkos Kernels 5.2.2 (ADR-001, point 4) in the folder of each Kokkos, and
#   the reference LAPACK and BLAS of netlib for it (ADR-001, point 6).

# An official Jupyter image (ADR-007, point 6), fixed by its digest.
ARG BASE_IMAGE=quay.io/jupyter/minimal-notebook:2026-11-16@sha256:26ff442c8f85dace0f83c8c2b3969a4ba3ca1218c8544d4faa6740bfc2be3788
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="SAGMAL course image" \
      org.opencontainers.image.description="Jupyter with GCC 12, CUDA 12.2, CMake, Ninja, LAPACK, Kokkos 5.2.2 and Kokkos Kernels 5.2.2 for the course SAGMAL"

# The base image ends as the user jovyan. The installation needs root.
USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# The compilers and the build tools come from conda-forge, in a separate
# environment. Fixed versions make a new build of the image give the same
# tools. The base image has no binutils. The package binutils gives the tools
# of the compiler (ar, ld) under their plain names, which CMake looks for.
# LAPACK and BLAS are the reference libraries of netlib, as the package
# liblapack-dev of Ubuntu in CI. They start no threads of their own, so they
# do not compete with the threads of Kokkos.
# MAMBA_REMOTE_MAX_RETRIES=2: at most 3 attempts for each download
# (rules/layer-0/resilience.md, part 3). HOME=/root: mamba writes its own
# files into the home folder, and the home folder of jovyan stays as in the
# base image.
# The licence texts of all packages, among them the CUDA EULA, go to
# /opt/sagmal/licenses before mamba removes its package cache. Section 2.3 of
# the CUDA Toolkit Supplement of the EULA permits the redistribution of the
# unchanged Linux files (docs/plan.md, step 8, DC8-8). The build stops if the
# licence of cuda-nvcc is not there.
ENV SAGMAL_TOOLCHAIN=/opt/sagmal/toolchain
RUN HOME=/root MAMBA_REMOTE_MAX_RETRIES=2 mamba create --yes --quiet \
        --prefix "${SAGMAL_TOOLCHAIN}" --override-channels --channel conda-forge \
        gcc=12.4.0 gxx=12.4.0 binutils=2.46.1 \
        cuda-nvcc=12.2.140 cuda-cudart-dev=12.2.140 cuda-driver-dev=12.2.140 \
        cmake=4.5.0 ninja=1.13.2 \
        "liblapack=3.11.0=*netlib" "libblas=3.11.0=*netlib" \
 && mkdir -p /opt/sagmal/licenses \
 && for meta in "${SAGMAL_TOOLCHAIN}"/conda-meta/*.json; do \
      dir="$(sed -n 's/.*"extracted_package_dir": "\([^"]*\)".*/\1/p' "${meta}")"; \
      if [ -n "${dir}" ] && [ -d "${dir}/info/licenses" ]; then \
        cp -r "${dir}/info/licenses" "/opt/sagmal/licenses/$(basename "${meta}" .json)"; \
      fi; \
    done \
 && compgen -G "/opt/sagmal/licenses/cuda-nvcc*" > /dev/null \
 && HOME=/root mamba clean --all --yes --quiet \
 && rm -rf /root/.conda /root/.mamba /root/.cache

# The toolchain comes first in PATH. CC and CXX select the compilers for
# CMake. nvcc_wrapper of Kokkos uses NVCC_WRAPPER_DEFAULT_COMPILER as the host
# compiler of CUDA.
ENV PATH="${SAGMAL_TOOLCHAIN}/bin:${PATH}" \
    CC="${SAGMAL_TOOLCHAIN}/bin/gcc" \
    CXX="${SAGMAL_TOOLCHAIN}/bin/g++" \
    NVCC_WRAPPER_DEFAULT_COMPILER="${SAGMAL_TOOLCHAIN}/bin/g++"

# The two installations of Kokkos and Kokkos Kernels. The script, the
# versions and the options are the same as for the download in the build of
# the framework (cmake/).
COPY cmake/SagmalDependencies.cmake cmake/SagmalScripts.cmake cmake/install_kokkos.cmake \
     /tmp/sagmal-install/
RUN cmake -DPREFIX=/opt/sagmal/kokkos-host -DBACKENDS="SERIAL;OPENMP" \
        -DWORK_DIR=/tmp/sagmal-install/host -P /tmp/sagmal-install/install_kokkos.cmake \
 && cmake -DPREFIX=/opt/sagmal/kokkos-cuda -DBACKENDS="SERIAL;OPENMP;CUDA" \
        -DWORK_DIR=/tmp/sagmal-install/cuda -P /tmp/sagmal-install/install_kokkos.cmake \
 && rm -rf /tmp/sagmal-install

# cmake/SagmalKokkos.cmake reads these two variables. A build without the
# backend Cuda uses the first one, a build with Cuda the second one.
ENV SAGMAL_KOKKOS_HOST_ROOT=/opt/sagmal/kokkos-host \
    SAGMAL_KOKKOS_CUDA_ROOT=/opt/sagmal/kokkos-cuda

# Back to the user of the base image. Nothing is installed in /home/jovyan:
# bwJupyter mounts the storage of the user there.
USER ${NB_UID}
WORKDIR "${HOME}"
