# Group 13 - build/run environment for the KTH Jupyter GPU server
# Usage (once per terminal, or add the line to ~/.bashrc):  source scripts/g13_env.sh
# The server's /usr/local/cuda has nvcc 12.5 but no cuBLAS; cuBLAS 12.8 comes from the
# Python environment in /opt/conda. The linker needs unversioned names (libX.so), so we
# create links to them in ~/cublas_link.
CUBLAS=/opt/conda/lib/python3.11/site-packages/nvidia/cublas
mkdir -p "$HOME/cublas_link"
ln -sf "$CUBLAS/lib/libcublas.so.12"   "$HOME/cublas_link/libcublas.so"
ln -sf "$CUBLAS/lib/libcublasLt.so.12" "$HOME/cublas_link/libcublasLt.so"
ln -sf /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 "$HOME/cublas_link/libnvidia-ml.so"
export CPATH="$CUBLAS/include${CPATH:+:$CPATH}"                       # headers (compile)
export LIBRARY_PATH="$HOME/cublas_link${LIBRARY_PATH:+:$LIBRARY_PATH}" # libraries (link)
export LD_LIBRARY_PATH="$CUBLAS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" # libraries (run)
# make cannot detect the H100 through MIG, so set its compute capability (9.0) by hand
export GPU_COMPUTE_CAPABILITY=90
export CPATH="/opt/conda/lib/python3.11/site-packages/nvidia/nvtx/include:$CPATH"   # NVTX headers (nsys labels)
