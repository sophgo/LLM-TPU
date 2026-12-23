#!/bin/bash
# Builds the Python module chat.*.so and the standalone test tp2_test.
#
#   ./compile.sh [libsophon root]
#
# The libsophon root holds include/ and lib/ of the runtime; it defaults to
# /opt/sophon/libsophon-current. pybind11 must be installed for the python3
# that runs the demo (pip3 install pybind11); when it is not in the default
# search path pass its cmake directory:
#
#   CMAKE_PREFIX_PATH=$(python3 -m pybind11 --cmakedir) ./compile.sh /path/to/libsophon
set -e
cd "$(dirname "$0")"
root=${1:-/opt/sophon/libsophon-current}
mkdir -p build
cd build
cmake .. -DSOPHON_ROOT="$root"
make -j"$(nproc)"
cp -f chat*.so ../
echo "built $(ls ../chat*.so) and build/tp2_test"
