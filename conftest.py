"""pytest setup. HNSW_CPP_DIR=<dir> makes `import _hnswcpp` find the module in <dir> first: used to test the
ASan + UBSan build (CMake option HNSW_SANITIZE) without overwriting the normal module next to hnsw.py."""
import os
import sys

if os.environ.get("HNSW_CPP_DIR"):
    sys.path.insert(0, os.environ["HNSW_CPP_DIR"])
