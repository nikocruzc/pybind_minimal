cmake_minimum_required(VERSION 3.18)
project(squared_relu LANGUAGES CXX)

# -------------------- Build options --------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# -------------------- Python ---------------------------
# Interpreter is required; Development.Module provides include dirs and (on modern CMake) module suffix handling
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
message(STATUS "Python: ${Python3_EXECUTABLE}")
message(STATUS "Python include dirs: ${Python3_INCLUDE_DIRS}")

# -------------------- Torch (LibTorch or pip torch) ----
find_package(Torch QUIET)

set(TORCH_USING_PIP FALSE)
set(TORCH_LIB_DIR "")
set(TORCH_INCLUDE_DIRS "")

if (Torch_FOUND)
  message(STATUS "Found LibTorch: ${Torch_DIR}")
  # Some CMake Torch packages already propagate includes via imported targets; still keep a var around
  if (DEFINED TORCH_INCLUDE_DIRS AND TORCH_INCLUDE_DIRS)
    list(APPEND TORCH_INCLUDE_DIRS "${TORCH_INCLUDE_DIRS}/torch/csrc/api/include")
  endif()
else()
  message(STATUS "LibTorch not found; falling back to pip 'torch' paths from Python")
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
            "import os,torch; root=os.path.dirname(torch.__file__); print(os.path.join(root,'include')); print(os.path.join(root,'lib'))"
    OUTPUT_VARIABLE _torch_paths
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  string(REPLACE "\n" ";" _torch_paths_list "${_torch_paths}")
  list(LENGTH _torch_paths_list _torch_paths_len)
  if(NOT _torch_paths_len EQUAL 2)
    message(FATAL_ERROR "Could not locate pip torch include/lib via Python. Is torch installed in ${Python3_EXECUTABLE}?")
  endif()

  list(GET _torch_paths_list 0 TORCH_INCLUDE_DIR)
  list(GET _torch_paths_list 1 TORCH_LIB_DIR)

  if (NOT EXISTS "${TORCH_INCLUDE_DIR}/torch/extension.h")
    message(FATAL_ERROR "torch/extension.h not found under ${TORCH_INCLUDE_DIR}")
  endif()
  if (NOT EXISTS "${TORCH_LIB_DIR}")
    message(FATAL_ERROR "Torch lib dir not found: ${TORCH_LIB_DIR}")
  endif()

  set(TORCH_USING_PIP TRUE)
  set(TORCH_INCLUDE_DIRS "${TORCH_INCLUDE_DIR};${TORCH_INCLUDE_DIR}/torch/csrc/api/include")

  # Core libs + torch_python for pybind type_caster<at::Tensor>
  file(GLOB TORCH_PIP_LIBS
       "${TORCH_LIB_DIR}/libtorch.so"
       "${TORCH_LIB_DIR}/libtorch_cpu.so"
       "${TORCH_LIB_DIR}/libc10.so"
       "${TORCH_LIB_DIR}/libtorch_python.so")
  if (TORCH_PIP_LIBS STREQUAL "")
    message(FATAL_ERROR "Could not find libtorch/libc10/libtorch_python under ${TORCH_LIB_DIR}")
  endif()
  message(STATUS "pip torch include: ${TORCH_INCLUDE_DIR}")
  message(STATUS "pip torch lib:     ${TORCH_LIB_DIR}")
endif()

# -------------------- Detect PyTorch's libstdc++ ABI -----------------------
# Avoids undefined symbol errors by matching PyTorch's _GLIBCXX_USE_CXX11_ABI
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(int(getattr(torch,'compiled_with_cxx11_abi', lambda: True)()))"
  OUTPUT_VARIABLE TORCH_CXX11_ABI
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if (NOT TORCH_CXX11_ABI MATCHES "^[01]$")
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(int(getattr(getattr(torch,'_C',object()), '_GLIBCXX_USE_CXX11_ABI', 1)))"
    OUTPUT_VARIABLE TORCH_CXX11_ABI
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
endif()
message(STATUS "PyTorch C++11 ABI (_GLIBCXX_USE_CXX11_ABI): ${TORCH_CXX11_ABI}")

# -------------------- Target: Python extension ---------
add_library(squared_relu MODULE
  ops/squared_relu.cpp
  ops/bindings.cpp
)

# Python headers/libs (fixes Python.h not found)
target_include_directories(squared_relu PRIVATE ${Python3_INCLUDE_DIRS})
if (TARGET Python3::Module)
  target_link_libraries(squared_relu PRIVATE Python3::Module)
elseif (Python3_LIBRARIES)
  target_link_libraries(squared_relu PRIVATE ${Python3_LIBRARIES})
endif()

# Torch includes & libs
if (Torch_FOUND)
  target_link_libraries(squared_relu PRIVATE "${TORCH_LIBRARIES}")
  # Try to link torch_python if available (needed for pybind11 type_caster<at::Tensor>)
  # Torch lib dir hint (may or may not be set by the package)
  if (NOT TORCH_LIB_DIR)
    # Try common hints based on Torch_DIR
    get_filename_component(_torch_prefix "${Torch_DIR}" DIRECTORY)
    set(TORCH_LIB_DIR "${_torch_prefix}/lib")
  endif()
  find_library(TORCH_PYTHON_LIBRARY torch_python HINTS "${TORCH_LIB_DIR}")
  if (TORCH_PYTHON_LIBRARY)
    target_link_libraries(squared_relu PRIVATE "${TORCH_PYTHON_LIBRARY}")
  endif()
else()
  target_include_directories(squared_relu PRIVATE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(squared_relu PRIVATE ${TORCH_PIP_LIBS})
  # Ensure runtime can find torch libs without env vars (Linux/Unix)
  if (UNIX AND NOT APPLE)
    set_target_properties(squared_relu PROPERTIES
      BUILD_RPATH "${TORCH_LIB_DIR}"
      INSTALL_RPATH "${TORCH_LIB_DIR}"
    )
  endif()
endif()

# Compile flags + ABI define
target_compile_options(squared_relu PRIVATE -O3 -fvisibility=hidden)
target_compile_definitions(squared_relu PRIVATE _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})

# Python extension naming: no "lib" prefix
set_target_properties(squared_relu PROPERTIES PREFIX "")

# -------------------- Testing --------------------------
include(CTest)

# Where the built module will live
set(_EXT_DIR "$<TARGET_FILE_DIR:squared_relu>")

# LD_LIBRARY_PATH for tests (needed when linking against pip torch's libs)
if (TORCH_USING_PIP)
  set(_TEST_LD_PATH "${TORCH_LIB_DIR}:$ENV{LD_LIBRARY_PATH}")
else()
  set(_TEST_LD_PATH "$ENV{LD_LIBRARY_PATH}")
endif()

if (BUILD_TESTING)
  add_test(NAME squared_relu_import
    COMMAND "${Python3_EXECUTABLE}" -c
            "import os,sys; sys.path.insert(0, r'${_EXT_DIR}'); import squared_relu; print('OK import')"
  )
  if (UNIX)
    set_tests_properties(squared_relu_import PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${_TEST_LD_PATH}"
    )
  endif()

  add_test(NAME squared_relu_script
    COMMAND "${Python3_EXECUTABLE}" -c
            "import os,sys,subprocess; sys.path.insert(0, r'${_EXT_DIR}'); subprocess.check_call([sys.executable, 'test/test_squared_relu.py'])"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  )
  if (UNIX)
    set_tests_properties(squared_relu_script PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${_TEST_LD_PATH}"
    )
  endif()
endif()

message(STATUS "CMake build type: ${CMAKE_BUILD_TYPE}")