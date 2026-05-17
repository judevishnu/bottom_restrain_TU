cmake_minimum_required(VERSION 3.18)
project(bottom_restraint LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 REQUIRED)
find_package(HOOMD REQUIRED)

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import hoomd, os; print(os.path.join(os.path.dirname(hoomd.__file__), 'include'))"
    OUTPUT_VARIABLE HOOMD_PYTHON_INCLUDE
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

message(STATUS "HOOMD Python include dir: ${HOOMD_PYTHON_INCLUDE}")

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import site; print(site.getsitepackages()[0])"
    OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

message(STATUS "Python site-packages: ${PYTHON_SITE_PACKAGES}")

pybind11_add_module(_bottom_restraint MODULE
    src/module.cc
    src/BottomYRotationRestraint.cc
    src/BottomYRotationRestraintGPU.cu
)

target_include_directories(_bottom_restraint PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${HOOMD_PYTHON_INCLUDE}
)

target_link_libraries(_bottom_restraint PRIVATE
    HOOMD::_hoomd
)

set_target_properties(_bottom_restraint PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

install(TARGETS _bottom_restraint
    LIBRARY DESTINATION ${PYTHON_SITE_PACKAGES}/bottom_restraint
)

install(FILES
    bottom_restraint/__init__.py
    bottom_restraint/force.py
    DESTINATION ${PYTHON_SITE_PACKAGES}/bottom_restraint
)