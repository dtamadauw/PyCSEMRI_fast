cmake_minimum_required(VERSION 3.15)
project(estimateR2starGivenFieldmap CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP)

add_library(estimateR2starGivenFieldmap SHARED
    estimateR2starGivenFieldmap.cpp
)

set_target_properties(estimateR2starGivenFieldmap PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_compile_definitions(estimateR2starGivenFieldmap PRIVATE
    NDEBUG
)

target_compile_options(estimateR2starGivenFieldmap PRIVATE
    -O3
    -march=native
    -fno-math-errno
    -fno-trapping-math
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(estimateR2starGivenFieldmap PRIVATE OpenMP::OpenMP_CXX)
    target_compile_options(estimateR2starGivenFieldmap PRIVATE ${OpenMP_CXX_FLAGS})
endif()

install(TARGETS estimateR2starGivenFieldmap
    LIBRARY DESTINATION pycsemri
    ARCHIVE DESTINATION pycsemri
)
