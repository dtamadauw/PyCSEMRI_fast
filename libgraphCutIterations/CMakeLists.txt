# libgraphCutIterations/CMakeLists.txt

add_library(graphCutIterations SHARED
    graphCutIterations.cpp
    createExpansionGraphVARPRO_fast.cpp
    findLocalMinima.cpp
)

target_include_directories(graphCutIterations PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${eigen_SOURCE_DIR}
    ${boost_SOURCE_DIR}
)

# Set compile options for this specific target.
target_compile_definitions(graphCutIterations PRIVATE NDEBUG EIGEN_NO_DEBUG)
target_compile_options(graphCutIterations PRIVATE -O3 -march=native -fPIC -w)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(graphCutIterations PUBLIC OpenMP::OpenMP_CXX)
endif()

# The destination for the final library file.
install(TARGETS graphCutIterations
    LIBRARY DESTINATION pycsemri
    ARCHIVE DESTINATION pycsemri
)


