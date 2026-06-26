cmake_minimum_required(VERSION 4.1.2)

set(CMAKE_C_COMPILER "/usr/bin/clang-18" CACHE PATH "" FORCE)

project(LocalLM C)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)


if(MSVC)
    add_compile_options(/O2 /W4 /arch:AVX2)
else()
    # Appended -mf16c directly to resolve vector-inlining blocks
    add_compile_options(-O3 -Wall -Wextra -mavx2 -mfma -mf16c)
endif()

add_library(arena STATIC dependencies/arena/lib/arena.c)
target_include_directories(arena PUBLIC dependencies/arena/include)

add_library(cstring STATIC dependencies/cstring/lib/cstring.c)
target_include_directories(cstring PUBLIC dependencies/cstring/include)

# add_library(kernels STATIC src/kernels_gemma4.c)
add_library(ngram STATIC src/ngram_engine.c)
target_include_directories(ngram PUBLIC includes)

add_executable(LocalLM src/main.c)

if(NOT MSVC)
    target_link_libraries(LocalLM PRIVATE m)
endif()


target_link_libraries(LocalLM PRIVATE arena)
target_link_libraries(LocalLM PRIVATE cstring)
# target_link_libraries(LocalLM PRIVATE kernels)
target_link_libraries(LocalLM PRIVATE ngram)


# add_executable(test_phase6 src/test_phase6.c)
# target_link_libraries(test_phase6 PRIVATE kernels m)
