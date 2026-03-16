cmake_minimum_required(VERSION 3.16)
project(cml C)

find_package(raylib 3.0 REQUIRED)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(ENABLE_ASAN "Enable AddressSanitizer" OFF)
option(ENABLE_UBSAN "Enable UndefinedBehaviorSanitizer" OFF)

add_executable(
                tensor
                src/main.c
                src/util.c
                src/tensor.c
                src/model.c
                src/matrix.c
                src/csv.c)

target_include_directories(tensor PRIVATE src)
target_link_directories(tensor PRIVATE src)
target_link_libraries(tensor PRIVATE m)

target_link_libraries(tensor PRIVATE raylib)
target_link_libraries(tensor PRIVATE "-framework IOKit")
target_link_libraries(tensor PRIVATE "-framework Cocoa")
target_link_libraries(tensor PRIVATE "-framework OpenGL")

target_compile_options(
  tensor
  PRIVATE
    $<$<CONFIG:Debug>:-O0 -g3 -fno-omit-frame-pointer>
)

if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    if(ENABLE_ASAN)
        target_compile_options(tensor PRIVATE -fsanitize=address)
        target_link_options(tensor PRIVATE -fsanitize=address)
    endif()

    if(ENABLE_UBSAN)
        target_compile_options(tensor PRIVATE -fsanitize=undefined)
        target_link_options(tensor PRIVATE -fsanitize=undefined)
    endif()
endif()
