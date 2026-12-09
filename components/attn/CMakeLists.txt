cmake_minimum_required(VERSION 3.24)
project(ds41_attn LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
set(DS41_TILELANG_DIR "" CACHE PATH "Extracted tilelang 0.1.12 package dir (contains src/ and 3rdparty/cutlass/include)")
if(NOT DS41_TILELANG_DIR OR NOT EXISTS "${DS41_TILELANG_DIR}/src/tl_templates")
  message(FATAL_ERROR "Set -DDS41_TILELANG_DIR=<path> to the extracted tilelang 0.1.12 headers")
endif()
find_package(CUDAToolkit REQUIRED)
add_library(ds41_attn SHARED
  src/quant.cu
  src/state.cu
  src/attention.cu
  src/index.cu
  src/topk.cu
  src/split.cu)
target_include_directories(ds41_attn
  PUBLIC include
  PRIVATE "${DS41_TILELANG_DIR}/src" "${DS41_TILELANG_DIR}/3rdparty/cutlass/include")
target_compile_definitions(ds41_attn PRIVATE ENABLE_BF16)
if(WIN32)
  target_compile_definitions(ds41_attn PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_link_libraries(ds41_attn PUBLIC CUDA::cudart)
set_target_properties(ds41_attn PROPERTIES CUDA_ARCHITECTURES "120a" CUDA_STANDARD 17 CXX_STANDARD 17)
target_compile_options(ds41_attn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;-ftz=false>)
if(MSVC)
  target_compile_options(ds41_attn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor;-Xcompiler=/bigobj>)
endif()
install(TARGETS ds41_attn LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
