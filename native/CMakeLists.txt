cmake_minimum_required(VERSION 3.16)
project(wevisone_ground CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# llama.cpp runtime discovery. No machine path is baked into the committed build:
# CMAKE_PREFIX_PATH, LLAMA_RUNTIME_ROOT, or a Homebrew prefix detected at configure
# time provide the root that holds include/{llama.h,mtmd.h} and lib/lib{llama,mtmd}.
set(_hints "")
if(DEFINED ENV{LLAMA_RUNTIME_ROOT})
  list(APPEND _hints "$ENV{LLAMA_RUNTIME_ROOT}")
endif()
if(DEFINED ENV{HOMEBREW_PREFIX})
  list(APPEND _hints "$ENV{HOMEBREW_PREFIX}")
endif()
if(APPLE)
  list(APPEND _hints /opt/homebrew /usr/local)
endif()

find_path(LLAMA_INCLUDE_DIR llama.h
  HINTS ${_hints} ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES include)
find_library(LLAMA_LIBRARY llama
  HINTS ${_hints} ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES lib)
find_library(MTMD_LIBRARY mtmd
  HINTS ${_hints} ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES lib)
find_library(GGML_LIBRARY ggml
  HINTS ${_hints} ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES lib)
find_library(GGML_BASE_LIBRARY ggml-base
  HINTS ${_hints} ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES lib)
find_path(GGML_INCLUDE_DIR ggml-backend.h
  HINTS ${_hints} ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES include)

if(NOT LLAMA_INCLUDE_DIR OR NOT LLAMA_LIBRARY OR NOT MTMD_LIBRARY OR NOT GGML_INCLUDE_DIR OR NOT GGML_BASE_LIBRARY)
  message(FATAL_ERROR
    "llama.cpp runtime not found. Point CMAKE_PREFIX_PATH or LLAMA_RUNTIME_ROOT at an "
    "install that provides include/llama.h, include/mtmd.h, include/ggml-backend.h, "
    "lib/libllama and lib/libmtmd.")
endif()

add_executable(wevisone-ground wevisone_ground.cpp)
target_include_directories(wevisone-ground PRIVATE ${LLAMA_INCLUDE_DIR} ${GGML_INCLUDE_DIR})
target_link_libraries(wevisone-ground PRIVATE ${MTMD_LIBRARY} ${LLAMA_LIBRARY} ${GGML_LIBRARY} ${GGML_BASE_LIBRARY})
target_link_libraries(wevisone-ground PRIVATE "-framework Foundation")

# The installed producer resolves llama.cpp, mtmd, ggml and the ggml backend plugins
# from its own packaged closure; native/package_runtime_closure.sh rewrites the build
# tree paths to @rpath and records the digests.
set_target_properties(wevisone-ground PROPERTIES
  INSTALL_RPATH "@loader_path/../lib"
  BUILD_WITH_INSTALL_RPATH OFF)

install(TARGETS wevisone-ground RUNTIME DESTINATION bin)
