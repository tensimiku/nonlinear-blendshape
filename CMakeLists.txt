cmake_minimum_required(VERSION 3.20)
project(nl_blendshape CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)

# Eigen: prefer local third_party/eigen if present, then system Eigen3, else FetchContent
add_library(eigen INTERFACE)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen/Eigen/Core")
  target_include_directories(eigen INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen)
else()
  find_package(Eigen3 3.3 QUIET NO_MODULE)
  if(TARGET Eigen3::Eigen)
    target_link_libraries(eigen INTERFACE Eigen3::Eigen)
  else()
    set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(eigen3 GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git GIT_TAG 3.4.0 GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(eigen3)
    target_link_libraries(eigen INTERFACE Eigen3::Eigen)
  endif()
endif()

# Core: blendshape model + non-linear feature space solver (EG2022 two-step)
add_library(nlbs_core STATIC src/blendshape.cpp)
target_include_directories(nlbs_core PUBLIC src)
target_link_libraries(nlbs_core PUBLIC eigen)

add_executable(nlbs_cli apps/cli.cpp)
target_link_libraries(nlbs_cli PRIVATE nlbs_core)

# Optional Dear ImGui + GLFW viewer
option(NLBS_VIEWER "Build the imgui/glfw viewer" OFF)
if(NLBS_VIEWER)
  set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  # X11 dev headers may be absent (pure wayland setups): fall back to the wayland backend
  include(CheckIncludeFileCXX)
  check_include_file_cxx(X11/Xlib.h NLBS_HAVE_X11)
  if(NOT NLBS_HAVE_X11)
    set(GLFW_BUILD_X11 OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_WAYLAND ON CACHE BOOL "" FORCE)
  endif()
  FetchContent_Declare(glfw GIT_REPOSITORY https://github.com/glfw/glfw GIT_TAG 3.4 GIT_SHALLOW TRUE)
  # docking release; since 1.92 misc/glad is gone and the opengl3 backend only ships a
  # stripped gl3w loader (no FBO entry points), so we plug the system GLEW into it
  FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui GIT_TAG v1.93.1-docking GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(glfw)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(GLEW REQUIRED IMPORTED_TARGET glew)
  FetchContent_GetProperties(imgui)
  if(NOT imgui_POPULATED)
    FetchContent_Populate(imgui)
    add_library(imgui STATIC
      ${imgui_SOURCE_DIR}/imgui.cpp
      ${imgui_SOURCE_DIR}/imgui_draw.cpp
      ${imgui_SOURCE_DIR}/imgui_tables.cpp
      ${imgui_SOURCE_DIR}/imgui_widgets.cpp
      ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
      ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
    set_source_files_properties(${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
      PROPERTIES COMPILE_DEFINITIONS IMGUI_IMPL_OPENGL_LOADER_CUSTOM
                 COMPILE_OPTIONS "-include;GL/glew.h")
    target_include_directories(imgui PUBLIC
      ${imgui_SOURCE_DIR}
      ${imgui_SOURCE_DIR}/backends)
    target_link_libraries(imgui PUBLIC glfw PkgConfig::GLEW ${CMAKE_DL_LIBS})
  endif()
  add_executable(nlbs_viewer apps/viewer.cpp)
  target_link_libraries(nlbs_viewer PRIVATE nlbs_core imgui)
endif()
