cmake_minimum_required(VERSION 3.10)

# Set the toolchain file for vcpkg integration
set(CMAKE_TOOLCHAIN_FILE "C:/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "Vcpkg toolchain file")

project(HandTrackingFilter LANGUAGES CXX)

# Enforce C++17 standard (supported by MSVC in VS 18)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCV package (will be resolved by vcpkg's toolchain file)
find_package(OpenCV REQUIRED)

# Print OpenCV details for build verification
message(STATUS "OpenCV library status:")
message(STATUS "    version: ${OpenCV_VERSION}")
message(STATUS "    libraries: ${OpenCV_LIBS}")
message(STATUS "    include path: ${OpenCV_INCLUDE_DIRS}")

# Include directory for header files
include_directories(include)

# Define the build target and its source files
add_executable(HandTrackingFilter
    src/main.cpp
    src/CameraStream.cpp
    src/GestureDetector.cpp
    src/FilterManager.cpp
)

# Link the OpenCV libraries to our executable
target_link_libraries(HandTrackingFilter PRIVATE ${OpenCV_LIBS})

# Set HandTrackingFilter as the default startup project in Visual Studio
set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT HandTrackingFilter)
