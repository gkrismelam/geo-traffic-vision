cmake_minimum_required(VERSION 3.20)
project(geostream_ingest LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# program name, then its source file
add_executable(frame_size src/frame_size.cpp)