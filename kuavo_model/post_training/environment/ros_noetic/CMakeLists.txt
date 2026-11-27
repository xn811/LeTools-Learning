cmake_minimum_required(VERSION 3.18)
project(letools_cv_bridge_compat LANGUAGES C CXX)

# Build pinned upstream C++/Python sources without catkin's system-Python setup.
# Development.Module does not embed libpython3.12.a in the extension on Linux.
find_package(Python3 3.12 EXACT REQUIRED COMPONENTS Interpreter Development.Module NumPy)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(PkgConfig REQUIRED)
pkg_check_modules(ROS REQUIRED IMPORTED_TARGET rosconsole sensor_msgs)
pkg_check_modules(TF2 REQUIRED IMPORTED_TARGET tf2)
pkg_check_modules(LZ4 REQUIRED IMPORTED_TARGET liblz4)

# The C++ bridge uses the distribution's Boost headers. Match its Regex DSO
# explicitly; ROS pkg-config libraries do not guarantee this transitive link.
find_path(PT_SYSTEM_BOOST_INCLUDE boost/version.hpp PATHS /usr/include NO_DEFAULT_PATH REQUIRED)
file(STRINGS "${PT_SYSTEM_BOOST_INCLUDE}/boost/version.hpp" boost_version_line
    REGEX "^#define BOOST_VERSION [0-9]+")
string(REGEX MATCH "[0-9]+" system_boost_number "${boost_version_line}")
if(NOT system_boost_number)
    message(FATAL_ERROR "Cannot identify the system Boost header version")
endif()
math(EXPR system_boost_major "${system_boost_number} / 100000")
math(EXPR system_boost_minor "${system_boost_number} / 100 % 1000")
math(EXPR system_boost_patch "${system_boost_number} % 100")
set(system_boost_version "${system_boost_major}.${system_boost_minor}.${system_boost_patch}")
find_file(PT_SYSTEM_BOOST_REGEX
    NAMES "libboost_regex.so.${system_boost_version}"
    PATHS "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}" "/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
    NO_DEFAULT_PATH REQUIRED)
message(STATUS "System Boost ${system_boost_version} Regex: ${PT_SYSTEM_BOOST_REGEX}")

foreach(required PT_CV_SOURCE PT_TF2_SOURCE PT_ROSLZ4_SOURCE PT_BOOST_INCLUDE PT_BOOST_LIBRARY PT_ROS_PREFIX)
    if(NOT DEFINED ${required} OR NOT EXISTS "${${required}}")
        message(FATAL_ERROR "Missing ${required}: ${${required}}")
    endif()
endforeach()
get_filename_component(private_boost_lib "${PT_BOOST_LIBRARY}" DIRECTORY)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# A private name avoids replacing the distribution's libcv_bridge.so.
add_library(letools_cv_bridge SHARED
    "${PT_CV_SOURCE}/src/cv_bridge.cpp"
    "${PT_CV_SOURCE}/src/rgb_colors.cpp")
target_include_directories(letools_cv_bridge PRIVATE "${PT_CV_SOURCE}/include" ${OpenCV_INCLUDE_DIRS})
target_include_directories(letools_cv_bridge SYSTEM BEFORE PRIVATE "${PT_SYSTEM_BOOST_INCLUDE}")
target_link_libraries(letools_cv_bridge PRIVATE PkgConfig::ROS ${OpenCV_LIBS} "${PT_SYSTEM_BOOST_REGEX}")
# This library does not use the Python C API: all its symbols must resolve now.
target_link_options(letools_cv_bridge PRIVATE "-Wl,--no-undefined")
set_target_properties(letools_cv_bridge PROPERTIES
    INSTALL_RPATH "${PT_ROS_PREFIX}/lib"
    BUILD_WITH_INSTALL_RPATH FALSE)

add_library(cv_bridge_boost MODULE
    "${PT_CV_SOURCE}/src/module.cpp"
    "${PT_CV_SOURCE}/src/module_opencv4.cpp")
target_compile_definitions(cv_bridge_boost PRIVATE PYTHON3)
target_include_directories(cv_bridge_boost BEFORE PRIVATE "${PT_BOOST_INCLUDE}")
target_include_directories(cv_bridge_boost PRIVATE
    "${PT_CV_SOURCE}/include" "${PT_CV_SOURCE}/src" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(cv_bridge_boost PRIVATE
    letools_cv_bridge "${PT_BOOST_LIBRARY}" Python3::Module Python3::NumPy
    PkgConfig::ROS ${OpenCV_LIBS})
set_target_properties(cv_bridge_boost PROPERTIES
    PREFIX ""
    INSTALL_RPATH "$ORIGIN/../../../..;${private_boost_lib};${PT_ROS_PREFIX}/lib"
    BUILD_WITH_INSTALL_RPATH FALSE)

set(python_destination "lib/python3.12/site-packages")
install(TARGETS letools_cv_bridge LIBRARY DESTINATION lib)
install(TARGETS cv_bridge_boost LIBRARY DESTINATION "${python_destination}/cv_bridge/boost")
install(DIRECTORY "${PT_CV_SOURCE}/python/cv_bridge/"
    DESTINATION "${python_destination}/cv_bridge"
    FILES_MATCHING PATTERN "*.py")
# Upstream catkin normally generates this package marker.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/boost_init.py" "# Native cv_bridge bindings.\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/boost_init.py"
    DESTINATION "${python_destination}/cv_bridge/boost" RENAME __init__.py)

# SDK imports tf2_py indirectly. The distribution extension targets Python 3.8;
# rebuild the original C API binding against the selected Python 3.12 instead.
add_library(letools_tf2_py MODULE "${PT_TF2_SOURCE}/src/tf2_py.cpp")
target_compile_definitions(letools_tf2_py PRIVATE PY_SSIZE_T_CLEAN)
target_include_directories(letools_tf2_py PRIVATE "${PT_TF2_SOURCE}/src")
target_link_libraries(letools_tf2_py PRIVATE Python3::Module PkgConfig::TF2)
set_target_properties(letools_tf2_py PROPERTIES
    PREFIX "" OUTPUT_NAME "_tf2"
    INSTALL_RPATH "${PT_ROS_PREFIX}/lib"
    BUILD_WITH_INSTALL_RPATH FALSE)
install(TARGETS letools_tf2_py LIBRARY DESTINATION "${python_destination}/tf2_py")
if(EXISTS "${PT_TF2_SOURCE}/src/tf2_py/__init__.py")
    install(DIRECTORY "${PT_TF2_SOURCE}/src/tf2_py/"
        DESTINATION "${python_destination}/tf2_py" FILES_MATCHING PATTERN "*.py")
else()
    # Equivalent package export of the complete native module, not a substitute API.
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tf2_init.py" "from ._tf2 import *\n")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/tf2_init.py"
        DESTINATION "${python_destination}/tf2_py" RENAME __init__.py)
endif()
install(FILES "${PT_TF2_SOURCE}/package.xml" "${PT_TF2_SOURCE}/src/tf2_py.cpp"
    "${PT_TF2_SOURCE}/src/python_compat.h" DESTINATION share/letools_tf2_py/upstream-notices)

# Keep the upstream two-library layout: lz4s.h defines global C constants, so
# the codec and Python wrapper must not be merged into one shared object.
add_library(letools_roslz4_core SHARED
    "${PT_ROSLZ4_SOURCE}/src/lz4s.c"
    "${PT_ROSLZ4_SOURCE}/src/xxhash.c")
target_compile_definitions(letools_roslz4_core PRIVATE XXH_NAMESPACE=ROSLZ4_)
target_include_directories(letools_roslz4_core PRIVATE
    "${PT_ROSLZ4_SOURCE}/include" "${PT_ROSLZ4_SOURCE}/src" "${PT_ROS_PREFIX}/include")
target_link_libraries(letools_roslz4_core PRIVATE PkgConfig::LZ4)
target_link_options(letools_roslz4_core PRIVATE "-Wl,--no-undefined")
set_target_properties(letools_roslz4_core PROPERTIES OUTPUT_NAME "letools_roslz4"
    C_STANDARD 99 C_STANDARD_REQUIRED ON)

add_library(letools_roslz4 MODULE "${PT_ROSLZ4_SOURCE}/src/_roslz4module.c")
target_compile_definitions(letools_roslz4 PRIVATE PY_SSIZE_T_CLEAN)
target_include_directories(letools_roslz4 PRIVATE
    "${PT_ROSLZ4_SOURCE}/include" "${PT_ROSLZ4_SOURCE}/src" "${PT_ROS_PREFIX}/include")
target_link_libraries(letools_roslz4 PRIVATE Python3::Module letools_roslz4_core)
set_target_properties(letools_roslz4 PROPERTIES PREFIX "" OUTPUT_NAME "_roslz4"
    INSTALL_RPATH "$ORIGIN/../../.." BUILD_WITH_INSTALL_RPATH FALSE
    C_STANDARD 99 C_STANDARD_REQUIRED ON)
install(TARGETS letools_roslz4_core LIBRARY DESTINATION lib)
install(TARGETS letools_roslz4 LIBRARY DESTINATION "${python_destination}/roslz4")
install(DIRECTORY "${PT_ROSLZ4_SOURCE}/src/roslz4/"
    DESTINATION "${python_destination}/roslz4" FILES_MATCHING PATTERN "*.py")
install(FILES "${PT_ROSLZ4_SOURCE}/package.xml" "${PT_ROSLZ4_SOURCE}/src/_roslz4module.c"
    "${PT_ROSLZ4_SOURCE}/src/lz4s.c" "${PT_ROSLZ4_SOURCE}/src/xxhash.c"
    DESTINATION share/letools_roslz4/upstream-notices)

# Retain upstream notices with the private installation.
install(FILES "${PT_CV_SOURCE}/package.xml" DESTINATION share/letools_cv_bridge)
install(FILES
    "${PT_CV_SOURCE}/src/module.cpp"
    "${PT_CV_SOURCE}/src/module.hpp"
    "${PT_CV_SOURCE}/src/cv_bridge.cpp"
    "${PT_CV_SOURCE}/python/cv_bridge/core.py"
    DESTINATION share/letools_cv_bridge/upstream-notices)
