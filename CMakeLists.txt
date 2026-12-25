cmake_minimum_required(VERSION 3.20)
project(vkfi LANGUAGES C)
find_path(VULKAN_HEADERS vulkan/vulkan_core.h HINTS "$ENV{VULKAN_SDK}/include" REQUIRED)
find_program(GLSLANG glslangValidator REQUIRED)
find_program(SPIRV_VAL spirv-val REQUIRED)
add_library(vkfi INTERFACE)
target_compile_features(vkfi INTERFACE c_std_11)
target_include_directories(vkfi INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}" "${VULKAN_HEADERS}")
foreach(source frame_motion.frag frame_midpoint.frag test_fullscreen.vert)
  get_filename_component(stage "${source}" NAME_WE)
  set(out "${CMAKE_CURRENT_BINARY_DIR}/${stage}.spv")
  add_custom_command(OUTPUT "${out}"
    COMMAND "${GLSLANG}" --target-env vulkan1.2 -V "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -o "${out}"
    COMMAND "${SPIRV_VAL}" --target-env vulkan1.2 "${out}"
    DEPENDS "${source}" VERBATIM)
  add_custom_target(${stage} ALL DEPENDS "${out}")
endforeach()
foreach(stage frame_motion frame_midpoint)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${stage}_mixed.spv"
    COMMAND "${GLSLANG}" --target-env vulkan1.2 -V -DVKFI_MIXED_PRECISION=1
            "${CMAKE_CURRENT_SOURCE_DIR}/${stage}.frag" -o "${CMAKE_CURRENT_BINARY_DIR}/${stage}_mixed.spv"
    COMMAND "${SPIRV_VAL}" --target-env vulkan1.2 "${CMAKE_CURRENT_BINARY_DIR}/${stage}_mixed.spv"
    DEPENDS ${stage}.frag VERBATIM)
  add_custom_target(${stage}_mixed ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/${stage}_mixed.spv")
endforeach()
enable_testing()
add_executable(test-history test_history.c)
target_link_libraries(test-history PRIVATE vkfi)
target_compile_options(test-history PRIVATE -UNDEBUG)
add_test(NAME history COMMAND test-history)
# Runs wherever a Vulkan loader and any device exist; reports "skipped" otherwise.
find_library(VULKAN_LOADER NAMES vulkan vulkan-1 HINTS "$ENV{VULKAN_SDK}/lib")
if(VULKAN_LOADER)
  add_executable(test-gpu test_gpu.c)
  target_link_libraries(test-gpu PRIVATE vkfi "${VULKAN_LOADER}")
  if(NOT MSVC)
    target_link_libraries(test-gpu PRIVATE m)
  endif()
  add_dependencies(test-gpu frame_motion frame_motion_mixed frame_midpoint frame_midpoint_mixed test_fullscreen)
  add_test(NAME gpu COMMAND test-gpu "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME gpu-mixed COMMAND test-gpu "${CMAKE_CURRENT_BINARY_DIR}" --mixed)
  set_tests_properties(gpu gpu-mixed PROPERTIES SKIP_RETURN_CODE 77)
endif()
