cmake_minimum_required(VERSION 3.16)
project(callbreak C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Shared warning flags for project targets
if(MSVC)
    set(CB_WARN_FLAGS /W4)
else()
    set(CB_WARN_FLAGS -Wall -Wextra)
endif()

# ---------------------------------------------------------------------------
# 1. Headless Verification & RL Simulation Target (ZERO raylib dependency)
# ---------------------------------------------------------------------------
add_executable(callbreak_headless
    src/core/callbreak.c
    src/agents/random_bot.c
    src/train/headless_main.c
)
target_include_directories(callbreak_headless PRIVATE src)
target_compile_options(callbreak_headless PRIVATE ${CB_WARN_FLAGS})

# ---------------------------------------------------------------------------
# 2. Graphical Game Target (links against raylib)
# ---------------------------------------------------------------------------
find_package(raylib 5.0 QUIET)
if(NOT raylib_FOUND)
    include(FetchContent)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(BUILD_GAMES OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        raylib
        GIT_REPOSITORY https://github.com/raysan5/raylib.git
        GIT_TAG        5.5
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(raylib)
endif()

add_executable(callbreak_game
    src/core/callbreak.c
    src/agents/random_bot.c
    src/ui/assets.c
    src/ui/renderer.c
    src/main.c
)
target_include_directories(callbreak_game PRIVATE src)
target_compile_options(callbreak_game PRIVATE ${CB_WARN_FLAGS})
target_link_libraries(callbreak_game PRIVATE raylib)

if(WIN32 AND NOT MSVC)
    target_link_libraries(callbreak_game PRIVATE winmm gdi32 opengl32)
endif()
