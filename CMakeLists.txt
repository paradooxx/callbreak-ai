cmake_minimum_required(VERSION 3.16)
project(callbreak C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Shared warning & optimization flags for project targets
if(MSVC)
    set(CB_WARN_FLAGS /W4)
else()
    set(CB_WARN_FLAGS -O3 -Wall -Wextra)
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
# 2. Pure-C Neural Network Unit Tests & Gradient Check (ZERO raylib dependency)
# ---------------------------------------------------------------------------
add_executable(test_nn
    src/nn/nn.c
    tests/test_nn.c
)
target_include_directories(test_nn PRIVATE src)
target_compile_options(test_nn PRIVATE ${CB_WARN_FLAGS})
if(UNIX AND NOT APPLE)
    target_link_libraries(test_nn PRIVATE m)
endif()

# ---------------------------------------------------------------------------
# 3. Headless Multi-Threaded PPO RL Trainer (ZERO raylib dependency)
# ---------------------------------------------------------------------------
add_executable(callbreak_train
    src/core/callbreak.c
    src/nn/nn.c
    src/agents/random_bot.c
    src/train/encoder.c
    src/train/train_main.c
)
target_include_directories(callbreak_train PRIVATE src)
target_compile_options(callbreak_train PRIVATE ${CB_WARN_FLAGS})
if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(callbreak_train PRIVATE Threads::Threads)
    if(NOT APPLE)
        target_link_libraries(callbreak_train PRIVATE m)
    endif()
endif()

# ---------------------------------------------------------------------------
# 3b. Vectorized C99 Environment Shared Library (for GPU PPO Training)
# ---------------------------------------------------------------------------
add_library(callbreak_env SHARED
    src/core/callbreak.c
    src/agents/random_bot.c
    src/train/encoder.c
    src/train/vec_env.c
)
target_include_directories(callbreak_env PRIVATE src)
target_compile_options(callbreak_env PRIVATE ${CB_WARN_FLAGS})
set_target_properties(callbreak_env PROPERTIES PREFIX "")
if(UNIX)
    target_link_libraries(callbreak_env PRIVATE Threads::Threads)
endif()

# ---------------------------------------------------------------------------
# 4. Graphical Game Target (links against raylib)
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
    src/nn/nn.c
    src/agents/random_bot.c
    src/agents/nn_bot.c
    src/train/encoder.c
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
