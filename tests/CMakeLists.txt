add_executable(
  unit_tests
  unit/smoke_test.cpp
  unit/bench_test.cpp
  unit/board_roundtrip_test.cpp
  unit/colour_flip_test.cpp
  unit/datagen_check_test.cpp
  unit/datagen_filter_test.cpp
  unit/datagen_game_test.cpp
  unit/datagen_rng_test.cpp
  unit/datagen_run_test.cpp
  unit/datagen_writer_test.cpp
  unit/format_test.cpp
  unit/hce_test.cpp
  unit/mate_prover_test.cpp
  unit/material_test.cpp
  unit/move_order_test.cpp
  unit/perft_test.cpp
  unit/position_test.cpp
  unit/search_legal_test.cpp
  unit/search_test.cpp
  unit/selfplay_rules_test.cpp
  unit/tt_test.cpp
  unit/uci_test.cpp
  unit/uci_text_test.cpp
  unit/zobrist_test.cpp)
target_include_directories(unit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# Committed fixtures shared with the Python tests: format_test.cpp (INV-D1) and hce_test.cpp.
target_compile_definitions(unit_tests PRIVATE NNUE_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(unit_tests PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(unit_tests)
gtest_discover_tests(unit_tests PROPERTIES LABELS fast)

# Prints the handcrafted evaluation of every record of a file. Not a test: the tuner compares its own
# evaluation with this output (python -m tuner.tune --check-parity).
add_executable(eval_dump tools/eval_dump.cpp)
target_link_libraries(eval_dump PRIVATE engine_core)
nnue_set_warnings(eval_dump)
# No output with exit status 0 would mean a file without records.
add_test(NAME eval_dump_refuses_a_directory COMMAND eval_dump ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(eval_dump_refuses_a_directory PROPERTIES LABELS fast WILL_FAIL TRUE)

# End-to-end: the engine binary itself, with piped input and from the command line. Covers the
# dispatch in main.cpp, which the unit tests do not reach.
add_test(NAME uci_session
         COMMAND ${CMAKE_COMMAND} -DENGINE=$<TARGET_FILE:engine> -DMODE=session
                 -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/uci/session_basic.txt
                 -P ${PROJECT_SOURCE_DIR}/cmake/run_uci_session.cmake)
add_test(NAME engine_bench_cli
         COMMAND ${CMAKE_COMMAND} -DENGINE=$<TARGET_FILE:engine> -DMODE=bench
                 -P ${PROJECT_SOURCE_DIR}/cmake/run_uci_session.cmake)
add_test(NAME engine_datagen_cli
         COMMAND ${CMAKE_COMMAND} -DENGINE=$<TARGET_FILE:engine> -DMODE=datagen
                 -DWORK=${CMAKE_CURRENT_BINARY_DIR}/datagen_cli
                 -P ${PROJECT_SOURCE_DIR}/cmake/run_uci_session.cmake)
set_tests_properties(uci_session engine_bench_cli engine_datagen_cli PROPERTIES LABELS fast
                     TIMEOUT 300)

# Bench signature (spec INV-I2, docs/decisions.md D-025). bench_signature compares this build's
# bench total with bench/signature.txt; local only, like perft_full, so its label must match
# neither "fast" nor "oracle" (CI runs the same comparison in the job bench-signature). The two
# negative tests prove that the check scripts fail on bad input; they run no engine and are cheap.
add_test(NAME bench_signature
         COMMAND ${CMAKE_COMMAND} -DSIGNATURE=${PROJECT_SOURCE_DIR}/bench/signature.txt
                 -DENGINE=$<TARGET_FILE:engine> -P ${PROJECT_SOURCE_DIR}/cmake/check_bench_signature.cmake)
set_tests_properties(bench_signature PROPERTIES LABELS signature TIMEOUT 300)
add_test(NAME check_bench_signature_negative
         COMMAND ${CMAKE_COMMAND} -DCHECK=${PROJECT_SOURCE_DIR}/cmake/check_bench_signature.cmake
                 -DWORK=${CMAKE_CURRENT_BINARY_DIR}/check_bench_signature_negative
                 -P ${PROJECT_SOURCE_DIR}/cmake/test_check_bench_signature.cmake)
find_package(Git QUIET)
add_test(NAME check_signature_commits_negative
         COMMAND ${CMAKE_COMMAND} -DCHECK=${PROJECT_SOURCE_DIR}/cmake/check_signature_commits.cmake
                 -DWORK=${CMAKE_CURRENT_BINARY_DIR}/check_signature_commits_negative
                 -DPROJECT_DIR=${PROJECT_SOURCE_DIR} -DGIT=${GIT_EXECUTABLE}
                 -P ${PROJECT_SOURCE_DIR}/cmake/test_check_signature_commits.cmake)
set_tests_properties(check_bench_signature_negative check_signature_commits_negative
                     PROPERTIES LABELS fast TIMEOUT 120)
# The driver prints this line when git is not installed, so ctest reports the test as skipped
# instead of passing it silently. A regular expression, not SKIP_RETURN_CODE: a cmake -P script can
# set its own exit code only from CMake 3.29 (cmake_language(EXIT)), above this project's minimum.
set_tests_properties(check_signature_commits_negative
                     PROPERTIES SKIP_REGULAR_EXPRESSION "check_signature_commits: skipped")

# The HCE self-play smoke check (64 games). Local only: run it in Release before review. Like
# perft_full below, the label must match neither "fast" nor "oracle", so that CI does not select it.
add_executable(selfplay_test selfplay/hce_vs_material_test.cpp)
target_include_directories(selfplay_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(selfplay_test PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(selfplay_test)
gtest_discover_tests(selfplay_test PROPERTIES LABELS selfplay TIMEOUT 1800)

# Oracle suites (protected) are added here as they are created, with LABELS oracle.
add_executable(perft_test oracle/perft_test.cpp)
target_link_libraries(perft_test PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(perft_test)
gtest_discover_tests(perft_test TEST_FILTER "Reduced/*" NO_PRETTY_VALUES PROPERTIES LABELS oracle)
# Local only. CI selects labels with the regex "fast|oracle", so this label must match neither word.
gtest_discover_tests(perft_test TEST_FILTER "Full/*" NO_PRETTY_VALUES PROPERTIES LABELS perft_full)

add_executable(mate_suite_test oracle/mate_suite_test.cpp)
target_include_directories(mate_suite_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mate_suite_test PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(mate_suite_test)
gtest_discover_tests(mate_suite_test TEST_FILTER "Suite/*:NullMove/*:Lmr/*:Aspiration/*"
                     NO_PRETTY_VALUES PROPERTIES LABELS oracle)
# Local only, like perft_full: the prover recheck, including cases too slow for the search runs.
gtest_discover_tests(mate_suite_test TEST_FILTER "Proof/*" NO_PRETTY_VALUES PROPERTIES LABELS
                     mate_proof)

add_executable(zugzwang_suite_test oracle/zugzwang_suite_test.cpp)
target_include_directories(zugzwang_suite_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(zugzwang_suite_test PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(zugzwang_suite_test)
gtest_discover_tests(zugzwang_suite_test TEST_FILTER "Suite/*" NO_PRETTY_VALUES TEST_PREFIX
                     "Zugzwang" PROPERTIES LABELS oracle)
gtest_discover_tests(zugzwang_suite_test TEST_FILTER "Proof/*" NO_PRETTY_VALUES TEST_PREFIX
                     "Zugzwang" PROPERTIES LABELS mate_proof)

add_executable(late_quiet_suite_test oracle/late_quiet_suite_test.cpp)
target_include_directories(late_quiet_suite_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(late_quiet_suite_test PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(late_quiet_suite_test)
gtest_discover_tests(late_quiet_suite_test TEST_FILTER "Suite/*" NO_PRETTY_VALUES TEST_PREFIX
                     "LateQuiet" PROPERTIES LABELS oracle)
gtest_discover_tests(late_quiet_suite_test TEST_FILTER "Proof/*" NO_PRETTY_VALUES TEST_PREFIX
                     "LateQuiet" PROPERTIES LABELS mate_proof)

add_executable(symmetry_test oracle/symmetry_test.cpp)
target_include_directories(symmetry_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(symmetry_test PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(symmetry_test)
gtest_discover_tests(symmetry_test PROPERTIES LABELS oracle)
