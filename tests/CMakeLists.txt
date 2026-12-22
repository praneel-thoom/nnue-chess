add_executable(
  unit_tests
  unit/smoke_test.cpp
  unit/bench_test.cpp
  unit/board_roundtrip_test.cpp
  unit/colour_flip_test.cpp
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
target_link_libraries(unit_tests PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(unit_tests)
gtest_discover_tests(unit_tests PROPERTIES LABELS fast)

# End-to-end: the engine binary itself, with piped input and from the command line. Covers the
# dispatch in main.cpp, which the unit tests do not reach.
add_test(NAME uci_session
         COMMAND ${CMAKE_COMMAND} -DENGINE=$<TARGET_FILE:engine> -DMODE=session
                 -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/uci/session_basic.txt
                 -P ${PROJECT_SOURCE_DIR}/cmake/run_uci_session.cmake)
add_test(NAME engine_bench_cli
         COMMAND ${CMAKE_COMMAND} -DENGINE=$<TARGET_FILE:engine> -DMODE=bench
                 -P ${PROJECT_SOURCE_DIR}/cmake/run_uci_session.cmake)
set_tests_properties(uci_session engine_bench_cli PROPERTIES LABELS fast TIMEOUT 300)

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
gtest_discover_tests(mate_suite_test TEST_FILTER "Suite/*" NO_PRETTY_VALUES PROPERTIES LABELS oracle)
# Local only, like perft_full: the prover recheck, including cases too slow for the search runs.
gtest_discover_tests(mate_suite_test TEST_FILTER "Proof/*" NO_PRETTY_VALUES PROPERTIES LABELS
                     mate_proof)

add_executable(symmetry_test oracle/symmetry_test.cpp)
target_include_directories(symmetry_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(symmetry_test PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(symmetry_test)
gtest_discover_tests(symmetry_test PROPERTIES LABELS oracle)
