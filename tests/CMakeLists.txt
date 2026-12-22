add_executable(
  unit_tests
  unit/smoke_test.cpp
  unit/board_roundtrip_test.cpp
  unit/hce_test.cpp
  unit/material_test.cpp
  unit/move_order_test.cpp
  unit/perft_test.cpp
  unit/position_test.cpp
  unit/search_legal_test.cpp
  unit/search_test.cpp
  unit/selfplay_rules_test.cpp
  unit/tt_test.cpp
  unit/zobrist_test.cpp)
target_include_directories(unit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(unit_tests PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(unit_tests)
gtest_discover_tests(unit_tests PROPERTIES LABELS fast)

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
