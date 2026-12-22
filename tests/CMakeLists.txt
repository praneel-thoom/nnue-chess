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
  unit/tt_test.cpp
  unit/zobrist_test.cpp)
target_include_directories(unit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(unit_tests PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(unit_tests)
gtest_discover_tests(unit_tests PROPERTIES LABELS fast)

# Oracle suites (protected) are added here as they are created, with LABELS oracle.
add_executable(perft_test oracle/perft_test.cpp)
target_link_libraries(perft_test PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(perft_test)
gtest_discover_tests(perft_test TEST_FILTER "Reduced/*" NO_PRETTY_VALUES PROPERTIES LABELS oracle)
# Local only. CI selects labels with the regex "fast|oracle", so this label must match neither word.
gtest_discover_tests(perft_test TEST_FILTER "Full/*" NO_PRETTY_VALUES PROPERTIES LABELS perft_full)
