add_executable(unit_tests unit/smoke_test.cpp)
target_link_libraries(unit_tests PRIVATE engine_core GTest::gtest_main)
nnue_set_warnings(unit_tests)
gtest_discover_tests(unit_tests PROPERTIES LABELS fast)

# Oracle suites (protected) are added here as they are created, with LABELS oracle.
