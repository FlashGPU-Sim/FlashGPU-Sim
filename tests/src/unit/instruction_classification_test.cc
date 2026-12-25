#include <gtest/gtest.h>
#include <new>
#include "abstract_hardware_model.h"

TEST(InstructionClassification, ReusedStorageDoesNotRetainMemoryKind) {
  for (const auto previous : {memory_load, memory_store}) {
    alignas(inst_t) unsigned char storage[sizeof(inst_t)];
    auto *inst = new (storage) inst_t;
    inst->memory_op = previous;
    inst->~inst_t();
    inst = new (storage) inst_t;
    inst->op = SP_OP;
    EXPECT_EQ(inst->memory_op, no_memory_op);
    EXPECT_FALSE(inst->is_load());
    EXPECT_FALSE(inst->is_store());
    inst->~inst_t();
  }
}
