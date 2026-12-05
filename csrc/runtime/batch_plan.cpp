#include "tinyserve/batch_plan.h"

#include <stdexcept>
#include <string>

BatchPlan BatchPlan::prefill(int slot, int start_pos, const std::vector<int32_t>& ids) {
    BatchPlan p;
    p.is_prefill = true;
    p.token_ids = ids;
    p.positions.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) p.positions[i] = start_pos + static_cast<int>(i);
    p.seqs.push_back({slot, start_pos, static_cast<int>(ids.size()), 0});
    return p;
}

BatchPlan BatchPlan::decode(const std::vector<DecodeItem>& items) {
    BatchPlan p;
    p.is_prefill = false;
    for (size_t i = 0; i < items.size(); ++i) {
        p.token_ids.push_back(items[i].token);
        p.positions.push_back(items[i].pos);
        p.seqs.push_back({items[i].slot, items[i].pos, 1, static_cast<int>(i)});
    }
    return p;
}

void validate_plan(const BatchPlan& plan, int max_seq, int num_slots, int vocab_size) {
    auto fail = [](const std::string& msg) { throw std::invalid_argument("BatchPlan: " + msg); };
    if (plan.seqs.empty()) fail("no sequences");
    if (plan.positions.size() != plan.token_ids.size()) fail("positions/token_ids size mismatch");
    if (plan.is_prefill && plan.num_seqs() != 1)
        fail("a prefill step takes exactly one sequence (for now)");

    std::vector<bool> slot_used(num_slots, false);
    int offset = 0;
    for (const SeqEntry& s : plan.seqs) {
        const std::string who = "slot " + std::to_string(s.slot) + ": ";
        if (s.slot < 0 || s.slot >= num_slots) fail(who + "out of range");
        if (slot_used[s.slot]) fail(who + "appears twice in one step");
        slot_used[s.slot] = true;
        if (s.num_tokens < 1) fail(who + "no tokens");
        if (!plan.is_prefill && s.num_tokens != 1)
            fail(who + "decode takes one token per sequence");
        if (s.start_pos < 0 || s.start_pos + s.num_tokens > max_seq)
            fail(who + "positions " + std::to_string(s.start_pos) + ".." +
                 std::to_string(s.start_pos + s.num_tokens - 1) + " do not fit in " +
                 std::to_string(max_seq));
        if (s.token_offset != offset) fail(who + "token_offset does not follow the previous one");
        if (offset + s.num_tokens > plan.num_tokens())
            fail("sequences need more tokens than token_ids has");
        for (int i = 0; i < s.num_tokens; ++i)
            if (plan.positions[offset + i] != s.start_pos + i)
                fail(who + "positions not consecutive");
        offset += s.num_tokens;
    }
    if (offset != plan.num_tokens()) fail("token_ids has tokens that belong to no sequence");
    for (int32_t id : plan.token_ids)
        if (id < 0 || id >= vocab_size) fail("bad token id " + std::to_string(id));
}
