#include "RadixCache.hpp"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <queue>
#include <stdexcept>

namespace lw {

RadixCache::RadixCache(int block_size) : block_size_(block_size) {
    if (block_size <= 0) {
        throw std::invalid_argument("RadixCache block_size must be positive");
    }
    Node root;
    root.id = 0;
    root.parent = -1;
    root.alive = true;
    root.last_access_ts = ++clock_;
    nodes_.push_back(std::move(root));
}

std::vector<int> RadixCache::block_key_at(const std::vector<int>& tokens, int pos) const {
    return std::vector<int>(tokens.begin() + pos, tokens.begin() + pos + block_size_);
}

int RadixCache::create_node(int parent, std::vector<int> key, std::vector<int> block_ids) {
    Node node;
    node.id = next_node_id_++;
    node.parent = parent;
    node.key = std::move(key);
    node.block_ids = std::move(block_ids);
    node.last_access_ts = ++clock_;
    node.alive = true;

    std::vector<int> first_blk = block_key_at(node.key, 0);
    int id = node.id;
    nodes_.push_back(std::move(node));
    nodes_[parent].children[std::move(first_blk)] = id;
    total_blocks_ += static_cast<int>(nodes_[id].block_ids.size());
    return id;
}

int RadixCache::split_node(int child_id, int split_token_pos) {
    Node& child = nodes_[child_id];
    int parent_id = child.parent;
    int split_blk_pos = split_token_pos / block_size_;

    std::vector<int> mid_key(child.key.begin(), child.key.begin() + split_token_pos);
    std::vector<int> mid_blocks(child.block_ids.begin(), child.block_ids.begin() + split_blk_pos);

    std::vector<int> rem_key(child.key.begin() + split_token_pos, child.key.end());
    std::vector<int> rem_blocks(child.block_ids.begin() + split_blk_pos, child.block_ids.end());

    Node mid;
    mid.id = next_node_id_++;
    mid.parent = parent_id;
    mid.key = std::move(mid_key);
    mid.block_ids = std::move(mid_blocks);
    mid.ref_count = child.ref_count;
    mid.last_access_ts = child.last_access_ts;
    mid.alive = true;
    int mid_id = mid.id;

    std::vector<int> old_first_blk = block_key_at(child.key, 0);
    std::vector<int> rem_first_blk = block_key_at(rem_key, 0);
    child.parent = mid_id;
    child.key = std::move(rem_key);
    child.block_ids = std::move(rem_blocks);
    mid.children[std::move(rem_first_blk)] = child_id;

    nodes_[parent_id].children[std::move(old_first_blk)] = mid_id;
    nodes_.push_back(std::move(mid));
    return mid_id;
}

RadixMatchResult RadixCache::match_prefix(const std::vector<int>& tokens) {
    RadixMatchResult res;
    int aligned_len = (static_cast<int>(tokens.size()) / block_size_) * block_size_;
    if (aligned_len == 0) return res;

    int curr = 0;
    int pos  = 0;
    uint64_t ts = ++clock_;
    nodes_[0].last_access_ts = ts;

    while (pos < aligned_len) {
        std::vector<int> blk_key = block_key_at(tokens, pos);
        auto it = nodes_[curr].children.find(blk_key);
        if (it == nodes_[curr].children.end()) break;

        int child_id = it->second;
        const int edge_len = static_cast<int>(nodes_[child_id].key.size());

        int match_toks = 0;
        while (match_toks < edge_len && (pos + match_toks) < aligned_len &&
               nodes_[child_id].key[match_toks] == tokens[pos + match_toks]) {
            ++match_toks;
        }

        int match_blks = match_toks / block_size_;
        int aligned_match_toks = match_blks * block_size_;
        if (aligned_match_toks == 0) break;

        if (aligned_match_toks < edge_len) {
            child_id = split_node(child_id, aligned_match_toks);
        }

        nodes_[child_id].last_access_ts = ts;
        res.block_ids.insert(
            res.block_ids.end(),
            nodes_[child_id].block_ids.begin(),
            nodes_[child_id].block_ids.end()
        );
        pos += aligned_match_toks;
        curr = child_id;
    }

    res.matched_tokens = pos;
    res.node_id = curr;
    return res;
}

int RadixCache::insert_prefix(
    const std::vector<int>& tokens,
    const std::vector<int>& block_ids,
    std::vector<int>* out_duplicate_blocks
) {
    int aligned_blks = std::min(static_cast<int>(tokens.size()) / block_size_,
                                static_cast<int>(block_ids.size()));
    int aligned_len = aligned_blks * block_size_;
    if (aligned_len == 0) return 0;

    int curr = 0;
    int pos  = 0;
    uint64_t ts = ++clock_;
    nodes_[0].last_access_ts = ts;

    while (pos < aligned_len) {
        std::vector<int> blk_key = block_key_at(tokens, pos);
        auto it = nodes_[curr].children.find(blk_key);
        if (it == nodes_[curr].children.end()) {
            std::vector<int> rem_key(tokens.begin() + pos, tokens.begin() + aligned_len);
            std::vector<int> rem_blks(block_ids.begin() + (pos / block_size_),
                                      block_ids.begin() + aligned_blks);
            return create_node(curr, std::move(rem_key), std::move(rem_blks));
        }

        int child_id = it->second;
        int edge_len = static_cast<int>(nodes_[child_id].key.size());
        int match_toks = 0;
        while (match_toks < edge_len && (pos + match_toks) < aligned_len &&
               nodes_[child_id].key[match_toks] == tokens[pos + match_toks]) {
            ++match_toks;
        }

        int match_blks = match_toks / block_size_;
        int aligned_match = match_blks * block_size_;

        if (aligned_match < edge_len) {
            child_id = split_node(child_id, aligned_match);
        }

        if (out_duplicate_blocks != nullptr) {
            int blk_start = pos / block_size_;
            for (int b = 0; b < match_blks; ++b) {
                if (block_ids[blk_start + b] != nodes_[child_id].block_ids[b]) {
                    out_duplicate_blocks->push_back(block_ids[blk_start + b]);
                }
            }
        }

        nodes_[child_id].last_access_ts = ts;
        pos += aligned_match;
        curr = child_id;
    }

    return curr;
}

void RadixCache::lock_ref(int node_id) {
    int curr = node_id;
    while (curr > 0) {
        nodes_[curr].ref_count += 1;
        curr = nodes_[curr].parent;
    }
}

void RadixCache::unlock_ref(int node_id) {
    int curr = node_id;
    while (curr > 0) {
        if (nodes_[curr].ref_count > 0) {
            nodes_[curr].ref_count -= 1;
        }
        curr = nodes_[curr].parent;
    }
}

std::vector<int> RadixCache::evict(int num_blocks_needed) {
    std::vector<int> freed_blocks;
    if (num_blocks_needed <= 0) return freed_blocks;

    struct Candidate {
        uint64_t ts;
        int node_id;
        bool operator>(const Candidate& o) const { return ts > o.ts; }
    };

    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pq;
    for (const Node& n : nodes_) {
        if (n.alive && n.id != 0 && n.ref_count == 0 && n.children.empty()) {
            pq.push({n.last_access_ts, n.id});
        }
    }

    while (!pq.empty() && static_cast<int>(freed_blocks.size()) < num_blocks_needed) {
        Candidate c = pq.top();
        pq.pop();

        Node& n = nodes_[c.node_id];
        if (!n.alive || n.ref_count > 0 || !n.children.empty()) continue;

        freed_blocks.insert(freed_blocks.end(), n.block_ids.begin(), n.block_ids.end());
        total_blocks_ -= static_cast<int>(n.block_ids.size());
        n.alive = false;

        int pid = n.parent;
        if (pid >= 0) {
            nodes_[pid].children.erase(block_key_at(n.key, 0));
            if (pid != 0 && nodes_[pid].alive && nodes_[pid].ref_count == 0 &&
                nodes_[pid].children.empty()) {
                pq.push({nodes_[pid].last_access_ts, pid});
            }
        }
    }

    return freed_blocks;
}

int RadixCache::node_count() const {
    int cnt = 0;
    for (const Node& n : nodes_) {
        if (n.alive) ++cnt;
    }
    return cnt;
}

} // namespace lw

#ifndef ENGINE_LIB
int main() {
    using namespace lw;

    const int blk_size = 4;
    RadixCache cache(blk_size);

    // Prompt A: [1,2,3,4 | 5,6,7,8 | 9,10,11,12] -> blocks [10, 11, 12]
    std::vector<int> pA = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<int> bA = {10, 11, 12};
    int nodeA = cache.insert_prefix(pA, bA);
    assert(cache.total_cached_blocks() == 3);

    // Prompt B shares first 2 blocks [1..8] and diverges at block 3 -> [13,14,15,16]
    std::vector<int> pB = {1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16};
    auto matchB = cache.match_prefix(pB);
    assert(matchB.matched_tokens == 8);
    assert(matchB.block_ids == (std::vector<int>{10, 11}));

    std::vector<int> dup_blocks;
    std::vector<int> bB = {99, 98, 13};
    int nodeB = cache.insert_prefix(pB, bB, &dup_blocks);
    assert(nodeB > 0);
    assert((dup_blocks == std::vector<int>{99, 98}));
    assert(cache.total_cached_blocks() == 4); // blocks 10, 11, 12, 13

    // Prompt C shares ONLY token 1 inside block 0 (intra-block divergence, e.g. common BOS token!)
    std::vector<int> pC = {1, 99, 98, 97};
    auto matchC = cache.match_prefix(pC);
    assert(matchC.matched_tokens == 0);
    int nodeC = cache.insert_prefix(pC, {14});
    assert(nodeC > 0);
    assert(cache.total_cached_blocks() == 5);

    // Lock nodeA, evict 2 blocks -> evicts nodeB (13) and nodeC (14), preserving locked nodeA!
    cache.lock_ref(nodeA);
    auto freed = cache.evict(2);
    assert(freed.size() == 2);
    assert(cache.total_cached_blocks() == 3);

    cache.unlock_ref(nodeA);
    auto freed2 = cache.evict(3);
    assert(freed2.size() == 3);
    assert(cache.total_cached_blocks() == 0);

    std::cout << "[RadixCache] Prefix match, edge split, intra-block BOS divergence, ref lock & LRU eviction OK\n";
    std::cout << "Result: PASS\n";
    return 0;
}
#endif
