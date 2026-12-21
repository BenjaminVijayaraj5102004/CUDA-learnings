#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace lw {

struct RadixMatchResult {
    int matched_tokens = 0;
    std::vector<int> block_ids;
    int node_id = 0; // Root is 0
};

struct BlockVecHash {
    size_t operator()(const std::vector<int>& v) const noexcept {
        size_t h = 0x9e3779b97f4a7c15ULL;
        for (int x : v) {
            h ^= std::hash<int>{}(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

// ---------------------------------------------------------------------------
// SGLang-style Block-Aligned Radix Tree Prefix Cache
// - Keys child edges by full `block_size`-token blocks so sibling branches
//   sharing partial intra-block tokens (e.g. same BOS token) never collide.
// - Supports O(L) prefix lookup, edge splitting on block divergence, reference
//   pinning for active sequences, and LRU eviction returning freed block IDs.
// ---------------------------------------------------------------------------
class RadixCache {
public:
    explicit RadixCache(int block_size = 16);

    // Find longest cached block-aligned prefix for `tokens`.
    // Updates last-access timestamp along matched path for LRU ordering.
    RadixMatchResult match_prefix(const std::vector<int>& tokens);

    // Insert (tokens, block_ids) where block_ids.size() == tokens.size() / block_size.
    // Returns node_id of the inserted leaf/prefix. Any block IDs in `block_ids`
    // that were already cached under an existing prefix are appended to
    // `out_duplicate_blocks` so the caller can return them to the free pool.
    int insert_prefix(
        const std::vector<int>& tokens,
        const std::vector<int>& block_ids,
        std::vector<int>* out_duplicate_blocks = nullptr
    );

    // Pin/unpin an active request's radix node (increments/decrements ref counts
    // from node up to root so active prefixes cannot be evicted).
    void lock_ref(int node_id);
    void unlock_ref(int node_id);

    // Evict unreferenced LRU leaf nodes until at least `num_blocks_needed`
    // physical KV blocks are reclaimed (or no evictable leaves remain).
    std::vector<int> evict(int num_blocks_needed);

    int block_size() const { return block_size_; }
    int total_cached_blocks() const { return total_blocks_; }
    int total_cached_tokens() const { return total_blocks_ * block_size_; }
    int node_count() const;

private:
    struct Node {
        int id = 0;
        int parent = -1;
        std::vector<int> key;          // Token IDs on incoming edge (multiple of block_size)
        std::vector<int> block_ids;    // Physical KV block IDs owning those tokens
        std::unordered_map<std::vector<int>, int, BlockVecHash> children;
        int ref_count = 0;
        uint64_t last_access_ts = 0;
        bool alive = true;
    };

    int block_size_;
    int next_node_id_ = 1;
    uint64_t clock_ = 0;
    int total_blocks_ = 0;
    std::vector<Node> nodes_;

    std::vector<int> block_key_at(const std::vector<int>& tokens, int pos) const;
    int create_node(int parent, std::vector<int> key, std::vector<int> block_ids);
    int split_node(int child_id, int split_token_pos);
};

} // namespace lw
