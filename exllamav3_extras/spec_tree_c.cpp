#include "spec-tree.h"
#include <random>
#include <cstring>

extern "C" {

void* spec_tree_create() {
    return new common_draft_tree_builder();
}

void spec_tree_destroy(void* ptr) {
    delete static_cast<common_draft_tree_builder*>(ptr);
}

int32_t spec_tree_build(
    void* ptr,
    const int32_t* hist, int32_t hist_len, int32_t id_last,
    const float* lattice, int32_t stride, int32_t n_rows, int32_t top_k,
    int32_t n_nodes, int32_t depth_max, int32_t draw, float temp, float entropy,
    uint64_t seed,
    int32_t* out_ids,
    int32_t* out_parents,
    int32_t* out_depths,
    int32_t* out_drawn,
    int32_t* out_q_offsets,
    int32_t* out_q_ids,
    float*   out_q_probs,
    int32_t  max_q_total
) {
    auto* builder = static_cast<common_draft_tree_builder*>(ptr);
    std::vector<llama_token> prompt(hist, hist + hist_len);
    builder->set_history(prompt, id_last);

    common_draft_tree_builder::options opt;
    opt.n_nodes   = n_nodes;
    opt.depth_max = depth_max;
    opt.draw      = (draw != 0);
    opt.fitted    = true;
    opt.suffix    = true;
    opt.temp      = opt.draw ? temp : 1.0f;
    opt.entropy   = entropy;

    std::mt19937_64 rng(seed);
    common_draft_tree_builder::lattice lat { lattice, (size_t) stride, n_rows, top_k };
    common_draft_tree tree = builder->build(lat, opt,
        [&](const auto&, int32_t, const llama_token*, const float* q, int32_t n) {
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            int32_t res = -1;
            for (int32_t k = 0; k < n; ++k) {
                if (q[k] > 0.0f) {
                    res = k;
                    u -= q[k];
                    if (u < 0.0) break;
                }
            }
            return res;
        });

    int32_t m = (int32_t) tree.nodes.size();
    int32_t q_off = 0;
    for (int32_t i = 0; i < m; ++i) {
        const auto& nd = tree.nodes[i];
        out_ids[i]     = nd.id;
        out_parents[i] = nd.parent;
        out_depths[i]  = nd.depth;
        out_drawn[i]   = nd.drawn;
        out_q_offsets[i] = q_off;
        for (const auto& td : nd.q) {
            if (q_off < max_q_total) {
                out_q_ids[q_off]   = td.id;
                out_q_probs[q_off] = td.p;
                q_off++;
            }
        }
    }
    out_q_offsets[m] = q_off;
    return m;
}

} // extern "C"
