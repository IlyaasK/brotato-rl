/* In-process Godot 3.7 GDNative (C++17, -O3 -march=native) MinGRU policy
 * inference & masked sampler for rlbridge-headlessrl.
 *
 * Eliminates:
 *   - Localhost TCP socket send/recv syscalls per step (policy_server)
 *   - Interpreted GDScript StreamPeerBuffer float-packing loops (384x put_float)
 *   - Interpreted GDScript 1.6 MB base64 weight decoding on boot
 *   - Interpreted GDScript softmax + xorshift32 sampling loop
 *
 * Reads PoolRealArray & PoolByteArray pointers ZERO-COPY in-process via
 * Godot's PoolArray read_access API (~2.5 us per forward step).
 */
#include <gdnative_api_struct.gen.h>
#include "../../brotato_fast/brotato_fast_net_cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static const godot_gdnative_core_api_struct* api = nullptr;
static const godot_gdnative_ext_nativescript_api_struct* nativescript_api = nullptr;

static std::vector<uint8_t> b64_decode(const std::string& in) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        int8_t d = T[c];
        if (d == -1) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

static bool extract_int(const std::string& s, size_t start, const char* key, int& out) {
    std::string needle = std::string("\"") + key + "\"";
    size_t pos = s.find(needle, start);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n')) pos++;
    out = std::atoi(s.c_str() + pos);
    return true;
}

static bool extract_string(const std::string& s, size_t start, const char* key, std::string& out) {
    std::string needle = std::string("\"") + key + "\"";
    size_t pos = s.find(needle, start);
    if (pos == std::string::npos) return false;
    size_t brace = s.find('}', start);
    if (brace != std::string::npos && pos > brace) return false;
    pos = s.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    size_t q1 = s.find('"', pos + 1);
    if (q1 == std::string::npos) return false;
    size_t q2 = s.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    out = s.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

static bool extract_tensor(const std::string& s, const char* name, std::vector<float>& dst, size_t expected_floats) {
    std::string needle = std::string("\"name\":\"") + name + "\"";
    size_t pos = s.find(needle);
    if (pos == std::string::npos) {
        needle = std::string("\"name\": \"") + name + "\"";
        pos = s.find(needle);
    }
    if (pos == std::string::npos) return false;
    size_t dpos = s.find("\"data\"", pos);
    if (dpos == std::string::npos) return false;
    size_t q1 = s.find('"', s.find(':', dpos) + 1);
    if (q1 == std::string::npos) return false;
    size_t q2 = s.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    std::vector<uint8_t> raw = b64_decode(s.substr(q1 + 1, q2 - q1 - 1));
    if (raw.size() != expected_floats * sizeof(float)) return false;
    dst.resize(expected_floats);
    std::memcpy(dst.data(), raw.data(), raw.size());
    return true;
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

struct NativePolicy {
    int obs_size = 0;
    int hidden = 0;
    int layers = 0;
    int actions = 0;
    int is_argmax = 0;
    bool is_v44 = false;
    bool is_v46 = false;
    uint32_t rng_state = 1u;
    int64_t samples_drawn = 0;
    float last_value = 0.0f;

    std::vector<float> w_enc;
    std::vector<float> w_dec;
    std::vector<std::vector<float>> w_mingru;
    std::vector<float> v44_packed;
    btf_v44::WeightsView v44_w;
    std::vector<float> v46_packed;
    btf_v46::WeightsView v46_w;
    std::vector<float> v44_scratch;
    float v44_out41[41] = {};
    std::vector<float> state;
    std::vector<float> cur, nxt, comb, logits, probs;

    uint32_t rng_next() {
        uint32_t x = rng_state;
        x ^= (x << 13);
        x ^= (x >> 17);
        x ^= (x << 5);
        rng_state = x;
        return x;
    }

    void configure_sampler(int argmax_mode, uint32_t seed_val) {
        is_argmax = argmax_mode;
        rng_state = seed_val + 0x9E3779B9u;
        if (rng_state == 0u) rng_state = 1u;
        samples_drawn = 0;
        (void)rng_next();
        (void)rng_next();
    }

    bool load(const std::string& path, int argmax_mode, uint32_t seed_val) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        size_t lpos = text.find("\"layout\"");
        if (lpos == std::string::npos) return false;
        if (!extract_int(text, lpos, "obs_size", obs_size)) return false;
        if (!extract_int(text, lpos, "hidden", hidden)) return false;
        if (!extract_int(text, lpos, "layers", layers)) return false;
        if (!extract_int(text, lpos, "actions", actions)) return false;

        std::string arch;
        extract_string(text, lpos, "arch", arch);
        is_v46 = (arch == "brotato_fast_v46");
        is_v44 = !is_v46 && ((arch == "brotato_fast_v44") || (arch == "brotato_fast_v45") ||
                 (obs_size == btf_v44::OBS_SIZE));

        if (is_v46) {
            if (obs_size != btf_v46::OBS_SIZE || hidden <= 0 || (hidden % 8) != 0 ||
                layers <= 0 || layers > 16) return false;
            const size_t H = (size_t)hidden;
            const std::pair<const char*, size_t> spec[25] = {
                {"encoder.global_w",  H * btf_v46::GLOBAL_W},
                {"encoder.item_emb",  (size_t)BTF_ITEM_TAB_ROWS * btf_v46::ITEM_EMB_D},
                {"encoder.en_l1",     (size_t)btf_v46::NET_D * btf_v46::EN_PAD_F},
                {"encoder.en_b1",     (size_t)btf_v46::NET_D},
                {"encoder.pr_l1",     (size_t)btf_v46::NET_D * btf_v46::PR_PAD_F},
                {"encoder.pr_b1",     (size_t)btf_v46::NET_D},
                {"encoder.pk_l1",     (size_t)btf_v46::NET_D * btf_v46::PK_PAD_F},
                {"encoder.pk_b1",     (size_t)btf_v46::NET_D},
                {"encoder.wpn_l1",    (size_t)btf_v46::NET_D * btf_v46::WPN_EXP_F},
                {"encoder.wpn_b1",    (size_t)btf_v46::NET_D},
                {"encoder.off_l1",    (size_t)btf_v46::NET_D * btf_v46::OFF_EXP_F},
                {"encoder.off_b1",    (size_t)btf_v46::NET_D},
                {"encoder.pool_w",    H * btf_v46::POOL_CAT_D},
                {"encoder.enc_bias",  H},
                {"encoder.enc_rms_w", H},
                {"decoder.verb_w",    (size_t)btf_v46::DEC_LIN_PAD * H},
                {"decoder.verb_b",    (size_t)btf_v46::DEC_LIN_PAD},
                {"decoder.q_w",       (size_t)btf_v46::DEC_QDIM * H},
                {"decoder.off_kw",    (size_t)btf_v46::NET_D * btf_v46::NET_D},
                {"decoder.wpn_kw",    (size_t)btf_v46::NET_D * btf_v46::NET_D},
                {"decoder.ltau",      (size_t)btf_v46::DEC_TAU_PAD},
                {"decoder.val_w1",    (size_t)btf_v46::VAL_HID * H},
                {"decoder.val_b1",    (size_t)btf_v46::VAL_HID},
                {"decoder.val_w2",    (size_t)btf_v46::VAL_HID},
                {"decoder.val_b2",    (size_t)btf_v46::VAL_B2_PAD},
            };
            v46_packed.clear();
            v46_packed.reserve(btf_v46::total_params(hidden, layers));
            std::vector<float> tmp;
            for (const auto& item : spec) {
                if (!extract_tensor(text, item.first, tmp, item.second)) return false;
                v46_packed.insert(v46_packed.end(), tmp.begin(), tmp.end());
            }
            for (int l = 0; l < layers; l++) {
                char name[64];
                std::snprintf(name, sizeof(name), "mingru.%d.weight", l);
                if (!extract_tensor(text, name, tmp, (size_t)3 * H * H)) return false;
                v46_packed.insert(v46_packed.end(), tmp.begin(), tmp.end());
            }
            if (!btf_v46::bind_packed(v46_packed.data(), v46_packed.size(), hidden, layers, v46_w)) {
                return false;
            }
            v44_packed.clear();
            w_enc.clear();
            w_dec.clear();
            w_mingru.clear();
            state.assign((size_t)layers * H, 0.0f);
            v44_scratch.resize((size_t)4 * H, 0.0f);
            configure_sampler(argmax_mode, seed_val);
            return true;
        }

        if (is_v44) {
            if (obs_size != btf_v44::OBS_SIZE || hidden <= 0 || (hidden % 8) != 0 ||
                layers <= 0 || layers > 16) return false;
            const size_t H = (size_t)hidden;
            const std::pair<const char*, size_t> spec[17] = {
                {"encoder.global_w", H * btf_v44::GLOBAL_W},
                {"encoder.item_emb", (size_t)BTF_ITEM_TAB_ROWS * btf_v44::ITEM_EMB_D},
                {"encoder.en_l1",    (size_t)btf_v44::NET_D * btf_v44::EN_PAD_F},
                {"encoder.en_l2",    H * btf_v44::NET_D},
                {"encoder.pr_l1",    (size_t)btf_v44::NET_D * btf_v44::PR_PAD_F},
                {"encoder.pr_l2",    H * btf_v44::NET_D},
                {"encoder.pk_l1",    (size_t)btf_v44::NET_D * btf_v44::PK_PAD_F},
                {"encoder.pk_l2",    H * btf_v44::NET_D},
                {"encoder.wpn_l1",   (size_t)btf_v44::NET_D * btf_v44::WPN_EXP_F},
                {"encoder.wpn_l2",   H * btf_v44::NET_D},
                {"encoder.off_l1",   (size_t)btf_v44::NET_D * btf_v44::OFF_EXP_F},
                {"encoder.off_l2",   H * btf_v44::NET_D},
                {"decoder.lin_w",    (size_t)btf_v44::DEC_LIN_PAD * H},
                {"decoder.q_w",      (size_t)btf_v44::DEC_QDIM * H},
                {"decoder.off_kw",   (size_t)btf_v44::NET_D * btf_v44::NET_D},
                {"decoder.wpn_kw",   (size_t)btf_v44::NET_D * btf_v44::NET_D},
                {"decoder.ltau",     (size_t)btf_v44::DEC_TAU_PAD},
            };
            v44_packed.clear();
            v44_packed.reserve(btf_v44::total_params(hidden, layers));
            std::vector<float> tmp;
            for (const auto& item : spec) {
                if (!extract_tensor(text, item.first, tmp, item.second)) return false;
                v44_packed.insert(v44_packed.end(), tmp.begin(), tmp.end());
            }
            for (int l = 0; l < layers; l++) {
                char name[64];
                std::snprintf(name, sizeof(name), "mingru.%d.weight", l);
                if (!extract_tensor(text, name, tmp, (size_t)3 * H * H)) return false;
                v44_packed.insert(v44_packed.end(), tmp.begin(), tmp.end());
            }
            if (!btf_v44::bind_packed(v44_packed.data(), v44_packed.size(), hidden, layers, v44_w)) {
                return false;
            }
            w_enc.clear();
            w_dec.clear();
            w_mingru.clear();
            state.assign((size_t)layers * H, 0.0f);
            v44_scratch.resize((size_t)4 * H, 0.0f);
            configure_sampler(argmax_mode, seed_val);
            return true;
        }

        if (!extract_tensor(text, "encoder.weight", w_enc, (size_t)hidden * obs_size)) return false;
        if (!extract_tensor(text, "decoder.weight", w_dec, (size_t)(actions + 1) * hidden)) return false;
        w_mingru.resize(layers);
        for (int l = 0; l < layers; l++) {
            char name[64];
            std::snprintf(name, sizeof(name), "mingru.%d.weight", l);
            if (!extract_tensor(text, name, w_mingru[l], (size_t)3 * hidden * hidden)) return false;
        }
        state.assign((size_t)layers * hidden, 0.0f);
        cur.resize(hidden);
        nxt.resize(hidden);
        comb.resize((size_t)3 * hidden);
        logits.resize(actions + 1);
        probs.resize(actions);
        configure_sampler(argmax_mode, seed_val);
        return true;
    }

    void reset() {
        std::fill(state.begin(), state.end(), 0.0f);
    }

    int select_from_head(const float* raw_logits, const uint8_t* hmask, int sz) {
        float ml[24];
        int best_idx = 0;
        int last_legal = -1;
        float best_val = -1e30f;
        for (int a = 0; a < sz; a++) {
            const bool legal = (hmask == nullptr || hmask[a] != 0u);
            if (legal) last_legal = a;
            float lv = legal ? raw_logits[a] : -10000.0f;
            ml[a] = lv;
            if (lv > best_val) {
                best_val = lv;
                best_idx = a;
            }
        }
        if (is_argmax) return best_idx;

        float hp[24];
        double total = 0.0;
        for (int a = 0; a < sz; a++) {
            const bool legal = (hmask == nullptr || hmask[a] != 0u);
            float pf = legal ? (float)std::exp((double)ml[a] - (double)best_val) : 0.0f;
            hp[a] = pf;
            total += (double)pf;
        }
        if (total <= 0.0) {
            samples_drawn++;
            return last_legal >= 0 ? last_legal : best_idx;
        }
        double u = ((double)rng_next() / 4294967296.0) * total;
        double acc = 0.0;
        for (int a = 0; a < sz; a++) {
            acc += (double)hp[a];
            if (u < acc && (hmask == nullptr || hmask[a] != 0u)) {
                samples_drawn++;
                return a;
            }
        }
        samples_drawn++;
        return last_legal >= 0 ? last_legal : best_idx;
    }

    int step_and_select(const float* __restrict__ obs, int n_obs,
                        const uint8_t* __restrict__ mask, int n_mask) {
        if (n_obs != obs_size || actions <= 0) return -1;
        if (is_v44 || is_v46) {
            if (is_v46) {
                btf_v46::forward_step(v46_w, obs, state.data(), v44_scratch.data(), v44_out41);
            } else {
                btf_v44::forward_step(v44_w, obs, state.data(), v44_scratch.data(), v44_out41);
            }
            last_value = v44_out41[btf_v44::ACT_TOTAL];
            uint8_t m40[btf_v44::ACT_TOTAL];
            if (mask != nullptr && n_mask >= 35) {
                btf_v44::flat35_to_mask40(mask, m40);
            } else if (mask != nullptr && n_mask == 31) {
                uint8_t m35[35] = {};
                std::memcpy(m35, mask, 31);
                btf_v44::flat35_to_mask40(m35, m40);
            } else {
                std::memset(m40, 1, sizeof(m40));
            }
            int verb = select_from_head(v44_out41, m40, btf_v44::ACT_VERBS);
            int sub_head = -1;
            if (verb == 9) sub_head = 1;
            else if (verb == 10) sub_head = 2;
            else if (verb == 11) sub_head = 3;
            else if (verb == 15) sub_head = 4;
            else if (verb == 12) sub_head = 5;
            int slot = 0;
            if (sub_head > 0) {
                int off = btf_v44::MASK_OFF[sub_head];
                int sz = btf_v44::ACT_SIZES[sub_head];
                slot = select_from_head(v44_out41 + off, m40 + off, sz);
            }
            return btf_v44::verb_slot_to_flat35(verb, slot);
        }
        const int H = hidden, O = obs_size;
        for (int r = 0; r < H; r++) {
            const float* __restrict__ row = &w_enc[(size_t)r * O];
            float acc = 0.0f;
            for (int c = 0; c < O; c++) acc += row[c] * obs[c];
            cur[r] = acc;
        }
        for (int l = 0; l < layers; l++) {
            const float* __restrict__ W = w_mingru[l].data();
            const int rows = 3 * H;
            for (int r = 0; r < rows; r++) {
                const float* __restrict__ row = &W[(size_t)r * H];
                float acc = 0.0f;
                for (int c = 0; c < H; c++) acc += row[c] * cur[c];
                comb[r] = acc;
            }
            float* __restrict__ st = &state[(size_t)l * H];
            for (int i = 0; i < H; i++) {
                float h_raw = comb[i];
                float g_raw = comb[H + i];
                float p_raw = comb[2 * H + i];
                float gate = sigmoid_f(g_raw);
                float h_tilde = (h_raw >= 0.0f) ? (h_raw + 0.5f) : sigmoid_f(h_raw);
                float h_new = (1.0f - gate) * st[i] + gate * h_tilde;
                float proj_sig = sigmoid_f(p_raw);
                st[i] = h_new;
                nxt[i] = proj_sig * h_new + (1.0f - proj_sig) * cur[i];
            }
            cur.swap(nxt);
        }
        const int D = actions + 1;
        for (int r = 0; r < D; r++) {
            const float* __restrict__ row = &w_dec[(size_t)r * H];
            float acc = 0.0f;
            for (int c = 0; c < H; c++) acc += row[c] * cur[c];
            logits[r] = acc;
        }
        last_value = logits[actions];

        const bool has_mask = (mask != nullptr && n_mask >= actions);
        int best_idx = 0;
        float best_val = -1e30f;
        for (int a = 0; a < actions; a++) {
            float lv = (has_mask && mask[a] == 0u) ? -10000.0f : logits[a];
            logits[a] = lv;
            if (lv > best_val) {
                best_val = lv;
                best_idx = a;
            }
        }
        if (is_argmax) return best_idx;

        double total = 0.0;
        for (int a = 0; a < actions; a++) {
            float pf = (float)std::exp((double)logits[a] - (double)best_val);
            probs[a] = pf;
            total += (double)pf;
        }
        double u = ((double)rng_next() / 4294967296.0) * total;
        double acc = 0.0;
        for (int a = 0; a < actions; a++) {
            acc += (double)probs[a];
            if (u < acc) {
                samples_drawn++;
                return a;
            }
        }
        samples_drawn++;
        return actions - 1;
    }
};

extern "C" {

GDCALLINGCONV void* bnp_create(godot_object* /*p_instance*/, void* /*p_method_data*/) {
    return new NativePolicy();
}

GDCALLINGCONV void bnp_destroy(godot_object* /*p_instance*/, void* /*p_method_data*/, void* p_user_data) {
    delete static_cast<NativePolicy*>(p_user_data);
}

GDCALLINGCONV godot_variant bnp_load_artifact(godot_object* /*p_inst*/, void* /*p_mdata*/,
                                              void* p_udata, int p_num_args, godot_variant** p_args) {
    godot_variant ret;
    auto* pol = static_cast<NativePolicy*>(p_udata);
    if (!pol || p_num_args < 3) {
        api->godot_variant_new_int(&ret, -1);
        return ret;
    }
    godot_string gs = api->godot_variant_as_string(p_args[0]);
    godot_char_string cs = api->godot_string_utf8(&gs);
    const char* cstr = api->godot_char_string_get_data(&cs);
    std::string path(cstr ? cstr : "");
    api->godot_char_string_destroy(&cs);
    api->godot_string_destroy(&gs);

    int argmax_mode = (int)api->godot_variant_as_int(p_args[1]);
    uint32_t seed_val = (uint32_t)api->godot_variant_as_int(p_args[2]);
    bool ok = pol->load(path, argmax_mode, seed_val);
    api->godot_variant_new_int(&ret, ok ? pol->obs_size : -1);
    return ret;
}

GDCALLINGCONV godot_variant bnp_configure(godot_object* /*p_inst*/, void* /*p_mdata*/,
                                          void* p_udata, int p_num_args, godot_variant** p_args) {
    godot_variant ret;
    auto* pol = static_cast<NativePolicy*>(p_udata);
    if (pol && p_num_args >= 2) {
        int argmax_mode = (int)api->godot_variant_as_int(p_args[0]);
        uint32_t seed_val = (uint32_t)api->godot_variant_as_int(p_args[1]);
        pol->configure_sampler(argmax_mode, seed_val);
        api->godot_variant_new_int(&ret, 1);
    } else {
        api->godot_variant_new_int(&ret, 0);
    }
    return ret;
}

GDCALLINGCONV godot_variant bnp_reset(godot_object* /*p_inst*/, void* /*p_mdata*/,
                                      void* p_udata, int /*p_num_args*/, godot_variant** /*p_args*/) {
    godot_variant ret;
    auto* pol = static_cast<NativePolicy*>(p_udata);
    if (pol) pol->reset();
    api->godot_variant_new_int(&ret, 1);
    return ret;
}

GDCALLINGCONV godot_variant bnp_step_masked(godot_object* /*p_inst*/, void* /*p_mdata*/,
                                            void* p_udata, int p_num_args, godot_variant** p_args) {
    godot_variant ret;
    auto* pol = static_cast<NativePolicy*>(p_udata);
    if (!pol || p_num_args < 2) {
        api->godot_variant_new_int(&ret, -1);
        return ret;
    }
    godot_pool_real_array pra = api->godot_variant_as_pool_real_array(p_args[0]);
    int n_obs = (int)api->godot_pool_real_array_size(&pra);
    godot_pool_real_array_read_access* ra = n_obs > 0 ? api->godot_pool_real_array_read(&pra) : nullptr;
    const float* obs_ptr = ra ? (const float*)api->godot_pool_real_array_read_access_ptr(ra) : nullptr;

    godot_pool_byte_array pba = api->godot_variant_as_pool_byte_array(p_args[1]);
    int n_mask = (int)api->godot_pool_byte_array_size(&pba);
    godot_pool_byte_array_read_access* ma = n_mask > 0 ? api->godot_pool_byte_array_read(&pba) : nullptr;
    const uint8_t* mask_ptr = ma ? api->godot_pool_byte_array_read_access_ptr(ma) : nullptr;

    int act = (obs_ptr != nullptr) ? pol->step_and_select(obs_ptr, n_obs, mask_ptr, n_mask) : -1;

    if (ma) api->godot_pool_byte_array_read_access_destroy(ma);
    api->godot_pool_byte_array_destroy(&pba);
    if (ra) api->godot_pool_real_array_read_access_destroy(ra);
    api->godot_pool_real_array_destroy(&pra);

    api->godot_variant_new_int(&ret, act);
    return ret;
}

GDCALLINGCONV godot_variant bnp_get_last_value(godot_object* /*p_inst*/, void* /*p_mdata*/,
                                               void* p_udata, int /*p_num_args*/, godot_variant** /*p_args*/) {
    godot_variant ret;
    auto* pol = static_cast<NativePolicy*>(p_udata);
    api->godot_variant_new_real(&ret, pol ? (double)pol->last_value : 0.0);
    return ret;
}

GDCALLINGCONV godot_variant bnp_get_samples_drawn(godot_object* /*p_inst*/, void* /*p_mdata*/,
                                                  void* p_udata, int /*p_num_args*/, godot_variant** /*p_args*/) {
    godot_variant ret;
    auto* pol = static_cast<NativePolicy*>(p_udata);
    api->godot_variant_new_int(&ret, pol ? pol->samples_drawn : 0);
    return ret;
}

void GDN_EXPORT godot_gdnative_init(godot_gdnative_init_options* o) {
    api = o->api_struct;
    for (unsigned int i = 0; i < api->num_extensions; i++) {
        if (api->extensions[i]->type == GDNATIVE_EXT_NATIVESCRIPT) {
            nativescript_api = reinterpret_cast<const godot_gdnative_ext_nativescript_api_struct*>(api->extensions[i]);
            break;
        }
    }
}

void GDN_EXPORT godot_gdnative_terminate(godot_gdnative_terminate_options* /*o*/) {
    api = nullptr;
    nativescript_api = nullptr;
}

void GDN_EXPORT godot_nativescript_init(void* p_handle) {
    if (!nativescript_api) return;
    godot_instance_create_func create = {bnp_create, nullptr, nullptr};
    godot_instance_destroy_func destroy = {bnp_destroy, nullptr, nullptr};
    nativescript_api->godot_nativescript_register_class(p_handle, "BrotatoNativePolicy", "Reference", create, destroy);

    godot_method_attributes attr = {GODOT_METHOD_RPC_MODE_DISABLED};
    auto reg = [&](const char* name, godot_variant (*fn)(godot_object*, void*, void*, int, godot_variant**)) {
        godot_instance_method m = {fn, nullptr, nullptr};
        nativescript_api->godot_nativescript_register_method(p_handle, "BrotatoNativePolicy", name, attr, m);
    };
    reg("load_artifact", bnp_load_artifact);
    reg("configure", bnp_configure);
    reg("reset", bnp_reset);
    reg("step_masked", bnp_step_masked);
    reg("get_last_value", bnp_get_last_value);
    reg("get_samples_drawn", bnp_get_samples_drawn);
}

} // extern "C"
