/* Native C++ (-O3 -march=native) MinGRU policy inference sidecar for retail
 * Brotato headless evaluation.
 *
 * Implements the EXACT same float32 forward pass as brotato_policy.gd and
 * src/algo.cu (linear encoder -> L layers of MinGRU -> linear decoder), over a
 * minimal binary TCP protocol so Godot 3.x (StreamPeerTCP) runs inference in
 * ~0.08 ms instead of ~50 ms of interpreted GDScript loops.
 *
 * Wire protocol (little-endian):
 *   Client -> Server:
 *     cmd = 0 (1 byte)                      : reset MinGRU hidden state
 *     cmd = 1 (1 byte) + float32[obs_size]  : forward step
 *   Server -> Client:
 *     cmd 0 reply: uint8_t(1)
 *     cmd 1 reply: float32[actions + 1]     (actions logits + value)
 */
#include <arpa/inet.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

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

struct Policy {
    int obs_size = 0;
    int hidden = 0;
    int layers = 0;
    int actions = 0;
    std::vector<float> w_enc;                     /* [hidden, obs_size] */
    std::vector<float> w_dec;                     /* [actions + 1, hidden] */
    std::vector<std::vector<float>> w_mingru;     /* [layers][3*hidden, hidden] */
    std::vector<float> state;                     /* [layers * hidden] */
    std::vector<float> cur, nxt, comb;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        size_t lpos = text.find("\"layout\"");
        if (lpos == std::string::npos) return false;
        if (!extract_int(text, lpos, "obs_size", obs_size)) return false;
        if (!extract_int(text, lpos, "hidden", hidden)) return false;
        if (!extract_int(text, lpos, "layers", layers)) return false;
        if (!extract_int(text, lpos, "actions", actions)) return false;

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
        return true;
    }

    void reset() {
        std::fill(state.begin(), state.end(), 0.0f);
    }

    void step(const float* obs, float* out_logits_val) {
        /* 1. Linear encoder: cur = obs @ w_enc^T */
        const int H = hidden, O = obs_size;
        for (int r = 0; r < H; r++) {
            const float* row = &w_enc[(size_t)r * O];
            float acc = 0.0f;
            for (int c = 0; c < O; c++) acc += row[c] * obs[c];
            cur[r] = acc;
        }

        /* 2. L layers of MinGRU (exact match to src/algo.cu & brotato_policy.gd) */
        for (int l = 0; l < layers; l++) {
            const float* W = w_mingru[l].data();
            const int rows = 3 * H;
            for (int r = 0; r < rows; r++) {
                const float* row = &W[(size_t)r * H];
                float acc = 0.0f;
                for (int c = 0; c < H; c++) acc += row[c] * cur[c];
                comb[r] = acc;
            }
            float* st = &state[(size_t)l * H];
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

        /* 3. Linear decoder: out = cur @ w_dec^T (actions logits + value) */
        const int D = actions + 1;
        for (int r = 0; r < D; r++) {
            const float* row = &w_dec[(size_t)r * H];
            float acc = 0.0f;
            for (int c = 0; c < H; c++) acc += row[c] * cur[c];
            out_logits_val[r] = acc;
        }
    }
};

static bool recv_all(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, 0);
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

static bool send_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (r <= 0) return false;
        sent += (size_t)r;
    }
    return true;
}

int main(int argc, char** argv) {
    std::string artifact;
    int port = 0;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--artifact") == 0 && i + 1 < argc) artifact = argv[++i];
        else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = std::atoi(argv[++i]);
    }
    if (artifact.empty()) {
        std::fprintf(stderr, "usage: %s --artifact policy.json [--port 0]\n", argv[0]);
        return 1;
    }

    Policy pol;
    if (!pol.load(artifact)) {
        std::fprintf(stderr, "policy_server: failed to load %s\n", artifact.c_str());
        return 1;
    }

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) return 1;
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) < 0) return 1;
    if (listen(srv, 4) < 0) return 1;

    socklen_t alen = sizeof(addr);
    if (getsockname(srv, (sockaddr*)&addr, &alen) < 0) return 1;
    int bound_port = ntohs(addr.sin_port);
    std::printf("READY %d %d %d\n", bound_port, pol.obs_size, pol.actions);
    std::fflush(stdout);

    std::vector<float> obs(pol.obs_size);
    std::vector<float> out(pol.actions + 1);

    for (;;) {
        int cli = accept(srv, nullptr, nullptr);
        if (cli < 0) break;
        int nodelay = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        uint8_t cmd = 0;
        while (recv_all(cli, &cmd, 1)) {
            if (cmd == 0) {
                pol.reset();
                uint8_t ok = 1;
                if (!send_all(cli, &ok, 1)) break;
            } else if (cmd == 1) {
                if (!recv_all(cli, obs.data(), (size_t)pol.obs_size * sizeof(float))) break;
                pol.step(obs.data(), out.data());
                if (!send_all(cli, out.data(), (size_t)(pol.actions + 1) * sizeof(float))) break;
            } else {
                break;
            }
        }
        close(cli);
        break; /* one episode per server instance */
    }
    close(srv);
    return 0;
}
