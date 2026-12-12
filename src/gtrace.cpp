// gtrace: shared instrumented best-first traversal over HNSW, Vamana and NSG graphs.
//
// One search routine serves every graph. The base layer is a CSR adjacency list; HNSW additionally keeps
// its upper layers (Faiss layout) and does Faiss's greedy upper-layer descent to pick the base-layer entry.
//
// Search (hnswlib / Faiss style best-first with a bounded result pool of width L):
//   pop the closest unexpanded candidate c; stop if the pool holds L results and c is worse than the
//   L-th (frontier exhausted) or if base-layer distance evaluations reached the cap; otherwise evaluate
//   every unvisited neighbour of c. Ties are broken by (distance, id) everywhere.
// With a large L the expansion sequence is a prefix-superset of every fixed-width search with a smaller
// width, so stopping a wide search early is exactly the search a stopping policy would run.
//
// trace(): logs a checkpoint at the first completed expansion after each multiple of `stride` base-layer
// evaluations, with the 24 features of proposal section 4 for every k in `ks`, the number of exact
// top-k neighbours currently held, and exact discovery times of the exact top-100.
//
// Distances are squared L2 in float32.  Build: see graph_io.compile_gtrace().

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
using std::int32_t;
using std::int64_t;
using std::vector;

typedef std::pair<float, int32_t> DI;   // (squared distance, id); lexicographic order = tie-break by id

static const int NFEAT = 24;
static const char *FEATURE_NAMES[NFEAT] = {
    "ndis", "n_expansions", "frontier_size", "evals_since_change", "k",
    "r_d1", "r_dq1", "r_dq2", "r_dq3", "r_frontier_min", "r_entry",
    "d_k", "d_entry", "n_insertions", "evals_per_expansion",
    "dk_change_l1", "dk_change_l2", "dk_change_l4",
    "turnover_l1", "turnover_l2", "turnover_l4",
    "missing_l1", "missing_l2", "missing_l4"};
static const int LAGS[3] = {1, 2, 4};

static inline float l2sq(const float *a, const float *b, int d) {
    float s = 0.f;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < d; i++) {
        float t = a[i] - b[i];
        s += t * t;
    }
    return s;
}

struct Graph {
    py::array_t<float, py::array::c_style | py::array::forcecast> base_arr;  // keeps the vectors alive
    const float *base = nullptr;
    int64_t n = 0;
    int d = 0;
    vector<int64_t> off;   // CSR offsets, n + 1
    vector<int32_t> nbr;   // CSR neighbours
    int32_t entry = 0;     // base-layer entry (flat graphs)
    // HNSW upper layers, Faiss layout
    bool hier = false;
    vector<int32_t> h_nbr;
    vector<int64_t> h_off;
    vector<int32_t> h_cum, h_levels;
    int32_t h_entry = -1;
    int h_maxlevel = -1;

    Graph(py::array_t<float, py::array::c_style | py::array::forcecast> base_, py::array_t<int64_t> off_,
          py::array_t<int32_t> nbr_, int32_t entry_)
        : base_arr(base_), entry(entry_) {
        if (base_arr.ndim() != 2) throw std::runtime_error("base must be 2-D");
        n = base_arr.shape(0);
        d = (int)base_arr.shape(1);
        base = base_arr.data();
        if (off_.size() != n + 1) throw std::runtime_error("offsets must have n + 1 entries");
        off.assign(off_.data(), off_.data() + off_.size());
        nbr.assign(nbr_.data(), nbr_.data() + nbr_.size());
        if (off.back() != (int64_t)nbr.size()) throw std::runtime_error("offsets[-1] != len(neighbors)");
        for (int32_t v : nbr)
            if (v < 0 || v >= n) throw std::runtime_error("neighbour id out of range");
        if (entry < 0 || entry >= n) throw std::runtime_error("entry out of range");
    }

    void set_hnsw_upper(py::array_t<int32_t> neighbors, py::array_t<int64_t> offsets, py::array_t<int32_t> cum,
                        py::array_t<int32_t> levels, int32_t entry_point, int max_level) {
        h_nbr.assign(neighbors.data(), neighbors.data() + neighbors.size());
        h_off.assign(offsets.data(), offsets.data() + offsets.size());
        h_cum.assign(cum.data(), cum.data() + cum.size());
        h_levels.assign(levels.data(), levels.data() + levels.size());
        h_entry = entry_point;
        h_maxlevel = max_level;
        hier = true;
    }

    double avg_degree() const { return n ? (double)nbr.size() / n : 0.0; }

    const float *vec(int32_t i) const { return base + (int64_t)i * d; }

    // Faiss HNSW::greedy_update_nearest over levels max_level..1. Returns base-layer entry.
    int32_t descend(const float *q, float &d_entry, int &upper_ndis) const {
        int32_t cur = h_entry;
        float dc = l2sq(q, vec(cur), d);
        upper_ndis = 1;
        for (int level = h_maxlevel; level >= 1; level--) {
            for (;;) {
                int32_t prev = cur;
                int64_t b = h_off[cur] + h_cum[level], e = h_off[cur] + h_cum[level + 1];
                for (int64_t j = b; j < e; j++) {
                    int32_t v = h_nbr[j];
                    if (v < 0) break;
                    float dv = l2sq(q, vec(v), d);
                    upper_ndis++;
                    if (dv < dc || (dv == dc && v < cur)) { cur = v; dc = dv; }
                }
                if (cur == prev) break;
            }
        }
        d_entry = dc;
        return cur;
    }
};

// Per-thread scratch: epoch-tagged visited array.
struct Scratch {
    vector<uint32_t> tag;
    uint32_t epoch = 0;
    explicit Scratch(int64_t n) : tag(n, 0) {}
    void next() {
        if (++epoch == 0) { std::fill(tag.begin(), tag.end(), 0); epoch = 1; }
    }
};

enum EndReason { EXHAUSTED = 0, CAPPED = 1 };

// Core best-first search. Observer gets on_eval(id, dist, ndis) and on_expansion(ndis, hops, cand, res, L).
template <class Obs>
static int search(const Graph &g, const float *q, int L, int64_t cap, Scratch &S, Obs &obs, int64_t &ndis,
                  int64_t &hops, int &upper_ndis) {
    S.next();
    vector<DI> cand;  // min-heap via std::greater
    vector<DI> res;   // max-heap
    cand.reserve(1024);
    res.reserve(L + 1);
    ndis = 0; hops = 0; upper_ndis = 0;
    int32_t ep;
    float dep;
    if (g.hier) {
        ep = g.descend(q, dep, upper_ndis);
    } else {
        ep = g.entry;
        dep = l2sq(q, g.vec(ep), g.d);
        ndis = 1;
    }
    S.tag[ep] = S.epoch;
    obs.on_entry(ep, dep, ndis);
    cand.push_back(DI(dep, ep));
    res.push_back(DI(dep, ep));
    auto gt = std::greater<DI>();
    int reason = EXHAUSTED;
    while (!cand.empty()) {
        DI c = cand.front();
        if ((int)res.size() >= L && c > res.front()) { reason = EXHAUSTED; break; }
        if (ndis >= cap) { reason = CAPPED; break; }
        std::pop_heap(cand.begin(), cand.end(), gt);
        cand.pop_back();
        hops++;
        int64_t b = g.off[c.second], e = g.off[c.second + 1];
        for (int64_t j = b; j < e; j++) {
            int32_t v = g.nbr[j];
            if (j + 1 < e) __builtin_prefetch(g.vec(g.nbr[j + 1]));
            if (S.tag[v] == S.epoch) continue;
            S.tag[v] = S.epoch;
            float dv = l2sq(q, g.vec(v), g.d);
            ndis++;
            DI x(dv, v);
            obs.on_eval(v, dv, ndis);
            if ((int)res.size() < L || x < res.front()) {
                cand.push_back(x);
                std::push_heap(cand.begin(), cand.end(), gt);
                res.push_back(x);
                std::push_heap(res.begin(), res.end());
                if ((int)res.size() > L) { std::pop_heap(res.begin(), res.end()); res.pop_back(); }
            }
        }
        obs.on_expansion(ndis, hops, cand, res, L);
    }
    if (cand.empty()) reason = EXHAUSTED;
    obs.on_end(res);
    return reason;
}

// ---------------------------------------------------------------------------------------------------------
// Fixed-width search

struct FixedObs {
    int k;
    vector<DI> top;
    void on_entry(int32_t, float, int64_t) {}
    void on_eval(int32_t, float, int64_t) {}
    void on_expansion(int64_t, int64_t, const vector<DI> &, const vector<DI> &, int) {}
    void on_end(const vector<DI> &res) {
        top = res;
        std::sort(top.begin(), top.end());
        if ((int)top.size() > k) top.resize(k);
    }
};

static py::dict fixed_width(const Graph &g, py::array_t<float, py::array::c_style | py::array::forcecast> Q, int L,
                            int k, int64_t cap, int nthreads) {
    if (Q.ndim() != 2 || Q.shape(1) != g.d) throw std::runtime_error("queries have the wrong shape");
    int64_t nq = Q.shape(0);
    int Leff = std::max(L, k);
    py::array_t<int64_t> I({nq, (int64_t)k});
    py::array_t<float> Dd({nq, (int64_t)k});
    py::array_t<int64_t> nd(nq), hp(nq);
    py::array_t<int32_t> up(nq);
    py::array_t<int8_t> rs(nq);
    py::array_t<double> lat(nq);
    auto pI = I.mutable_unchecked<2>();
    auto pD = Dd.mutable_unchecked<2>();
    auto pnd = nd.mutable_unchecked<1>();
    auto php = hp.mutable_unchecked<1>();
    auto pup = up.mutable_unchecked<1>();
    auto prs = rs.mutable_unchecked<1>();
    auto plat = lat.mutable_unchecked<1>();
    const float *qp = Q.data();
    if (nthreads <= 0) nthreads = omp_get_max_threads();
    {
        py::gil_scoped_release rel;
#pragma omp parallel num_threads(nthreads)
        {
            Scratch S(g.n);
#pragma omp for schedule(dynamic, 16)
            for (int64_t i = 0; i < nq; i++) {
                FixedObs obs;
                obs.k = k;
                int64_t ndis, hops;
                int upn;
                auto t0 = std::chrono::steady_clock::now();
                int r = search(g, qp + i * g.d, Leff, cap, S, obs, ndis, hops, upn);
                auto t1 = std::chrono::steady_clock::now();
                plat(i) = std::chrono::duration<double, std::milli>(t1 - t0).count();
                for (int j = 0; j < k; j++) {
                    pI(i, j) = j < (int)obs.top.size() ? obs.top[j].second : -1;
                    pD(i, j) = j < (int)obs.top.size() ? obs.top[j].first : INFINITY;
                }
                pnd(i) = ndis; php(i) = hops; pup(i) = upn; prs(i) = (int8_t)r;
            }
        }
    }
    py::dict out;
    out["I"] = I; out["D"] = Dd; out["ndis"] = nd; out["hops"] = hp; out["upper_ndis"] = up;
    out["end_reason"] = rs; out["latency_ms"] = lat;
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// Instrumented trace

struct KState {
    int k;
    int64_t last_change = 0;      // ndis of the last change of the top-k set
    int64_t insertions = 0;       // cumulative insertions into the top-k
    int64_t next_cp;              // next checkpoint threshold
    // history of past checkpoints (most recent last): d_k and sorted top-k ids
    vector<float> hist_dk;
    vector<vector<int32_t>> hist_ids;
    // outputs
    vector<float> feats;
    vector<int32_t> cp_ndis;
    vector<int16_t> cp_idx, cp_hit, cp_res;
};

struct TraceObs {
    const vector<std::pair<int32_t, int16_t>> *gt;  // sorted (id, rank) for the exact top-100
    int kmax, stride;
    int64_t cap;
    vector<KState> ks;
    vector<DI> top;                 // sorted top-kmax of evaluated nodes
    vector<int32_t> disc;           // discovery ndis per exact rank, -1 = never
    float d_entry = 0.f;
    vector<int32_t> tmp_ids;

    int gt_rank(int32_t id) const {
        auto it = std::lower_bound(gt->begin(), gt->end(), std::make_pair(id, (int16_t)-32768));
        if (it != gt->end() && it->first == id) return it->second;
        return -1;
    }
    void insert(int32_t id, float dist, int64_t ndis) {
        int r = gt_rank(id);
        if (r >= 0 && disc[r] < 0) disc[r] = (int32_t)ndis;
        DI x(dist, id);
        if ((int)top.size() >= kmax && !(x < top.back())) return;
        auto it = std::upper_bound(top.begin(), top.end(), x);
        int p = (int)(it - top.begin());
        top.insert(it, x);
        if ((int)top.size() > kmax) top.pop_back();
        for (auto &s : ks)
            if (p < s.k) { s.insertions++; s.last_change = ndis; }
    }
    void on_entry(int32_t id, float dist, int64_t ndis) {
        d_entry = dist;
        insert(id, dist, ndis);
    }
    void on_eval(int32_t id, float dist, int64_t ndis) { insert(id, dist, ndis); }

    void checkpoint(KState &s, int64_t ndis, int64_t hops, int64_t frontier, float fmin) {
        int k = s.k;
        int nres = std::min<int>(k, (int)top.size());
        float dk = top[nres - 1].first;
        float eps = 1e-6f * d_entry + 1e-20f;
        float den = dk + eps;
        auto rank_d = [&](int r) { return top[std::min(r, nres) - 1].first; };
        float f[NFEAT];
        f[0] = (float)ndis;
        f[1] = (float)hops;
        f[2] = (float)frontier;
        f[3] = (float)(ndis - s.last_change);
        f[4] = (float)k;
        f[5] = top[0].first / den;
        f[6] = rank_d((k + 3) / 4) / den;
        f[7] = rank_d((k + 1) / 2) / den;
        f[8] = rank_d((3 * k + 3) / 4) / den;
        f[9] = frontier > 0 ? fmin / den : 0.f;
        f[10] = d_entry / den;
        f[11] = dk;
        f[12] = d_entry;
        f[13] = (float)s.insertions;
        f[14] = (float)ndis / (float)std::max<int64_t>(hops, 1);
        tmp_ids.resize(nres);
        for (int j = 0; j < nres; j++) tmp_ids[j] = top[j].second;
        std::sort(tmp_ids.begin(), tmp_ids.end());
        int H = (int)s.hist_dk.size();
        for (int li = 0; li < 3; li++) {
            int lag = LAGS[li];
            if (H >= lag) {
                float dl = s.hist_dk[H - lag];
                const vector<int32_t> &ids = s.hist_ids[H - lag];
                f[15 + li] = dl > 0.f ? dk / dl - 1.f : 0.f;
                int absent = 0;
                for (int32_t v : tmp_ids)
                    if (!std::binary_search(ids.begin(), ids.end(), v)) absent++;
                f[18 + li] = (float)absent / (float)nres;
                f[21 + li] = 0.f;
            } else {
                f[15 + li] = 0.f; f[18 + li] = 0.f; f[21 + li] = 1.f;
            }
        }
        s.feats.insert(s.feats.end(), f, f + NFEAT);
        s.cp_ndis.push_back((int32_t)ndis);
        s.cp_idx.push_back((int16_t)(ndis / stride));
        int hit = 0;
        for (int j = 0; j < nres; j++) {
            int r = gt_rank(top[j].second);
            if (r >= 0 && r < k) hit++;
        }
        s.cp_hit.push_back((int16_t)hit);
        s.cp_res.push_back((int16_t)nres);
        // keep the last 4 checkpoints of history
        s.hist_dk.push_back(dk);
        s.hist_ids.push_back(tmp_ids);
        if (s.hist_dk.size() > 4) { s.hist_dk.erase(s.hist_dk.begin()); s.hist_ids.erase(s.hist_ids.begin()); }
    }

    void on_expansion(int64_t ndis, int64_t hops, const vector<DI> &cand, const vector<DI> &res, int L) {
        bool any = false;
        for (auto &s : ks) any |= ndis >= s.next_cp;
        if (!any) return;
        // frontier = unexpanded candidates that are still inside the width-L pool
        int64_t frontier = 0;
        float fmin = 0.f;
        bool full = (int)res.size() >= L;
        DI worst = res.front();
        for (const DI &c : cand)
            if (!full || !(c > worst)) frontier++;
        if (!cand.empty() && (!full || !(cand.front() > worst))) fmin = cand.front().first;
        for (auto &s : ks) {
            if (ndis < s.next_cp || s.next_cp > cap) continue;
            checkpoint(s, ndis, hops, frontier, fmin);
            s.next_cp = (ndis / stride + 1) * (int64_t)stride;
        }
    }
    void on_end(const vector<DI> &) {}

    int final_hit(int k) const {
        int nres = std::min<int>(k, (int)top.size()), hit = 0;
        for (int j = 0; j < nres; j++) {
            int r = gt_rank(top[j].second);
            if (r >= 0 && r < k) hit++;
        }
        return hit;
    }
};

struct QOut {
    vector<KState> ks;
    vector<int32_t> disc;
    vector<int16_t> final_hit;
    int32_t final_ndis, upper_ndis;
    int8_t reason;
};

static py::dict trace(const Graph &g, py::array_t<float, py::array::c_style | py::array::forcecast> Q,
                      py::array_t<int32_t, py::array::c_style | py::array::forcecast> GT, int L, int64_t cap,
                      vector<int> kvals, int stride, int nthreads) {
    if (Q.ndim() != 2 || Q.shape(1) != g.d) throw std::runtime_error("queries have the wrong shape");
    int64_t nq = Q.shape(0);
    if (GT.ndim() != 2 || GT.shape(0) != nq) throw std::runtime_error("GT must be [nq, kgt]");
    int kgt = (int)GT.shape(1);
    int kmax = 0;
    for (int k : kvals) {
        if (k < 1 || k > kgt) throw std::runtime_error("every k must be in [1, GT columns]");
        kmax = std::max(kmax, k);
    }
    if (L < kmax) throw std::runtime_error("L must be >= max(k)");
    vector<QOut> outs(nq);
    const float *qp = Q.data();
    const int32_t *gp = GT.data();
    if (nthreads <= 0) nthreads = omp_get_max_threads();
    {
        py::gil_scoped_release rel;
#pragma omp parallel num_threads(nthreads)
        {
            Scratch S(g.n);
            vector<std::pair<int32_t, int16_t>> gt(kgt);
#pragma omp for schedule(dynamic, 8)
            for (int64_t i = 0; i < nq; i++) {
                for (int r = 0; r < kgt; r++) gt[r] = std::make_pair(gp[i * kgt + r], (int16_t)r);
                std::sort(gt.begin(), gt.end());
                TraceObs obs;
                obs.gt = &gt;
                obs.kmax = kmax;
                obs.stride = stride;
                obs.cap = cap;
                obs.disc.assign(kgt, -1);
                obs.top.reserve(kmax + 1);
                for (int k : kvals) {
                    KState s;
                    s.k = k;
                    s.next_cp = stride;
                    obs.ks.push_back(std::move(s));
                }
                int64_t ndis, hops;
                int upn;
                int r = search(g, qp + i * g.d, L, cap, S, obs, ndis, hops, upn);
                QOut &o = outs[i];
                o.reason = (int8_t)r;
                o.final_ndis = (int32_t)ndis;
                o.upper_ndis = upn;
                o.disc = std::move(obs.disc);
                for (auto &s : obs.ks) o.final_hit.push_back((int16_t)obs.final_hit(s.k));
                o.ks = std::move(obs.ks);
                for (auto &s : o.ks) { s.hist_dk.clear(); s.hist_ids.clear(); }
            }
        }
    }
    py::dict out;
    // per-query arrays shared by every k
    py::array_t<int8_t> reason(nq);
    py::array_t<int32_t> fnd(nq), upn(nq);
    py::array_t<int32_t> disc({nq, (int64_t)kgt});
    {
        auto pr = reason.mutable_unchecked<1>();
        auto pf = fnd.mutable_unchecked<1>();
        auto pu = upn.mutable_unchecked<1>();
        auto pd = disc.mutable_unchecked<2>();
        for (int64_t i = 0; i < nq; i++) {
            pr(i) = outs[i].reason; pf(i) = outs[i].final_ndis; pu(i) = outs[i].upper_ndis;
            for (int r = 0; r < kgt; r++) pd(i, r) = outs[i].disc[r];
        }
    }
    out["q_end_reason"] = reason;
    out["q_final_ndis"] = fnd;
    out["q_upper_ndis"] = upn;
    out["disc"] = disc;
    py::dict perk;
    for (size_t ki = 0; ki < kvals.size(); ki++) {
        int64_t N = 0;
        for (int64_t i = 0; i < nq; i++) N += (int64_t)outs[i].ks[ki].cp_ndis.size();
        py::array_t<float> F({N, (int64_t)NFEAT});
        py::array_t<int32_t> qrow(N), cnd(N), qlen(nq);
        py::array_t<int16_t> cidx(N), chit(N), cres(N), fhit(nq);
        py::array_t<int64_t> qstart(nq);
        float *pF = F.mutable_data();
        int32_t *pq = qrow.mutable_data(), *pn = cnd.mutable_data(), *pl = qlen.mutable_data();
        int16_t *pc = cidx.mutable_data(), *ph = chit.mutable_data(), *pr = cres.mutable_data(),
                *pfh = fhit.mutable_data();
        int64_t *ps = qstart.mutable_data();
        int64_t at = 0;
        for (int64_t i = 0; i < nq; i++) {
            KState &s = outs[i].ks[ki];
            int64_t m = (int64_t)s.cp_ndis.size();
            ps[i] = at; pl[i] = (int32_t)m; pfh[i] = outs[i].final_hit[ki];
            if (m) {
                std::memcpy(pF + at * NFEAT, s.feats.data(), sizeof(float) * m * NFEAT);
                std::memcpy(pn + at, s.cp_ndis.data(), sizeof(int32_t) * m);
                std::memcpy(pc + at, s.cp_idx.data(), sizeof(int16_t) * m);
                std::memcpy(ph + at, s.cp_hit.data(), sizeof(int16_t) * m);
                std::memcpy(pr + at, s.cp_res.data(), sizeof(int16_t) * m);
                for (int64_t j = 0; j < m; j++) pq[at + j] = (int32_t)i;
            }
            at += m;
            vector<float>().swap(s.feats);
        }
        py::dict d;
        d["feats"] = F; d["qrow"] = qrow; d["ndis"] = cnd; d["ckpt"] = cidx; d["n_hit"] = chit; d["n_res"] = cres;
        d["q_start"] = qstart; d["q_len"] = qlen; d["q_final_hit"] = fhit;
        perk[py::int_(kvals[ki])] = d;
    }
    out["per_k"] = perk;
    return out;
}

PYBIND11_MODULE(gtrace, m) {
    m.doc() = "Shared instrumented best-first traversal for HNSW / Vamana / NSG";
    py::class_<Graph>(m, "Graph")
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast>, py::array_t<int64_t>,
                      py::array_t<int32_t>, int32_t>(),
             py::arg("base"), py::arg("offsets"), py::arg("neighbors"), py::arg("entry"))
        .def("set_hnsw_upper", &Graph::set_hnsw_upper, py::arg("neighbors"), py::arg("offsets"),
             py::arg("cum_nneighbor_per_level"), py::arg("levels"), py::arg("entry_point"), py::arg("max_level"))
        .def_readonly("n", &Graph::n)
        .def_readonly("d", &Graph::d)
        .def_readonly("entry", &Graph::entry)
        .def_readonly("hierarchical", &Graph::hier)
        .def("avg_degree", &Graph::avg_degree);
    m.def("fixed_width", &fixed_width, py::arg("graph"), py::arg("queries"), py::arg("L"), py::arg("k"),
          py::arg("cap") = (int64_t)1 << 40, py::arg("nthreads") = 0,
          "Fixed-width best-first search. Returns dict with I, D, ndis, hops, upper_ndis, end_reason, latency_ms.");
    m.def("trace", &trace, py::arg("graph"), py::arg("queries"), py::arg("gt"), py::arg("L"), py::arg("cap"),
          py::arg("ks"), py::arg("stride") = 128, py::arg("nthreads") = 0,
          "Instrumented search with checkpoint features and exact discovery times.");
    vector<std::string> names(FEATURE_NAMES, FEATURE_NAMES + NFEAT);
    m.attr("FEATURE_NAMES") = names;
    m.attr("NFEAT") = NFEAT;
}
