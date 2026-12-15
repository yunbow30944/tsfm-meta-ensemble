"""Extracted from phase2_stage_a/stage_a_pipeline.py."""

from collections import Counter
import ctypes
from dataclasses import dataclass

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


CPP = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

constexpr int M = 15;
constexpr int Q = 9;
struct Knot { double x, before, after, slope; };
struct Cdf { Knot knot[Q]; int count; };

Cdf cdf(const double* q) {
    Cdf out {};
    for (int first = 0; first < Q;) {
        int past = first + 1;
        while (past < Q && q[past] == q[first]) ++past;
        const double right = past == Q ? 1.0 : past / 10.0;
        out.knot[out.count++] = {q[first], first == 0 ? 0.0 : (first + 1) / 10.0,
                                right, past == Q ? 0.0 : 0.1 / (q[past] - q[first])};
        first = past;
    }
    return out;
}

double square_integral(double left, double right, double width) {
    return width / 3.0 * (left * left + right * right + left * right);
}

double distance(const Cdf& aa, const Cdf& bb) {
    int ia = 0, ib = 0;
    double prior = std::min(aa.knot[0].x, bb.knot[0].x);
    double av = 0, bv = 0, as = 0, bs = 0, total = 0;
    while (ia < aa.count || ib < bb.count) {
        const double next_a = ia < aa.count ? aa.knot[ia].x : INFINITY;
        const double next_b = ib < bb.count ? bb.knot[ib].x : INFINITY;
        const double next = std::min(next_a, next_b);
        const double width = next - prior;
        const double aend = next_a == next ? aa.knot[ia].before : av + as * width;
        const double bend = next_b == next ? bb.knot[ib].before : bv + bs * width;
        total += square_integral(av - bv, aend - bend, width);
        if (next_a == next) { av = aa.knot[ia].after; as = aa.knot[ia++].slope; } else av = aend;
        if (next_b == next) { bv = bb.knot[ib].after; bs = bb.knot[ib++].slope; } else bv = bend;
        prior = next;
    }
    return total;
}

double crps(const double* q, double y) {
    Cdf point {};
    point.count = 1;
    point.knot[0] = {y, 0., 1., 0.};
    return distance(cdf(q), point);
}

int segment_of(int lead, int horizon) {
    const int bigger = (horizon + 2) / 3;
    const int next = bigger + (horizon + 1) / 3;
    return lead < bigger ? 0 : lead < next ? 1 : 2;
}

extern "C" void window_grams(int count, int horizon, int members, const double* q, const double* y,
                             const unsigned char* mask, const double* scales, double* gram, double* dist,
                             double* lead_grams, double* lead_dist, int* valid_leads) {
    const int pairs = members * members;
    #pragma omp parallel for schedule(dynamic, 8)
    for (int row = 0; row < count; ++row) {
        double all[3][M * M] {};
        double risk[3][M] {};
        int seen[3] {};
        for (int lead = 0; lead < horizon; ++lead) {
            int pos = row * horizon + lead;
            if (!mask[pos]) continue;
            const int segment = segment_of(lead, horizon);
            ++seen[segment];
            Cdf curves[M];
            for (int model = 0; model < members; ++model) curves[model] = cdf(q + (pos * members + model) * Q);
            if (y) {
                Cdf point {};
                point.count = 1;
                point.knot[0] = {y[pos], 0., 1., 0.};
                for (int model = 0; model < members; ++model)
                    risk[segment][model] += distance(curves[model], point);
            }
            for (int left = 0; left < members; ++left)
                for (int right = left + 1; right < members; ++right)
                    all[segment][left * members + right] += distance(curves[left], curves[right]);
        }
        const int total = seen[0] + seen[1] + seen[2];
        for (int segment = 0; segment < 3; ++segment) valid_leads[row * 3 + segment] = seen[segment];
        for (int left = 0; left < members; ++left) {
            for (int right = left; right < members; ++right) {
                const int upper = left * members + right, lower = right * members + left;
                double sum_d = 0, sum_g = 0;
                for (int segment = 0; segment < 3; ++segment) {
                    const double db = all[segment][upper];
                    const double gb = 0.5 * (risk[segment][left] + risk[segment][right] - db);
                    const double divisor = std::max(seen[segment], 1) * scales[row];
                    const int block = (row * 3 + segment) * pairs;
                    lead_dist[block + upper] = lead_dist[block + lower] = db / divisor;
                    if (lead_grams) lead_grams[block + upper] = lead_grams[block + lower] = gb / divisor;
                    sum_d += db;
                    sum_g += gb;
                }
                dist[row * pairs + upper] = dist[row * pairs + lower] = sum_d / (total * scales[row]);
                if (gram) gram[row * pairs + upper] = gram[row * pairs + lower] = sum_g / (total * scales[row]);
            }
        }
    }
}

void mixture(const double* q, const double* mass, int members, double* horizontal, double* vertical) {
    struct Change { double x, atom, slope_change; };
    Change changes[M * Q];
    int count = 0, active = 0, only = -1;
    for (int member = 0; member < members; ++member) {
        if (mass[member] <= 0) continue;
        ++active;
        only = member;
        Cdf curve = cdf(q + member * Q);
        double slope = 0.;
        for (int level = 0; level < Q; ++level) horizontal[level] += mass[member] * q[member * Q + level];
        for (int i = 0; i < curve.count; ++i) {
            const auto node = curve.knot[i];
            changes[count++] = {node.x, mass[member] * (node.after - node.before),
                                mass[member] * (node.slope - slope)};
            slope = node.slope;
        }
    }
    if (active == 1) {
        std::copy_n(q + only * Q, Q, vertical);
        return;
    }
    std::sort(changes, changes + count, [](const Change& a, const Change& b) { return a.x < b.x; });
    long double value = 0, slope = 0;
    double prior = changes[0].x;
    int level = 0;
    for (int i = 0; i < count && level < Q;) {
        const double next = changes[i].x;
        const long double before = value + slope * (next - prior);
        while (level < Q && (level + 1) / 10.0 <= before + 5e-14L) {
            const long double delta = (level + 1) / 10.0 - value;
            vertical[level++] = slope > 0
                ? std::clamp(prior + double(delta / slope), prior, next) : prior;
        }
        value = before;
        while (i < count && changes[i].x == next) {
            value += changes[i].atom;
            slope += changes[i++].slope_change;
        }
        while (level < Q && (level + 1) / 10.0 <= value + 5e-14L) vertical[level++] = next;
        prior = next;
    }
    while (level < Q) vertical[level++] = changes[count - 1].x;
}

extern "C" void pool(int count, int horizon, const double* q, const double* weights,
                     int segments, double* h, double* v) {
    #pragma omp parallel for schedule(static)
    for (int ix = 0; ix < count * horizon; ++ix) {
        int segment = segments == 1 ? 0 : segment_of(ix % horizon, horizon);
        const double* masses = weights + (ix / horizon * segments + segment) * M;
        mixture(q + ix * M * Q, masses, M, h + ix * Q, v + ix * Q);
    }
}

void score_step(const double* q, double y, double scale, double* out) {
    double wql = 0;
    for (int level = 0; level < Q; ++level) {
        const double error = y - q[level];
        const double tau = (level + 1) / 10.0;
        wql += error >= 0 ? tau * error : (tau - 1) * error;
    }
    const double ae = std::abs(q[4] - y);
    const double ae_scaled = ae / scale;
    const double raw_crps = crps(q, y);
    out[0] += 2 * wql / Q;
    out[1] += raw_crps / scale;
    out[2] += ae_scaled;
    out[3] += ae_scaled * ae_scaled;
    out[4] += raw_crps;
    out[5] += ae;
    out[6] += ae * ae;
    out[7] += std::abs(y);
    out[8] += 1;
}

extern "C" void score(int count, int horizon, const double* h, const double* v,
                      const double* y, const unsigned char* mask, const double* scales,
                      double lo, double hi, double beta, double* result) {
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < count; ++row) {
        double* out = result + row * 9;
        for (int lead = 0; lead < horizon; ++lead) {
            const int pos = row * horizon + lead;
            if (!mask[pos]) continue;
            const double* base = h + pos * Q;
            const double* other = v + pos * Q;
            const double center = (1 - beta) * base[4] + beta * other[4];
            double q[Q];
            for (int level = 0; level < Q; ++level) {
                double a = level < 4 ? lo : hi;
                q[level] = center + (1 - a) * (base[level] - base[4]) + a * (other[level] - other[4]);
            }
            score_step(q, y[pos], scales[row], out);
        }
    }
}

void synapse_mass(const double* scores, double* masses) {
    const double minimum = *std::min_element(scores, scores + M);
    double normalizer = 0;
    for (int member = 0; member < M; ++member) {
        masses[member] = minimum > 1e-12 ? 1.0 / scores[member] : std::exp(minimum - scores[member]);
        normalizer += masses[member];
    }
    for (int member = 0; member < M; ++member) masses[member] /= normalizer;
}

extern "C" void synapse(int count, int horizon, const double* q, const double* scales,
                        const double* prior, double* fixed, double* dynamic) {
    double prior_weights[M];
    synapse_mass(prior, prior_weights);
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < count; ++row) {
        double weights[M], cumulative[M] {};
        std::copy_n(prior_weights, M, weights);
        for (int lead = 0; lead < horizon; ++lead) {
            const int pos = row * horizon + lead;
            const double* raw = q + pos * M * Q;
            double unused[Q] {}, unused_dyn[Q] {};
            mixture(raw, prior_weights, M, unused, fixed + pos * Q);
            mixture(raw, weights, M, unused_dyn, dynamic + pos * Q);
            double pseudo = dynamic[pos * Q + 4];
            double update[M];
            for (int member = 0; member < M; ++member) {
                cumulative[member] += crps(raw + member * Q, pseudo) / scales[row];
                update[member] = (cumulative[member] + (horizon - lead - 1) * prior[member]) / horizon;
            }
            synapse_mass(update, weights);
        }
    }
}

struct Face { int n; std::array<int, 5> index; };

void faces(int models, int max_k, int leading, Face face, std::vector<Face>& result) {
    if (face.n) result.push_back(face);
    if (face.n == max_k) return;
    for (int next = leading; next < models; ++next) {
        face.index[face.n++] = next;
        faces(models, max_k, next + 1, face, result);
        --face.n;
    }
}

bool face_optimum(int models, const double* g, const Face& face, double* w) {
    const int n = face.n - 1;
    const int last = face.index[n];
    const double pivot = g[last * models + last];
    double lhs[4][5] {};
    double maximum = 0.;
    for (int i = 0; i < n; ++i) {
        const int a = face.index[i];
        const double qa = g[a * models + last];
        for (int j = 0; j < n; ++j) {
            const int b = face.index[j];
            lhs[i][j] = (g[a * models + b] - qa) + (pivot - g[b * models + last]);
            maximum = std::max(maximum, std::abs(lhs[i][j]));
        }
        lhs[i][n] = pivot - qa;
    }
    for (int i = 0; i < n; ++i) {
        int pivot_row = i;
        for (int j = i + 1; j < n; ++j)
            if (std::abs(lhs[j][i]) > std::abs(lhs[pivot_row][i])) pivot_row = j;
        if (std::abs(lhs[pivot_row][i]) <= maximum * 2e-13) return false;
        if (pivot_row != i) for (int j = i; j <= n; ++j) std::swap(lhs[i][j], lhs[pivot_row][j]);
        for (int j = i + 1; j < n; ++j) {
            const double multiplier = lhs[j][i] / lhs[i][i];
            for (int k = i + 1; k <= n; ++k) lhs[j][k] -= multiplier * lhs[i][k];
        }
    }
    double total = 0;
    for (int i = n - 1; i >= 0; --i) {
        double rhs = lhs[i][n];
        for (int j = i + 1; j < n; ++j) rhs -= lhs[i][j] * w[j];
        w[i] = rhs / lhs[i][i];
        if (w[i] <= 0.) return false;
        total += w[i];
    }
    w[n] = 1. - total;
    return w[n] > 0.;
}

extern "C" void sparse(int count, int models, int max_k, const double* matrices, double* weights) {
    std::vector<Face> subsets;
    faces(models, max_k, 0, Face {}, subsets);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int row = 0; row < count; ++row) {
        const double* g = matrices + row * models * models;
        double best[5] = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
        for (const Face& face : subsets) {
            double w[5] {};
            if (!face_optimum(models, g, face, w)) continue;
            double loss = 0.;
            for (int i = 0; i < face.n; ++i)
                for (int j = 0; j < face.n; ++j)
                    loss += w[i] * g[face.index[i] * models + face.index[j]] * w[j];
            for (int k = face.n - 1; k < max_k; ++k) {
                if (loss >= best[k]) continue;
                best[k] = loss;
                double* out = weights + (row * max_k + k) * models;
                std::fill_n(out, models, 0.);
                for (int i = 0; i < face.n; ++i) out[face.index[i]] = w[i];
            }
        }
    }
}
"""


class Kernels:
    def call(self, name, *args):
        func = getattr(self.lib, name)
        func.restype = None
        passed = []
        for arg in args:
            if isinstance(arg, np.ndarray):
                require(arg.flags.c_contiguous, f"{name}: non-contiguous array")
                passed.append(ctypes.c_void_p(arg.ctypes.data))
            elif isinstance(arg, int):
                passed.append(ctypes.c_int(arg))
            elif arg is None:
                passed.append(ctypes.c_void_p())
            else:
                passed.append(ctypes.c_double(arg))
        func(*passed)

    def grams(self, quantiles, truth, mask, scales):
        count, horizon, members, _ = quantiles.shape
        shape = (count, members, members)
        lead_shape = (count, 3, members, members)
        dist, lead_dist = np.empty(shape), np.empty(lead_shape)
        gram = np.empty(shape) if truth is not None else None
        lead_gram = np.empty(lead_shape) if truth is not None else None
        valid_leads = np.empty((count, 3), dtype=np.int32)
        require(mask.any(axis=1).all(), "Gram requires at least one valid lead per row")
        self.call("window_grams", count, horizon, members, quantiles, truth, mask, scales,
                  gram, dist, lead_gram, lead_dist, valid_leads)
        return gram, dist, lead_gram, lead_dist, valid_leads

    def pool(self, quantiles, weights):
        count, horizon = quantiles.shape[:2]
        require(weights.shape in ((count, 15), (count, 3, 15))
                and np.allclose(weights.sum(axis=-1), 1, atol=1e-11) and (weights >= 0).all(),
                "Pool weights must lie in the simplex")
        horizontal, vertical = np.zeros((count, horizon, 9)), np.zeros((count, horizon, 9))
        self.call("pool", count, horizon, quantiles, np.ascontiguousarray(weights), 1 if weights.ndim == 2 else 3,
                  horizontal, vertical)
        require((np.diff(vertical, axis=-1) >= 0).all(), "CDF mixture quantile ordering failed")
        return horizontal, vertical

    def sparse(self, matrices, max_k=5):
        matrices = np.ascontiguousarray(matrices, dtype=np.float64)
        count, members = matrices.shape[:2]
        weights = np.zeros((count, max_k, members))
        self.call("sparse", count, members, max_k, matrices, weights)
        require(np.allclose(weights.sum(axis=-1), 1, atol=1e-11), "Sparse QP infeasible")
        return weights


def history_features(extract, context, raw, adjacent, horizon, fallback):
    raw = np.asarray(raw, dtype=float)
    context = np.asarray(context, dtype=float)
    require(len(raw) > 0 and len(raw) == len(context) and np.isfinite(context).all(), "Invalid feature history")
    valid = np.isfinite(raw)
    use = adjacent[1:] & valid[1:] & valid[:-1]
    scale = float(np.mean(np.abs(np.diff(raw)[use]))) if use.any() else 0.
    if not scale > 0:
        scale = float(np.mean(np.abs(raw[valid]))) if valid.any() else 0.
        if not scale > 0:
            scale = 1.
            fallback["unit_history_scale"] += 1
        else:
            fallback["level_history_scale"] += 1
    middle = len(context) // 2
    previous = float(np.std(context[:middle])) if middle else 0.
    recent = float(np.std(context[middle:]))
    standard = float(np.std(context))
    volatility_ratio = recent / previous if previous > 0 else (1. if recent == 0 else 10.)
    standard_features = list(extract(context.reshape(-1, 1), fallback).values())
    extras = [np.log1p(scale), np.log1p(np.abs(context).mean()), np.mean(context == 0),
              np.log1p(len(context)), np.log1p(horizon), horizon / len(context),
              volatility_ratio, (context[-1] - context.mean()) / standard if standard > 0 else 0.]
    result = np.asarray(standard_features + extras)
    require(result.shape == (30,) and np.isfinite(result).all() and np.isfinite(scale), "Invalid features or scale")
    return result, scale


@dataclass
class Data:
    name: str
    source: str
    train: dict
    val: dict
    val_fold: np.ndarray


def geometric(values, axis=0):
    return np.exp(np.log(np.maximum(values, 1e-300)).mean(axis=axis))


def config_scores(rows):
    values = rows.sum(axis=0)
    mass, count = values[7:9]
    require(count > 0., "Empty evaluation subset")
    wql = values[0] / mass if mass > 0 else values[0] / count
    return (np.array([wql, *(values[1:4] / count)]), np.array([wql, *(values[4:7] / count)]))


def training_tables(data, exponent):
    config_counts = Counter(cfg.source for cfg in data)
    weighted, risks, by_config, zero_counts = {}, {}, {}, {}
    for cfg in data:
        matrices = cfg.train["G"]
        equal_risk = matrices.mean(axis=(1, 2))
        require((equal_risk >= -1e-10).all(), f"{cfg.name}: negative equal mixture Gram risk")
        zero_counts[cfg.name] = int((equal_risk <= 0).sum())
        risk = np.maximum(equal_risk, 1e-15)
        rho = 1 / (len(config_counts) * config_counts[cfg.source])
        weights = rho * risk ** (-exponent) / (risk ** (1 - exponent)).sum()
        require(abs(float(weights @ equal_risk) - rho) < 1e-8, f"{cfg.name}: invalid equal risk normalization")
        weighted[cfg.name] = weights
        risks[cfg.name] = risk
        by_config[cfg.name] = np.einsum("i,imn->mn", weights / rho, matrices)
    global_matrix = sum(by_config[cfg.name] / (len(config_counts) * config_counts[cfg.source]) for cfg in data)
    require(np.isclose(global_matrix.mean(), 1, atol=1e-8), "Global Equal-V training loss is different from one")
    return weighted, risks, by_config, global_matrix, zero_counts


def normalized_p50_gram(cfg):
    y, p50, scales, mask = (cfg.train[key] for key in ("y", "p50", "scales", "mask"))
    errors = (p50 - y[..., None]) / scales[:, None, None]
    errors[~mask] = 0
    return np.einsum("ihm,ihn->imn", errors, errors, optimize=True) / mask.sum(axis=1)[:, None, None]


def masked_weights(logits, budget):
    import torch

    if budget == logits.shape[-1]:
        return logits.softmax(dim=-1)
    selected = torch.argsort(logits, dim=-1, descending=True, stable=True)[..., :budget]
    return torch.zeros_like(logits).scatter(-1, selected, logits.gather(-1, selected).softmax(dim=-1))
