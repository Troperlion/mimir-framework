#include "Diffusion.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace Mimir::Sampling {
namespace {
constexpr std::array<const char *, 17> sampler_names{
    {"euler", "euler_ancestral", "heun", "lms", "ddim", "ddpm", "dpm2", "dpm2_ancestral",
     "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde", "dpmpp_2s_ancestral", "unipc", "lcm", "deis",
     "ipndm", "res_multistep"}};
constexpr std::array<const char *, 7> scheduler_names{
    {"karras", "exponential", "normal", "beta", "sgm_uniform", "simple", "ddim_uniform"}};
std::string key(const std::string &s) {
    std::string r;
    for (unsigned char c : s) {
        if (c == '+')
            r += 'p';
        else if (std::isalnum(c))
            r += char(std::tolower(c));
    }
    return r;
}
void require(bool ok, const char *message) {
    if (!ok)
        throw std::invalid_argument(message);
}
void finite(const Tensor &x) {
    for (float v : x)
        if (!std::isfinite(v))
            throw std::runtime_error("Diffusion: non-finite tensor");
}
void validate(const Options &o) {
    require(o.steps > 0 && o.steps <= 100000, "Diffusion: steps must be in [1,100000]");
    require(o.order >= 1 && o.order <= 4, "Diffusion: order must be in [1,4]");
    for (double v : {o.eta, o.noise_scale, o.rho, o.beta_alpha, o.beta_beta})
        require(std::isfinite(v), "Diffusion: non-finite option");
    require(o.eta >= 0 && o.noise_scale >= 0 && o.rho > 0 && o.beta_alpha > 0 && o.beta_beta > 0,
            "Diffusion: invalid noise/scheduler options");
    (void)name(o.sampler);
    (void)name(o.scheduler);
}
// Continued fraction for the regularized incomplete beta, then bisection PPF.
double betaFraction(double a, double b, double x) {
    constexpr double tiny = 1e-300;
    double c = 1, d = 1 - (a + b) * x / (a + 1);
    if (std::abs(d) < tiny)
        d = tiny;
    d = 1 / d;
    double h = d;
    for (int m = 1; m <= 400; ++m) {
        double aa = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
        d = 1 + aa * d;
        if (std::abs(d) < tiny)
            d = tiny;
        c = 1 + aa / c;
        if (std::abs(c) < tiny)
            c = tiny;
        d = 1 / d;
        h *= d * c;
        aa = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
        d = 1 + aa * d;
        if (std::abs(d) < tiny)
            d = tiny;
        c = 1 + aa / c;
        if (std::abs(c) < tiny)
            c = tiny;
        d = 1 / d;
        double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1) < 2e-14)
            return h;
    }
    throw std::runtime_error("Diffusion: beta continued fraction did not converge");
}
double betaCDF(double x, double a, double b) {
    if (x <= 0)
        return 0;
    if (x >= 1)
        return 1;
    double f = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) +
                        b * std::log1p(-x));
    return x < (a + 1) / (a + b + 2) ? f * betaFraction(a, b, x) / a
                                     : 1 - f * betaFraction(b, a, 1 - x) / b;
}
double betaPPF(double p, double a, double b) {
    if (p <= 0)
        return 0;
    if (p >= 1)
        return 1;
    double lo = 0, hi = 1;
    for (int i = 0; i < 80; ++i) {
        double m = (lo + hi) / 2;
        if (betaCDF(m, a, b) < p)
            lo = m;
        else
            hi = m;
    }
    return (lo + hi) / 2;
}
Tensor derivative(const Tensor &x, const Tensor &d, double s) {
    Tensor r(x.size());
    for (size_t j = 0; j < x.size(); ++j)
        r[j] = float((x[j] - d[j]) / s);
    return r;
}
Tensor linear(const Tensor &x, double a, const Tensor &y, double b) {
    Tensor r(x.size());
    for (size_t j = 0; j < x.size(); ++j)
        r[j] = float(a * x[j] + b * y[j]);
    return r;
}
void add(Tensor &x, const Tensor &y, double a) {
    for (size_t j = 0; j < x.size(); ++j)
        x[j] = float(x[j] + a * y[j]);
}
std::pair<double, double> ancestral(double from, double to, double eta) {
    if (to == 0 || eta == 0)
        return {to, 0};
    double up = std::min(to, eta * to * std::sqrt(std::max(0., 1 - to * to / (from * from))));
    return {std::sqrt(std::max(0., to * to - up * up)), up};
}
// Integrate a Lagrange basis in normalized local coordinates: avoids
// cancellation for tiny end-of-schedule intervals and works on arbitrary
// nonuniform grids.
std::vector<double> weights(const std::vector<double> &nodes, double start, double end) {
    const double dt = end - start;
    std::vector<double> result(nodes.size());
    for (size_t j = 0; j < nodes.size(); ++j) {
        std::vector<double> poly{1};
        double denom = 1;
        const double nj = (nodes[j] - start) / dt;
        for (size_t k = 0; k < nodes.size(); ++k)
            if (k != j) {
                double nk = (nodes[k] - start) / dt;
                denom *= nj - nk;
                std::vector<double> next(poly.size() + 1);
                for (size_t q = 0; q < poly.size(); ++q) {
                    next[q] -= nk * poly[q];
                    next[q + 1] += poly[q];
                }
                poly = std::move(next);
            }
        require(std::abs(denom) > 1e-20, "Diffusion: degenerate multistep grid");
        for (size_t q = 0; q < poly.size(); ++q)
            result[j] += dt * poly[q] / ((q + 1) * denom);
    }
    return result;
}
// DEIS-tAB: interpolate epsilon in the VP time coordinate, integrate in sigma.
// d(sigma)/dt is absorbed by the change of integration variable.
std::vector<double> deisWeights(const std::vector<double> &nodes, double a, double b) {
    constexpr double eps = .001, smin = .002, smax = 80;
    const double bd = 2 * (std::log1p(smin * smin) / eps - std::log1p(smax * smax)) / (eps - 1);
    const double bm = std::log1p(smax * smax) - .5 * bd;
    auto t = [&](double s) { return (std::sqrt(bm * bm + 2 * bd * std::log1p(s * s)) - bm) / bd; };
    std::vector<double> ts;
    for (double n : nodes)
        ts.push_back(t(n));
    std::vector<double> w(nodes.size());
    constexpr int intervals = 256;
    for (int k = 0; k <= intervals; ++k) {
        double s = a + (b - a) * double(k) / intervals, u = t(s);
        double factor = (k == 0 || k == intervals) ? 1 : (k % 2 ? 4 : 2);
        for (size_t j = 0; j < ts.size(); ++j) {
            double p = 1;
            for (size_t q = 0; q < ts.size(); ++q)
                if (q != j)
                    p *= (u - ts[q]) / (ts[j] - ts[q]);
            w[j] += factor * p;
        }
    }
    for (double &v : w)
        v *= (b - a) / (3 * intervals);
    return w;
}
// Small dense solve for UniPC B(h) coefficients (at most order three).
std::vector<double> solve(std::vector<std::vector<double>> a, std::vector<double> b) {
    size_t n = b.size();
    for (size_t k = 0; k < n; ++k) {
        size_t pivot = k;
        for (size_t j = k + 1; j < n; ++j)
            if (std::abs(a[j][k]) > std::abs(a[pivot][k]))
                pivot = j;
        require(std::abs(a[pivot][k]) > 1e-14, "Diffusion: singular UniPC system");
        std::swap(a[k], a[pivot]);
        std::swap(b[k], b[pivot]);
        double d = a[k][k];
        for (size_t j = k; j < n; ++j)
            a[k][j] /= d;
        b[k] /= d;
        for (size_t i = 0; i < n; ++i)
            if (i != k) {
                double f = a[i][k];
                for (size_t j = k; j < n; ++j)
                    a[i][j] -= f * a[k][j];
                b[i] -= f * b[k];
            }
    }
    return b;
}
} // namespace
const char *name(Sampler s) {
    auto i = static_cast<size_t>(s);
    require(i < sampler_names.size(), "Diffusion: invalid sampler enum");
    return sampler_names[i];
}
const char *name(Scheduler s) {
    auto i = static_cast<size_t>(s);
    require(i < scheduler_names.size(), "Diffusion: invalid scheduler enum");
    return scheduler_names[i];
}
Sampler parseSampler(const std::string &s) {
    auto k = key(s);
    if (k == "eulera")
        k = "eulerancestral";
    if (k == "dpm2a")
        k = "dpm2ancestral";
    for (size_t i = 0; i < sampler_names.size(); ++i)
        if (key(sampler_names[i]) == k)
            return static_cast<Sampler>(i);
    throw std::invalid_argument("Diffusion: unknown sampler '" + s + "'");
}
Scheduler parseScheduler(const std::string &s) {
    auto k = key(s);
    for (size_t i = 0; i < scheduler_names.size(); ++i)
        if (key(scheduler_names[i]) == k)
            return static_cast<Scheduler>(i);
    throw std::invalid_argument("Diffusion: unknown scheduler '" + s + "'");
}
std::vector<std::string> samplers() { return {sampler_names.begin(), sampler_names.end()}; }
std::vector<std::string> schedulers() { return {scheduler_names.begin(), scheduler_names.end()}; }
VPSchedule::VPSchedule(int steps, double bs, double be) {
    require(steps >= 2 && steps <= 100000 && std::isfinite(bs) && std::isfinite(be) && bs > 0 &&
                be >= bs && be < 1,
            "Diffusion: invalid VP schedule");
    double loga = 0;
    for (int i = 0; i < steps; ++i) {
        loga += std::log1p(-(bs + (be - bs) * i / (steps - 1)));
        double s = std::sqrt(std::expm1(-loga));
        require(std::isfinite(s), "Diffusion: VP sigma overflow");
        sigmas_.push_back(s);
    }
}
double VPSchedule::sigma(double t) const {
    require(std::isfinite(t), "Diffusion: invalid timestep");
    t = std::clamp(t, 0., double(sigmas_.size() - 1));
    size_t i = size_t(t), j = std::min(i + 1, sigmas_.size() - 1);
    return std::exp(std::log(sigmas_[i]) * (1 - (t - i)) + std::log(sigmas_[j]) * (t - i));
}
double VPSchedule::timestep(double s) const {
    require(std::isfinite(s) && s > 0, "Diffusion: invalid sigma");
    if (s <= sigmas_.front())
        return 0;
    if (s >= sigmas_.back())
        return sigmas_.size() - 1;
    auto it = std::lower_bound(sigmas_.begin(), sigmas_.end(), s);
    size_t hi = it - sigmas_.begin(), lo = hi - 1;
    return lo +
           (std::log(s) - std::log(sigmas_[lo])) / (std::log(sigmas_[hi]) - std::log(sigmas_[lo]));
}
std::vector<double> Diffusion::schedule(const VPSchedule &vp, const Options &o) {
    validate(o);
    const auto &training = vp.sigmas();
    const double top = training.back(), bottom = training.front(), last = training.size() - 1;
    std::vector<double> out;
    out.reserve(o.steps + 1);
    if (o.scheduler == Scheduler::DDIMUniform) {
        const size_t stride = std::max(size_t(1), training.size() / size_t(o.steps));
        for (size_t index = 1; index < training.size(); index += stride)
            out.push_back(training[index]);
        std::reverse(out.begin(), out.end());
        out.push_back(0);
        return out;
    }
    for (int i = 0; i < o.steps; ++i) {
        double u = o.steps == 1 ? 0 : double(i) / (o.steps - 1), s = 0;
        switch (o.scheduler) {
        case Scheduler::Karras:
            s = std::pow(std::pow(top, 1 / o.rho) +
                             u * (std::pow(bottom, 1 / o.rho) - std::pow(top, 1 / o.rho)),
                         o.rho);
            break;
        case Scheduler::Exponential:
            s = std::exp(std::log(top) + u * (std::log(bottom) - std::log(top)));
            break;
        case Scheduler::Normal:
            s = vp.sigma(last * (1 - u));
            break;
        case Scheduler::SGMUniform:
            s = vp.sigma(last * (1 - double(i) / o.steps));
            break;
        case Scheduler::Simple:
            s = training[training.size() - 1 -
                         std::min(training.size() - 1,
                                  size_t(double(i) * training.size() / o.steps))];
            break;
        case Scheduler::DDIMUniform: {
            size_t stride = std::max(size_t(1), training.size() / size_t(o.steps));
            size_t index =
                std::min(training.size() - 1, size_t(1) + size_t(o.steps - 1 - i) * stride);
            s = training[index];
            break;
        }
        case Scheduler::Beta:
            s = training[size_t(
                std::llround(betaPPF(1 - double(i) / o.steps, o.beta_alpha, o.beta_beta) * last))];
            break;
        }
        if (out.empty() || s < out.back())
            out.push_back(s); // Discrete grids may repeat.
    }
    out.push_back(0);
    return out;
}
Tensor Diffusion::noise(size_t n, double sigma, std::uint64_t seed) {
    require(std::isfinite(sigma) && sigma >= 0, "Diffusion: invalid initial sigma");
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal;
    Tensor x(n);
    for (auto &v : x)
        v = float(sigma * normal(rng));
    finite(x);
    return x;
}
Tensor Diffusion::sample(Tensor x, const std::vector<double> &sigmas, const Denoiser &model,
                         const Options &o, const Progress &progress, const NoiseSampler &source) {
    validate(o);
    require(bool(model), "Diffusion: missing denoiser");
    require(!x.empty(), "Diffusion: empty latent");
    finite(x);
    require(sigmas.size() >= 2 && sigmas.back() == 0, "Diffusion: sigmas must end at zero");
    for (size_t i = 0; i + 1 < sigmas.size(); ++i)
        require(std::isfinite(sigmas[i]) && sigmas[i] > 0 && sigmas[i] > sigmas[i + 1],
                "Diffusion: sigmas must be finite and strictly decreasing");
    std::mt19937_64 rng(o.seed);
    std::normal_distribution<float> normal;
    auto eval = [&](const Tensor &y, double s) {
        finite(y);
        Tensor d = model(y, s);
        require(d.size() == x.size(), "Diffusion: denoiser shape mismatch");
        finite(d);
        return d;
    };
    auto noise = [&](double a, double b) {
        Tensor n;
        if (source)
            n = source(a, b, x.size());
        else {
            n.resize(x.size());
            for (auto &v : n)
                v = normal(rng);
        }
        require(n.size() == x.size(), "Diffusion: noise shape mismatch");
        finite(n);
        return n;
    };
    Tensor unipc_cached;
    std::vector<Tensor> dh, eh;
    std::vector<double> sh; // newest first, bounded by order.
    double h1 = 0, h2 = 0;
    for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
        const double a = sigmas[i], b = sigmas[i + 1];
        const Tensor d =
            o.sampler == Sampler::UniPC && !unipc_cached.empty() ? unipc_cached : eval(x, a);
        const Tensor eps = derivative(x, d, a);
        double h = b > 0 ? std::log(a / b) : 0;
        if (b == 0)
            x = d;
        else
            switch (o.sampler) {
            case Sampler::Euler:
                add(x, eps, b - a);
                break;
            case Sampler::DDIM:
                x = linear(d, 1, eps, b);
                break;
            case Sampler::EulerAncestral: {
                auto [down, up] = ancestral(a, b, o.eta);
                add(x, eps, down - a);
                if (up > 0 && o.noise_scale > 0)
                    add(x, noise(a, b), up * o.noise_scale);
                break;
            }
            case Sampler::Heun: {
                auto predicted = linear(x, 1, eps, b - a);
                auto e2 = derivative(predicted, eval(predicted, b), b);
                add(x, eps, .5 * (b - a));
                add(x, e2, .5 * (b - a));
                break;
            }
            case Sampler::DPM2:
            case Sampler::DPM2Ancestral: {
                const bool stochastic = o.sampler == Sampler::DPM2Ancestral;
                auto [down, up] = ancestral(a, b, stochastic ? o.eta : 0);
                if (down == 0)
                    x = d;
                else {
                    double mid = std::sqrt(a * down);
                    auto xm = linear(x, 1, eps, mid - a);
                    auto em = derivative(xm, eval(xm, mid), mid);
                    add(x, em, down - a);
                }
                if (up > 0 && o.noise_scale > 0)
                    add(x, noise(a, b), up * o.noise_scale);
                break;
            }
            case Sampler::DDPM: {
                double ac = 1 / (1 + a * a), ap = 1 / (1 + b * b), alpha = ac / ap;
                auto vp = linear(x, std::sqrt(ac), eps, -(1 - alpha) / std::sqrt(1 - ac));
                for (auto &v : vp)
                    v = float(v / std::sqrt(alpha));
                if (o.noise_scale > 0)
                    add(vp, noise(a, b),
                        std::sqrt((1 - alpha) * (1 - ap) / (1 - ac)) * o.noise_scale);
                for (auto &v : vp)
                    v = float(v / std::sqrt(ap));
                x = std::move(vp);
                break;
            }
            case Sampler::LCM:
                x = d;
                if (o.noise_scale > 0)
                    add(x, noise(a, b), b * o.noise_scale);
                break;
            case Sampler::LMS:
            case Sampler::DEIS: {
                size_t order = std::min<size_t>(
                    o.sampler == Sampler::DEIS ? std::min(o.order, 3u) : o.order, eh.size() + 1);
                std::vector<double> nodes{a};
                for (size_t j = 1; j < order; ++j)
                    nodes.push_back(sh[j - 1]);
                auto w =
                    o.sampler == Sampler::DEIS ? deisWeights(nodes, a, b) : weights(nodes, a, b);
                add(x, eps, w[0]);
                for (size_t j = 1; j < order; ++j)
                    add(x, eh[j - 1], w[j]);
                break;
            }
            case Sampler::IPNDM: {
                static constexpr double c[4][4] = {{1, 0, 0, 0},
                                                   {1.5, -.5, 0, 0},
                                                   {23. / 12, -16. / 12, 5. / 12, 0},
                                                   {55. / 24, -59. / 24, 37. / 24, -9. / 24}};
                size_t k = std::min<size_t>(o.order, eh.size() + 1);
                add(x, eps, (b - a) * c[k - 1][0]);
                for (size_t j = 1; j < k; ++j)
                    add(x, eh[j - 1], (b - a) * c[k - 1][j]);
                break;
            }
            case Sampler::DPMpp2SAncestral: {
                auto [down, up] = ancestral(a, b, o.eta);
                if (down == 0)
                    x = d;
                else {
                    double H = std::log(a / down), mid = std::sqrt(a * down);
                    auto xm = linear(x, mid / a, d, -std::expm1(-H * .5));
                    auto dm = eval(xm, mid);
                    x = linear(x, down / a, dm, -std::expm1(-H));
                }
                if (up > 0 && o.noise_scale > 0)
                    add(x, noise(a, b), up * o.noise_scale);
                break;
            }
            case Sampler::DPMpp2M: {
                auto den = d;
                if (!dh.empty()) {
                    double r = h1 / h;
                    add(den, d, 1 / (2 * r));
                    add(den, dh[0], -1 / (2 * r));
                }
                x = linear(x, b / a, den, -std::expm1(-h));
                break;
            }
            case Sampler::DPMpp2MSDE:
            case Sampler::DPMpp3MSDE: {
                double H = (1 + o.eta) * h, c = -std::expm1(-H);
                x = linear(x, b / a * std::exp(-o.eta * h), d, c);
                if (!dh.empty()) {
                    double r0 = h1 / h;
                    if (o.sampler == Sampler::DPMpp2MSDE) {
                        add(x, d, .5 * c / r0);
                        add(x, dh[0], -.5 * c / r0);
                    } else {
                        auto d10 = linear(d, 1 / r0, dh[0], -1 / r0);
                        double phi2 = std::expm1(-H) / H + 1;
                        if (dh.size() >= 2) {
                            double r1 = h2 / h;
                            auto d11 = linear(dh[0], 1 / r1, dh[1], -1 / r1);
                            auto diff = linear(d10, 1, d11, -1);
                            add(d10, diff, r0 / (r0 + r1));
                            add(x, d10, phi2);
                            add(x, diff, -(phi2 / H - .5) / (r0 + r1));
                        } else
                            add(x, d10, phi2);
                    }
                }
                if (o.eta > 0 && o.noise_scale > 0)
                    add(x, noise(a, b), b * std::sqrt(-std::expm1(-2 * o.eta * h)) * o.noise_scale);
                break;
            }
            case Sampler::RESMultistep: {
                double c = -std::expm1(-h);
                auto next = linear(x, b / a, d, c);
                if (!dh.empty()) {
                    double phi1 = c / h, phi2 = (1 - phi1) / h, r = h1 / h;
                    add(next, d, h * phi2 / r);
                    add(next, dh[0], -h * phi2 / r);
                }
                x = std::move(next);
                break;
            }
            case Sampler::UniPC: {
                // UniP/UniC, data-prediction form, B(h)=h (bh1), order <=3.
                size_t order = std::min<size_t>(
                    {size_t(o.order), size_t(3), dh.size() + 1, sigmas.size() - i - 1});
                std::vector<double> r;
                std::vector<Tensor> D;
                for (size_t j = 0; j + 1 < order; ++j) {
                    double rk = -std::log(sh[j] / a) / h;
                    r.push_back(rk);
                    D.push_back(linear(dh[j], 1 / rk, d, -1 / rk));
                }
                r.push_back(1);
                const double hh = -h, B = hh, p1 = std::expm1(hh);
                std::vector<double> rhs;
                double pk = p1 / hh - 1, factorial = 1;
                for (size_t j = 0; j < order; ++j) {
                    rhs.push_back(pk * factorial / B);
                    factorial *= j + 2;
                    pk = pk / hh - 1 / factorial;
                }
                std::vector<std::vector<double>> R(order, std::vector<double>(order));
                for (size_t q = 0; q < order; ++q)
                    for (size_t j = 0; j < order; ++j)
                        R[q][j] = std::pow(r[j], double(q));
                auto base = linear(x, b / a, d, -p1), pred = base;
                if (order > 1) {
                    std::vector<double> rp;
                    if (order == 2)
                        rp = {.5};
                    else {
                        auto A = R;
                        A.pop_back();
                        for (auto &row : A)
                            row.pop_back();
                        auto bp = rhs;
                        bp.pop_back();
                        rp = solve(A, bp);
                    }
                    for (size_t j = 0; j < D.size(); ++j)
                        add(pred, D[j], -B * rp[j]);
                }
                auto dt = eval(pred, b);
                unipc_cached = dt;
                std::vector<double> rc = order == 1 ? std::vector<double>{.5} : solve(R, rhs);
                for (size_t j = 0; j < D.size(); ++j)
                    add(base, D[j], -B * rc[j]);
                add(base, dt, -B * rc.back());
                add(base, d, B * rc.back());
                x = std::move(base);
                break;
            }
            }
        finite(x);
        dh.insert(dh.begin(), d);
        eh.insert(eh.begin(), eps);
        sh.insert(sh.begin(), a);
        if (dh.size() > 4) {
            dh.pop_back();
            eh.pop_back();
            sh.pop_back();
        }
        h2 = h1;
        h1 = h;
        if (progress)
            progress(int(i + 1), int(sigmas.size() - 1));
    }
    return x;
}
} // namespace Mimir::Sampling
