#pragma once
#include "annotor_skeleton.hpp"
namespace arcade {
struct SkeletonPoint {
    float x = 0, y = 0;
};
inline SkeletonPoint operator+(SkeletonPoint a, SkeletonPoint b) { return {a.x + b.x, a.y + b.y}; }
inline SkeletonPoint operator-(SkeletonPoint a, SkeletonPoint b) { return {a.x - b.x, a.y - b.y}; }
inline SkeletonPoint operator*(SkeletonPoint a, float k) { return {a.x * k, a.y * k}; }
inline float dot(SkeletonPoint a, SkeletonPoint b) { return a.x * b.x + a.y * b.y; }
inline float norm(SkeletonPoint a) { return std::sqrt(dot(a, a)); }
inline SkeletonPoint perpendicular(SkeletonPoint a) { return {-a.y, a.x}; }
inline float jointWrap(float a) { return std::atan2(std::sin(a), std::cos(a)); }
struct SkeletonBone {
    int a, b;
    float length;
};
struct SkeletonJoint {
    int a, b, c;
    float center, half, torque;
    std::string name;
    bool actuated = true;
};
struct SkeletonAttachment {
    int point;
    float t;
};
struct ArticulatedWorld {
    static constexpr int inputs = 448, actions = 121, maxPoints = 64, maxJoints = 40;
    static constexpr float duration = 45.f, stepSeconds = .1f, lengthTolerance = .0005f,
                           angleTolerance = .002f;
    Morphology kind;
    json annotorSource;
    std::vector<std::string> pointNames;
    std::vector<int> motorJoints;
    int rootIndex = 0, trunkIndex = 1, headIndex = -1;
    float restAxis = 0;
    std::vector<SkeletonPoint> position, velocity, restPosition;
    std::vector<float> inverseMass, radius;
    std::vector<SkeletonBone> bones;
    std::vector<SkeletonJoint> joints;
    std::vector<SkeletonAttachment> attachments;
    std::vector<int> feet;
    std::array<int, maxJoints> motors{};
    float x = 0, y = 0, vx = 0, vy = 0, angle = 0, omega = 0, target = 4, time = 0, settled = 0,
          effort = 0;
    int steps = 0;
    bool done = false, won = false;
    std::string reason;
    explicit ArticulatedWorld(Morphology m = Morphology::Biped, json source = json())
        : kind(m), annotorSource(std::move(source)) {
        build();
        restPosition = position;
        configureMotors();
        sync();
    }
    bool apodal() const { return kind == Morphology::Apode; }
    int legCount() const { return morphLegs(kind); }
    const char *title() const { return morphTitle(kind); }
    bool fromAnnotor() const { return !annotorSource.is_null(); }
    int validActions() const { return 1 + 3 * int(motorJoints.size()); }
    int motorJoint(int action) const { return motorJoints.at(size_t((action - 1) / 3)); }
    void configureMotors() {
        motorJoints.clear();
        for (size_t i = 0; i < joints.size(); ++i)
            if (joints[i].actuated)
                motorJoints.push_back(int(i));
    }
    float halfBody() const { return legCount() <= 2 ? 0 : .325f + .045f * (legCount() - 4); }
    float cellHalfWidth() const { return apodal() ? 1.f : halfBody() + .6f; }
    int addPoint(float px, float py, float mass, float r) {
        position.push_back({px, py});
        velocity.push_back({});
        inverseMass.push_back(mass > 0 ? 1 / mass : 0);
        radius.push_back(r);
        return int(position.size() - 1);
    }
    void addBone(int a, int b) { bones.push_back({a, b, norm(position[b] - position[a])}); }
    void build() {
        position.clear();
        velocity.clear();
        inverseMass.clear();
        radius.clear();
        bones.clear();
        joints.clear();
        attachments.clear();
        feet.clear();
        if (fromAnnotor()) {
            buildAnnotor();
            return;
        }
        constexpr float pi = 3.14159265359f;
        if (apodal()) {
            for (int i = 0; i < 9; ++i) {
                addPoint((i - 4) * .15f, .08f, .5f, .06f);
                feet.push_back(i);
                if (i)
                    addBone(i - 1, i);
            }
            for (int i = 1; i < 8; ++i)
                joints.push_back({i - 1, i, i + 1, pi, .65f, .6f, "colonne " + std::to_string(i)});
        } else {
            const int n = legCount();
            const bool biped = n == 2;
            addPoint(biped ? 0 : -halfBody(), biped ? .92f : .60f, 2.f, .08f);
            addPoint(biped ? 0 : halfBody(), biped ? 1.37f : .60f, 2.f, .08f);
            addBone(0, 1);
            for (int i = 0; i < n; ++i) {
                float t = biped ? 0 : .08f + .84f * (i / 2) / float(n / 2 - 1);
                auto hip = position[0] * (1 - t) + position[1] * t;
                int h = addPoint(hip.x, hip.y, 0, 0);
                attachments.push_back({h, t});
                float upper = biped ? .50f : .33f, lower = biped ? .50f : .33f;
                float tilt = (i % 2 ? .15f : -.15f);
                int k = addPoint(hip.x + upper * std::sin(.4f + tilt),
                                 hip.y - upper * std::cos(.4f + tilt), 1.f / n, .025f);
                int f = addPoint(position[k].x - lower * std::sin(.5f - tilt),
                                 position[k].y - lower * std::cos(.5f - tilt), .6f / n, .035f);
                addBone(h, k);
                addBone(k, f);
                feet.push_back(f);
                joints.push_back({1, h, k, biped ? pi : -pi * .5f, .95f, 18.f / n,
                                  "hanche " + std::to_string(i + 1)});
                joints.push_back(
                    {h, k, f, 2.05f, .98f, 14.f / n, "genou " + std::to_string(i + 1)});
            }
        }
        require(position.size() <= maxPoints && joints.size() <= maxJoints, "Squelette trop grand");
        rootIndex = apodal() ? 4 : 0;
        trunkIndex = apodal() ? 8 : 1;
        headIndex = apodal() ? 8 : -1;
        restAxis = legCount() == 2 ? pi * .5f : 0;
        pointNames.resize(position.size());
        for (size_t i = 0; i < position.size(); ++i)
            pointNames[i] = "point_" + std::to_string(i);
        if (!apodal()) {
            pointNames[0] = legCount() == 2 ? "bassin" : "corps arrière";
            pointNames[1] = legCount() == 2 ? "torse" : "corps avant";
            for (int i = 0; i < legCount(); ++i) {
                pointNames[2 + i * 3] = "hanche " + std::to_string(i + 1);
                pointNames[3 + i * 3] = "genou " + std::to_string(i + 1);
                pointNames[4 + i * 3] = "pied " + std::to_string(i + 1);
            }
        }
    }
#include "annotor_skeleton_build.inc"
    float jointAngle(const SkeletonJoint &j) const {
        auto u = position[j.a] - position[j.b], v = position[j.c] - position[j.b];
        return std::atan2(u.x * v.y - u.y * v.x, dot(u, v));
    }
    float jointOffset(int i) const { return jointWrap(jointAngle(joints[i]) - joints[i].center); }
    std::array<SkeletonPoint, 3> gradient(const SkeletonJoint &j) const {
        auto u = position[j.a] - position[j.b], v = position[j.c] - position[j.b];
        auto a = perpendicular(u) * (-1 / std::max(1e-8f, dot(u, u))),
             c = perpendicular(v) * (1 / std::max(1e-8f, dot(v, v)));
        return {a, (a + c) * -1, c};
    }
    float angularSpeed(int i) const {
        auto g = gradient(joints[i]);
        auto j = joints[i];
        return dot(g[0], velocity[j.a]) + dot(g[1], velocity[j.b]) + dot(g[2], velocity[j.c]);
    }
    void syncAttachments() {
        for (auto a : attachments)
            position[a.point] = position[0] * (1 - a.t) + position[1] * a.t;
    }
    using ConstraintGradient = std::array<SkeletonPoint, maxPoints>;
    void expand(ConstraintGradient &g) const {
        for (auto a : attachments) {
            g[0] = g[0] + g[a.point] * (1 - a.t);
            g[1] = g[1] + g[a.point] * a.t;
            g[a.point] = {};
        }
    }
    void correct(ConstraintGradient g, float error) {
        expand(g);
        float d = 0;
        for (size_t i = 0; i < position.size(); ++i)
            d += inverseMass[i] * dot(g[i], g[i]);
        float lambda = -error / std::max(1e-8f, d);
        for (size_t i = 0; i < position.size(); ++i)
            if (inverseMass[i] > 0)
                position[i] = position[i] + g[i] * (lambda * inverseMass[i]);
        syncAttachments();
    }
    void project() {
        syncAttachments();
        for (const auto &b : bones) {
            auto delta = position[b.b] - position[b.a];
            float length = std::max(1e-8f, norm(delta));
            ConstraintGradient g{};
            g[b.a] = delta * (-1 / length);
            g[b.b] = delta * (1 / length);
            correct(g, length - b.length);
        }
        for (size_t i = 0; i < joints.size(); ++i) {
            auto j = joints[i];
            float offset = jointOffset(int(i)),
                  error = offset - std::clamp(offset, -j.half, j.half);
            if (std::abs(error) < 1e-6f)
                continue;
            auto v = gradient(j);
            ConstraintGradient g{};
            g[j.a] = g[j.a] + v[0];
            g[j.b] = g[j.b] + v[1];
            g[j.c] = g[j.c] + v[2];
            correct(g, std::clamp(error, -.25f, .25f));
        }
        for (size_t i = 0; i < position.size(); ++i)
            if (inverseMass[i] > 0)
                position[i].y = std::max(position[i].y, radius[i]);
        syncAttachments();
    }
    float boneError() const {
        float e = 0;
        for (auto b : bones)
            e = std::max(e, std::abs(norm(position[b.a] - position[b.b]) - b.length));
        return e;
    }
    float attachmentError() const {
        float e = 0;
        for (auto a : attachments)
            e = std::max(e, norm(position[a.point] - position[0] * (1 - a.t) - position[1] * a.t));
        return e;
    }
    float limitError() const {
        float e = 0;
        for (size_t i = 0; i < joints.size(); ++i)
            e = std::max(e, std::abs(jointOffset(int(i))) - joints[i].half);
        return e;
    }
    int contacts() const {
        int n = 0;
        for (int f : feet)
            n += position[f].y <= radius[f] + .004f;
        return n;
    }
    void sync() {
        auto p = fromAnnotor()     ? position[rootIndex]
                 : apodal()        ? position[4]
                 : legCount() == 2 ? position[0]
                                   : (position[0] + position[1]) * .5f;
        auto v = fromAnnotor()     ? velocity[rootIndex]
                 : apodal()        ? velocity[4]
                 : legCount() == 2 ? velocity[0]
                                   : (velocity[0] + velocity[1]) * .5f;
        x = p.x;
        y = p.y;
        vx = v.x;
        vy = v.y;
        auto axis = position[trunkIndex] - position[fromAnnotor() ? rootIndex : 0];
        angle = jointWrap(std::atan2(axis.y, axis.x) - restAxis);
        omega = 0;
    }
    void reset(unsigned seed) {
        auto m = kind;
        auto source = annotorSource;
        *this = ArticulatedWorld(m, std::move(source));
        std::mt19937 random(seed);
        target = (random() % 2 ? -1.f : 1.f) * (2.5f + (random() % 301) / 100.f);
        for (int i = 0; i < 200; ++i)
            project();
        require(boneError() <= lengthTolerance && attachmentError() <= lengthTolerance &&
                    limitError() <= angleTolerance,
                "Pose initiale incompatible avec le squelette et le sol");
        sync();
    }
    bool inGoal() const {
        if (std::abs(x - target) >= .5f || std::abs(vx) >= .35f || std::abs(angle) >= .28f ||
            contacts() < (apodal() ? 3 : legCount()))
            return false;
        for (int f : feet)
            if (std::abs(position[f].x - target) >= cellHalfWidth())
                return false;
        return true;
    }
    float step(int action) {
        require(!done && action >= 0 && action < validActions(), "Action articulaire invalide");
        if (action == 0)
            motors.fill(0);
        else
            motors[motorJoint(action)] = (action - 1) % 3 - 1;
        float before = std::abs(target - x);
        effort = 0;
        constexpr float dt = stepSeconds / 8;
        for (int tick = 0; tick < 8; ++tick) {
            auto old = position;
            auto previousVelocity = velocity;
            std::vector<SkeletonPoint> force(position.size(), SkeletonPoint{0, 0});
            for (size_t i = 0; i < joints.size(); ++i) {
                auto j = joints[i];
                auto g = gradient(j);
                float torque = j.actuated ? motors[i] * j.torque - .015f * angularSpeed(int(i)) : 0;
                torque = std::clamp(torque, -j.torque, j.torque);
                effort += std::abs(torque) * dt;
                force[j.a] = force[j.a] + g[0] * torque;
                force[j.b] = force[j.b] + g[1] * torque;
                force[j.c] = force[j.c] + g[2] * torque;
            }
            for (auto a : attachments) {
                force[0] = force[0] + force[a.point] * (1 - a.t);
                force[1] = force[1] + force[a.point] * a.t;
                force[a.point] = {};
            }
            for (size_t i = 0; i < position.size(); ++i)
                if (inverseMass[i] > 0) {
                    velocity[i] =
                        velocity[i] * std::exp(-.4f * dt) + force[i] * (inverseMass[i] * dt);
                    velocity[i].y -= 9.81f * dt;
                    position[i] = position[i] + velocity[i] * dt;
                }
            auto predicted = velocity;
            for (int pass = 0; pass < 200; ++pass) {
                project();
                if (pass % 10 == 9 && boneError() <= lengthTolerance &&
                    attachmentError() <= lengthTolerance && limitError() <= angleTolerance)
                    break;
            }
            // A failed solve never exposes stretched bones or forbidden angles.
            if (boneError() > lengthTolerance || attachmentError() > lengthTolerance ||
                limitError() > angleTolerance) {
                position = old;
                velocity = previousVelocity;
                done = true;
                reason = "Contraintes du squelette non résolues";
                break;
            }
            for (size_t i = 0; i < position.size(); ++i) {
                velocity[i] = (position[i] - old[i]) * (1 / dt);
                if (inverseMass[i] > 0 && position[i].y <= radius[i] + .0001f) {
                    float normal = std::max(0.f, velocity[i].y - predicted[i].y) + .01f;
                    velocity[i].x -= std::clamp(velocity[i].x, -.8f * normal, .8f * normal);
                    velocity[i].y = std::max(0.f, velocity[i].y);
                }
            }
            for (auto a : attachments)
                velocity[a.point] = velocity[0] * (1 - a.t) + velocity[1] * a.t;
        }
        sync();
        ++steps;
        time = std::min(duration, steps * stepSeconds);
        if (!done && !apodal() &&
            (y < (legCount() == 2 ? .28f : .19f) || std::abs(angle) > 1.05f)) {
            done = true;
            reason = "Chute : équilibre perdu";
        } else if (!done && std::abs(x) > 8) {
            done = true;
            reason = "Sortie du terrain";
        } else if (!done && inGoal()) {
            settled += stepSeconds;
            if (settled >= .6f) {
                done = won = true;
                reason = "Arrivée stabilisée";
            }
        } else
            settled = 0;
        if (!done && time >= duration) {
            done = true;
            reason = "Temps écoulé";
        }
        return 3 * (before - std::abs(target - x)) - .008f - .003f * effort +
               (done ? (won ? 20.f : -8.f) : 0.f);
    }
    std::vector<float> observe() const {
        std::vector<float> o(inputs, 0);
        o[0] = x / 8;
        o[1] = y;
        o[2] = vx / 3;
        o[3] = vy / 3;
        o[4] = angle;
        o[5] = (target - x) / 8;
        o[6] = time / duration;
        o[7] = settled / .6f;
        o[8] = contacts() / float(feet.size());
        o[9] = joints.size() / 40.f;
        o[10] = position.size() / 64.f;
        o[11] = effort;
        o[16 + int(kind)] = 1;
        for (size_t i = 0; i < position.size(); ++i) {
            int k = 32 + int(i) * 4;
            o[k] = (position[i].x - x);
            o[k + 1] = position[i].y;
            o[k + 2] = velocity[i].x / 4;
            o[k + 3] = velocity[i].y / 4;
        }
        for (size_t i = 0; i < joints.size(); ++i) {
            int k = 288 + int(i) * 4;
            o[k] = jointOffset(int(i)) / joints[i].half;
            o[k + 1] = angularSpeed(int(i)) / 10;
            o[k + 2] = motors[i];
            o[k + 3] = joints[i].half;
        }
        return o;
    }
    json skeleton() const {
        json bs = json::array(), js = json::array(), as = json::array();
        for (auto b : bones)
            bs.push_back({b.a, b.b, b.length});
        for (auto j : joints)
            js.push_back({{"name", j.name},
                          {"nodes", {j.a, j.b, j.c}},
                          {"center", j.center},
                          {"half_range", j.half},
                          {"max_torque", j.torque},
                          {"actuated", j.actuated}});
        for (auto a : attachments)
            as.push_back({a.point, a.t});
        json result;
        if (fromAnnotor())
            result = annotorSource.at("skeleton");
        else {
            json ps = json::array(), edges = json::array();
            std::vector<int> parent(position.size(), -1);
            float minX = restPosition[0].x, maxX = minX, minY = restPosition[0].y, maxY = minY;
            for (auto p : restPosition) {
                minX = std::min(minX, p.x);
                maxX = std::max(maxX, p.x);
                minY = std::min(minY, p.y);
                maxY = std::max(maxY, p.y);
            }
            float extent = std::max(.2f, std::max(maxX - minX, maxY - minY)) * 1.25f;
            for (auto b : bones)
                if (parent[b.b] < 0 && b.b != 0)
                    parent[b.b] = b.a;
            for (auto a : attachments)
                parent[a.point] = 0;
            for (size_t i = 0; i < position.size(); ++i) {
                bool support = std::find(feet.begin(), feet.end(), int(i)) != feet.end();
                ps.push_back(
                    {{"name", pointNames[i]},
                     {"parent", parent[i] < 0 ? json(nullptr) : json(pointNames[parent[i]])},
                     {"role", support ? "support" : "articulation majeure"},
                     {"position",
                      {.5f + (restPosition[i].x - (minX + maxX) * .5f) / extent,
                       .5f - (restPosition[i].y - (minY + maxY) * .5f) / extent}}});
            }
            for (auto bone : bones)
                edges.push_back(
                    {{"from", pointNames[bone.a]}, {"to", pointNames[bone.b]}, {"label", "os"}});
            result = {{"name", morphSlug(kind)},
                      {"points", ps},
                      {"edges", edges},
                      {"physics", {{"scale_m_per_pixel", extent / 1024.f}}}};
        }
        result["simulation"] = {
            {"format", "arcade_articulated_annotor_v3"},
            {"reference_image_size",
             fromAnnotor() ? json::array({annotorSource.at("width"), annotorSource.at("height")})
                           : json::array({1024, 1024})},
            {"point_names", pointNames},
            {"bones", bs},
            {"joints", js},
            {"attachments", as},
            {"inverse_mass", inverseMass},
            {"radii", radius},
            {"root", rootIndex},
            {"trunk", trunkIndex},
            {"rest_axis", restAxis}};
        return result;
    }
    uint64_t skeletonFingerprint() const {
        uint64_t h = 1469598103934665603ULL;
        for (unsigned char c : skeleton().dump()) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        return h;
    }
    json state() const {
        json ps = json::array(), vs = json::array();
        for (auto p : position)
            ps.push_back({p.x, p.y});
        for (auto v : velocity)
            vs.push_back({v.x, v.y});
        return {{"morphology", morphSlug(kind)},
                {"positions", ps},
                {"velocities", vs},
                {"motors", motors},
                {"target", target},
                {"time", time},
                {"steps", steps},
                {"settled", settled},
                {"effort", effort},
                {"done", done},
                {"won", won},
                {"reason", reason}};
    }
    void restore(const json &j) {
        require(j.at("morphology") == morphSlug(kind) &&
                    j.at("positions").size() == position.size() &&
                    j.at("velocities").size() == velocity.size(),
                "Squelette de reprise incompatible");
        for (size_t i = 0; i < position.size(); ++i) {
            position[i] = {j.at("positions")[i][0], j.at("positions")[i][1]};
            velocity[i] = {j.at("velocities")[i][0], j.at("velocities")[i][1]};
        }
        motors = j.at("motors").get<decltype(motors)>();
        target = j.at("target");
        time = j.at("time");
        steps = j.at("steps");
        settled = j.at("settled");
        effort = j.at("effort");
        done = j.at("done");
        won = j.at("won");
        reason = j.at("reason");
        sync();
        for (float v : observe())
            require(std::isfinite(v), "Etat articulaire non fini");
        for (int m : motors)
            require(m >= -1 && m <= 1, "Couple moteur invalide");
        require(steps >= 0 && steps <= 450 && time == steps * stepSeconds &&
                    std::abs(target) >= 2.5f && std::abs(target) <= 5.5f &&
                    boneError() <= lengthTolerance && attachmentError() <= lengthTolerance &&
                    limitError() <= angleTolerance,
                "Etat articulaire invalide");
    }
};
using LocomotionWorld = ArticulatedWorld;
} // namespace arcade
