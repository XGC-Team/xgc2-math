// Fleet scan benchmark of xgc2_math::scene: what one fleet tick costs for N robots on one thread, measured the way a
// simulator does the work (scan, then the PointCloud2 float32 x y z records). Not a test; run it by hand:
//
//   bench_scene_lidar [--parts FILE] [--robots N] [--ticks T] [--mode penetrating|raycast]
//                     [--frame body_attached|world_aligned] [--path tagged|into|beams] [--moving K] [--seed S]
//
// Without --parts the scene is a synthetic stand-in for the native Swarm-Formation forest (60 pillars, 20 rings of 126
// thin capsules: 2580 parts). --parts reads one part per line, as written by
//
//   import json, sys
//   for o in json.load(open(sys.argv[1]))['obstacles']:
//       op = o['pose']['position']; oq = o['pose'].get('orientation', [0, 0, 0, 1])
//       for p in o['parts']:
//           g = p['geometry']; pp = p.get('pose', {}).get('position', [0, 0, 0])
//           pq = p.get('pose', {}).get('orientation', [0, 0, 0, 1]); v = g.get('vertices', [])
//           print(*[g['type'], *op, *oq, *pp, *pq, g.get('radius', 0), g.get('height', 0),
//                   *g.get('size', [0, 0, 0]), len(v), *[c for x in v for c in x]])
//
// (quaternions x y z w). Robots start on a grid over the scene and move along +x by 0.075 m per tick (1.5 m/s at
// 20 Hz). The sensor is a bridge_equivalent penetrating one (8 m, full sphere, buried samples kept) or a 360 x 32
// raycast over the same range. --path tagged scans with scanTagged() and packs the records afterwards; --path into
// writes them in place with scanInto() into a buffer reused across ticks. --moving K also times rebuilding the scene
// after its first K obstacles moved, from scratch and from the previous scene (a dynamic scene revision). The checksum
// covers every output byte, so two builds or paths that print the same checksum produced identical clouds point for
// point; the output format is that of the original world_lidar benchmark, which makes the two comparable.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "xgc2_math/scene.hpp"

namespace {

using xgc2_math::scene::LidarScene;
using xgc2_math::scene::Obstacle;
using xgc2_math::scene::SceneObstacleDescription;
using xgc2_math::scene::ScenePartDescription;
using xgc2_math::scene::SensorConfig;
using xgc2_math::scene::TaggedPoint;
using xgc2_math::scene::WorldLidar;
using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Process CPU time in ms: steadier than wall time on a busy host.
double cpuMs() {
    return 1e3 * static_cast<double>(std::clock()) / CLOCKS_PER_SEC;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

std::vector<SceneObstacleDescription> readParts(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot read " + path);
    }
    std::vector<SceneObstacleDescription> scene;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string type;
        double op[3], oq[4], pp[3], pq[4], radius, height, size[3];
        int vertices = 0;
        s >> type >> op[0] >> op[1] >> op[2] >> oq[0] >> oq[1] >> oq[2] >> oq[3] >> pp[0] >> pp[1] >> pp[2] >> pq[0] >>
            pq[1] >> pq[2] >> pq[3] >> radius >> height >> size[0] >> size[1] >> size[2] >> vertices;
        if (!s) {
            continue;
        }
        ScenePartDescription part;
        xgc2_math::geometry::Geometry g;
        g.type = xgc2_math::geometry::geometryTypeFromName(type);
        part.pose.position = Eigen::Vector3d(pp[0], pp[1], pp[2]);
        part.pose.orientation = Eigen::Quaterniond(pq[3], pq[0], pq[1], pq[2]);
        g.radius = radius;
        g.height = height;
        g.size = {size[0], size[1], size[2]};
        for (int k = 0; k < vertices; ++k) {
            Eigen::Vector3d v;
            s >> v.x() >> v.y() >> v.z();
            g.vertices.push_back({v.x(), v.y(), v.z()});
        }
        SceneObstacleDescription obstacle;
        part.geometry = xgc2_math::geometry::encodeGeometry(g);
        obstacle.pose.position = Eigen::Vector3d(op[0], op[1], op[2]);
        obstacle.pose.orientation = Eigen::Quaterniond(oq[3], oq[0], oq[1], oq[2]);
        obstacle.parts.push_back(part);
        scene.push_back(obstacle);
    }
    return scene;
}

// 60 pillars (r 0.15..0.4 m, 4 m tall) and 20 tilted rings of 126 capsules (r 0.05 m, about 1 m ring radius) over
// x [-16, 16], y [-8, 8].
std::vector<Obstacle> syntheticForest(unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> x(-16.0, 16.0), y(-8.0, 8.0), u(0.0, 1.0);
    std::vector<Obstacle> out;
    out.reserve(60 + 20 * 126); // pillars, then ring segments
    for (int i = 0; i < 60; ++i) {
        out.push_back(Obstacle::cylinder(Eigen::Vector3d(x(rng), y(rng), 1.0), 0.15 + 0.25 * u(rng), 4.0));
    }
    const double pi = 3.14159265358979323846;
    const int segments = 126;
    for (int r = 0; r < 20; ++r) {
        const Eigen::Vector3d center(x(rng), y(rng), 0.8 + 1.6 * u(rng));
        const Eigen::Quaterniond tilt =
            Eigen::Quaterniond(Eigen::AngleAxisd(2.0 * pi * u(rng), Eigen::Vector3d::UnitZ())) *
            Eigen::Quaterniond(Eigen::AngleAxisd(0.6 * u(rng), Eigen::Vector3d::UnitX()));
        for (int k = 0; k < segments; ++k) {
            const double a0 = 2.0 * pi * k / segments, a1 = 2.0 * pi * (k + 1) / segments;
            const Eigen::Vector3d p0 = center + tilt * Eigen::Vector3d(std::cos(a0), std::sin(a0), 0);
            const Eigen::Vector3d p1 = center + tilt * Eigen::Vector3d(std::cos(a1), std::sin(a1), 0);
            const Eigen::Quaterniond along = Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitZ(), p1 - p0);
            out.push_back(Obstacle::capsule(0.5 * (p0 + p1), 0.05, (p1 - p0).norm(), along));
        }
    }
    return out;
}

struct Fnv {
    std::uint64_t h = 1469598103934665603ull;
    void add(const void* data, std::size_t n) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < n; ++i) {
            h = (h ^ p[i]) * 1099511628211ull;
        }
    }
};

// The cloud records: float32 x y z per point.
void pack(const std::vector<TaggedPoint>& points, std::vector<std::uint8_t>* data) {
    data->resize(12 * points.size());
    std::uint8_t* out = data->data();
    for (const auto& p : points) {
        const float f[3] = {static_cast<float>(p.point.x()), static_cast<float>(p.point.y()),
                            static_cast<float>(p.point.z())};
        std::memcpy(out, f, sizeof f);
        out += sizeof f;
    }
}

int run(int argc, char** argv) {
    std::string parts, mode = "penetrating", path = "tagged", frame;
    int robots = 7, ticks = 40, moving = 0;
    unsigned seed = 7;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i], value = argv[i + 1];
        if (key == "--parts") {
            parts = value;
        } else if (key == "--robots") {
            robots = std::max(1, std::atoi(value.c_str()));
        } else if (key == "--ticks") {
            ticks = std::max(1, std::atoi(value.c_str()));
        } else if (key == "--mode") {
            mode = value;
        } else if (key == "--frame") {
            frame = value;
        } else if (key == "--moving") {
            moving = std::max(0, std::atoi(value.c_str()));
        } else if (key == "--path") {
            path = value;
        } else if (key == "--seed") {
            seed = static_cast<unsigned>(std::atoi(value.c_str()));
        } else {
            std::fprintf(stderr, "unknown option %s\n", key.c_str());
            return 2;
        }
    }
    const std::vector<Obstacle> obstacles =
        parts.empty() ? syntheticForest(seed) : xgc2_math::scene::toObstacles(readParts(parts));
    for (const bool keep : {true, false}) {
        std::vector<double> wall, cpu;
        std::size_t samples = 0;
        for (int k = 0; k < 5; ++k) {
            const auto start = Clock::now();
            const double cpu_start = cpuMs();
            const LidarScene scene(obstacles, 0.1, keep);
            cpu.push_back(cpuMs() - cpu_start);
            wall.push_back(msSince(start));
            samples = scene.sampleCount();
        }
        std::printf("scene build keep_buried=%d: %zu parts, %zu samples, median of 5: %.2f ms wall, %.2f ms cpu\n",
                    keep ? 1 : 0, obstacles.size(), samples, median(wall), median(cpu));
    }

    if (moving > 0) {
        for (const bool keep : {true, false}) {
            std::vector<Obstacle> moved = obstacles;
            auto previous = std::make_shared<const LidarScene>(moved, 0.1, keep);
            std::vector<double> full, incremental;
            for (int k = 0; k < 9; ++k) {
                for (int i = 0; i < std::min<int>(moving, static_cast<int>(moved.size())); ++i) {
                    moved[static_cast<std::size_t>(i)].position.x() += 0.05;
                }
                double start = cpuMs();
                const LidarScene scratch(moved, 0.1, keep);
                full.push_back(cpuMs() - start);
                start = cpuMs();
                auto rebuilt = std::make_shared<const LidarScene>(moved, 0.1, keep, *previous);
                incremental.push_back(cpuMs() - start);
                previous = rebuilt;
            }
            std::printf(
                "scene rebuild after moving %d obstacles, keep_buried=%d, cpu median of 9: %.2f ms from scratch, "
                "%.2f ms from the previous scene\n",
                moving, keep ? 1 : 0, median(full), median(incremental));
        }
    }

    SensorConfig config;
    // Keep the historical identity benchmark when --frame is absent.
    Eigen::Quaterniond attitude = Eigen::Quaterniond::Identity();
    if (!frame.empty()) {
        config.scan_frame = xgc2_math::scene::parseScanFrame(frame);
        attitude = Eigen::AngleAxisd(.53, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(-.31, Eigen::Vector3d::UnitY()) *
                   Eigen::AngleAxisd(.27, Eigen::Vector3d::UnitX());
    }
    config.range = 8.0;
    config.h_fov_deg = 360.0;
    config.v_fov_deg = frame.empty() ? 180.0 : 75.0;
    config.surface_spacing = 0.1;
    if (mode == "penetrating") {
        config.mode = SensorConfig::kPenetrating;
        config.penetrating_keep_buried = true;
    } else if (mode == "raycast") {
        config.mode = SensorConfig::kRaycast;
        config.h_res = 360;
        config.v_res = 32;
    } else {
        std::fprintf(stderr, "--mode must be penetrating or raycast\n");
        return 2;
    }
    if (path != "tagged" && path != "into" && path != "beams") {
        std::fprintf(stderr, "--path must be tagged, into or beams\n");
        return 2;
    }
    auto scene = std::make_shared<const LidarScene>(obstacles, config.surface_spacing, config.penetrating_keep_buried);
    std::vector<std::unique_ptr<WorldLidar>> fleet;
    std::vector<Eigen::Vector3d> start;
    const int side = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(robots))));
    for (int i = 0; i < robots; ++i) {
        fleet.push_back(std::make_unique<WorldLidar>(config));
        fleet.back()->setScene(scene);
        const int column = i % side, row = i / side;
        start.emplace_back(-16.0 + 30.0 * (column + 0.5) / side, -7.0 + 14.0 * (row + 0.5) / side, 0.5);
    }
    std::vector<std::vector<std::uint8_t>> clouds(static_cast<std::size_t>(robots));
    std::vector<xgc2_math::scene::BeamScan> beams(robots);
    std::vector<double> tick_ms, tick_cpu;
    double points = 0.0;
    Fnv checksum;
    for (int t = 0; t < ticks; ++t) {
        const auto tick_start = Clock::now();
        const double cpu_start = cpuMs();
        for (std::size_t i = 0; i < clouds.size(); ++i) {
            const Eigen::Vector3d p = start[i] + Eigen::Vector3d(0.075 * t, 0.0, 0.0);
            if (path == "beams") {
                fleet[i]->scanBeamsInto(p, attitude, {}, &beams[i], false, &clouds[i]);
            } else if (path == "into") {
                fleet[i]->scanInto(p, attitude, {}, false, &clouds[i]);
            } else {
                pack(fleet[i]->scanTagged(p, attitude, {}), &clouds[i]);
            }
        }
        tick_cpu.push_back(cpuMs() - cpu_start);
        tick_ms.push_back(msSince(tick_start));
        for (const auto& cloud : clouds) {
            checksum.add(cloud.data(), cloud.size());
            points += static_cast<double>(cloud.size()) / 12.0;
        }
    }
    std::vector<double> sorted = tick_ms;
    std::sort(sorted.begin(), sorted.end());
    const double mean = std::accumulate(tick_ms.begin(), tick_ms.end(), 0.0) / static_cast<double>(tick_ms.size());
    if (!frame.empty()) std::printf("%s ", frame.c_str());
    std::printf("%s via %s, %d robots, %d ticks: tick wall mean %.2f p50 %.2f p95 %.2f ms, cpu p50 %.2f ms "
                "(%.3f ms/scan), %.0f points/scan, checksum %016llx\n",
                mode.c_str(), path.c_str(), robots, ticks, mean, sorted[sorted.size() / 2],
                sorted[std::min(sorted.size() - 1, sorted.size() * 95 / 100)], median(tick_cpu),
                median(tick_cpu) / robots, points / (static_cast<double>(ticks) * robots),
                static_cast<unsigned long long>(checksum.h));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bench_scene_lidar: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "bench_scene_lidar: unknown error\n");
    }
    return 1;
}
