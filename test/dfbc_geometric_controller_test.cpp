#include "xgc2_math/control/dfbc_geometric_controller.hpp"
#include "xgc2_math/geometry/kinematics.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace xgc2_math::control;
using Eigen::Vector2d;
using Eigen::Vector3d;

namespace {

void require(bool condition, const char* reason) {
    if (!condition) {
        throw std::runtime_error(reason);
    }
}

DfbcGeometricInput makeHoverInput() {
    DfbcGeometricInput input;
    input.current.position = Vector3d(0.0, 0.0, 1.0);
    input.current.velocity = Vector3d::Zero();
    input.current.attitude = Eigen::Quaterniond::Identity();
    input.current.body_rate = Vector3d::Zero();
    input.reference.position = Vector3d(0.0, 0.0, 1.0);
    input.reference.velocity = Vector3d::Zero();
    input.reference.acceleration = Vector3d::Zero();
    input.reference.jerk = Vector3d::Zero();
    input.reference.snap = Vector3d::Zero();
    input.reference.yaw = 0.0;
    input.reference.yaw_rate = 0.0;
    input.reference.yaw_accel = 0.0;
    input.dt = 0.01;
    return input;
}

void testZeroConfigLegacyParity() {
    DfbcGeometricConfig config;
    config.position_natural_frequency = Vector3d(2.0, 2.0, 2.2);
    config.position_damping_ratio = Vector3d(0.9, 0.9, 1.0);
    config.acceleration_correction_enabled = true;
    config.acceleration_correction_gain = Vector3d(0.35, 0.35, 0.0);
    config.acceleration_correction_limit = Vector3d(2.0, 2.0, 0.0);
    config.acceleration_correction_filter_tau = 0.0;

    DfbcGeometricController controller(config);
    DfbcGeometricInput input = makeHoverInput();
    input.reference.position = Vector3d(0.5, -0.25, 1.2);
    input.reference.velocity = Vector3d(0.3, -0.1, 0.05);
    input.reference.acceleration = Vector3d(0.4, -0.2, 0.1);
    input.has_measured_acceleration = true;
    input.measured_acceleration = Vector3d(0.1, -0.05, 0.0);

    const auto out = controller.compute(input);
    require(out.success, "legacy parity compute succeeded");
    require(out.velocity_integral.isZero(0.0), "zero integral config keeps integral strictly zero");
    const Vector3d expected_kp(4.0, 4.0, 4.84);
    const Vector3d expected_kv(3.6, 3.6, 4.4);
    const Vector3d expected_nom = input.reference.acceleration +
                                  expected_kp.cwiseProduct(input.reference.position - input.current.position) +
                                  expected_kv.cwiseProduct(input.reference.velocity - input.current.velocity);
    require(out.nominal_acceleration.isApprox(expected_nom, 1e-12), "nominal accel matches legacy formula");
    const Vector3d raw_err = expected_nom - input.measured_acceleration;
    const Vector3d expected_corr(std::max(-2.0, std::min(2.0, 0.35 * raw_err.x())),
                                 std::max(-2.0, std::min(2.0, 0.35 * raw_err.y())), 0.0);
    require(out.acceleration_correction.isApprox(expected_corr, 1e-12), "accel correction matches legacy");
    require(out.corrected_acceleration.isApprox(expected_nom + expected_corr, 1e-12),
            "corrected accel matches legacy when integral and saturation are disabled");
}

void testClosedLoopDragRejectionCase1() {
    // A1 Option A gains with Case 1 accel correction (velocity_integral outside raw_error).
    DfbcGeometricConfig config;
    config.position_natural_frequency = Vector3d(2.4, 2.4, 2.2);
    config.position_damping_ratio = Vector3d(0.9, 0.9, 1.0);
    config.acceleration_correction_enabled = true;
    config.acceleration_correction_gain = Vector3d(0.35, 0.35, 0.0);
    config.acceleration_correction_limit = Vector3d(2.0, 2.0, 0.0);
    config.acceleration_correction_filter_tau = 0.0;
    config.velocity_integral_gain = Vector3d(2.0, 2.0, 0.5);
    config.velocity_integral_limit = Vector3d(2.5, 2.5, 1.5);
    config.max_horizontal_acceleration = 6.0;
    config.max_vertical_acceleration = 4.5;

    DfbcGeometricController controller(config);
    const double dt = 0.01;
    const double drag_coeff = 0.45;
    const Vector3d v_cruise(1.5, -0.8, 0.0);
    const Vector3d constant_z_disturbance(0.0, 0.0, -0.35);

    Vector3d p(0.0, 0.0, 1.0);
    Vector3d v = Vector3d::Zero();
    Vector3d last_applied_accel = Vector3d::Zero();
    DfbcGeometricOutput last_out;

    for (int k = 0; k < 6000; ++k) {
        const double t = k * dt;
        DfbcGeometricInput input = makeHoverInput();
        input.current.position = p;
        input.current.velocity = v;
        input.reference.position = Vector3d(0.0, 0.0, 1.0) + v_cruise * t;
        input.reference.velocity = v_cruise;
        input.reference.acceleration = Vector3d::Zero();
        input.has_measured_acceleration = true;
        input.measured_acceleration = last_applied_accel;
        input.dt = dt;

        last_out = controller.compute(input);
        require(last_out.success, "closed-loop drag rejection compute succeeded");
        require(last_out.corrected_acceleration.head<2>().norm() <= config.max_horizontal_acceleration + 1e-12,
                "horizontal accel stayed within saturation limit");
        require(std::abs(last_out.corrected_acceleration.z()) <= config.max_vertical_acceleration + 1e-12,
                "vertical accel stayed within saturation limit");

        const Vector3d drag = -drag_coeff * v;
        const Vector3d applied = last_out.corrected_acceleration + drag + constant_z_disturbance;
        const auto next = xgc2_math::stepWorldAcceleration({p, v}, applied, dt);
        p = next.position;
        v = next.velocity;
        last_applied_accel = applied;
        if (k == 499) {
            const Vector3d ref_5s = Vector3d(0.0, 0.0, 1.0) + v_cruise * (500 * dt);
            require((p.head<2>() - ref_5s.head<2>()).norm() < 1.0e-2,
                    "XY drag rejection converges below 10 mm within 5 s after saturated step");
        }
    }

    const Vector3d expected_ref = Vector3d(0.0, 0.0, 1.0) + v_cruise * (6000 * dt);
    const double final_pos_err = (p - expected_ref).norm();
    const double final_vel_err = (v - v_cruise).norm();
    const Vector3d expected_integral = drag_coeff * v_cruise - constant_z_disturbance;

    require(final_pos_err < 1.0e-3, "cascaded velocity integral eliminates steady-state drag position error");
    require(final_vel_err < 1.0e-3, "cascaded velocity integral eliminates steady-state drag velocity error");
    require((last_out.velocity_integral - expected_integral).norm() < 5.0e-3,
            "velocity integral converges to exact steady-state disturbance compensation");
    require(last_out.acceleration_correction.norm() < 5.0e-3,
            "Case 1 leaves acceleration_correction near zero at steady state");
}

void testHorizontalSaturationDirectionalAntiWindup() {
    DfbcGeometricConfig config;
    config.position_natural_frequency = Vector3d(2.0, 2.0, 2.0);
    config.position_damping_ratio = Vector3d(1.0, 1.0, 1.0);
    config.velocity_integral_gain = Vector3d(2.0, 2.0, 0.0);
    config.velocity_integral_limit = Vector3d(2.5, 2.5, 0.0);
    config.max_horizontal_acceleration = 6.0;
    config.max_vertical_acceleration = 4.5;

    DfbcGeometricController controller(config);

    // 1. Already saturated purely along +X (accel_cmd.x = 12 > 6): outward X push is blocked on tick 0 (no 1-tick lag).
    DfbcGeometricInput sat = makeHoverInput();
    sat.reference.position.x() = 3.0;  // kp=4 => accel_cmd.x = 12
    sat.dt = 0.05;
    auto out = controller.compute(sat);
    require(out.success, "saturated horizontal compute succeeded");
    require(std::abs(out.corrected_acceleration.head<2>().norm() - 6.0) < 1e-12,
            "horizontal accel saturated to exact XY norm bound");
    require(std::abs(out.velocity_integral.x()) < 1e-12,
            "current-tick directional anti-windup blocks outward radial windup with zero 1-tick lag");
    require(std::abs(out.velocity_integral.y()) < 1e-12, "zero Y error keeps Y integral zero");

    // 2. While saturated predominantly along +X (via +X feedforward accel), a perpendicular +Y error
    // MUST still integrate tangentially while radial outward windup remains zero.
    DfbcGeometricInput tang = makeHoverInput();
    tang.reference.acceleration.x() = 12.0;  // drives a_prov predominantly along +X
    tang.reference.position.y() = 0.5;       // pure +Y error => du = (0, 0.1), non-collinear with a_prov
    tang.reference.velocity.y() = 0.5;
    tang.dt = 0.05;
    out = controller.compute(tang);
    require(out.success, "tangential saturated compute succeeded");
    require(out.corrected_acceleration.head<2>().norm() <= 6.0 + 1e-12, "XY norm remains bounded");
    require(out.velocity_integral.y() > 0.05, "tangential steering continues integrating during saturation");
    const Vector2d dir = out.nominal_acceleration.head<2>().normalized();
    require(std::abs(dir.dot(out.velocity_integral.head<2>())) < 1e-12,
            "projected integral step is strictly tangential with zero outward radial windup");

    // 3. Build unsaturated +X integral, then saturate along +X while error reverses (-X) => must unwind immediately!
    controller.reset();
    DfbcGeometricInput build = makeHoverInput();
    build.reference.position.x() = 0.5;  // accel_cmd.x = 2.0 < 6.0
    build.dt = 0.1;
    for (int i = 0; i < 5; ++i) {
        out = controller.compute(build);
        require(out.success, "build unsaturated integral");
    }
    const double built_ix = out.velocity_integral.x();
    require(built_ix > 0.4, "positive X integral accumulated");

    // Saturate via large feedforward accel.x = +8 while velocity_error.x = -2 (inward unwinding!).
    DfbcGeometricInput unwind = makeHoverInput();
    unwind.reference.acceleration.x() = 8.0;
    unwind.reference.velocity.x() = -2.0;  // accel_cmd.x = 8 + 4*(-2) = 0? Use accel=14 so a_prov.x >= 6!
    unwind.reference.acceleration.x() = 16.0;  // accel_cmd.x = 16 - 8 = 8 >= 6, while e_v + lam*e_p = -2 < 0!
    unwind.dt = 0.05;
    out = controller.compute(unwind);
    require(out.success, "inward unwinding compute succeeded");
    require(out.velocity_integral.x() < built_ix - 0.05,
            "inward unwinding reduces integral immediately even while total accel is saturated");

    // 4. Crossing from strictly inside to outside the circle stops on the boundary without overshoot.
    controller.reset();
    DfbcGeometricInput cross = makeHoverInput();
    cross.reference.acceleration.x() = 5.9;  // strictly inside 6.0 by 0.1
    cross.reference.velocity.x() = 0.5;      // du_x = 2.0 * 0.5 * 0.2 = +0.2 > 0.1, accel_cmd = 5.9 + 2 = 7.9?
    // Choose accel_cmd.x = 5.9 with e_v = 0.5 => a_ff = 5.9 - 4*0.5 = 3.9, so accel_cmd.x = 5.9, du_x = +0.2.
    cross.reference.acceleration.x() = 3.9;
    cross.dt = 0.2;
    out = controller.compute(cross);
    require(out.success, "boundary crossing compute succeeded");
    require(std::abs(out.velocity_integral.x() - 0.1) < 1e-12,
            "inside-to-outside crossing clamps integral step directly to circle boundary");
    require(std::abs(out.corrected_acceleration.x() - 6.0) < 1e-12, "corrected accel lands on 6.0");

    // 5. Single horizontal axis enabled (ki_x > 0, ki_y = 0) must not leak into disabled Y axis.
    DfbcGeometricConfig single_xy = config;
    single_xy.velocity_integral_gain = Vector3d(2.0, 0.0, 0.0);
    single_xy.velocity_integral_limit = Vector3d(2.5, 0.0, 0.0);
    controller.configure(single_xy);
    DfbcGeometricInput diag = makeHoverInput();
    diag.reference.position = Vector3d(1.5, 1.5, 1.0);  // accel_cmd = (6, 6), norm = 8.485 > 6
    diag.dt = 0.05;
    out = controller.compute(diag);
    require(out.success, "single-axis saturated compute succeeded");
    require(std::abs(out.velocity_integral.x()) < 1e-12, "single-axis outward X blocked");
    require(out.velocity_integral.y() == 0.0, "disabled Y axis remains strictly zero");

    // 6. Per-axis clamped integral + diagonal XY saturation corner case:
    //    Drive velocity_integral to (-2.5, 0), then hold a_prov = (4.5, 4.5) (norm = 6.36 > 6.0)
    //    with positive Y error for 3 s (300 ticks at 10 ms). Uniform tangential headroom scaling
    //    must prevent the X clamp at -2.5 from turning projected (-dx, +dy) into pure outward (0, +dy)!
    controller.configure(config);
    DfbcGeometricInput drive_neg_x = makeHoverInput();
    drive_neg_x.reference.position.x() = -0.5;  // accel_cmd.x = -2.0, so a_prov.x = -4.5 stays inside 6.0
    drive_neg_x.dt = 0.2;
    for (int i = 0; i < 20; ++i) {
        out = controller.compute(drive_neg_x);
        require(out.success, "drive integral to -lim_x");
    }
    require(std::abs(out.velocity_integral.x() + 2.5) < 1e-12 && std::abs(out.velocity_integral.y()) < 1e-12,
            "integral pinned at (-2.5, 0)");

    // With u_i = (-2.5, 0), choose accel_cmd = (7.0, 4.5) so a_prov = (4.5, 4.5) (norm 6.364 > 6.0),
    // with e_p = (0, 0.25) -> du_raw = (0, +0.005) at dt = 0.01 (and a_ff = (7.0, 3.5)).
    DfbcGeometricInput corner = makeHoverInput();
    corner.reference.position.y() = 0.25;
    corner.reference.acceleration = Vector3d(7.0, 3.5, 0.0);
    corner.dt = 0.01;
    for (int i = 0; i < 300; ++i) {
        out = controller.compute(corner);
        require(out.success, "corner anti-windup step succeeded");
    }
    require(std::abs(out.velocity_integral.x() + 2.5) < 1e-12, "X integral stays pinned at -2.5");
    require(std::abs(out.velocity_integral.y()) < 1e-12,
            "clamped-axis headroom scaling prevents residual outward Y windup over 3 s");

    // Partial headroom near -2.5 (e.g. u_i = (-2.495, 0)) must scale both tangential components
    // identically, preserving exact orthogonality to dir = (1, 1)/sqrt(2) without residual outward drift.
    controller.configure(config);
    DfbcGeometricInput near_neg_x = makeHoverInput();
    near_neg_x.reference.position.x() = -0.5;  // du_x = -0.1 per 0.1 s step, a_prov stays inside 6.0
    near_neg_x.dt = 0.1;
    for (int i = 0; i < 24; ++i) {  // 24 * (-0.1) = -2.40
        out = controller.compute(near_neg_x);
        require(out.success, "drive near -lim_x");
    }
    near_neg_x.reference.position.x() = -0.475;  // du_x = 2 * (-0.475) * 0.1 = -0.095 -> u_x = -2.495
    out = controller.compute(near_neg_x);
    require(std::abs(out.velocity_integral.x() + 2.495) < 1e-12, "seeded u_x = -2.495");
    DfbcGeometricInput partial = makeHoverInput();
    partial.reference.position.y() = 1.0;  // du_raw = (0, +0.02) at dt=0.01 -> proj (-0.01, +0.01) -> scaled (-0.005, +0.005)
    partial.reference.acceleration = Vector3d(6.995, 0.5, 0.0);  // accel_cmd=(6.995, 4.5), a_prov=(4.5, 4.5)
    partial.dt = 0.01;
    out = controller.compute(partial);
    require(out.success, "partial headroom step succeeded");
    require(std::abs(out.velocity_integral.x() + 2.5) < 1e-12, "X reaches -2.5 exactly");
    require(std::abs(out.velocity_integral.y() - 0.005) < 1e-12,
            "Y scaled by exact same factor as X, preserving dir.dot(du) == 0");
}

void testVerticalSaturationAndLimitAntiWindup() {
    DfbcGeometricConfig config;
    config.position_natural_frequency = Vector3d(2.0, 2.0, 2.0);
    config.position_damping_ratio = Vector3d(1.0, 1.0, 1.0);
    config.velocity_integral_gain = Vector3d(0.0, 0.0, 1.0);
    config.velocity_integral_limit = Vector3d(0.0, 0.0, 1.5);
    config.max_vertical_acceleration = 4.5;

    DfbcGeometricController controller(config);

    // Positive vertical saturation (+4.5): blocks positive Z windup.
    DfbcGeometricInput up = makeHoverInput();
    up.reference.position.z() = 3.0;  // e_z = 2 => accel_cmd.z = 8 > 4.5
    up.dt = 0.1;
    auto out = controller.compute(up);
    require(out.success, "positive Z saturation succeeded");
    require(std::abs(out.corrected_acceleration.z() - 4.5) < 1e-12, "positive Z saturated to +4.5");
    require(std::abs(out.velocity_integral.z()) < 1e-12, "positive Z anti-windup blocks upward growth");

    // Negative vertical saturation (-4.5): blocks negative Z windup AND keeps thrust strictly positive.
    DfbcGeometricInput down = makeHoverInput();
    down.reference.position.z() = -3.0;  // e_z = -4 => accel_cmd.z = -16 < -4.5
    down.dt = 0.1;
    out = controller.compute(down);
    require(out.success, "negative Z saturation succeeded with positive thrust");
    require(std::abs(out.corrected_acceleration.z() + 4.5) < 1e-12, "negative Z saturated to -4.5");
    require(out.specific_thrust > config.gravity - 4.5 - 1e-9, "thrust stays safely positive under -max_z");
    require(std::abs(out.velocity_integral.z()) < 1e-12, "negative Z anti-windup blocks downward growth");

    // Per-axis integral limit [-1.5, +1.5] and dt cap at 0.2 s.
    DfbcGeometricInput lim_in = makeHoverInput();
    lim_in.reference.position.z() = 1.25;  // e_z = 0.25 => kp*e = 1.0 < 4.5, lam*e = 0.25
    lim_in.dt = 10.0;                      // must cap at 0.2 s => du = 1.0 * 0.25 * 0.2 = 0.05
    out = controller.compute(lim_in);
    require(out.success, "dt cap step succeeded");
    require(std::abs(out.velocity_integral.z() - 0.05) < 1e-12, "integral dt capped at 0.2 s");

    for (int i = 0; i < 60; ++i) {
        out = controller.compute(lim_in);
        require(out.success, "clamp loop succeeded");
    }
    require(std::abs(out.velocity_integral.z() - 1.5) < 1e-12, "velocity integral clamped at +limit");

    // NaN / non-positive dt skips integration cleanly without corrupting state.
    lim_in.dt = std::numeric_limits<double>::quiet_NaN();
    out = controller.compute(lim_in);
    require(out.success, "NaN dt still computes cleanly");
    require(std::abs(out.velocity_integral.z() - 1.5) < 1e-12, "NaN dt preserves integral");
    lim_in.dt = -0.05;
    out = controller.compute(lim_in);
    require(out.success && std::abs(out.velocity_integral.z() - 1.5) < 1e-12, "negative dt preserves integral");
}

void testImuDropoutRetainsIntegralAndResetsAccelLpf() {
    DfbcGeometricConfig config;
    config.position_natural_frequency = Vector3d(2.0, 2.0, 2.0);
    config.position_damping_ratio = Vector3d(1.0, 1.0, 1.0);
    config.acceleration_correction_enabled = true;
    config.acceleration_correction_gain = Vector3d(0.5, 0.5, 0.0);
    config.acceleration_correction_limit = Vector3d(2.0, 2.0, 0.0);
    config.acceleration_correction_filter_tau = 0.05;  // alpha(0.01) = 1/6
    config.velocity_integral_gain = Vector3d(2.0, 2.0, 0.0);
    config.velocity_integral_limit = Vector3d(2.5, 2.5, 0.0);

    DfbcGeometricController controller(config);
    DfbcGeometricInput input = makeHoverInput();
    input.reference.position.x() = 0.5;  // accel_cmd.x = 2.0
    input.has_measured_acceleration = true;
    input.measured_acceleration = Vector3d::Zero();
    input.dt = 0.01;

    DfbcGeometricOutput out;
    for (int i = 0; i < 10; ++i) {
        out = controller.compute(input);
        require(out.success && out.acceleration_correction_active, "nominal accel correction active");
    }
    const double pre_dropout_integral = out.velocity_integral.x();
    const double pre_dropout_lpf = out.acceleration_error.x();
    require(pre_dropout_integral > 0.05, "integral built up before IMU dropout");
    require(pre_dropout_lpf > 1.0, "accel LPF built up before IMU dropout");

    // IMU drops out: acceleration correction omitted, velocity_integral RETAINED and continues integrating!
    input.has_measured_acceleration = false;
    out = controller.compute(input);
    require(out.success, "compute succeeds during IMU dropout");
    require(!out.acceleration_correction_active, "accel correction inactive during IMU dropout");
    require(out.acceleration_correction.isZero(0.0), "accel correction omitted during IMU dropout");
    require(out.velocity_integral.x() > pre_dropout_integral, "velocity integral retained and updated during dropout");

    // IMU reacquires with raw_error = 2.0: LPF MUST start fresh from zero => e_a_lpf = alpha * 2.0 = 1/3,
    // NOT continuing from pre_dropout_lpf > 1.0!
    input.has_measured_acceleration = true;
    input.measured_acceleration = Vector3d::Zero();
    out = controller.compute(input);
    require(out.success && out.acceleration_correction_active, "accel correction active on reacquisition");
    const double expected_fresh_lpf = (0.01 / (0.05 + 0.01)) * 2.0;
    require(std::abs(out.acceleration_error.x() - expected_fresh_lpf) < 1e-12,
            "accel LPF restarted cleanly from zero on IMU reacquisition");
}

void testFailedComputeDoesNotCommitStateAndResetClearsAll() {
    DfbcGeometricConfig config;
    config.position_natural_frequency = Vector3d(2.0, 2.0, 2.0);
    config.position_damping_ratio = Vector3d(1.0, 1.0, 1.0);
    config.acceleration_correction_enabled = true;
    config.acceleration_correction_gain = Vector3d(0.5, 0.5, 0.0);
    config.acceleration_correction_limit = Vector3d(2.0, 2.0, 0.0);
    config.acceleration_correction_filter_tau = 0.05;
    config.velocity_integral_gain = Vector3d(2.0, 2.0, 1.0);
    config.velocity_integral_limit = Vector3d(2.5, 2.5, 1.5);
    // Keep max_vertical_acceleration = 0 so a huge negative Z command triggers thrust_norm < min_specific_thrust!
    config.max_vertical_acceleration = 0.0;

    DfbcGeometricController controller(config);
    DfbcGeometricInput good = makeHoverInput();
    good.reference.position.x() = 0.5;
    good.has_measured_acceleration = true;
    good.measured_acceleration = Vector3d::Zero();
    good.dt = 0.05;
    const auto before = controller.compute(good);
    require(before.success && before.velocity_integral.x() > 0.01, "seeded valid integral state");

    // Trigger thrust_norm < min_specific_thrust failure while both candidate_integral.z() (-0.1)
    // and next_filtered_acceleration_error (dropout reset to 0) differ from the committed state.
    DfbcGeometricInput fail = makeHoverInput();
    fail.reference.velocity.z() = -1.0;  // du_z = 1.0 * (-1.0) * 0.1 = -0.1, kv*e_v = -4.0
    fail.reference.acceleration =
        Vector3d(-before.velocity_integral.x(), 0.0, -config.gravity + 4.1);
    fail.has_measured_acceleration = false;
    fail.dt = 0.1;
    const auto failed = controller.compute(fail);
    require(!failed.success, "zero-thrust command fails cleanly");
    require(failed.velocity_integral.isApprox(before.velocity_integral, 1e-12),
            "failed compute reports unchanged velocity integral");

    // Verify neither velocity_integral_ nor filtered_acceleration_error_ was mutated by the failed call!
    DfbcGeometricInput probe = makeHoverInput();
    probe.dt = 0.0;  // zero dt so neither integral nor LPF changes on probe
    probe.has_measured_acceleration = true;
    probe.measured_acceleration = Vector3d::Zero();
    const auto after_fail = controller.compute(probe);
    require(after_fail.success, "probe after failed compute succeeded");
    require(after_fail.velocity_integral.isApprox(before.velocity_integral, 1e-12),
            "failed compute did not commit velocity_integral");
    require(after_fail.acceleration_error.isApprox(before.acceleration_error, 1e-12),
            "failed compute did not commit acceleration LPF");

    // reset() clears both integral and acceleration LPF.
    controller.reset();
    const auto after_reset = controller.compute(probe);
    require(after_reset.success, "probe after reset succeeded");
    require(after_reset.velocity_integral.isZero(0.0), "reset zeroes velocity_integral");
    require(after_reset.acceleration_error.isZero(0.0), "reset zeroes acceleration LPF");
}

}  // namespace

int main() {
    testZeroConfigLegacyParity();
    testClosedLoopDragRejectionCase1();
    testHorizontalSaturationDirectionalAntiWindup();
    testVerticalSaturationAndLimitAntiWindup();
    testImuDropoutRetainsIntegralAndResetsAccelLpf();
    testFailedComputeDoesNotCommitStateAndResetClearsAll();
    std::cout << "DFBC geometric controller Option A tests passed\n";
    return 0;
}
