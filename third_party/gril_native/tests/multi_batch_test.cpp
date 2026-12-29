/*
 * Multi-segment GRIL batch solver equivalence and synthetic recovery tests.
 * Copyright (C) 2026 whl-cal contributors.
 * GPL-2.0-only; see ../LICENSE.
 */

#include <Gril_Calib/BatchTrace.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

BatchTrace build_synthetic_trace(double t0, int n_lidar, double wz_amp,
                                 double freq_hz, const M3D &R_LI,
                                 const V3D &T_LI, double tau_s,
                                 const V3D &acc_bias_imu) {
  BatchTrace trace;
  trace.orig_odom_freq = 10;
  trace.cut_frame_num = 3;
  trace.timediff_imu_wrt_lidar = 0.0;
  trace.move_start_time = t0 + 3.5;

  const M3D R_IL = R_LI.transpose();
  const V3D T_IL = -R_IL * T_LI;
  const V3D g_world(0.0, 0.0, 9.81);
  const double dt_imu = 0.01;
  const int n_imu = static_cast<int>((n_lidar / 30.0 + 2.0) / dt_imu);

  auto pose_at = [&](double t) {
    const double u = std::max(0.0, t - (t0 + 2.0));
    const double psi =
        (wz_amp / (2.0 * M_PI * freq_hz)) * (1.0 - std::cos(2.0 * M_PI * freq_hz * u));
    const double wz = wz_amp * std::sin(2.0 * M_PI * freq_hz * u);
    const double speed = 3.0 + 0.8 * std::sin(1.2 * u);
    // Circular-like planar acceleration consistent with v(t)
    const M3D R_wl = Eigen::AngleAxisd(psi, V3D::UnitZ()).toRotationMatrix();
    const V3D v_w = R_wl * V3D(speed, 0.0, 0.0);
    const V3D a_w = R_wl * V3D(0.8 * 1.2 * std::cos(1.2 * u), speed * wz, 0.0);
    const V3D w_l(0.0, 0.0, wz);
    const double alpha_z =
        wz_amp * 2.0 * M_PI * freq_hz * std::cos(2.0 * M_PI * freq_hz * u);
    const V3D alpha_l(0.0, 0.0, alpha_z);
    return std::tuple<M3D, V3D, V3D, V3D, V3D>{R_wl, v_w, a_w, w_l, alpha_l};
  };

  for (int k = 0; k < n_imu; ++k) {
    const double t_imu = t0 + k * dt_imu;
    const double t_phys = t_imu + tau_s;
    M3D R_wl;
    V3D v_w, a_w, w_l, alpha_l;
    std::tie(R_wl, v_w, a_w, w_l, alpha_l) = pose_at(t_phys);
    const V3D w_imu = R_LI * w_l;
    const V3D lever_l =
        w_l.cross(w_l.cross(T_IL)) + alpha_l.cross(T_IL);
    // a_I = R_LI * (R_wl^T * (a_w + g_world) + lever_l) + acc_bias_imu
    const V3D a_l_spec = R_wl.transpose() * (a_w + g_world) + lever_l;
    const V3D a_imu = R_LI * a_l_spec + acc_bias_imu;
    CalibState imu;
    imu.timeStamp = t_imu;
    imu.ang_vel = w_imu;
    imu.linear_acc = a_imu;
    trace.normalized_imu_states.push_back(imu);
  }

  for (int k = 0; k < n_lidar; ++k) {
    const double t_lid = t0 + 0.5 + k / 30.0;
    M3D R_wl;
    V3D v_w, a_w, w_l, alpha_l;
    std::tie(R_wl, v_w, a_w, w_l, alpha_l) = pose_at(t_lid);
    CalibState lid;
    lid.timeStamp = t_lid;
    lid.rot_end = R_wl;
    lid.pos_end = V3D(0.0, 0.0, 0.0);
    lid.ang_vel = w_l;
    lid.linear_vel = v_w;
    trace.lidar_states.push_back(lid);

    GroundConstraint gc;
    gc.lidar_wrt_ground = QD::Identity();
    gc.imu_wrt_ground = QD(R_LI.transpose());
    gc.normal_lidar = V3D::UnitZ();
    gc.distance_lidar = 1.0;
    trace.ground_constraints.push_back(gc);
  }
  return trace;
}

void write_conf(const std::string &path) {
  std::ofstream out(path);
  out << "data_accum_length 300\n"
      << "x_accumulate 0.001\n"
      << "y_accumulate 0.001\n"
      << "z_accumulate 0.99\n"
      << "svd_threshold 0.01\n"
      << "imu_sensor_height 0.5\n"
      << "trans_IL_x 0.0\n"
      << "trans_IL_y 0.0\n"
      << "trans_IL_z 0.0\n"
      << "bound_th 0.5\n"
      << "set_boundary false\n"
      << "verbose false\n"
      << "gyro_factor 13.0\n"
      << "acc_factor 1.0\n"
      << "ground_factor 5.0\n"
      << "normalize_butterworth_gain true\n"
      << "world_frame_gravity_in_acc_cost true\n"
      << "ground_plane_imu_to_ground true\n"
      << "use_imu_angular_in_acc_cost true\n"
      << "skip_secondary_acc_norm true\n";
}

Eigen::Matrix4d read_matrix(const std::string &path) {
  std::ifstream in(path);
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string text = buf.str();
  const std::string marker =
      "Homogeneous Transformation Matrix from LiDAR frmae L to IMU frame I:";
  const std::size_t pos = text.find(marker);
  require(pos != std::string::npos, "missing matrix in " + path);
  std::istringstream stream(text.substr(pos + marker.size()));
  Eigen::Matrix4d H = Eigen::Matrix4d::Identity();
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      require(static_cast<bool>(stream >> H(r, c)), "bad matrix in " + path);
  return H;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "usage: gril_native_multi_batch_test BATCH_EXEC MULTI_EXEC\n";
    return 2;
  }
  const std::string batch_exec = argv[1];
  const std::string multi_exec = argv[2];
  char dir_tpl[] = "/tmp/gril_multi_batch_test_XXXXXX";
  char *tmp_cstr = mkdtemp(dir_tpl);
  require(tmp_cstr != nullptr, "mkdtemp failed");
  const std::string tmp(tmp_cstr);

  const M3D R_LI_gt =
      Eigen::AngleAxisd(0.5 * M_PI, V3D::UnitZ()).toRotationMatrix();
  const V3D T_LI_gt(0.05, 1.15, 0.50);
  const double tau_gt = -0.025;

  const BatchTrace seg1 = build_synthetic_trace(
      100.0, 900, 0.45, 0.35, R_LI_gt, T_LI_gt, tau_gt, V3D(0.002, -0.001, 0.0));
  const BatchTrace seg2 = build_synthetic_trace(
      500.0, 900, -0.45, 0.35, R_LI_gt, T_LI_gt, tau_gt, V3D(-0.003, 0.002, 0.0));
  const std::string t1 = tmp + "/seg1.txt";
  const std::string t2 = tmp + "/seg2.txt";
  const std::string conf = tmp + "/native.conf";
  const std::string res_single_batch = tmp + "/res_single_batch.txt";
  const std::string res_single_multi = tmp + "/res_single_multi.txt";
  const std::string res_joint = tmp + "/res_joint.txt";
  const std::string report_joint = tmp + "/report_joint.yaml";

  write_batch_trace_file(t1, seg1);
  write_batch_trace_file(t2, seg2);
  write_conf(conf);

  require(std::system((batch_exec + " --trace " + t1 + " --config " + conf +
                       " --output " + res_single_batch)
                          .c_str()) == 0,
          "gril_native_batch failed");
  require(std::system((multi_exec + " --trace " + t1 + " --config " + conf +
                       " --output " + res_single_multi)
                          .c_str()) == 0,
          "gril_native_multi_batch single failed");

  const Eigen::Matrix4d H_batch = read_matrix(res_single_batch);
  const Eigen::Matrix4d H_multi = read_matrix(res_single_multi);
  require((H_batch - H_multi).cwiseAbs().maxCoeff() < 1e-4,
          "single-segment multi_batch must match gril_native_batch");

  require(std::system((multi_exec + " --trace " + t1 + " --trace " + t2 +
                       " --config " + conf + " --output " + res_joint +
                       " --report " + report_joint)
                          .c_str()) == 0,
          "gril_native_multi_batch joint failed");
  const Eigen::Matrix4d H_joint = read_matrix(res_joint);
  const double trans_err = (H_joint.block<3, 1>(0, 3) - T_LI_gt).norm();
  const double rot_err_rad =
      Eigen::AngleAxisd(H_joint.block<3, 3>(0, 0).transpose() * R_LI_gt).angle();
  require(trans_err < 0.08, "joint synthetic translation error too large: " +
                                std::to_string(trans_err));
  require(rot_err_rad < 0.01, "joint synthetic rotation error too large: " +
                                  std::to_string(rot_err_rad));
  {
    std::ifstream rep_in(report_joint);
    require(static_cast<bool>(rep_in), "missing joint YAML report");
  }
  for (const std::string &p : {t1, t2, conf, res_single_batch, res_single_multi,
                               res_joint, report_joint}) {
    std::remove(p.c_str());
  }
  rmdir(tmp.c_str());
  return 0;
}
