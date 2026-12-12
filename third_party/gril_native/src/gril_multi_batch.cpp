/*
 * Multi-segment shared-extrinsic GRIL batch solver.
 * Copyright (C) 2026 whl-cal contributors.
 * GPL-2.0-only; see ../LICENSE.
 */

#include <Gril_Calib/BatchTrace.h>

#include <Eigen/Dense>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct NativeConfig {
  double data_accum_length = 300.0;
  double x_accumulate = 0.1;
  double y_accumulate = 0.1;
  double z_accumulate = 0.1;
  double svd_threshold = 0.01;
  double imu_sensor_height = 0.1;
  double trans_IL_x = 0.0;
  double trans_IL_y = 0.0;
  double trans_IL_z = 0.0;
  double bound_th = 0.1;
  bool set_boundary = false;
  bool verbose = false;
  double gyro_factor = 1.0;
  double acc_factor = 1.0;
  double ground_factor = 1.0;
  QD rotation_LI_seed = QD::Identity();
  bool rotation_LI_seed_provided = false;
  double max_xcorr_lag_s = -1.0;
  double max_time_lag_2_s = -1.0;
  int rot_init_max_iters = 50;
  bool use_imu_angular_in_acc_cost = false;
  bool skip_secondary_acc_norm = false;
  int tail_trim_states = 20;
  bool normalize_butterworth_gain = false;
  bool world_frame_gravity_in_acc_cost = false;
  bool ground_plane_imu_to_ground = false;
  double acc_bias_bound_m_s2 = 0.01;
};

double parse_double(const std::string &text, const std::string &key) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value))
    throw std::runtime_error("invalid value for " + key);
  return value;
}

int parse_int(const std::string &text, const std::string &key) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size())
    throw std::runtime_error("invalid integer for " + key);
  return value;
}

bool parse_bool(const std::string &text, const std::string &key) {
  if (text == "0" || text == "false")
    return false;
  if (text == "1" || text == "true")
    return true;
  throw std::runtime_error("invalid boolean for " + key);
}

NativeConfig read_config(const std::string &path) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("cannot open native config: " + path);

  std::map<std::string, std::string> values;
  std::string raw;
  int line_number = 0;
  while (std::getline(input, raw)) {
    line_number++;
    const std::size_t comment = raw.find('#');
    if (comment != std::string::npos)
      raw.erase(comment);
    std::istringstream line(raw);
    std::string key;
    std::string value;
    if (!(line >> key))
      continue;
    if (!(line >> value))
      throw std::runtime_error("missing config value at line " +
                               std::to_string(line_number));
    std::string extra;
    if (line >> extra)
      throw std::runtime_error("extra config field at line " +
                               std::to_string(line_number));
    if (!values.emplace(key, value).second)
      throw std::runtime_error("duplicate config key: " + key);
  }

  const auto take = [&](const char *key) {
    const auto it = values.find(key);
    if (it == values.end())
      throw std::runtime_error(std::string("missing config key: ") + key);
    const std::string value = it->second;
    values.erase(it);
    return value;
  };

  NativeConfig config;
  config.data_accum_length =
      parse_double(take("data_accum_length"), "data_accum_length");
  config.x_accumulate = parse_double(take("x_accumulate"), "x_accumulate");
  config.y_accumulate = parse_double(take("y_accumulate"), "y_accumulate");
  config.z_accumulate = parse_double(take("z_accumulate"), "z_accumulate");
  config.svd_threshold = parse_double(take("svd_threshold"), "svd_threshold");
  config.imu_sensor_height =
      parse_double(take("imu_sensor_height"), "imu_sensor_height");
  config.trans_IL_x = parse_double(take("trans_IL_x"), "trans_IL_x");
  config.trans_IL_y = parse_double(take("trans_IL_y"), "trans_IL_y");
  config.trans_IL_z = parse_double(take("trans_IL_z"), "trans_IL_z");
  config.bound_th = parse_double(take("bound_th"), "bound_th");
  config.set_boundary = parse_bool(take("set_boundary"), "set_boundary");
  config.verbose = parse_bool(take("verbose"), "verbose");
  config.gyro_factor = parse_double(take("gyro_factor"), "gyro_factor");
  config.acc_factor = parse_double(take("acc_factor"), "acc_factor");
  config.ground_factor = parse_double(take("ground_factor"), "ground_factor");
  if (values.count("rotation_LI_qx") || values.count("rotation_LI_qy") ||
      values.count("rotation_LI_qz") || values.count("rotation_LI_qw")) {
    const double x = parse_double(take("rotation_LI_qx"), "rotation_LI_qx");
    const double y = parse_double(take("rotation_LI_qy"), "rotation_LI_qy");
    const double z = parse_double(take("rotation_LI_qz"), "rotation_LI_qz");
    const double w = parse_double(take("rotation_LI_qw"), "rotation_LI_qw");
    config.rotation_LI_seed = QD(w, x, y, z);
    config.rotation_LI_seed_provided = true;
  }
  if (values.count("max_xcorr_lag_s"))
    config.max_xcorr_lag_s =
        parse_double(take("max_xcorr_lag_s"), "max_xcorr_lag_s");
  if (values.count("max_time_lag_2_s"))
    config.max_time_lag_2_s =
        parse_double(take("max_time_lag_2_s"), "max_time_lag_2_s");
  if (values.count("rot_init_max_iters"))
    config.rot_init_max_iters =
        parse_int(take("rot_init_max_iters"), "rot_init_max_iters");
  if (values.count("use_imu_angular_in_acc_cost"))
    config.use_imu_angular_in_acc_cost = parse_bool(
        take("use_imu_angular_in_acc_cost"), "use_imu_angular_in_acc_cost");
  if (values.count("skip_secondary_acc_norm"))
    config.skip_secondary_acc_norm =
        parse_bool(take("skip_secondary_acc_norm"), "skip_secondary_acc_norm");
  if (values.count("tail_trim_states"))
    config.tail_trim_states =
        parse_int(take("tail_trim_states"), "tail_trim_states");
  if (values.count("normalize_butterworth_gain"))
    config.normalize_butterworth_gain = parse_bool(
        take("normalize_butterworth_gain"), "normalize_butterworth_gain");
  if (values.count("world_frame_gravity_in_acc_cost"))
    config.world_frame_gravity_in_acc_cost =
        parse_bool(take("world_frame_gravity_in_acc_cost"),
                   "world_frame_gravity_in_acc_cost");
  if (values.count("ground_plane_imu_to_ground"))
    config.ground_plane_imu_to_ground = parse_bool(
        take("ground_plane_imu_to_ground"), "ground_plane_imu_to_ground");
  if (values.count("acc_bias_bound_m_s2")) {
    config.acc_bias_bound_m_s2 =
        parse_double(take("acc_bias_bound_m_s2"), "acc_bias_bound_m_s2");
    if (!(config.acc_bias_bound_m_s2 > 0.0))
      throw std::runtime_error("acc_bias_bound_m_s2 must be positive");
  }
  if (!values.empty())
    throw std::runtime_error("unknown config key: " + values.begin()->first);
  return config;
}

struct SequenceData {
  std::string trace_path;
  std::deque<CalibState> imu;
  std::deque<CalibState> lidar;
  std::deque<QD> ground_lidar;
  std::deque<QD> ground_imu;
  std::deque<double> distance;
  double timediff_imu_wrt_lidar = 0.0;
  double coarse_lag = 0.0;
  double time_lag_2 = 0.0;
  double gyro_bias[3] = {0.0, 0.0, 0.0};
  double acc_bias[3] = {0.0, 0.0, 0.0};
  std::vector<ceres::ResidualBlockId> ground_blocks;
  std::vector<ceres::ResidualBlockId> gyro_blocks;
  std::vector<ceres::ResidualBlockId> acc_blocks;
};

SequenceData prepare_sequence(const std::string &path,
                              const NativeConfig &config) {
  BatchTrace trace = read_batch_trace_file(path);
  std::string reason;
  if (!validate_batch_trace_for_calibration(trace, &reason))
    throw std::runtime_error(path + ": " + reason);

  Gril_Calib g;
  g.data_accum_length = config.data_accum_length;
  g.x_accumulate = config.x_accumulate;
  g.y_accumulate = config.y_accumulate;
  g.z_accumulate = config.z_accumulate;
  g.svd_threshold = config.svd_threshold;
  g.imu_sensor_height = config.imu_sensor_height;
  g.trans_IL_x = config.trans_IL_x;
  g.trans_IL_y = config.trans_IL_y;
  g.trans_IL_z = config.trans_IL_z;
  g.bound_th = config.bound_th;
  g.set_boundary = config.set_boundary;
  g.verbose = config.verbose;
  g.max_xcorr_lag_s = config.max_xcorr_lag_s;
  g.max_time_lag_2_s = config.max_time_lag_2_s;
  g.rot_init_max_iters = config.rot_init_max_iters;
  g.use_imu_angular_in_acc_cost = config.use_imu_angular_in_acc_cost;
  g.skip_secondary_acc_norm = config.skip_secondary_acc_norm;
  g.tail_trim_states = config.tail_trim_states;
  g.normalize_butterworth_gain = config.normalize_butterworth_gain;
  g.world_frame_gravity_in_acc_cost = config.world_frame_gravity_in_acc_cost;
  g.ground_plane_imu_to_ground = config.ground_plane_imu_to_ground;
  g.acc_bias_bound_m_s2 = config.acc_bias_bound_m_s2;

  std::deque<QD> lq;
  std::deque<QD> iq;
  std::deque<V3D> normals;
  std::deque<double> distance;
  for (const auto &c : trace.ground_constraints) {
    lq.push_back(c.lidar_wrt_ground);
    iq.push_back(c.imu_wrt_ground);
    normals.push_back(c.normal_lidar);
    distance.push_back(c.distance_lidar);
  }
  g.set_batch_inputs(trace.normalized_imu_states, trace.lidar_states, lq, iq,
                     normals, distance);
  g.downsample_interpolate_IMU(trace.move_start_time);
  g.IMU_time_compensate(0.0, true);
  std::deque<CalibState> imu1;
  std::deque<CalibState> lidar1;
  g.zero_phase_filt(g.get_IMU_state(), imu1);
  if (!g.skip_secondary_acc_norm)
    g.normalize_acc(imu1);
  g.zero_phase_filt(g.get_Lidar_state(), lidar1);
  g.set_IMU_state(imu1);
  g.set_Lidar_state(lidar1);
  g.cut_sequence_tail();
  g.xcorr_temporal_init(trace.orig_odom_freq * trace.cut_frame_num);

  SequenceData seq;
  seq.trace_path = path;
  seq.timediff_imu_wrt_lidar = trace.timediff_imu_wrt_lidar;
  seq.coarse_lag = g.get_lag_time_1();
  g.IMU_time_compensate(seq.coarse_lag, false);
  g.central_diff();
  std::deque<CalibState> imu2;
  std::deque<CalibState> lidar2;
  g.zero_phase_filt(g.get_IMU_state(), imu2);
  g.zero_phase_filt(g.get_Lidar_state(), lidar2);
  g.set_states_2nd_filter(imu2, lidar2);
  g.acc_interpolate();
  g.align_Group(g.get_IMU_state(),
                const_cast<std::deque<QD> &>(g.get_Lidar_wrt_ground()),
                const_cast<std::deque<QD> &>(g.get_IMU_wrt_ground()),
                normals,
                const_cast<std::deque<double> &>(
                    g.get_distance_Lidar_wrt_ground()));
  seq.imu = g.get_IMU_state();
  seq.lidar = g.get_Lidar_state();
  seq.ground_lidar = g.get_Lidar_wrt_ground();
  seq.ground_imu = g.get_IMU_wrt_ground();
  seq.distance = g.get_distance_Lidar_wrt_ground();
  if (seq.imu.empty() || seq.imu.size() != seq.lidar.size() ||
      seq.ground_lidar.size() != seq.lidar.size() ||
      seq.ground_imu.size() != seq.lidar.size() ||
      seq.distance.size() != seq.lidar.size())
    throw std::runtime_error("misaligned sequence state and ground counts in " +
                             path);
  return seq;
}

double evaluate_rms(ceres::Problem &problem,
                    const std::vector<ceres::ResidualBlockId> &blocks) {
  if (blocks.empty())
    return 0.0;
  ceres::Problem::EvaluateOptions options;
  options.apply_loss_function = false;
  options.residual_blocks = blocks;
  double cost = 0.0;
  if (!problem.Evaluate(options, &cost, nullptr, nullptr, nullptr))
    throw std::runtime_error("residual evaluation failed");
  return std::sqrt(2.0 * cost / (3.0 * static_cast<double>(blocks.size())));
}

struct FixedResult {
  M3D R_LI = M3D::Identity();
  V3D T_LI = V3D::Zero();
  double time_offset_s = 0.0;
};

FixedResult read_fixed_result(const std::string &path) {
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("cannot open fixed result: " + path);
  std::stringstream buf;
  buf << input.rdbuf();
  const std::string text = buf.str();

  FixedResult out;
  std::smatch match;
  const std::regex lag_re("Time Lag IMU to LiDAR[^=]*=\\s*([-+0-9.eE]+)");
  if (!std::regex_search(text, match, lag_re))
    throw std::runtime_error("missing Time Lag IMU to LiDAR in " + path);
  out.time_offset_s = std::stod(match[1].str());

  const std::string marker =
      "Homogeneous Transformation Matrix from LiDAR frmae L to IMU frame I:";
  const std::size_t pos = text.find(marker);
  if (pos == std::string::npos)
    throw std::runtime_error("missing Homogeneous Transformation Matrix in " +
                             path);
  std::istringstream stream(text.substr(pos + marker.size()));
  Eigen::Matrix4d H = Eigen::Matrix4d::Identity();
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      if (!(stream >> H(r, c)))
        throw std::runtime_error("malformed 4x4 matrix in " + path);
  out.R_LI = H.block<3, 3>(0, 0);
  out.T_LI = H.block<3, 1>(0, 3);
  return out;
}

void write_result(const std::string &path, const M3D &rotation,
                  const V3D &translation, double time_offset_s,
                  const V3D &gyro_bias, const V3D &acc_bias) {
  std::ofstream output(path);
  if (!output)
    throw std::runtime_error("cannot create result file: " + path);
  output << "LiDAR-IMU calibration result:\n";
  output.setf(std::ios::fixed);
  output << std::setprecision(6) << "Rotation LiDAR to IMU (degree)     = "
         << (RotMtoEuler(rotation) * 57.3).transpose() << "\n"
         << "Translation LiDAR to IMU (meter)   = " << translation.transpose()
         << "\n"
         << "Time Lag IMU to LiDAR (second)     = " << time_offset_s << "\n"
         << "Bias of Gyroscope  (rad/s)         = " << gyro_bias.transpose()
         << "\n"
         << "Bias of Accelerometer (meters/s^2) = " << acc_bias.transpose()
         << "\n\n";
  Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
  transform.block<3, 3>(0, 0) = rotation;
  transform.block<3, 1>(0, 3) = translation;
  output << "Homogeneous Transformation Matrix from LiDAR frmae L "
            "to IMU frame I:\n"
         << transform << "\n\n\n";
}

M3D skew_mat(const V3D &v) {
  M3D m;
  m << 0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0;
  return m;
}

void write_yaml_vec(std::ostream &out, const std::vector<double> &vals) {
  out << "[";
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (i > 0)
      out << ", ";
    out << vals[i];
  }
  out << "]";
}

void usage(const char *program) {
  std::cerr << "Usage: " << program
            << " --trace TRACE [--trace TRACE ...] --config CONFIG --output "
               "RESULT [--report REPORT.yaml] [--fixed-result RESULT.txt] "
               "[--share-time-offset 1|0]\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    std::vector<std::string> trace_paths;
    std::string config_path;
    std::string output_path;
    std::string report_path;
    std::string fixed_result_path;
    bool share_time_offset = true;

    for (int i = 1; i < argc; ++i) {
      const std::string arg(argv[i]);
      if (arg == "--trace" && i + 1 < argc) {
        trace_paths.emplace_back(argv[++i]);
      } else if (arg == "--config" && i + 1 < argc) {
        config_path = argv[++i];
      } else if (arg == "--output" && i + 1 < argc) {
        output_path = argv[++i];
      } else if (arg == "--report" && i + 1 < argc) {
        report_path = argv[++i];
      } else if (arg == "--fixed-result" && i + 1 < argc) {
        fixed_result_path = argv[++i];
      } else if (arg == "--share-time-offset" && i + 1 < argc) {
        share_time_offset = parse_bool(argv[++i], "--share-time-offset");
      } else {
        usage(argv[0]);
        return 2;
      }
    }
    if (trace_paths.empty() || config_path.empty() || output_path.empty()) {
      usage(argv[0]);
      return 2;
    }

    const NativeConfig config = read_config(config_path);
    GYRO_FACTOR_ = config.gyro_factor;
    ACC_FACTOR_ = config.acc_factor;
    GROUND_FACTOR_ = config.ground_factor;

    std::vector<SequenceData> seqs;
    seqs.reserve(trace_paths.size());
    for (const std::string &tp : trace_paths)
      seqs.push_back(prepare_sequence(tp, config));

    // When sharing total clock offset across segments, all traces must share
    // the same hard clock offset H (otherwise total lag differs by H_s).
    const double ref_hard_diff = seqs.front().timediff_imu_wrt_lidar;
    if (share_time_offset) {
      for (const auto &s : seqs) {
        if (std::abs(s.timediff_imu_wrt_lidar - ref_hard_diff) > 1e-6)
          throw std::runtime_error(
              "cannot share scalar time offset across mismatched "
              "timediff_imu_wrt_lidar segments");
      }
    }

    // 1. Rotation-only initialization across all segments
    double r_li[4] = {1.0, 0.0, 0.0, 0.0};
    if (config.rotation_LI_seed_provided) {
      const QD seed = config.rotation_LI_seed.normalized();
      r_li[0] = seed.w();
      r_li[1] = seed.x();
      r_li[2] = seed.y();
      r_li[3] = seed.z();
    }
    double rot_only_cost = 0.0;
    {
      ceres::Problem rotation;
      rotation.AddParameterBlock(r_li, 4,
                                 new ceres::QuaternionParameterization());
      for (const auto &s : seqs) {
        for (std::size_t i = 0; i < s.imu.size(); ++i) {
          rotation.AddResidualBlock(
              Angular_Vel_Cost_only_Rot::Create(s.imu[i].ang_vel,
                                                s.lidar[i].ang_vel),
              nullptr, r_li);
        }
      }
      ceres::Solver::Options opt;
      opt.max_num_iterations = std::max(1, config.rot_init_max_iters);
      ceres::Solver::Summary summary;
      ceres::Solve(opt, &rotation, &summary);
      if (!summary.IsSolutionUsable())
        throw std::runtime_error("rotation-only solve failed");
      rot_only_cost = summary.final_cost;
    }

    const QD q_il_init =
        QD(r_li[0], r_li[1], r_li[2], r_li[3]).normalized().conjugate();
    double r_il[4] = {q_il_init.w(), q_il_init.x(), q_il_init.y(),
                      q_il_init.z()};
    double trans[3] = {config.trans_IL_x, config.trans_IL_y, config.trans_IL_z};
    double shared_lag2 = 0.0;
    if (seqs.size() == 1) {
      shared_lag2 = 0.0;
    } else if (share_time_offset) {
      double mean_coarse = 0.0;
      for (const auto &s : seqs)
        mean_coarse += s.coarse_lag / static_cast<double>(seqs.size());
      shared_lag2 = ref_hard_diff + mean_coarse;
    }

    ceres::Problem problem;
    problem.AddParameterBlock(r_il, 4,
                              new ceres::QuaternionParameterization());
    problem.AddParameterBlock(trans, 3);
    auto *angular_loss = new ceres::ScaledLoss(new ceres::CauchyLoss(0.5), 0.5,
                                               ceres::TAKE_OWNERSHIP);
    auto *acc_loss = new ceres::ScaledLoss(new ceres::CauchyLoss(0.5), 0.2,
                                           ceres::TAKE_OWNERSHIP);
    auto *ground_loss = new ceres::ScaledLoss(new ceres::HuberLoss(0.5), 0.3,
                                              ceres::TAKE_OWNERSHIP);

    const bool multi_shared_clock = (seqs.size() > 1 && share_time_offset);
    for (auto &s : seqs) {
      s.time_lag_2 = 0.0;
      double *time_ptr =
          multi_shared_clock ? &shared_lag2 : &s.time_lag_2;
      for (std::size_t i = 0; i < s.imu.size(); ++i) {
        s.ground_blocks.push_back(problem.AddResidualBlock(
            Ground_Plane_Cost_IL::Create(s.ground_lidar[i], s.ground_imu[i],
                                         s.distance[i],
                                         config.imu_sensor_height,
                                         config.ground_plane_imu_to_ground),
            ground_loss, r_il, trans));

        // When multi_shared_clock is active, *time_ptr represents total lag
        // (H + tau1 + tau2); otherwise *time_ptr is tau2 matching gril_batch.
        const double delta =
            multi_shared_clock
                ? (s.lidar[i].timeStamp - s.imu[i].timeStamp -
                   s.timediff_imu_wrt_lidar - s.coarse_lag)
                : (s.lidar[i].timeStamp - s.imu[i].timeStamp);
        s.gyro_blocks.push_back(problem.AddResidualBlock(
            Angular_Vel_IL_Cost::Create(s.imu[i].ang_vel, s.imu[i].ang_acc,
                                        s.lidar[i].ang_vel, delta),
            angular_loss, r_il, s.gyro_bias, time_ptr));
        s.acc_blocks.push_back(problem.AddResidualBlock(
            Linear_acc_Rot_Cost_without_Gravity::Create(
                s.lidar[i], s.imu[i].linear_acc, s.ground_lidar[i],
                config.use_imu_angular_in_acc_cost, s.imu[i].ang_vel,
                s.imu[i].ang_acc, config.world_frame_gravity_in_acc_cost),
            acc_loss, r_il, s.acc_bias, trans));
      }
      for (int idx = 0; idx < 3; ++idx) {
        problem.SetParameterLowerBound(s.gyro_bias, idx, -0.01);
        problem.SetParameterUpperBound(s.gyro_bias, idx, 0.01);
        problem.SetParameterLowerBound(s.acc_bias, idx,
                                       -config.acc_bias_bound_m_s2);
        problem.SetParameterUpperBound(s.acc_bias, idx,
                                       config.acc_bias_bound_m_s2);
      }
      if (!multi_shared_clock && config.max_time_lag_2_s >= 0.0 &&
          fixed_result_path.empty()) {
        problem.SetParameterLowerBound(time_ptr, 0, -config.max_time_lag_2_s);
        problem.SetParameterUpperBound(time_ptr, 0, config.max_time_lag_2_s);
      }
    }
    if (multi_shared_clock && config.max_time_lag_2_s >= 0.0 &&
        fixed_result_path.empty()) {
      double min_coarse = seqs.front().coarse_lag;
      double max_coarse = seqs.front().coarse_lag;
      for (const auto &s : seqs) {
        min_coarse = std::min(min_coarse, s.coarse_lag);
        max_coarse = std::max(max_coarse, s.coarse_lag);
      }
      problem.SetParameterLowerBound(
          &shared_lag2, 0,
          ref_hard_diff + min_coarse - config.max_time_lag_2_s);
      problem.SetParameterUpperBound(
          &shared_lag2, 0,
          ref_hard_diff + max_coarse + config.max_time_lag_2_s);
    }

    if (config.set_boundary && fixed_result_path.empty()) {
      for (int idx = 0; idx < 3; ++idx) {
        problem.SetParameterLowerBound(trans, idx, trans[idx] - config.bound_th);
        problem.SetParameterUpperBound(trans, idx, trans[idx] + config.bound_th);
      }
    }

    if (!fixed_result_path.empty()) {
      const FixedResult fixed = read_fixed_result(fixed_result_path);
      const QD q_il_fixed(fixed.R_LI.transpose());
      r_il[0] = q_il_fixed.w();
      r_il[1] = q_il_fixed.x();
      r_il[2] = q_il_fixed.y();
      r_il[3] = q_il_fixed.z();
      const V3D t_il_fixed = -fixed.R_LI.transpose() * fixed.T_LI;
      trans[0] = t_il_fixed[0];
      trans[1] = t_il_fixed[1];
      trans[2] = t_il_fixed[2];
      problem.SetParameterBlockConstant(r_il);
      problem.SetParameterBlockConstant(trans);
      if (multi_shared_clock) {
        shared_lag2 = fixed.time_offset_s;
        problem.SetParameterBlockConstant(&shared_lag2);
      } else {
        for (auto &s : seqs) {
          s.time_lag_2 =
              fixed.time_offset_s - s.timediff_imu_wrt_lidar - s.coarse_lag;
          problem.SetParameterBlockConstant(&s.time_lag_2);
        }
      }
    }

    ceres::Solver::Options opt;
    opt.num_threads = 1;
    if (!fixed_result_path.empty()) {
      opt.linear_solver_type = ceres::DENSE_QR;
    } else {
      opt.use_explicit_schur_complement = true;
      opt.linear_solver_type = ceres::ITERATIVE_SCHUR;
      opt.preconditioner_type = ceres::SCHUR_JACOBI;
    }
    ceres::Solver::Summary summary;
    ceres::Solve(opt, &problem, &summary);
    if (!summary.IsSolutionUsable())
      throw std::runtime_error("multi-segment solve failed: " +
                               summary.BriefReport());

    const QD q_il_final =
        QD(r_il[0], r_il[1], r_il[2], r_il[3]).normalized();
    const M3D R_LI = q_il_final.toRotationMatrix().transpose();
    const V3D T_IL(trans[0], trans[1], trans[2]);
    const V3D T_LI = -R_LI * T_IL;
    const double total_time_offset_s =
        multi_shared_clock
            ? shared_lag2
            : (seqs.front().timediff_imu_wrt_lidar + seqs.front().coarse_lag +
               seqs.front().time_lag_2);

    // Report mean gyro bias & acc bias (in IMU frame) across segments in result
    V3D mean_bg = V3D::Zero();
    V3D mean_ba_imu = V3D::Zero();
    for (const auto &s : seqs) {
      mean_bg += V3D(s.gyro_bias[0], s.gyro_bias[1], s.gyro_bias[2]);
      mean_ba_imu += R_LI * V3D(s.acc_bias[0], s.acc_bias[1], s.acc_bias[2]);
    }
    mean_bg /= static_cast<double>(seqs.size());
    mean_ba_imu /= static_cast<double>(seqs.size());

    write_result(output_path, R_LI, T_LI, total_time_offset_s, mean_bg,
                 mean_ba_imu);

    if (!report_path.empty()) {
      // Compute combined translation regressor SVD & rotation Hessian
      std::size_t total_states = 0;
      for (const auto &s : seqs)
        total_states += s.imu.size();
      Eigen::MatrixXd A_trans(3 * total_states, 3);
      M3D H_rot = M3D::Zero();
      std::size_t row = 0;
      const M3D R_IL = R_LI.transpose();
      for (const auto &s : seqs) {
        for (std::size_t i = 0; i < s.imu.size(); ++i) {
          const V3D w_L = config.use_imu_angular_in_acc_cost
                              ? (R_IL * s.imu[i].ang_vel)
                              : s.lidar[i].ang_vel;
          const V3D a_L = config.use_imu_angular_in_acc_cost
                              ? (R_IL * s.imu[i].ang_acc)
                              : s.lidar[i].ang_acc;
          const M3D W = skew_mat(w_L);
          A_trans.block<3, 3>(static_cast<Eigen::Index>(3 * row), 0) =
              W * W + skew_mat(a_L);
          const M3D Jg = skew_mat(R_IL * s.imu[i].ang_vel);
          H_rot += Jg.transpose() * Jg;
          ++row;
        }
      }
      Eigen::JacobiSVD<Eigen::MatrixXd> svd3(A_trans);
      Eigen::JacobiSVD<Eigen::MatrixXd> svdxy(A_trans.leftCols(2));
      Eigen::SelfAdjointEigenSolver<M3D> eig_rot(H_rot);
      const V3D euler_deg = RotMtoEuler(R_LI) * 57.3;

      std::ofstream rep(report_path);
      if (!rep)
        throw std::runtime_error("cannot create report file: " + report_path);
      rep << std::setprecision(12);
      rep << "schema_version: 1\n"
          << "segment_count: " << seqs.size() << "\n"
          << "share_time_offset: " << (share_time_offset ? "true" : "false")
          << "\n"
          << "fixed_evaluation: "
          << (fixed_result_path.empty() ? "false" : "true") << "\n"
          << "cost_rotation_only: " << rot_only_cost << "\n"
          << "cost_initial: " << summary.initial_cost << "\n"
          << "cost_final: " << summary.final_cost << "\n"
          << "solver_usable: " << (summary.IsSolutionUsable() ? "true" : "false")
          << "\n"
          << "result:\n"
          << "  rotation_xyz_deg: ";
      write_yaml_vec(rep, {euler_deg[0], euler_deg[1], euler_deg[2]});
      rep << "\n  translation_LI_m: ";
      write_yaml_vec(rep, {T_LI[0], T_LI[1], T_LI[2]});
      rep << "\n  translation_IL_m: ";
      write_yaml_vec(rep, {T_IL[0], T_IL[1], T_IL[2]});
      rep << "\n  q_IL_wxyz: ";
      write_yaml_vec(
          rep, {q_il_final.w(), q_il_final.x(), q_il_final.y(), q_il_final.z()});
      rep << "\n  time_offset_s: " << total_time_offset_s << "\n"
          << "observability:\n"
          << "  total_states: " << total_states << "\n"
          << "  rotation_hessian_eigenvalues: ";
      write_yaml_vec(rep, {eig_rot.eigenvalues()[0], eig_rot.eigenvalues()[1],
                           eig_rot.eigenvalues()[2]});
      rep << "\n  translation_3d_singular_values: ";
      write_yaml_vec(rep, {svd3.singularValues()[0], svd3.singularValues()[1],
                           svd3.singularValues()[2]});
      rep << "\n  translation_xy_singular_values: ";
      write_yaml_vec(rep,
                     {svdxy.singularValues()[0], svdxy.singularValues()[1]});
      rep << "\nsegments:\n";
      const char *axes[3] = {"x", "y", "z"};
      for (std::size_t idx = 0; idx < seqs.size(); ++idx) {
        const auto &s = seqs[idx];
        const double seg_time_offset =
            multi_shared_clock
                ? shared_lag2
                : (s.timediff_imu_wrt_lidar + s.coarse_lag + s.time_lag_2);
        rep << "  - index: " << idx << "\n"
            << "    trace: \"" << s.trace_path << "\"\n"
            << "    states: " << s.imu.size() << "\n"
            << "    timediff_imu_wrt_lidar_s: " << s.timediff_imu_wrt_lidar
            << "\n"
            << "    coarse_lag_s: " << s.coarse_lag << "\n"
            << "    effective_time_offset_s: " << seg_time_offset << "\n"
            << "    weighted_ground_rms: "
            << evaluate_rms(problem, s.ground_blocks) << "\n"
            << "    weighted_gyro_rms: "
            << evaluate_rms(problem, s.gyro_blocks) << "\n"
            << "    weighted_acc_rms: "
            << evaluate_rms(problem, s.acc_blocks) << "\n"
            << "    gyro_bias_imu_rad_s: ";
        write_yaml_vec(rep,
                       {s.gyro_bias[0], s.gyro_bias[1], s.gyro_bias[2]});
        rep << "\n    acc_bias_lidar_m_s2: ";
        write_yaml_vec(rep, {s.acc_bias[0], s.acc_bias[1], s.acc_bias[2]});
        rep << "\n    acc_bias_saturated_axes: [";
        bool first_ax = true;
        for (int a = 0; a < 3; ++a) {
          if (std::abs(s.acc_bias[a]) >= 0.97 * config.acc_bias_bound_m_s2) {
            if (!first_ax)
              rep << ", ";
            rep << axes[a];
            first_ax = false;
          }
        }
        rep << "]\n    gyro_bias_saturated_axes: [";
        first_ax = true;
        for (int a = 0; a < 3; ++a) {
          if (std::abs(s.gyro_bias[a]) >= 0.97 * 0.01) {
            if (!first_ax)
              rep << ", ";
            rep << axes[a];
            first_ax = false;
          }
        }
        rep << "]\n";
      }
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "gril_native_multi_batch: " << error.what() << "\n";
    return 1;
  }
}
