#include "blendshape.h"
#include "bvh.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

double vertexRms(const Eigen::MatrixXd& X, const std::vector<Eigen::Vector3d>& ref) {
  double s = 0.0;
  const int n = static_cast<int>(ref.size());
  for (int v = 0; v < n; ++v) s += (X.col(v) - ref[v]).squaredNorm();
  return std::sqrt(s / n);
}

double vertexRms(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B) {
  return (A - B).norm() / std::sqrt(static_cast<double>(A.cols()));
}

double triArea(const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& c) {
  return 0.5 * (b - a).cross(c - a).norm();
}

struct AreaStats {
  double min_ratio = 1e30;
  double max_ratio_all = 0.0;
  double max_ratio_reg = 0.0;
  int min_tri = -1;
  int max_tri_all = -1;
  int max_tri_reg = -1;
  int collapsed = 0;
};

AreaStats computeAreaStats(const TriMesh& neutral, const Eigen::MatrixXd& X,
                           double reg_area_thresh = 1e-4) {
  AreaStats st;
  for (size_t j = 0; j < neutral.F.size(); ++j) {
    const auto& f = neutral.F[j];
    double an = triArea(neutral.V[f.x()], neutral.V[f.y()], neutral.V[f.z()]);
    if (an <= 1e-12) continue;
    double ax = triArea(X.col(f.x()), X.col(f.y()), X.col(f.z()));
    double r = ax / an;
    if (r < st.min_ratio) {
      st.min_ratio = r;
      st.min_tri = static_cast<int>(j);
    }
    if (r > st.max_ratio_all) {
      st.max_ratio_all = r;
      st.max_tri_all = static_cast<int>(j);
    }
    if (an >= reg_area_thresh && r > st.max_ratio_reg) {
      st.max_ratio_reg = r;
      st.max_tri_reg = static_cast<int>(j);
    }
    if (r < 0.25) ++st.collapsed;
  }
  return st;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: %s <ict_dataset_dir> [out_dir]\n", argv[0]);
    return 1;
  }
  const std::string dir = argv[1];
  const std::string out = argc > 2 ? argv[2] : "out";
  fs::create_directories(out);

  // blendshapes: prefer named shapes/ dir (ARKit-style), fall back to identity*.obj
  const std::string shapes_dir = fs::exists(fs::path(dir) / "shapes") ? dir + "/shapes" : dir;
  std::vector<std::string> paths;
  for (auto& e : fs::directory_iterator(shapes_dir)) {
    if (e.path().extension() != ".obj") continue;
    if (shapes_dir == dir && e.path().string().find("identity") == std::string::npos) continue;
    paths.push_back(e.path().string());
  }
  std::sort(paths.begin(), paths.end());
  std::printf("found %zu blendshapes in %s\n", paths.size(), shapes_dir.c_str());

  TriMesh neutral = TriMesh::loadOBJ(dir + "/generic_neutral_mesh.obj");
  std::printf("neutral mesh: %zu verts, %zu tris\n", neutral.V.size(), neutral.F.size());

  std::vector<std::vector<Eigen::Vector3d>> targets;
  targets.reserve(paths.size());
  for (auto& p : paths) targets.push_back(TriMesh::loadOBJ(p).V);

  auto t0 = std::chrono::steady_clock::now();
  NLBlendshape model;
  model.init(neutral, targets);
  auto t1 = std::chrono::steady_clock::now();
  std::printf("init: %.1f ms | mouth ROI collision tris: %d\n",
              std::chrono::duration<double, std::milli>(t1 - t0).count(),
              model.numCollisionTris());

  const int M = model.numShapes();
  const int N = model.numVerts();

  // per-shape RMS displacement
  double max_rms = 0.0;
  int max_idx = 0;
  for (int i = 0; i < M; ++i) {
    double r = model.B().col(i).norm() / std::sqrt(static_cast<double>(N));
    if (r > max_rms) {
      max_rms = r;
      max_idx = i;
    }
  }
  std::printf("max per-shape vertex RMS: %.4f (%s)\n", max_rms,
              fs::path(paths[max_idx]).filename().c_str());

  auto index_of = [&](const std::string& name) {
    for (size_t i = 0; i < paths.size(); ++i)
      if (fs::path(paths[i]).stem() == name) return static_cast<int>(i);
    return 0;
  };
  const int i_jaw = index_of("jawOpen");
  const int i_smile = index_of("mouthSmile_L");
  const int i_blink = index_of("eyeBlink_L");
  const int i_puffL = index_of("cheekPuff_L");
  const int i_puffR = index_of("cheekPuff_R");

  // 1. Unit tests: NL(0) = neutral, NL(e_i) = example i for ALL M shapes
  {
    Eigen::VectorXd z = Eigen::VectorXd::Zero(M);
    Eigen::MatrixXd x0 = model.nonlinear(z);
    std::printf("NL(0) vs neutral RMS: %.8f\n", vertexRms(x0, neutral.V));

    double max_repro_rms = 0.0;
    int worst_shape = 0;
    for (int i = 0; i < M; ++i) {
      Eigen::VectorXd e = Eigen::VectorXd::Zero(M);
      e(i) = 1.0;
      double r = vertexRms(model.nonlinear(e), targets[i]);
      if (r > max_repro_rms) {
        max_repro_rms = r;
        worst_shape = i;
      }
    }
    std::printf("NL(e_i) all-%d shapes max RMS: %.8f (worst: %s)\n", M, max_repro_rms,
                fs::path(paths[worst_shape]).stem().c_str());
  }

  // 2. Translation invariance check: shift neutral + targets by T = (100, -50, 25)
  {
    const Eigen::Vector3d shift(100.0, -50.0, 25.0);
    TriMesh shifted_neutral = neutral;
    for (auto& v : shifted_neutral.V) v += shift;
    std::vector<std::vector<Eigen::Vector3d>> shifted_targets = targets;
    for (auto& tv : shifted_targets)
      for (auto& v : tv) v += shift;
    NLBlendshape shifted_model;
    shifted_model.init(shifted_neutral, shifted_targets);

    Eigen::VectorXd w = Eigen::VectorXd::Zero(M);
    w(i_jaw) = 0.6;
    w(i_smile) = 0.4;
    Eigen::MatrixXd xa = model.nonlinear(w).colwise() + shift;
    Eigen::MatrixXd xb = shifted_model.nonlinear(w);
    std::printf("translation invariance (jaw=0.6, smile=0.4) RMS: %.8f\n", vertexRms(xa, xb));
  }

  // 3. Single-shape sweep: linear vs non-linear over t in [0, 1] + OBJ dump
  auto saveMesh = [&](const std::string& p, const Eigen::MatrixXd& X) {
    std::vector<Eigen::Vector3d> V(X.cols());
    for (int v = 0; v < static_cast<int>(X.cols()); ++v) V[v] = X.col(v);
    TriMesh::saveOBJ(p, V, neutral.F);
  };
  for (int shape : {i_jaw, i_smile}) {
    for (int k = 0; k <= 10; ++k) {
      double t = k / 10.0;
      Eigen::VectorXd w = Eigen::VectorXd::Zero(M);
      w(shape) = t;
      Eigen::MatrixXd xl = model.linear(w), xn = model.nonlinear(w);
      if (k == 5)
        std::printf("shape %03d (%s) t=0.5: lin-vs-nl vertex RMS %.4f\n", shape,
                    fs::path(paths[shape]).stem().c_str(), vertexRms(xl, xn));
      char buf[160];
      std::snprintf(buf, sizeof buf, "%s/s%03d_t%.1f_lin.obj", out.c_str(), shape, t);
      saveMesh(buf, xl);
      std::snprintf(buf, sizeof buf, "%s/s%03d_t%.1f_nl.obj", out.c_str(), shape, t);
      saveMesh(buf, xn);
    }
  }

  // 4. jawOpen sweep: area ratios (NL vs linear reference) + mouth-corner max diff
  {
    std::vector<int> mouth_corner_verts;
    for (int v = 0; v < N; ++v) {
      const auto& p = neutral.V[v];
      if (std::abs(std::abs(p.x()) - 2.21) < 0.3 && std::abs(p.y() + 3.48) < 0.3 &&
          std::abs(p.z() - 10.12) < 0.3) {
        mouth_corner_verts.push_back(v);
      }
    }
    for (double t : {0.2, 0.4, 0.6, 0.8, 1.0}) {
      Eigen::VectorXd w = Eigen::VectorXd::Zero(M);
      w(i_jaw) = t;
      Eigen::MatrixXd xl = model.linear(w);
      Eigen::MatrixXd xn = model.nonlinear(w);
      AreaStats sl = computeAreaStats(neutral, xl);
      AreaStats sn = computeAreaStats(neutral, xn);
      double mc_max = 0.0;
      for (int v : mouth_corner_verts) mc_max = std::max(mc_max, (xn.col(v) - xl.col(v)).norm());
      std::printf(
          "jawOpen t=%.1f | NL min=%.3f (#%d) max_reg=%.2f (#%d) max_all=%.2f (#%d) coll=%d | "
          "LIN min=%.3f max_reg=%.2f max_all=%.2f | corner_max_diff=%.4f\n",
          t, sn.min_ratio, sn.min_tri, sn.max_ratio_reg, sn.max_tri_reg, sn.max_ratio_all,
          sn.max_tri_all, sn.collapsed, sl.min_ratio, sl.max_ratio_reg, sl.max_ratio_all, mc_max);
    }
  }

  // 5. All-57-shapes t=0.6 health check
  {
    double worst_nl_min = 1e30, worst_nl_max_reg = 0.0;
    double worst_lin_min = 1e30, worst_lin_max_reg = 0.0;
    int min_shape = 0, max_shape = 0;
    int total_collapsed = 0;
    for (int i = 0; i < M; ++i) {
      Eigen::VectorXd w = Eigen::VectorXd::Zero(M);
      w(i) = 0.6;
      AreaStats sn = computeAreaStats(neutral, model.nonlinear(w));
      AreaStats sl = computeAreaStats(neutral, model.linear(w));
      if (sn.min_ratio < worst_nl_min) {
        worst_nl_min = sn.min_ratio;
        min_shape = i;
      }
      if (sn.max_ratio_reg > worst_nl_max_reg) {
        worst_nl_max_reg = sn.max_ratio_reg;
        max_shape = i;
      }
      worst_lin_min = std::min(worst_lin_min, sl.min_ratio);
      worst_lin_max_reg = std::max(worst_lin_max_reg, sl.max_ratio_reg);
      total_collapsed += sn.collapsed;
    }
    std::printf(
        "all-%d shapes t=0.6: NL min=%.3f (%s) max_reg=%.2f (%s) collapsed=%d | LIN min=%.3f max_reg=%.2f\n",
        M, worst_nl_min, fs::path(paths[min_shape]).stem().c_str(), worst_nl_max_reg,
        fs::path(paths[max_shape]).stem().c_str(), total_collapsed, worst_lin_min, worst_lin_max_reg);
  }

  // 6. Multi-shape sum(w) > 1 checks (disjoint + overlapping + 4-shape stack)
  {
    Eigen::VectorXd w = Eigen::VectorXd::Zero(M);
    w(i_jaw) = 1.0;
    w(i_blink) = 1.0;
    Eigen::MatrixXd x_jb = model.nonlinear(w);
    // Disjoint verification: upper region (y > 1.0) vs eyeBlink_L, lower region (y < -1.5) vs jawOpen
    double up_err = 0.0, low_err = 0.0;
    int up_n = 0, low_n = 0;
    for (int v = 0; v < N; ++v) {
      if (neutral.V[v].y() > 1.0) {
        up_err += (x_jb.col(v) - targets[i_blink][v]).squaredNorm();
        ++up_n;
      } else if (neutral.V[v].y() < -1.5) {
        low_err += (x_jb.col(v) - targets[i_jaw][v]).squaredNorm();
        ++low_n;
      }
    }
    std::printf("disjoint jawOpen=1+eyeBlink_L=1 (sum=2): upper-vs-blink RMS %.4f, lower-vs-jaw RMS %.4f\n",
                std::sqrt(up_err / std::max(1, up_n)), std::sqrt(low_err / std::max(1, low_n)));

    w.setZero();
    w(i_jaw) = 0.5;
    w(i_smile) = 0.5;
    std::printf("jaw+smile .5/.5: lin-vs-nl RMS %.4f\n", vertexRms(model.linear(w), model.nonlinear(w)));
    w(i_jaw) = 1.0;
    w(i_smile) = 1.0;
    AreaStats s_js = computeAreaStats(neutral, model.nonlinear(w));
    std::printf("jaw+smile 1/1  : lin-vs-nl RMS %.4f | area min=%.3f max_reg=%.2f coll=%d\n",
                vertexRms(model.linear(w), model.nonlinear(w)), s_js.min_ratio, s_js.max_ratio_reg,
                s_js.collapsed);

    w(i_puffL) = 1.0;
    w(i_puffR) = 1.0;
    AreaStats s_4 = computeAreaStats(neutral, model.nonlinear(w));
    std::printf("4-shape stack (sum=4): area min=%.3f max_reg=%.2f coll=%d\n", s_4.min_ratio,
                s_4.max_ratio_reg, s_4.collapsed);
  }

  // 7. Pin reconstruction regression test (explicitly including vertex 0!)
  {
    Eigen::VectorXd ws = Eigen::VectorXd::Zero(M);
    ws(i_smile) = 0.6;
    Eigen::MatrixXd xref = model.nonlinear(ws);
    std::vector<std::pair<double, int>> d2;
    for (int v = 0; v < N; ++v)
      d2.emplace_back((xref.col(v) - neutral.V[v]).norm(), v);
    std::sort(d2.rbegin(), d2.rend());

    std::vector<int> pids;
    pids.push_back(0);  // ensure vertex 0 is not double-counted when pinned
    for (int k = 0; k < 7; ++k) pids.push_back(d2[k * 40].second);
    Eigen::MatrixXd bt(pids.size(), 3);
    for (size_t k = 0; k < pids.size(); ++k) {
      bt.row(static_cast<int>(k)) =
          (xref.col(pids[k]) + Eigen::Vector3d(0.1, -0.05, 0.08)).transpose();
    }
    auto meanPinErr = [&](const Eigen::MatrixXd& X) {
      double e = 0.0;
      for (size_t k = 0; k < pids.size(); ++k) {
        e += (X.col(pids[k]) - bt.row(static_cast<int>(k)).transpose()).squaredNorm();
      }
      return std::sqrt(e / pids.size());
    };
    model.setPins(pids, bt, 100.0);
    double err100 = meanPinErr(model.nonlinear(ws));
    model.setPinBeta(0.0);
    double err0 = meanPinErr(model.nonlinear(ws));
    model.setPinBeta(10000.0);
    double err10k = meanPinErr(model.nonlinear(ws));
    std::printf(
        "pinned reconstruction (incl. v0): mean pin error beta=0 -> %.5f | beta=100 -> %.5f | "
        "beta=10000 -> %.5f\n",
        err0, err100, err10k);
    model.setPinBeta(100.0);
    model.clearPins();
  }

  // 8. Step-1 box-constrained QP check
  {
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Eigen::VectorXd w_gt = Eigen::VectorXd::Zero(M);
    for (int i = 0; i < 6 && i < M; ++i) w_gt(i) = u(rng);
    Eigen::MatrixXd x_gt = model.linear(w_gt);
    std::vector<int> pins;
    for (int k = 0; k < 200; ++k) pins.push_back(static_cast<int>(rng() % N));
    Eigen::MatrixXd m(pins.size(), 3);
    for (size_t k = 0; k < pins.size(); ++k)
      m.row(static_cast<int>(k)) = (x_gt.col(pins[k]) - neutral.V[pins[k]]).transpose();
    Eigen::VectorXd w_hat = model.solveWeights(pins, m, Eigen::VectorXd::Zero(M));
    Eigen::MatrixXd xl_hat = model.linear(w_hat);
    double res2 = 0.0;
    for (size_t k = 0; k < pins.size(); ++k)
      res2 += (xl_hat.col(pins[k]) - neutral.V[pins[k]] - m.row(static_cast<int>(k)).transpose()).squaredNorm();

    // Check box constraints + single-shape recovery + QP optimality vs unconstrained+clamp
    const double alpha = 0.1, mu = 0.001;
    Eigen::MatrixXd Bbar(3 * pins.size(), M);
    Eigen::VectorXd mm(3 * pins.size());
    for (size_t k = 0; k < pins.size(); ++k) {
      Bbar.middleRows<3>(3 * k) = model.B().middleRows<3>(3 * pins[k]);
      mm.segment<3>(3 * k) = m.row(static_cast<int>(k)).transpose();
    }
    Eigen::VectorXd w_unc_clamp =
        ((Bbar.transpose() * Bbar + (alpha + mu) * Eigen::MatrixXd::Identity(M, M))
             .ldlt()
             .solve(Bbar.transpose() * mm))
            .cwiseMin(1.0)
            .cwiseMax(0.0);
    auto obj = [&](const Eigen::VectorXd& w) {
      return (Bbar * w - mm).squaredNorm() + (alpha + mu) * w.squaredNorm();
    };
    const bool in_box = (w_hat.array() >= 0.0).all() && (w_hat.array() <= 1.0).all();

    Eigen::VectorXd e = Eigen::VectorXd::Zero(M);
    e(i_jaw) = 0.5;
    Eigen::MatrixXd xs = model.linear(e);
    std::vector<std::pair<double, int>> disp;
    disp.reserve(N);
    for (int v = 0; v < N; ++v) disp.emplace_back((xs.col(v) - neutral.V[v]).norm(), v);
    std::sort(disp.rbegin(), disp.rend());
    Eigen::MatrixXd ms2(std::min<size_t>(disp.size(), 200), 3);
    std::vector<int> pins2;
    for (int k = 0; k < ms2.rows(); ++k) {
      int v = disp[k].second;
      pins2.push_back(v);
      ms2.row(k) = (xs.col(v) - neutral.V[v]).transpose();
    }
    Eigen::VectorXd ws = model.solveWeights(pins2, ms2, Eigen::VectorXd::Zero(M));
    std::printf(
        "DM: pin RMS residual %.4f | in_box=%s | obj_qp=%.4f <= obj_clamp=%.4f | "
        "jawOpen=0.5 recovery=%.3f\n",
        std::sqrt(res2 / pins.size()), in_box ? "yes" : "no", obj(w_hat), obj(w_unc_clamp), ws(i_jaw));
  }

  // 9. Timing benchmark (1 active shape and 8 active shapes)
  {
    Eigen::VectorXd w1 = Eigen::VectorXd::Zero(M);
    w1(i_jaw) = 0.6;
    auto a = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) model.nonlinear(w1);
    auto b = std::chrono::steady_clock::now();
    double ms1 = std::chrono::duration<double, std::milli>(b - a).count() / 20.0;

    Eigen::VectorXd w8 = Eigen::VectorXd::Zero(M);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int i = 0; i < 8 && i < M; ++i) w8(i) = u(rng);
    a = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) model.nonlinear(w8);
    b = std::chrono::steady_clock::now();
    double ms8 = std::chrono::duration<double, std::milli>(b - a).count() / 20.0;
    std::printf("nl solve timing: %.2f ms/frame (1 active), %.2f ms/frame (8 active)\n", ms1, ms8);
  }

  // 10. mouthPucker=0.5 preservation + Screenshot stress pose (sum(w) = 7.34) BVH collision test
  {
    const int i_pucker = index_of("mouthPucker");
    Eigen::VectorXd wp = Eigen::VectorXd::Zero(M);
    wp(i_pucker) = 0.5;
    model.setCollisionHandling(false);
    double rms_puck_off = vertexRms(model.linear(wp), model.nonlinear(wp));
    model.setCollisionHandling(true);
    Eigen::MatrixXd xp_on = model.nonlinear(wp);
    double rms_puck_on = vertexRms(model.linear(wp), xp_on);
    std::printf("mouthPucker t=0.5 lin-vs-nl RMS: col_off=%.4f col_on=%.4f (collided=%d verts)\n",
                rms_puck_off, rms_puck_on, model.lastCollidedVerts());

    Eigen::VectorXd w_stress = Eigen::VectorXd::Zero(M);
    const std::pair<const char*, double> stress_weights[] = {
        {"eyeSquint_L", 0.29},      {"eyeWide_L", 0.34},       {"jawLeft", 0.39},
        {"jawOpen", 0.88},          {"jawRight", 0.52},        {"mouthClose", 0.56},
        {"mouthDimple_L", 0.28},    {"mouthFrown_L", 0.28},    {"mouthFrown_R", 0.54},
        {"mouthFunnel", 0.56},      {"mouthLeft", 0.38},       {"mouthLowerDown_L", 0.87},
        {"mouthLowerDown_R", 0.46}, {"mouthPress_L", 0.99},
    };
    for (const auto& kv : stress_weights) w_stress(index_of(kv.first)) = kv.second;

    Eigen::MatrixXd x_lin = model.linear(w_stress);
    auto count_filtered_pairs = [&](const Eigen::MatrixXd& X) {
      TriBVH bvh;
      bvh.build(X, neutral.F, model.collisionTris());
      int hits = 0;
      bvh.querySelfPairs(0.0, [&](int ta, int tb) {
        const auto& fa = neutral.F[static_cast<size_t>(ta)];
        const auto& fb = neutral.F[static_cast<size_t>(tb)];
        if (!geom::triTriIntersect(X.col(fa.x()), X.col(fa.y()), X.col(fa.z()),
                                   X.col(fb.x()), X.col(fb.y()), X.col(fb.z()))) {
          return;
        }
        if (!geom::triTriIntersect(x_lin.col(fa.x()), x_lin.col(fa.y()), x_lin.col(fa.z()),
                                   x_lin.col(fb.x()), x_lin.col(fb.y()), x_lin.col(fb.z()))) {
          ++hits;
        }
      });
      return hits;
    };

    model.setCollisionHandling(false);
    auto a = std::chrono::steady_clock::now();
    Eigen::MatrixXd x_nocol = model.nonlinear(w_stress);
    auto b = std::chrono::steady_clock::now();
    double ms_nocol = std::chrono::duration<double, std::milli>(b - a).count();
    int pairs_before = count_filtered_pairs(x_nocol);
    AreaStats st_before = computeAreaStats(neutral, x_nocol);

    model.setCollisionHandling(true);
    a = std::chrono::steady_clock::now();
    Eigen::MatrixXd x_col = model.nonlinear(w_stress);
    b = std::chrono::steady_clock::now();
    double ms_col = std::chrono::duration<double, std::milli>(b - a).count();
    int pairs_after = count_filtered_pairs(x_col);
    AreaStats st_after = computeAreaStats(neutral, x_col);

    auto area11971 = [&](const Eigen::MatrixXd& X) {
      const auto& f = neutral.F[11971];
      return triArea(X.col(f.x()), X.col(f.y()), X.col(f.z()));
    };
    std::printf(
        "stress sum(w)=%.2f | NO-COL: %.2f ms, pairs=%d, area min=%.3f max_reg=%.2f max_all=%.2f coll=%d, "
        "|v6205-lin|=%.4f, a11971=%.4f\n",
        w_stress.sum(), ms_nocol, pairs_before, st_before.min_ratio, st_before.max_ratio_reg,
        st_before.max_ratio_all, st_before.collapsed, (x_nocol.col(6205) - x_lin.col(6205)).norm(),
        area11971(x_nocol));
    std::printf(
        "stress sum(w)=%.2f | BVH-COL: %.2f ms, init_pairs=%d, col_verts=%d, rem_pairs=%d, "
        "area min=%.3f max_reg=%.2f max_all=%.2f coll=%d, |v6205-lin|=%.4f, a11971=%.4f\n",
        w_stress.sum(), ms_col, model.lastCollidedPairs(), model.lastCollidedVerts(), pairs_after,
        st_after.min_ratio, st_after.max_ratio_reg, st_after.max_ratio_all, st_after.collapsed,
        (x_col.col(6205) - x_lin.col(6205)).norm(), area11971(x_col));

    for (double bc : {100.0, 1000.0, 10000.0}) {
      model.setCollisionHandling(true, 0.0, bc, false);
      Eigen::MatrixXd x_soft = model.nonlinear(w_stress);
      std::printf("stress soft beta_col=%7.1f | rem_pairs=%3d, |v6205-lin|=%.4f\n", bc,
                  count_filtered_pairs(x_soft), (x_soft.col(6205) - x_lin.col(6205)).norm());
    }

    // 11. Legacy 526-vertex lip linear blendshape soft constraint (GraphicsViewer iksolver.cpp v0)
    model.setCollisionHandling(false);
    model.setLinearBlend(true, 1000.0);
    {
      const double rms0_lb = vertexRms(model.nonlinear(Eigen::VectorXd::Zero(M)), neutral.V);
      double worst_lb = 0.0;
      for (int i = 0; i < M; ++i) {
        Eigen::VectorXd e = Eigen::VectorXd::Zero(M);
        e(i) = 1.0;
        worst_lb = std::max(worst_lb, vertexRms(model.nonlinear(e), targets[i]));
      }
      const double rms_puck_lb = vertexRms(model.linear(wp), model.nonlinear(wp));
      std::printf(
          "lip526 (lambda=1000): NL(0)=%.8f, max_NL(e_i)=%.8f, mouthPucker t=0.5 lin-vs-nl=%.4f\n",
          rms0_lb, worst_lb, rms_puck_lb);

      for (double lw : {0.1, 0.5, 1.0, 10.0}) {
        const double lambda = 1000.0 * lw;
        model.setLinearBlend(true, lambda);
        auto a_lb = std::chrono::steady_clock::now();
        Eigen::MatrixXd x_lb;
        for (int it = 0; it < 20; ++it) x_lb = model.nonlinear(w_stress);
        auto b_lb = std::chrono::steady_clock::now();
        const double ms_lb = std::chrono::duration<double, std::milli>(b_lb - a_lb).count() / 20.0;
        const int pairs_lb = count_filtered_pairs(x_lb);
        const AreaStats st_lb = computeAreaStats(neutral, x_lb);
        std::printf(
            "stress lip526 lw=%4.1f (lambda=%7.1f): %.2f ms, rem_pairs=%3d, "
            "area min=%.3f max_reg=%.2f max_all=%.2f coll=%d, |v6205-lin|=%.4f, a11971=%.4f\n",
            lw, lambda, ms_lb, pairs_lb, st_lb.min_ratio, st_lb.max_ratio_reg,
            st_lb.max_ratio_all, st_lb.collapsed, (x_lb.col(6205) - x_lin.col(6205)).norm(),
            area11971(x_lb));
        if (lw == 1.0) saveMesh(out + "/stress_734_nl_lip526_w1000.obj", x_lb);
      }
    }
    model.setLinearBlend(false, 1000.0);
    model.setCollisionHandling(true);

    saveMesh(out + "/stress_734_lin.obj", x_lin);
    saveMesh(out + "/stress_734_nl_nocol.obj", x_nocol);
    saveMesh(out + "/stress_734_nl_col.obj", x_col);
  }

  std::printf("done -> %s\n", out.c_str());
  return 0;
}
