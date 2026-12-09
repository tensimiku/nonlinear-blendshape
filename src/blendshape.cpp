#include "blendshape.h"
#include "bvh.h"

#include <Eigen/Dense>
#include <Eigen/SparseCore>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using Triplet = Eigen::Triplet<double>;

Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(),
       v.z(), 0.0, -v.x(),
       -v.y(), v.x(), 0.0;
  return m;
}

// Identify the mouth boundary loop (largest interior boundary loop) and expand k rings
// to collect lip/mouth-corner triangles for fast BVH self-collision detection.
std::vector<int> findLipCollisionTris(const TriMesh& mesh, const std::vector<char>& valid,
                                      const std::vector<std::vector<int>>& adj, int rings = 12) {
  const size_t N = mesh.V.size();
  const size_t F_count = mesh.F.size();

  std::vector<std::pair<int, int>> edges;
  edges.reserve(F_count * 3);
  for (size_t j = 0; j < F_count; ++j) {
    if (!valid[j]) continue;
    const auto& f = mesh.F[j];
    const int vs[3] = {f.x(), f.y(), f.z()};
    for (int e = 0; e < 3; ++e) {
      int a = vs[e], b = vs[(e + 1) % 3];
      if (a > b) std::swap(a, b);
      edges.emplace_back(a, b);
    }
  }
  std::sort(edges.begin(), edges.end());

  std::vector<std::vector<int>> b_adj(N);
  std::vector<int> b_verts;
  for (size_t i = 0; i < edges.size(); ++i) {
    const bool dup_prev = (i > 0 && edges[i] == edges[i - 1]);
    const bool dup_next = (i + 1 < edges.size() && edges[i] == edges[i + 1]);
    if (!dup_prev && !dup_next) {
      const int a = edges[i].first, b = edges[i].second;
      b_adj[static_cast<size_t>(a)].push_back(b);
      b_adj[static_cast<size_t>(b)].push_back(a);
      b_verts.push_back(a);
      b_verts.push_back(b);
    }
  }

  std::vector<char> vis(N, 0);
  std::vector<std::vector<int>> loops;
  std::vector<int> q;
  for (int v : b_verts) {
    if (vis[static_cast<size_t>(v)]) continue;
    std::vector<int> loop;
    vis[static_cast<size_t>(v)] = 1;
    q.push_back(v);
    while (!q.empty()) {
      int u = q.back();
      q.pop_back();
      loop.push_back(u);
      for (int nb : b_adj[static_cast<size_t>(u)]) {
        if (!vis[static_cast<size_t>(nb)]) {
          vis[static_cast<size_t>(nb)] = 1;
          q.push_back(nb);
        }
      }
    }
    loops.push_back(std::move(loop));
  }

  std::vector<int> result;
  if (loops.size() >= 2) {
    // Largest loop is the outer perimeter; largest remaining interior loop is the mouth opening
    size_t outer_idx = 0;
    for (size_t i = 1; i < loops.size(); ++i) {
      if (loops[i].size() > loops[outer_idx].size()) outer_idx = i;
    }
    size_t mouth_idx = (outer_idx == 0) ? 1 : 0;
    for (size_t i = 0; i < loops.size(); ++i) {
      if (i == outer_idx) continue;
      if (loops[i].size() > loops[mouth_idx].size()) mouth_idx = i;
    }

    std::vector<char> in_ring(N, 0);
    std::vector<int> frontier = loops[mouth_idx];
    for (int v : frontier) in_ring[static_cast<size_t>(v)] = 1;
    for (int r = 0; r < rings; ++r) {
      std::vector<int> next_frontier;
      for (int u : frontier) {
        for (int nb : adj[static_cast<size_t>(u)]) {
          if (!in_ring[static_cast<size_t>(nb)]) {
            in_ring[static_cast<size_t>(nb)] = 1;
            next_frontier.push_back(nb);
          }
        }
      }
      frontier = std::move(next_frontier);
      if (frontier.empty()) break;
    }

    for (size_t j = 0; j < F_count; ++j) {
      if (!valid[j]) continue;
      const auto& f = mesh.F[j];
      if (in_ring[static_cast<size_t>(f.x())] && in_ring[static_cast<size_t>(f.y())] &&
          in_ring[static_cast<size_t>(f.z())]) {
        result.push_back(static_cast<int>(j));
      }
    }
  }

  if (result.empty()) {
    for (size_t j = 0; j < F_count; ++j) {
      if (valid[j]) result.push_back(static_cast<int>(j));
    }
  }
  return result;
}
}  // namespace

void NLBlendshape::polar(const Eigen::Matrix3d& A, Eigen::Matrix3d& R, Eigen::Matrix3d& S) {
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(A, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d U = svd.matrixU();
  const Eigen::Matrix3d& V = svd.matrixV();
  Eigen::Vector3d sv = svd.singularValues();
  if ((U * V.transpose()).determinant() < 0.0) {
    U.col(2) = -U.col(2);
    sv(2) = -sv(2);
  }
  R = U * V.transpose();
  S = V * sv.asDiagonal() * V.transpose();
}

Eigen::Vector3d NLBlendshape::logRotVec(const Eigen::Matrix3d& R) {
  Eigen::AngleAxisd aa(R);
  double theta = aa.angle();
  if (theta < 1e-12) return Eigen::Vector3d::Zero();
  return aa.axis() * theta;
}

Eigen::Matrix3d NLBlendshape::expRotVec(const Eigen::Vector3d& omega) {
  double theta2 = omega.squaredNorm();
  if (theta2 < 1e-12) {
    double c1 = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0;
    double c2 = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0;
    Eigen::Matrix3d K = skew(omega);
    return Eigen::Matrix3d::Identity() + c1 * K + c2 * (K * K);
  }
  double theta = std::sqrt(theta2);
  double s_half = std::sin(0.5 * theta);
  double c1 = std::sin(theta) / theta;
  double c2 = 2.0 * s_half * s_half / theta2;
  Eigen::Matrix3d K = skew(omega);
  return Eigen::Matrix3d::Identity() + c1 * K + c2 * (K * K);
}

void NLBlendshape::init(const TriMesh& neutral,
                        const std::vector<std::vector<Eigen::Vector3d>>& targets) {
  neutral_ = neutral;
  N_ = static_cast<int>(neutral_.V.size()); // vertex num
  M_ = static_cast<int>(targets.size()); // blendshape num
  if (N_ == 0) throw std::runtime_error("empty neutral mesh");
  if (M_ == 0) throw std::runtime_error("no blendshape targets");

  x0_.resize(3 * N_);
  for (int v = 0; v < N_; ++v) x0_.segment<3>(3 * v) = neutral_.V[v];

  B_.resize(3 * N_, M_);
  for (int i = 0; i < M_; ++i) {
    if (static_cast<int>(targets[i].size()) != N_)
      throw std::runtime_error("topology mismatch on target " + std::to_string(i));
    for (int v = 0; v < N_; ++v) {
      B_.block<3, 1>(3 * v, i) = targets[i][v] - neutral_.V[v];
    }
  }

  // Per-triangle Sumner & Popovic (2004) 4-point deformation gradient + 2D Schur-complement basis
  const size_t F_count = neutral_.F.size();
  tris_.assign(F_count, PerTriangle{});
  valid_.assign(F_count, 1);
  n_valid_ = 0;

  std::vector<double> valid_areas;
  valid_areas.reserve(F_count);

  for (size_t j = 0; j < F_count; ++j) {
    const auto& f = neutral_.F[j];
    const Eigen::Vector3d& v0 = neutral_.V[f.x()];
    const Eigen::Vector3d& v1 = neutral_.V[f.y()];
    const Eigen::Vector3d& v2 = neutral_.V[f.z()];

    Eigen::Vector3d e1 = v1 - v0;
    Eigen::Vector3d e2 = v2 - v0;
    Eigen::Vector3d c = e1.cross(e2);
    double len = c.norm();
    if (len <= 1e-12 || e1.norm() <= 1e-12) {
      valid_[j] = 0;
      continue;
    }

    PerTriangle& tri = tris_[j];
    tri.area = 0.5 * len;
    valid_areas.push_back(tri.area);
    ++n_valid_;

    // 4th vertex perpendicular to triangle, scaled by 1 / sqrt(|(v1-v0) x (v2-v0)|) (SP04 Eq. 1)
    Eigen::Vector3d e3 = c / std::sqrt(len);
    Eigen::Matrix3d V;
    V.col(0) = e1;
    V.col(1) = e2;
    V.col(2) = e3;
    Eigen::Matrix3d Vinv = V.inverse(); // inverse of neutral

    // Deformation gradient row weights for the 3 real vertices
    Eigen::Vector3d r1 = Vinv.row(0).transpose();
    Eigen::Vector3d r2 = Vinv.row(1).transpose();
    Eigen::Vector3d g0 = -(r1 + r2);
    Eigen::Vector3d g1 = r1;
    Eigen::Vector3d g2 = r2;

    // Orthonormal 2D frame spanning the neutral triangle plane (orthogonal to r3)
    Eigen::Vector3d u1 = e1.normalized();
    Eigen::Vector3d n_hat = c / len;
    Eigen::Vector3d u2 = n_hat.cross(u1);
    tri.basis.col(0) = u1;
    tri.basis.col(1) = u2;

    tri.grad2d.col(0) = tri.basis.transpose() * g0;
    tri.grad2d.col(1) = tri.basis.transpose() * g1;
    tri.grad2d.col(2) = tri.basis.transpose() * g2;

    tri.rotVec.resize(M_);
    tri.dS.resize(M_);
    for (int i = 0; i < M_; ++i) { // calc deformation gradient T(w)
      const Eigen::Vector3d& t0 = targets[i][f.x()];
      const Eigen::Vector3d& t1 = targets[i][f.y()];
      const Eigen::Vector3d& t2 = targets[i][f.z()];
      Eigen::Vector3d te1 = t1 - t0;
      Eigen::Vector3d te2 = t2 - t0;
      Eigen::Vector3d tc = te1.cross(te2);
      double tlen = tc.norm();
      Eigen::Vector3d te3 =
          (tlen > 1e-12) ? Eigen::Vector3d(tc / std::sqrt(tlen)) : Eigen::Vector3d::Zero();

      Eigen::Matrix3d Vt;
      Vt.col(0) = te1;
      Vt.col(1) = te2;
      Vt.col(2) = te3;
      Eigen::Matrix3d A = Vt * Vinv; // T for neutral -> blendshape

      Eigen::Matrix3d R, S; // decompose to T(w) = R(w)S(w)
      polar(A, R, S);
      tri.rotVec[i] = logRotVec(R);
      tri.dS[i] = S - Eigen::Matrix3d::Identity();
    }
  }

  if (n_valid_ == 0) throw std::runtime_error("no valid triangles in neutral mesh");
  if (n_valid_ != static_cast<int>(F_count)) {
    std::printf("excluded %zu zero-area triangles\n", F_count - static_cast<size_t>(n_valid_));
  }

  // Area weighting: omega_j = area_j / median_area (unless NLBS_AREA_WEIGHT=0|off)
  const char* aw_env = std::getenv("NLBS_AREA_WEIGHT");
  const bool use_area_weight = !(aw_env && (std::string(aw_env) == "0" || std::string(aw_env) == "off"));
  double median_area = 1.0;
  if (use_area_weight && !valid_areas.empty()) {
    size_t mid = valid_areas.size() / 2;
    std::nth_element(valid_areas.begin(), valid_areas.begin() + mid, valid_areas.end());
    median_area = std::max(valid_areas[mid], 1e-12);
  }
  for (size_t j = 0; j < F_count; ++j) {
    if (!valid_[j]) continue;
    double omega = use_area_weight ? (tris_[j].area / median_area) : 1.0;
    tris_[j].sqrt_w = std::sqrt(omega);
  }

  // Connected components + minimal-displacement vertex anchor per component
  std::vector<double> max_disp(N_, 0.0);
  for (int i = 0; i < M_; ++i) {
    for (int v = 0; v < N_; ++v) {
      double d = B_.block<3, 1>(3 * v, i).norm();
      if (d > max_disp[v]) max_disp[v] = d;
    }
  }
  std::vector<std::vector<int>> adj(N_);
  for (size_t j = 0; j < F_count; ++j) {
    if (!valid_[j]) continue;
    const auto& f = neutral_.F[j];
    adj[f.x()].push_back(f.y());
    adj[f.y()].push_back(f.x());
    adj[f.y()].push_back(f.z());
    adj[f.z()].push_back(f.y());
    adj[f.z()].push_back(f.x());
    adj[f.x()].push_back(f.z());
  }
  comp_id_.assign(N_, -1);
  comp_anchor_.clear();
  std::vector<int> stack;
  for (int v = 0; v < N_; ++v) {
    if (comp_id_[v] >= 0) continue;
    int cid = static_cast<int>(comp_anchor_.size());
    int best_v = v;
    double best_d = max_disp[v];
    comp_id_[v] = cid;
    stack.push_back(v);
    while (!stack.empty()) {
      int u = stack.back();
      stack.pop_back();
      if (max_disp[u] < best_d) {
        best_d = max_disp[u];
        best_v = u;
      }
      for (int nb : adj[u]) {
        if (comp_id_[nb] < 0) {
          comp_id_[nb] = cid;
          stack.push_back(nb);
        }
      }
    }
    comp_anchor_.push_back(best_v);
  }

  collision_tris_ = findLipCollisionTris(neutral_, valid_, adj, 12);

  buildG();
  H_base_ = Eigen::SparseMatrix<double>(G_.transpose() * G_);
  H_base_.makeCompressed();
  clearPins();
}

void NLBlendshape::buildG() {
  const size_t m = neutral_.F.size();
  std::vector<Triplet> trips;
  trips.reserve(static_cast<size_t>(n_valid_) * 6);
  int k = 0;
  for (size_t j = 0; j < m; ++j) {
    if (!valid_[j]) continue;
    const auto& f = neutral_.F[j];
    const auto& tri = tris_[j];
    for (int d = 0; d < 2; ++d) {
      const int row = 2 * k + d;
      trips.emplace_back(row, f.x(), tri.sqrt_w * tri.grad2d(d, 0));
      trips.emplace_back(row, f.y(), tri.sqrt_w * tri.grad2d(d, 1));
      trips.emplace_back(row, f.z(), tri.sqrt_w * tri.grad2d(d, 2));
    }
    ++k;
  }
  G_.resize(2 * n_valid_, N_);
  G_.setFromTriplets(trips.begin(), trips.end());
  G_.makeCompressed();
}

void NLBlendshape::buildCandFactorize() {
  const size_t n_comp = comp_anchor_.size();
  std::vector<char> comp_has_pin(n_comp, 0);
  for (int v : pins_) {
    if (v < 0 || v >= N_) throw std::out_of_range("pin vertex index out of range");
    if (beta_ > 1e-6) comp_has_pin[static_cast<size_t>(comp_id_[v])] = 1;
  }
  active_anchors_.clear();
  for (size_t c = 0; c < n_comp; ++c) {
    if (!comp_has_pin[c]) active_anchors_.push_back(comp_anchor_[c]);
  }

  std::vector<Triplet> trips;
  trips.reserve(pins_.size() + active_anchors_.size());
  if (beta_ > 0.0) {
    for (int v : pins_) trips.emplace_back(v, v, beta_);
  }
  for (int v : active_anchors_) trips.emplace_back(v, v, kAnchorBeta);

  CtC_.resize(N_, N_);
  CtC_.setFromTriplets(trips.begin(), trips.end());
  CtC_.makeCompressed();

  H_ = H_base_ + CtC_;
  H_.makeCompressed();
  llt_ = std::make_shared<Eigen::SimplicialLLT<Eigen::SparseMatrix<double>>>();
  llt_->compute(H_);
  if (llt_->info() != Eigen::Success) throw std::runtime_error("SparseLLT failed");
  col_llt_.analyzePattern(H_);
  has_factor_ = true;
}

void NLBlendshape::setCollisionHandling(bool enabled, double eps, double beta_col,
                                        bool hard_equality) {
  collision_enabled_ = enabled;
  collision_eps_ = std::max(0.0, eps);
  collision_beta_ = std::max(0.0, beta_col);
  collision_hard_ = hard_equality;
}

void NLBlendshape::setPins(const std::vector<int>& pins, const Eigen::MatrixXd& b, double beta) {
  if (static_cast<int>(b.rows()) != static_cast<int>(pins.size()) || b.cols() != 3)
    throw std::invalid_argument("pin target matrix shape mismatch");
  pins_ = pins;
  pin_b_ = b;
  beta_ = std::max(0.0, beta);
  buildCandFactorize();
}

void NLBlendshape::setPinBeta(double beta) {
  beta_ = std::max(0.0, beta);
  if (!pins_.empty()) buildCandFactorize();
}

void NLBlendshape::updatePinTargets(const Eigen::MatrixXd& b) {
  if (static_cast<int>(b.rows()) != static_cast<int>(pins_.size()) || b.cols() != 3)
    throw std::invalid_argument("pin target matrix shape mismatch");
  pin_b_ = b;
}

void NLBlendshape::clearPins() {
  pins_.clear();
  pin_b_.resize(0, 3);
  buildCandFactorize();
}

Eigen::MatrixXd NLBlendshape::linear(const Eigen::VectorXd& w) const {
  if (w.size() != M_) throw std::invalid_argument("weight vector size mismatch");
  Eigen::VectorXd x = x0_ + B_ * w;
  return Eigen::Map<const Eigen::MatrixXd>(x.data(), 3, N_);
}

// EG2022 Eq. (3)-(4): T_j(w) = exp( sum_i w_i log R_ij ) * ( I + sum_i w_i (S_ij - I) )
// Returned as (2*n_valid_ x 3) matrix with rows sqrt(omega_j) * (T_j(w) * B_j)^T.
Eigen::MatrixXd NLBlendshape::featureTarget(const Eigen::VectorXd& w) const {
  if (w.size() != M_) throw std::invalid_argument("weight vector size mismatch");
  std::vector<int> active_i;
  active_i.reserve(M_);
  for (int i = 0; i < M_; ++i) {
    if (std::abs(w(i)) > 1e-12) active_i.push_back(i);
  }

  Eigen::MatrixXd T(2 * n_valid_, 3);
  const size_t F_count = neutral_.F.size();
  int k = 0;
  for (size_t j = 0; j < F_count; ++j) {
    if (!valid_[j]) continue;
    const auto& tri = tris_[j];
    Eigen::Vector3d omega = Eigen::Vector3d::Zero();
    Eigen::Matrix3d Sbar = Eigen::Matrix3d::Identity();
    for (int i : active_i) {
      const double wi = w(i);
      omega += wi * tri.rotVec[i];
      Sbar += wi * tri.dS[i];
    }
    Eigen::Matrix3d Tj = expRotVec(omega) * Sbar;
    T.middleRows<2>(2 * k) = tri.sqrt_w * (Tj * tri.basis).transpose();
    ++k;
  }
  return T;
}

// EG2022 Eq. (5): single separable N x N linear solve, plus optional BVH lip self-collision pass
Eigen::MatrixXd NLBlendshape::nonlinear(const Eigen::VectorXd& w) const {
  if (!has_factor_) throw std::runtime_error("NLBlendshape not initialized");
  last_collided_verts_ = 0;
  last_collided_pairs_ = 0;

  Eigen::MatrixXd T = featureTarget(w);
  Eigen::MatrixXd rhs = G_.transpose() * T;  // N x 3

  if (beta_ > 0.0) {
    for (size_t k = 0; k < pins_.size(); ++k) {
      rhs.row(pins_[k]) += beta_ * pin_b_.row(k);
    }
  }
  for (int v : active_anchors_) {
    Eigen::Vector3d xv = neutral_.V[v] + B_.middleRows<3>(3 * v) * w;
    rhs.row(v) += kAnchorBeta * xv.transpose();
  }

  Eigen::MatrixXd X = llt_->solve(rhs).transpose();  // 3 x N

  // EG2022 Sec. 3, Fig. 1: BVH lip-region self-collision detection + linear-blend equality constraints
  if (collision_enabled_ && !collision_tris_.empty()) {
    const Eigen::MatrixXd X_lin = linear(w);
    const char* cf_env = std::getenv("NLBS_COLLISION_FILTER");
    const bool filter_by_lin = !(cf_env && std::string(cf_env) == "0");
    const bool exact_penetration = (collision_eps_ <= 0.0);
    const double eps_query = exact_penetration ? 0.0 : collision_eps_;
    const double eps2 = collision_eps_ * collision_eps_;

    std::vector<char> pin_mask(static_cast<size_t>(N_), 0);
    for (int v : pins_) pin_mask[static_cast<size_t>(v)] = 1;

    std::vector<char> col_mask(static_cast<size_t>(N_), 0);
    int total_col_verts = 0;

    for (int iter = 0; iter < 2; ++iter) {
      TriBVH bvh;
      bvh.build(X, neutral_.F, collision_tris_);
      int pairs_hit = 0;
      bool added = false;

      bvh.querySelfPairs(eps_query, [&](int ta, int tb) {
        const auto& fa = neutral_.F[static_cast<size_t>(ta)];
        const auto& fb = neutral_.F[static_cast<size_t>(tb)];
        if (exact_penetration) {
          if (!geom::triTriIntersect(X.col(fa.x()), X.col(fa.y()), X.col(fa.z()),
                                     X.col(fb.x()), X.col(fb.y()), X.col(fb.z()))) {
            return;
          }
          if (filter_by_lin &&
              geom::triTriIntersect(X_lin.col(fa.x()), X_lin.col(fa.y()), X_lin.col(fa.z()),
                                    X_lin.col(fb.x()), X_lin.col(fb.y()), X_lin.col(fb.z()))) {
            return;
          }
        } else {
          const double d2_nl = geom::triTriDistSq(
              X.col(fa.x()), X.col(fa.y()), X.col(fa.z()),
              X.col(fb.x()), X.col(fb.y()), X.col(fb.z()));
          if (d2_nl >= eps2) return;
          if (filter_by_lin) {
            const double d2_lin = geom::triTriDistSq(
                X_lin.col(fa.x()), X_lin.col(fa.y()), X_lin.col(fa.z()),
                X_lin.col(fb.x()), X_lin.col(fb.y()), X_lin.col(fb.z()));
            if (!(d2_nl < d2_lin)) return;
          }
        }
        ++pairs_hit;
        const int vs[6] = {fa.x(), fa.y(), fa.z(), fb.x(), fb.y(), fb.z()};
        for (int v : vs) {
          if (pin_mask[static_cast<size_t>(v)]) continue;
          if (!col_mask[static_cast<size_t>(v)]) {
            col_mask[static_cast<size_t>(v)] = 1;
            added = true;
            ++total_col_verts;
          }
        }
      });

      if (iter == 0) last_collided_pairs_ = pairs_hit;
      if (!added) break;
      if (!collision_hard_ && collision_beta_ <= 0.0) break;

      Eigen::SparseMatrix<double> H_col = H_;
      Eigen::MatrixXd rhs_col = rhs;
      if (collision_hard_) {
        // Enforce {x_v = (x_0 + B w)_v} as exact Dirichlet equality constraints
        // while preserving H_'s sparsity pattern for col_llt_.factorize().
        for (int col = 0; col < N_; ++col) {
          if (!col_mask[static_cast<size_t>(col)]) continue;
          const Eigen::RowVector3d x_c = X_lin.col(col).transpose();
          for (Eigen::SparseMatrix<double>::InnerIterator it(H_col, col); it; ++it) {
            if (!col_mask[static_cast<size_t>(it.row())]) {
              rhs_col.row(it.row()) -= it.value() * x_c;
            }
          }
        }
        for (int col = 0; col < N_; ++col) {
          const bool c_col = col_mask[static_cast<size_t>(col)] != 0;
          for (Eigen::SparseMatrix<double>::InnerIterator it(H_col, col); it; ++it) {
            const int row = it.row();
            if (c_col || col_mask[static_cast<size_t>(row)]) {
              it.valueRef() = (row == col) ? 1.0 : 0.0;
            }
          }
        }
        for (int v = 0; v < N_; ++v) {
          if (col_mask[static_cast<size_t>(v)]) rhs_col.row(v) = X_lin.col(v).transpose();
        }
      } else {
        for (int v = 0; v < N_; ++v) {
          if (!col_mask[static_cast<size_t>(v)]) continue;
          H_col.coeffRef(v, v) += collision_beta_;
          rhs_col.row(v) += collision_beta_ * X_lin.col(v).transpose();
        }
      }

      col_llt_.factorize(H_col);
      if (col_llt_.info() != Eigen::Success)
        throw std::runtime_error("collision SparseLLT failed");
      X = col_llt_.solve(rhs_col).transpose();
      last_collided_verts_ = total_col_verts;
    }
  }

  return X;
}

// EG2022 Eq. (2): box-constrained (0 <= w <= 1) ridge-regularized blendshape weights
Eigen::VectorXd NLBlendshape::solveWeights(const std::vector<int>& pins,
                                           const Eigen::MatrixXd& m,
                                           const Eigen::VectorXd& w0,
                                           double alpha, double mu) const {
  const int n = static_cast<int>(pins.size());
  if (static_cast<int>(m.rows()) != n || m.cols() != 3)
    throw std::invalid_argument("solveWeights pin displacement matrix shape mismatch");
  if (w0.size() != M_)
    throw std::invalid_argument("solveWeights w0 size mismatch");

  Eigen::MatrixXd A = (alpha + mu) * Eigen::MatrixXd::Identity(M_, M_);
  Eigen::VectorXd rhs = alpha * w0;
  if (n > 0) {
    Eigen::MatrixXd Bbar(3 * n, M_);
    Eigen::VectorXd mm(3 * n);
    for (int k = 0; k < n; ++k) {
      Bbar.middleRows<3>(3 * k) = B_.middleRows<3>(3 * pins[k]);
      mm.segment<3>(3 * k) = m.row(k).transpose();
    }
    A.noalias() += Bbar.transpose() * Bbar;
    rhs.noalias() += Bbar.transpose() * mm;
  }

  // Fast path: unconstrained optimum already satisfies 0 <= w <= 1
  Eigen::VectorXd w = A.ldlt().solve(rhs);
  if ((w.array() >= 0.0).all() && (w.array() <= 1.0).all()) return w;

  // Box-constrained QP via cyclic projected Gauss-Seidel from clamped warm start
  w = w.cwiseMin(1.0).cwiseMax(0.0);
  for (int iter = 0; iter < 200; ++iter) {
    double max_diff = 0.0;
    for (int i = 0; i < M_; ++i) {
      double aii = A(i, i);
      if (aii <= 0.0) continue;
      double grad = A.row(i).dot(w) - rhs(i);
      double wi_new = std::clamp(w(i) - grad / aii, 0.0, 1.0);
      double diff = std::abs(wi_new - w(i));
      if (diff > max_diff) max_diff = diff;
      w(i) = wi_new;
    }
    if (max_diff < 1e-9) break;
  }
  return w;
}
