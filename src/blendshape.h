#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <Eigen/Sparse>
#include "mesh.h"

#include <memory>
#include <vector>

// Non-linear blendshape interpolation following
//  - Alexa, Cohen-Or, Levin: As-Rigid-As-Possible Shape Interpolation (SIGGRAPH 2000)
//  - Sumner & Popovic: Deformation Transfer for Triangle Meshes (SIGGRAPH 2004)
//  - Sumner et al.: Mesh-Based Inverse Kinematics (MeshIK, SIGGRAPH 2005)
//  - Roh, Kim et al.: Interactive Facial Expression Editing with Non-linear
//    Blendshape Interpolation (Eurographics 2022), two-step formulation:
//      step 1: blendshape weights w by box-constrained ridge-regularized direct manipulation
//      step 2: per-triangle deformation gradients (Sumner'04 4th-vertex Schur complement)
//              T_j(w) = exp( sum_i w_i log R_ij ) * ( I + sum_i w_i (S_ij - I) )
//              x* = argmin_x sum_j omega_j ||(G_j x - T_j(w)) P_||_j||_F^2 + beta ||C x - b||_F^2
class NLBlendshape {
 public:
  // targets: per-blendshape deformed vertex lists (same topology as neutral)
  void init(const TriMesh& neutral, const std::vector<std::vector<Eigen::Vector3d>>& targets);

  int numShapes() const { return M_; }
  int numVerts() const { return N_; }

  // linear blendshape model: x_lin = x0 + B w
  Eigen::MatrixXd linear(const Eigen::VectorXd& w) const;

  // non-linear feature-space reconstruction for given weights (single linear solve)
  Eigen::MatrixXd nonlinear(const Eigen::VectorXd& w) const;

  // --- step 2b: lip-region BVH self-collision handling (EG2022 Sec. 3, Fig. 1) ---
  void setCollisionHandling(bool enabled, double eps = 0.0, double beta_col = 100.0,
                            bool hard_equality = true);
  bool collisionHandlingEnabled() const { return collision_enabled_; }
  double collisionEps() const { return collision_eps_; }
  double collisionBeta() const { return collision_beta_; }
  bool collisionHardEquality() const { return collision_hard_; }
  int lastCollidedVerts() const { return last_collided_verts_; }
  int lastCollidedPairs() const { return last_collided_pairs_; }
  int numCollisionTris() const { return static_cast<int>(collision_tris_.size()); }
  const std::vector<int>& collisionTris() const { return collision_tris_; }

  // --- step 2c: fixed-vertex linear blendshape soft constraints (legacy 526-vert lip mask) ---
  // Adds weight * sum_{v in verts} ||x_v - (x_0 + B w)_v||^2 directly into H_ (cached LLT).
  static const std::vector<int>& legacyIctLipVerts();
  void setLinearBlendVerts(const std::vector<int>& verts);
  void setLinearBlend(bool enabled, double weight);
  void setLinearBlendEnabled(bool enabled);
  void setLinearBlendWeight(double weight);
  bool linearBlendEnabled() const { return linear_blend_enabled_; }
  double linearBlendWeight() const { return linear_blend_weight_; }
  int numLinearBlendVerts() const { return static_cast<int>(linear_blend_verts_.size()); }
  const std::vector<int>& linearBlendVerts() const { return linear_blend_verts_; }

  // blendshape targets as 3N x M matrix B (columns = target - neutral)
  const Eigen::MatrixXd& B() const { return B_; }
  const TriMesh& mesh() const { return neutral_; }

  // --- step 1: direct manipulation (Eq. 2 of EG2022) ---
  // pins: vertex ids, m: pin target displacements from neutral (n_pins x 3).
  Eigen::VectorXd solveWeights(const std::vector<int>& pins,
                               const Eigen::MatrixXd& m,
                               const Eigen::VectorXd& w0,
                               double alpha = 0.1, double mu = 0.001) const;
  // set pin constraints used by nonlinear() (C, b) and refactorize
  void setPins(const std::vector<int>& pins, const Eigen::MatrixXd& b, double beta = 100.0);
  void setPinBeta(double beta);
  double pinBeta() const { return beta_; }
  // update pin target positions (absolute, n_pins x 3) without re-factorization
  void updatePinTargets(const Eigen::MatrixXd& b);
  void clearPins();
  int numPins() const { return static_cast<int>(pins_.size()); }
  const std::vector<int>& pinVerts() const { return pins_; }

 private:
  struct PerTriangle {
    Eigen::Matrix<double, 3, 2> basis;   // 2D orthonormal frame B_j = [u1, u2] of neutral triangle
    Eigen::Matrix<double, 2, 3> grad2d;  // columns B_j^T g_a for vertices a = 0, 1, 2
    double area = 0.0;
    double sqrt_w = 1.0;                 // sqrt(area_weight)
    std::vector<Eigen::Vector3d> rotVec; // axis-angle vector log(R_ij)^v in R^3
    std::vector<Eigen::Matrix3d> dS;     // S_ij - I (symmetric)
  };

  void buildG();
  void buildCandFactorize();
  Eigen::MatrixXd featureTarget(const Eigen::VectorXd& w) const;

  static void polar(const Eigen::Matrix3d& A, Eigen::Matrix3d& R, Eigen::Matrix3d& S);
  static Eigen::Vector3d logRotVec(const Eigen::Matrix3d& R);
  static Eigen::Matrix3d expRotVec(const Eigen::Vector3d& omega);

  TriMesh neutral_;
  int N_ = 0, M_ = 0;
  Eigen::VectorXd x0_;                         // 3N neutral vertex positions
  Eigen::MatrixXd B_;                          // 3N x M
  std::vector<PerTriangle> tris_;
  std::vector<char> valid_;                    // false only for truly zero-area neutral triangles
  int n_valid_ = 0;

  // Separable scalar system (2*n_valid_ x N_ and N_ x N_) via Schur complement over 4th vertices
  Eigen::SparseMatrix<double> G_;              // 2m x N
  Eigen::SparseMatrix<double> H_base_;         // G^T G (N x N)
  Eigen::SparseMatrix<double> CtC_;            // N x N diagonal pin + anchor weights
  Eigen::SparseMatrix<double> H_;              // cached H_base_ + CtC_
  double beta_ = 100.0;
  std::vector<int> pins_;
  Eigen::MatrixXd pin_b_;                      // n_pins x 3

  // Per-connected-component minimal-displacement anchors for gauge fixing
  std::vector<int> comp_id_;                   // size N
  std::vector<int> comp_anchor_;               // one anchor vertex per component
  std::vector<int> active_anchors_;            // anchors for components without user pins

  static constexpr double kAnchorBeta = 100.0;

  // Lip-region BVH self-collision handling (EG2022 Eq. 5 second pass)
  std::vector<int> collision_tris_;
  bool collision_enabled_ = true;
  double collision_eps_ = 0.0;
  double collision_beta_ = 100.0;
  bool collision_hard_ = true;
  mutable int last_collided_verts_ = 0;
  mutable int last_collided_pairs_ = 0;
  mutable Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> col_llt_;

  // Fixed-vertex soft linear-blend constraints (e.g., legacy 526 ICT mouth/lip vertices)
  std::vector<int> linear_blend_verts_;
  std::vector<int> active_linear_blend_verts_;  // deduplicated, in-range, non-pinned subset
  bool linear_blend_enabled_ = false;
  double linear_blend_weight_ = 1000.0;         // legacy 1000 * linear_weight (default 1.0 -> 1000)

  std::shared_ptr<Eigen::SimplicialLLT<Eigen::SparseMatrix<double>>> llt_;
  bool has_factor_ = false;
};
