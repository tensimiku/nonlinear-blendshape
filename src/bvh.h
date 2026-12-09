#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <vector>

namespace geom {

struct AABB {
  Eigen::Vector3d mn = Eigen::Vector3d::Constant(1e30);
  Eigen::Vector3d mx = Eigen::Vector3d::Constant(-1e30);

  void expand(const Eigen::Vector3d& p) {
    mn = mn.cwiseMin(p);
    mx = mx.cwiseMax(p);
  }

  void expand(const AABB& o) {
    mn = mn.cwiseMin(o.mn);
    mx = mx.cwiseMax(o.mx);
  }

  bool overlaps(const AABB& o, double eps = 0.0) const {
    return (mx.x() + eps >= o.mn.x() && o.mx.x() + eps >= mn.x() &&
            mx.y() + eps >= o.mn.y() && o.mx.y() + eps >= mn.y() &&
            mx.z() + eps >= o.mn.z() && o.mx.z() + eps >= mn.z());
  }
};

// Moller-Trumbore segment [p0, p1] vs triangle (v0, v1, v2)
inline bool segTriIntersect(const Eigen::Vector3d& p0, const Eigen::Vector3d& p1,
                            const Eigen::Vector3d& v0, const Eigen::Vector3d& v1,
                            const Eigen::Vector3d& v2) {
  const Eigen::Vector3d dir = p1 - p0;
  const Eigen::Vector3d e1 = v1 - v0;
  const Eigen::Vector3d e2 = v2 - v0;
  const Eigen::Vector3d h = dir.cross(e2);
  const double a = e1.dot(h);
  if (std::abs(a) < 1e-12) return false;
  const double f = 1.0 / a;
  const Eigen::Vector3d s = p0 - v0;
  const double u = f * s.dot(h);
  if (u < -1e-9 || u > 1.0 + 1e-9) return false;
  const Eigen::Vector3d q = s.cross(e1);
  const double v = f * dir.dot(q);
  if (v < -1e-9 || u + v > 1.0 + 1e-9) return false;
  const double t = f * e2.dot(q);
  return t >= 0.0 && t <= 1.0;
}

// Ericson, Real-Time Collision Detection Sec. 5.1.5: squared distance from point p to triangle (a, b, c)
inline double pointTriDistSq(const Eigen::Vector3d& p, const Eigen::Vector3d& a,
                             const Eigen::Vector3d& b, const Eigen::Vector3d& c) {
  const Eigen::Vector3d ab = b - a;
  const Eigen::Vector3d ac = c - a;
  const Eigen::Vector3d ap = p - a;
  const double d1 = ab.dot(ap);
  const double d2 = ac.dot(ap);
  if (d1 <= 0.0 && d2 <= 0.0) return ap.squaredNorm();

  const Eigen::Vector3d bp = p - b;
  const double d3 = ab.dot(bp);
  const double d4 = ac.dot(bp);
  if (d3 >= 0.0 && d4 <= d3) return bp.squaredNorm();

  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    const double v = d1 / (d1 - d3);
    return (ap - v * ab).squaredNorm();
  }

  const Eigen::Vector3d cp = p - c;
  const double d5 = ab.dot(cp);
  const double d6 = ac.dot(cp);
  if (d6 >= 0.0 && d5 <= d6) return cp.squaredNorm();

  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    const double w = d2 / (d2 - d6);
    return (ap - w * ac).squaredNorm();
  }

  const double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return (bp - w * (c - b)).squaredNorm();
  }

  const double denom = 1.0 / (va + vb + vc);
  const double v = vb * denom;
  const double w = vc * denom;
  return (ap - ab * v - ac * w).squaredNorm();
}

// Ericson Sec. 5.1.9: squared distance between segments [p1, q1] and [p2, q2]
inline double segSegDistSq(const Eigen::Vector3d& p1, const Eigen::Vector3d& q1,
                           const Eigen::Vector3d& p2, const Eigen::Vector3d& q2) {
  const Eigen::Vector3d d1 = q1 - p1;
  const Eigen::Vector3d d2 = q2 - p2;
  const Eigen::Vector3d r = p1 - p2;
  const double a = d1.squaredNorm();
  const double e = d2.squaredNorm();
  const double f = d2.dot(r);

  double s = 0.0, t = 0.0;
  if (a <= 1e-18 && e <= 1e-18) {
    return r.squaredNorm();
  }
  if (a <= 1e-18) {
    t = std::clamp(f / e, 0.0, 1.0);
  } else {
    const double c = d1.dot(r);
    if (e <= 1e-18) {
      s = std::clamp(-c / a, 0.0, 1.0);
    } else {
      const double b = d1.dot(d2);
      const double denom = a * e - b * b;
      s = (denom > 1e-18) ? std::clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
      t = (b * s + f) / e;
      if (t < 0.0) {
        t = 0.0;
        s = std::clamp(-c / a, 0.0, 1.0);
      } else if (t > 1.0) {
        t = 1.0;
        s = std::clamp((b - c) / a, 0.0, 1.0);
      }
    }
  }
  const Eigen::Vector3d diff = (p1 + d1 * s) - (p2 + d2 * t);
  return diff.squaredNorm();
}

// Exact triangle-triangle penetration test (6 edge-vs-triangle tests)
inline bool triTriIntersect(const Eigen::Vector3d& a0, const Eigen::Vector3d& a1,
                            const Eigen::Vector3d& a2, const Eigen::Vector3d& b0,
                            const Eigen::Vector3d& b1, const Eigen::Vector3d& b2) {
  return segTriIntersect(a0, a1, b0, b1, b2) || segTriIntersect(a1, a2, b0, b1, b2) ||
         segTriIntersect(a2, a0, b0, b1, b2) || segTriIntersect(b0, b1, a0, a1, a2) ||
         segTriIntersect(b1, b2, a0, a1, a2) || segTriIntersect(b2, b0, a0, a1, a2);
}

// Exact squared distance between triangles (a0, a1, a2) and (b0, b1, b2); returns 0 if intersecting.
inline double triTriDistSq(const Eigen::Vector3d& a0, const Eigen::Vector3d& a1,
                           const Eigen::Vector3d& a2, const Eigen::Vector3d& b0,
                           const Eigen::Vector3d& b1, const Eigen::Vector3d& b2) {
  if (triTriIntersect(a0, a1, a2, b0, b1, b2)) return 0.0;

  double best = pointTriDistSq(a0, b0, b1, b2);
  best = std::min(best, pointTriDistSq(a1, b0, b1, b2));
  best = std::min(best, pointTriDistSq(a2, b0, b1, b2));
  best = std::min(best, pointTriDistSq(b0, a0, a1, a2));
  best = std::min(best, pointTriDistSq(b1, a0, a1, a2));
  best = std::min(best, pointTriDistSq(b2, a0, a1, a2));

  const Eigen::Vector3d ae[3][2] = {{a0, a1}, {a1, a2}, {a2, a0}};
  const Eigen::Vector3d be[3][2] = {{b0, b1}, {b1, b2}, {b2, b0}};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      best = std::min(best, segSegDistSq(ae[i][0], ae[i][1], be[j][0], be[j][1]));
    }
  }
  return best;
}

}  // namespace geom

class TriBVH {
 public:
  // X is 3 x N matrix of vertex positions
  void build(const Eigen::MatrixXd& X, const std::vector<Eigen::Vector3i>& F,
             const std::vector<int>& tri_indices) {
    items_.clear();
    nodes_.clear();
    if (tri_indices.empty()) return;

    items_.resize(tri_indices.size());
    for (size_t i = 0; i < tri_indices.size(); ++i) {
      const int tj = tri_indices[i];
      const Eigen::Vector3i& f = F[static_cast<size_t>(tj)];
      Item& it = items_[i];
      it.tri_idx = tj;
      it.v[0] = f.x();
      it.v[1] = f.y();
      it.v[2] = f.z();
      const Eigen::Vector3d p0 = X.col(it.v[0]);
      const Eigen::Vector3d p1 = X.col(it.v[1]);
      const Eigen::Vector3d p2 = X.col(it.v[2]);
      it.box.expand(p0);
      it.box.expand(p1);
      it.box.expand(p2);
      it.centroid = (p0 + p1 + p2) * (1.0 / 3.0);
    }

    nodes_.reserve(items_.size() * 2);
    buildNode(0, static_cast<int>(items_.size()));
  }

  template <typename Fn>
  void querySelfPairs(double eps, Fn&& fn) const {
    if (nodes_.empty()) return;
    traverseSelf(0, eps, fn);
  }

 private:
  struct Item {
    int tri_idx = -1;
    int v[3] = {0, 0, 0};
    geom::AABB box;
    Eigen::Vector3d centroid;
  };

  struct Node {
    geom::AABB box;
    int left = -1;
    int right = -1;
    int start = 0;
    int count = 0;
    bool isLeaf() const { return count > 0; }
  };

  static constexpr int kLeafSize = 4;

  int buildNode(int start, int end) {
    const int node_idx = static_cast<int>(nodes_.size());
    nodes_.emplace_back();

    geom::AABB box;
    geom::AABB cbox;
    for (int i = start; i < end; ++i) {
      box.expand(items_[static_cast<size_t>(i)].box);
      cbox.expand(items_[static_cast<size_t>(i)].centroid);
    }
    nodes_[static_cast<size_t>(node_idx)].box = box;

    const int n = end - start;
    if (n <= kLeafSize) {
      nodes_[static_cast<size_t>(node_idx)].start = start;
      nodes_[static_cast<size_t>(node_idx)].count = n;
      return node_idx;
    }

    const Eigen::Vector3d ext = cbox.mx - cbox.mn;
    int axis = 0;
    if (ext.y() > ext.x() && ext.y() >= ext.z())
      axis = 1;
    else if (ext.z() > ext.x() && ext.z() >= ext.y())
      axis = 2;

    const int mid = start + n / 2;
    std::nth_element(items_.begin() + start, items_.begin() + mid, items_.begin() + end,
                     [axis](const Item& a, const Item& b) {
                       return a.centroid(axis) < b.centroid(axis);
                     });

    const int left = buildNode(start, mid);
    const int right = buildNode(mid, end);
    nodes_[static_cast<size_t>(node_idx)].left = left;
    nodes_[static_cast<size_t>(node_idx)].right = right;
    return node_idx;
  }

  static bool shareVertex(const Item& a, const Item& b) {
    return a.v[0] == b.v[0] || a.v[0] == b.v[1] || a.v[0] == b.v[2] ||
           a.v[1] == b.v[0] || a.v[1] == b.v[1] || a.v[1] == b.v[2] ||
           a.v[2] == b.v[0] || a.v[2] == b.v[1] || a.v[2] == b.v[2];
  }

  template <typename Fn>
  void testItems(const Item& a, const Item& b, double eps, Fn&& fn) const {
    if (shareVertex(a, b)) return;
    if (!a.box.overlaps(b.box, eps)) return;
    const int ta = std::min(a.tri_idx, b.tri_idx);
    const int tb = std::max(a.tri_idx, b.tri_idx);
    fn(ta, tb);
  }

  template <typename Fn>
  void traverseSelf(int idx, double eps, Fn&& fn) const {
    const Node& nd = nodes_[static_cast<size_t>(idx)];
    if (nd.isLeaf()) {
      const int end = nd.start + nd.count;
      for (int i = nd.start; i < end; ++i) {
        for (int j = i + 1; j < end; ++j) {
          testItems(items_[static_cast<size_t>(i)], items_[static_cast<size_t>(j)], eps, fn);
        }
      }
      return;
    }
    traverseSelf(nd.left, eps, fn);
    traverseSelf(nd.right, eps, fn);
    traversePair(nd.left, nd.right, eps, fn);
  }

  template <typename Fn>
  void traversePair(int ia, int ib, double eps, Fn&& fn) const {
    const Node& a = nodes_[static_cast<size_t>(ia)];
    const Node& b = nodes_[static_cast<size_t>(ib)];
    if (!a.box.overlaps(b.box, eps)) return;

    if (a.isLeaf() && b.isLeaf()) {
      for (int i = a.start; i < a.start + a.count; ++i) {
        for (int j = b.start; j < b.start + b.count; ++j) {
          testItems(items_[static_cast<size_t>(i)], items_[static_cast<size_t>(j)], eps, fn);
        }
      }
      return;
    }

    if (a.isLeaf()) {
      traversePair(ia, b.left, eps, fn);
      traversePair(ia, b.right, eps, fn);
    } else if (b.isLeaf()) {
      traversePair(a.left, ib, eps, fn);
      traversePair(a.right, ib, eps, fn);
    } else {
      traversePair(a.left, b.left, eps, fn);
      traversePair(a.left, b.right, eps, fn);
      traversePair(a.right, b.left, eps, fn);
      traversePair(a.right, b.right, eps, fn);
    }
  }

  std::vector<Item> items_;
  std::vector<Node> nodes_;
};
