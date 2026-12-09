#pragma once
#include <Eigen/Core>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct TriMesh {
  std::vector<Eigen::Vector3d> V;          // vertices
  std::vector<Eigen::Vector3i> F;          // triangle indices

  static TriMesh loadOBJ(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    TriMesh m;
    std::string line;
    while (std::getline(in, line)) {
      std::istringstream ss(line);
      std::string tag;
      ss >> tag;
      if (tag == "v") {
        Eigen::Vector3d v;
        ss >> v.x() >> v.y() >> v.z();
        m.V.push_back(v);
      } else if (tag == "f") {
        Eigen::Vector3i f;
        for (int k = 0; k < 3; ++k) {
          std::string tok;
          if (!(ss >> tok)) throw std::runtime_error("non-triangle face in " + path);
          f(k) = std::stoi(tok.substr(0, tok.find('/'))) - 1;  // OBJ is 1-based
        }
        m.F.push_back(f);
      }
    }
    return m;
  }

  static void saveOBJ(const std::string& path, const std::vector<Eigen::Vector3d>& V,
                      const std::vector<Eigen::Vector3i>& F) {
    std::ofstream out(path);
    for (const auto& v : V) out << "v " << v.x() << " " << v.y() << " " << v.z() << "\n";
    for (const auto& f : F) out << "f " << f.x() + 1 << " " << f.y() + 1 << " " << f.z() + 1 << "\n";
  }
};
