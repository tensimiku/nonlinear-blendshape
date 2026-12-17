// Dear ImGui + GLFW viewer for the EG2022 non-linear blendshape model.
//
// Rendering architecture
// ----------------------
// Each dockable viewport window ("Linear combination of blendshape" / "Our
// method") owns exactly one FBO sized 1:1 with its ImGui image rect. Per frame:
//   mesh+pin passes render into the per-window FBOs  ->  default framebuffer
//   re-bound -> ImGui::Render + ImGui_ImplOpenGL3_RenderDrawData -> swap.
// Mouse picking/dragging is computed in FBO coordinates: (io.MousePos -
// image_rect.Min) of GetItemRectMin()/GetItemRectMax(), i.e. the same pixel
// space as the FBO that produced the image (never raw GLFW cursor coords).
//
// UI layout (dockable, initial: left / center / right):
//   - "Blendshape weights"  : one 0..1 slider per blendshape (file-name stems)
//   - linear viewport       : x = x0 + B w
//   - non-linear viewport   : "Our method" = pure feature-space reconstruction
//     x = (GtG)^-1 Gt T(w)  (vertex0 anchor only; NO pin constraints)
// Both viewports share one orbit camera.
//
// Direct manipulation (EG2022 step 1 <-> step 2 loop):
//   Pins are a viewer-side concept only: they are used to obtain weights via
//   Eq. 2 and are rendered as beads, but they never enter the reconstruction
//   (the model keeps its pin-free decomposition, vertex0 anchor).
//   - LMB click on mesh: places a yellow *candidate* bead on the nearest
//     projected vertex (FBO-space pick). Q adds it to the pin list; W removes
//     the last pin (no refactorization on either action).
//   - while pins are active, every frame solveWeights(pins, m, w_prev) solves
//     the weights from the pin displacements m = target - neutral (Eq. 2,
//     w_prev = previous solution as inertia) and nonlinear(w) then reconstructs
//     purely from those weights (Eq. 5 without the C x = b pin rows). Dragging
//     a pin handle moves its target in the camera image plane at pin depth.
//   - RMB drag rotates the shared camera, wheel zooms; "Clear pins" removes all
//   - moving a slider switches to "manual" mode: weights stay user-controlled;
//     grabbing a pin switches back to "active"
// Without pins the sliders drive linear()/nonlinear() directly.
//
// Usage: nlbs_viewer [dataset_dir] [--selftest N]
//   --selftest N : render N frames then read back the non-linear viewport FBO
//                  and the main framebuffer (pixel-coverage sanity report) and
//                  exit 0/1 -- lets a headless/CI session verify rendering.
#define GLFW_INCLUDE_NONE
#include <GL/glew.h>
#include <GLFW/glfw3.h>

#define IMGUI_DEFINE_MATH_OPERATORS
#include "imgui.h"
#include "imgui_internal.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"

#include "blendshape.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const double kPi = 3.14159265358979323846;
static const double kPickPx = 15.0;    // click radius for pin handles / vertex pick
static const double kClickPx = 5.0;    // press->release travel under this counts as click
static const int kMaxPins = 256;

#define VIEWER_LOG(...) std::fprintf(stderr, "[viewer] " __VA_ARGS__)

static void glcheck(const char* stage) {
  GLenum e;
  while ((e = glGetError()) != GL_NO_ERROR)
    VIEWER_LOG("GL error 0x%04x after %s\n", e, stage);
}

// ---------------------------------------------------------------- camera ----
struct Camera {
  Eigen::Vector3d target = Eigen::Vector3d::Zero();
  double radius = 1.0;
  double yaw = 0.0, pitch = 0.06;   // yaw 0 looks from +Z (face front, Y-up data)
  double dist = 3.0;                // from target
  // auto-fitted to the mesh bounding sphere on load (see main)
  Eigen::Vector3d eye() const {
    return target + dist * Eigen::Vector3d(std::cos(pitch) * std::sin(yaw),
                                           std::sin(pitch),
                                           std::cos(pitch) * std::cos(yaw));
  }
  Eigen::Matrix4d view() const {
    Eigen::Vector3d e = eye();
    Eigen::Vector3d z = (e - target).normalized();
    Eigen::Vector3d x = Eigen::Vector3d::UnitY().cross(z).normalized();
    Eigen::Vector3d y = z.cross(x);
    Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
    m(0, 0) = x.x(); m(0, 1) = x.y(); m(0, 2) = x.z(); m(0, 3) = -x.dot(e);
    m(1, 0) = y.x(); m(1, 1) = y.y(); m(1, 2) = y.z(); m(1, 3) = -y.dot(e);
    m(2, 0) = z.x(); m(2, 1) = z.y(); m(2, 2) = z.z(); m(2, 3) = -z.dot(e);
    return m;
  }
  // near/far derived from the model scale (radius) to avoid clipping / z-fighting
  Eigen::Matrix4d proj(double aspect) const {
    double f = 1.0 / std::tan(45.0 * kPi / 180.0 / 2.0);
    double near = std::max(0.01, dist - 2.5 * radius), far = dist + 4.0 * radius;
    Eigen::Matrix4d m = Eigen::Matrix4d::Zero();
    m(0, 0) = f / aspect; m(1, 1) = f;
    m(2, 2) = -(far + near) / (far - near); m(2, 3) = -2 * far * near / (far - near);
    m(3, 2) = -1;
    return m;
  }
};

// ------------------------------------------------------------- GL helpers ----
static GLuint compileShader(GLenum type, const char* src) {
  GLuint s = glCreateShader(type);
  glShaderSource(s, 1, &src, nullptr);
  glCompileShader(s);
  GLint ok = 0;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[1024];
    glGetShaderInfoLog(s, sizeof log, nullptr, log);
    VIEWER_LOG("shader compile error: %s\n", log);
    return 0;
  }
  return s;
}

static GLuint makeProgram(const char* vs, const char* fs) {
  GLuint v = compileShader(GL_VERTEX_SHADER, vs), f = compileShader(GL_FRAGMENT_SHADER, fs);
  if (!v || !f) return 0;
  GLuint p = glCreateProgram();
  glAttachShader(p, v);
  glAttachShader(p, f);
  glLinkProgram(p);
  glDeleteShader(v);
  glDeleteShader(f);
  GLint ok = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) {
    char log[1024];
    glGetProgramInfoLog(p, sizeof log, nullptr, log);
    VIEWER_LOG("program link error: %s\n", log);
    return 0;
  }
  return p;
}

// Indexed mesh: per-vertex pos/nrm (smooth) + static index EBO.
// Indices never change (topology is fixed), so the EBO is uploaded once.
struct GpuMesh {
  GLuint vao = 0, pos = 0, nrm = 0, ebo = 0;
  int n_verts = 0;
  int index_count = 0;  // 3 * n_tris
};

static GpuMesh createGpuMesh(const TriMesh& m) {
  GpuMesh g;
  g.n_verts = static_cast<int>(m.V.size());
  g.index_count = static_cast<int>(3 * m.F.size());
  glGenVertexArrays(1, &g.vao);
  glBindVertexArray(g.vao);
  glGenBuffers(1, &g.pos);
  glBindBuffer(GL_ARRAY_BUFFER, g.pos);
  glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(3 * sizeof(float) * size_t(g.n_verts)), nullptr, GL_DYNAMIC_DRAW);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
  glEnableVertexAttribArray(0);
  glGenBuffers(1, &g.nrm);
  glBindBuffer(GL_ARRAY_BUFFER, g.nrm);
  glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(3 * sizeof(float) * size_t(g.n_verts)), nullptr, GL_DYNAMIC_DRAW);
  glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
  glEnableVertexAttribArray(1);
  // static EBO: flattened face indices (already 0-based)
  glGenBuffers(1, &g.ebo);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g.ebo);
  std::vector<unsigned int> idx(size_t(g.index_count));
  for (size_t t = 0; t < m.F.size(); ++t) {
    idx[3 * t + 0] = unsigned(m.F[t](0));
    idx[3 * t + 1] = unsigned(m.F[t](1));
    idx[3 * t + 2] = unsigned(m.F[t](2));
  }
  glBufferData(GL_ELEMENT_ARRAY_BUFFER, GLsizeiptr(idx.size() * sizeof(unsigned int)), idx.data(),
               GL_STATIC_DRAW);
  glBindVertexArray(0);
  return g;
}

// positions per-vertex; smooth normals: accumulate unnormalized face normals
// (cross product length = 2*area, i.e. area-weighted) into their vertices,
// then normalize. O(F + N), well under 1 ms for this mesh.
static void uploadMesh(GpuMesh& g, const Eigen::MatrixXd& X, const TriMesh& m,
                       std::vector<float>& pos, std::vector<float>& nrm) {
  const int n = g.n_verts;
  pos.resize(3 * size_t(n));
  for (int v = 0; v < n; ++v) {
    pos[3 * v + 0] = float(X(0, v));
    pos[3 * v + 1] = float(X(1, v));
    pos[3 * v + 2] = float(X(2, v));
  }
  nrm.assign(3 * size_t(n), 0.0f);
  for (size_t t = 0; t < m.F.size(); ++t) {
    const Eigen::Vector3i& f = m.F[t];
    Eigen::Vector3d v0 = X.col(f(0)), v1 = X.col(f(1)), v2 = X.col(f(2));
    Eigen::Vector3d fn = (v1 - v0).cross(v2 - v0);  // area-weighted
    const int vi[3] = {f(0), f(1), f(2)};
    for (int k = 0; k < 3; ++k) {
      nrm[3 * vi[k] + 0] += float(fn.x());
      nrm[3 * vi[k] + 1] += float(fn.y());
      nrm[3 * vi[k] + 2] += float(fn.z());
    }
  }
  for (int v = 0; v < n; ++v) {
    float* p = &nrm[3 * v];
    float len = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    if (len > 0) {
      p[0] /= len;
      p[1] /= len;
      p[2] /= len;
    }
  }
  glBindBuffer(GL_ARRAY_BUFFER, g.pos);
  glBufferSubData(GL_ARRAY_BUFFER, 0, GLsizeiptr(pos.size() * sizeof(float)), pos.data());
  glBindBuffer(GL_ARRAY_BUFFER, g.nrm);
  glBufferSubData(GL_ARRAY_BUFFER, 0, GLsizeiptr(nrm.size() * sizeof(float)), nrm.data());
}

// One FBO per viewport window, recreated whenever the window content size
// changes, so the FBO always matches the displayed image rect 1:1.
struct Target {
  GLuint tex = 0, fbo = 0, rbo = 0;
  int w = 0, h = 0;
};

static void ensureTarget(Target& t, int w, int h) {
  if (w < 16 || h < 16) return;
  if (t.fbo && t.w == w && t.h == h) return;
  if (!t.fbo) {
    glGenFramebuffers(1, &t.fbo);
    glGenTextures(1, &t.tex);
    glGenRenderbuffers(1, &t.rbo);
  }
  t.w = w;
  t.h = h;
  glBindTexture(GL_TEXTURE_2D, t.tex);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);  // no mipmaps -> avoid
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);  // incomplete-texture black
  glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
  glBindRenderbuffer(GL_RENDERBUFFER, t.rbo);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, t.rbo);
  GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
  if (status != GL_FRAMEBUFFER_COMPLETE)
    VIEWER_LOG("FBO incomplete: 0x%x (%dx%d)\n", status, w, h);
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

// Screen-space rect of the viewport image inside its ImGui window, captured
// with GetItemRectMin()/GetItemRectSize() right after ImGui::Image. All mouse
// math (picking, dragging) is expressed relative to this rect, which equals
// the FBO of that window 1:1.
struct ViewRect {
  ImVec2 org, size;
  bool valid() const { return size.x > 16 && size.y > 16; }
  bool contains(const ImVec2& p) const {
    return valid() && p.x >= org.x && p.x <= org.x + size.x && p.y >= org.y && p.y <= org.y + size.y;
  }
  // ImGui window coords -> image/FBO pixel coords (identity by construction,
  // kept explicit so DPI scaling could not silently break picking)
  ImVec2 to_fbo(const ImVec2& p) const { return ImVec2(p.x - org.x, p.y - org.y); }
};

// percentage of pixels that differ from the given background color
static double coverage_pct(const std::vector<unsigned char>& px, int br, int bg, int bb, int tol) {
  size_t n = px.size() / 4, diff = 0;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char* p = px.data() + 4 * i;
    if (std::abs(int(p[0]) - br) > tol || std::abs(int(p[1]) - bg) > tol || std::abs(int(p[2]) - bb) > tol)
      ++diff;
  }
  return n ? 100.0 * double(diff) / double(n) : 0.0;
}

// save RGBA readback (GL bottom-up origin) as a top-down binary PPM
static void save_ppm(const char* path, int w, int h, const unsigned char* rgba) {
  fs::path p(path);
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  FILE* f = std::fopen(path, "wb");
  if (!f) return;
  std::fprintf(f, "P6\n%d %d\n255\n", w, h);
  for (int y = h - 1; y >= 0; --y)
    for (int x = 0; x < w; ++x)
      std::fwrite(rgba + 4 * (size_t(y) * w + x), 3, 1, f);
  std::fclose(f);
}

// ------------------------------------------------------------------ main ----
int main(int argc, char** argv) {
  std::string dir;
  int selftest_frames = 0;  // --selftest N: render N frames, verify readback, exit
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--selftest") == 0)
      selftest_frames = (i + 1 < argc && std::atoi(argv[i + 1]) > 0) ? std::atoi(argv[++i]) : 200;
    else
      dir = argv[i];
  }
  if (dir.empty()) {
    std::printf("usage: %s <ict_dataset_dir> [--selftest N]\n", argv[0]);
    return 1;
  }

  // ---- blendshape targets: prefer <dir>/shapes/*.obj (file name stem = label),
  // fall back to legacy <dir>/identity*.obj. Sorted alphabetically (case-insensitive,
  // so PupilDilate_* comes last); slider order follows this order.
  if (!fs::exists(dir) || !fs::is_directory(dir)) {
    VIEWER_LOG("dataset dir not found: %s\n", dir.c_str());
    return 1;
  }
  std::vector<std::string> paths;
  fs::path shapes_dir = fs::path(dir) / "shapes";
  if (fs::is_directory(shapes_dir))
    for (auto& e : fs::directory_iterator(shapes_dir))
      if (e.path().extension() == ".obj") paths.push_back(e.path().string());
  if (paths.empty())
    for (auto& e : fs::directory_iterator(dir))
      if (e.path().string().find("identity") != std::string::npos && e.path().extension() == ".obj")
        paths.push_back(e.path().string());
  std::sort(paths.begin(), paths.end(), [](const std::string& a, const std::string& b) {
    std::string ka = fs::path(a).stem().string(), kb = fs::path(b).stem().string();
    std::transform(ka.begin(), ka.end(), ka.begin(), ::tolower);
    std::transform(kb.begin(), kb.end(), kb.begin(), ::tolower);
    return ka < kb;
  });
  if (paths.empty()) {
    VIEWER_LOG("no blendshape .obj found in %s\n", dir.c_str());
    return 1;
  }
  std::printf("found %zu blendshapes (%s)\n", paths.size(),
              fs::is_directory(shapes_dir) ? shapes_dir.c_str() : dir.c_str());

  auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  auto now = std::chrono::steady_clock::now;

  auto t0 = now();
  TriMesh neutral = TriMesh::loadOBJ(dir + "/generic_neutral_mesh.obj");
  std::printf("neutral mesh: %zu verts, %zu tris\n", neutral.V.size(), neutral.F.size());
  std::vector<std::vector<Eigen::Vector3d>> targets;
  targets.reserve(paths.size());
  for (auto& p : paths) targets.push_back(TriMesh::loadOBJ(p).V);
  std::printf("loaded targets in %.0f ms, initializing model...\n", ms(t0, now()));

  NLBlendshape model;
  t0 = now();
  model.init(neutral, targets);
  std::printf("model init: %.1f ms\n", ms(t0, now()));
  const int M = model.numShapes();
  const size_t N = neutral.V.size(), NT = neutral.F.size();

  std::vector<std::string> names(M);
  for (int i = 0; i < M; ++i) names[i] = fs::path(paths[i]).stem().string();

  // camera auto-fit: frame the mesh bounding sphere (center, radius, distance,
  // near/far scale) so the model can never be off-screen or clipped
  Camera cam;
  int nose_vid = 0;  // most forward (max-z) vertex; used by --selftest DM injection
  {
    Eigen::Vector3d mn(1e18, 1e18, 1e18), mx(-1e18, -1e18, -1e18);
    for (const auto& v : neutral.V) {
      mn = mn.cwiseMin(v);
      mx = mx.cwiseMax(v);
    }
    cam.target = 0.5 * (mn + mx);
    cam.radius = 0.5 * (mx - mn).norm();
    cam.dist = 2.2 * cam.radius;
    size_t b = 0;
    for (size_t v = 1; v < N; ++v)
      if (neutral.V[v].z() > neutral.V[b].z()) b = v;
    nose_vid = int(b);
  }
  const double dist_min = cam.radius * 1.1, dist_max = cam.radius * 8.0;
  VIEWER_LOG("camera fit: center=(%.2f %.2f %.2f) radius=%.2f dist=%.2f\n", cam.target.x(),
             cam.target.y(), cam.target.z(), cam.radius, cam.dist);

  // ---- window / GL context
  // The system GLEW build is GLX-only, so the supported path is the X11
  // backend (works through XWayland on native Wayland desktops).
  // Override with NLBS_PLATFORM=x11|wayland|auto; "wayland" exercises the EGL
  // path and fails fast with an explanatory message (GLEW cannot init there).
  const char* plat_env = std::getenv("NLBS_PLATFORM");
  const std::string plat = plat_env && *plat_env ? plat_env : "auto";
  if (plat == "wayland")
    glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_WAYLAND);
  else if (plat == "x11" || plat == "auto")
    glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
  else {
    VIEWER_LOG("unknown NLBS_PLATFORM='%s' (use x11|wayland|auto)\n", plat.c_str());
    return 1;
  }
  if (!glfwInit()) {
    VIEWER_LOG("glfwInit failed for platform '%s'; try NLBS_PLATFORM=wayland or NLBS_PLATFORM=x11\n",
               plat.c_str());
    return 1;
  }
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
  GLFWwindow* win = glfwCreateWindow(1600, 900, "Non-linear Blendshape Viewer", nullptr, nullptr);
  if (!win) {
    VIEWER_LOG("glfwCreateWindow failed (platform '%s'); try NLBS_PLATFORM=wayland or NLBS_PLATFORM=x11\n",
               plat.c_str());
    glfwTerminate();
    return 1;
  }
  VIEWER_LOG("window created (1600x900, glfw platform %d)\n", glfwGetPlatform());
  glfwMakeContextCurrent(win);
  glfwSwapInterval(selftest_frames ? 0 : 1);
  glewExperimental = GL_TRUE;
  if (glewInit() != GLEW_OK) {
    VIEWER_LOG("glewInit failed: this GLEW build is GLX-only and the current context is EGL "
               "(native Wayland). Run through XWayland: NLBS_PLATFORM=x11 (default). "
               "Full native-Wayland support would need an EGL-friendly loader (glad2/egl).\n");
    return 1;
  }
  {
    char title[256];
    std::snprintf(title, sizeof title, "Non-linear Blendshape Viewer | GL %s",
                  (const char*)glGetString(GL_VERSION));
    glfwSetWindowTitle(win, title);
    VIEWER_LOG("glew ok: %s\n", (const char*)glGetString(GL_VERSION));
  }
  // core profile: without this the vertex shader's gl_PointSize is ignored
  // and pin/candidate beads render as (or collapse to) default 1px points.
  glEnable(GL_PROGRAM_POINT_SIZE);

  // ---- GL resources
  const char* kVS =
      "#version 330 core\n"
      "layout(location = 0) in vec3 aPos;\n"
      "layout(location = 1) in vec3 aNormal;\n"
      "uniform mat4 uView, uProj;\n"
      "out vec3 vN;\n"
      "void main() {\n"
      "  vN = aNormal;\n"
      "  gl_Position = uProj * uView * vec4(aPos, 1.0);\n"
      "}\n";
  const char* kFS =
      "#version 330 core\n"
      "in vec3 vN;\n"
      "uniform vec3 uEye;\n"
      "out vec4 FragColor;\n"
      "void main() {\n"
      "  vec3 n = normalize(vN);\n"
      "  vec3 e = normalize(uEye);\n"  // view direction: flip normal toward camera (winding-agnostic)
      "  if (dot(n, e) < 0.0) n = -n;\n"
      "  vec3 L1 = normalize(vec3(0.4, 0.7, 0.9));\n"
      "  vec3 L2 = normalize(vec3(-0.5, 0.1, -0.4));\n"
      "  float d1 = max(dot(n, L1), 0.0);\n"
      "  float d2 = max(dot(n, L2), 0.0);\n"
      "  vec3 base = vec3(0.82, 0.71, 0.66);\n"
      "  FragColor = vec4(base * (0.18 + 0.75 * d1 + 0.22 * d2), 1.0);\n"
      "}\n";
  GLuint prog = makeProgram(kVS, kFS);
  if (!prog) return 1;
  GLint uView = glGetUniformLocation(prog, "uView");
  GLint uProj = glGetUniformLocation(prog, "uProj");
  GLint uEye = glGetUniformLocation(prog, "uEye");

  const char* kVS_pts =
      "#version 330 core\n"
      "layout(location = 0) in vec3 aPos;\n"
      "uniform mat4 uView, uProj;\n"
      "void main() {\n"
      "  gl_Position = uProj * uView * vec4(aPos, 1.0);\n"
      "  gl_PointSize = 16.0;\n"
      "}\n";
  const char* kFS_pts =
      "#version 330 core\n"
      "uniform vec4 uColor;\n"
      "out vec4 FragColor;\n"
      "void main() {\n"
      "  vec2 c = gl_PointCoord - 0.5;\n"
      "  float d = dot(c, c);\n"
      "  if (d > 0.25) discard;\n"
      "  float sh = smoothstep(0.25, 0.02, d);\n"
      "  FragColor = vec4(uColor.rgb * mix(0.45, 1.0, sh), 1.0);\n"
      "}\n";
  GLuint prog_pts = makeProgram(kVS_pts, kFS_pts);
  if (!prog_pts) return 1;
  GLint uView_pts = glGetUniformLocation(prog_pts, "uView");
  GLint uProj_pts = glGetUniformLocation(prog_pts, "uProj");
  GLint uColor_pts = glGetUniformLocation(prog_pts, "uColor");
  GLuint pin_vao = 0, pin_vbo = 0;
  glGenVertexArrays(1, &pin_vao);
  glBindVertexArray(pin_vao);
  glGenBuffers(1, &pin_vbo);
  glBindBuffer(GL_ARRAY_BUFFER, pin_vbo);
  glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(3 * sizeof(float) * kMaxPins), nullptr, GL_DYNAMIC_DRAW);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
  glEnableVertexAttribArray(0);
  glBindVertexArray(0);
  GLuint cand_vao = 0, cand_vbo = 0;  // single preview bead awaiting confirmation
  glGenVertexArrays(1, &cand_vao);
  glBindVertexArray(cand_vao);
  glGenBuffers(1, &cand_vbo);
  glBindBuffer(GL_ARRAY_BUFFER, cand_vbo);
  glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(3 * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
  glEnableVertexAttribArray(0);
  glBindVertexArray(0);
  VIEWER_LOG("shaders/VAOs ok\n");

  GpuMesh gpu_lin = createGpuMesh(neutral);
  GpuMesh gpu_nl = createGpuMesh(neutral);
  Target tgt_lin, tgt_nl;

  // ---- ImGui: context first, then platform backend, then renderer backend
  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
  ImGui::StyleColorsDark();
  ImGuiStyle& st = ImGui::GetStyle();
  st.WindowPadding = ImVec2(8, 8);

  ImFontConfig cfg;
  cfg.SizePixels = 15.0f;
  ImFont* font = io.Fonts->AddFontDefaultVector(&cfg);
  ImFontConfig cfg_big;
  cfg_big.SizePixels = 26.0f;
  ImFont* font_big = io.Fonts->AddFontDefaultVector(&cfg_big);
  IM_ASSERT(font != nullptr && font_big != nullptr);
  io.FontDefault = font;

  ImGui_ImplGlfw_InitForOpenGL(win, true);
  ImGui_ImplOpenGL3_Init("#version 330");
  VIEWER_LOG("imgui backends ok\n");

  // ---- state
  std::vector<float> weights(M, 0.0f);
  std::vector<float> stage_pos, stage_nrm;
  bool dirty = true;
  double ms_linear = 0, ms_nonlin = 0, ms_weights = 0;
  bool view_hovered = false;  // mouse over either viewport (last frame)
  ViewRect rect_lin, rect_nl;

  // pin (direct manipulation) state — viewer-side only! The model stays in its
  // pin-free state so nonlinear() performs the pure reconstruction (vertex0
  // anchor); pins feed solveWeights (Eq. 2) and the bead rendering only.
  std::vector<int> pin_vids;                    // vertex ids, order == bead list
  std::vector<Eigen::Vector3d> pin_targets;     // absolute target positions
  int drag_pin = -1;
  ViewRect drag_rect;
  bool pins_active = true;                      // true: w solved from pins; false: manual sliders
  bool enforce_pins = false;                    // Eq. (5) hard-ish pin constraints (C x = b)
  bool resolve_collisions = true;               // Eq. (5) BVH lip self-collision pass
  float beta_pin = 100.0f;                      // Eq. (5) pin weight beta
  float beta_col = 1000.0f;                     // Eq. (5) soft collision weight beta_col
  bool col_hard = true;                         // true: exact Dirichlet; false: soft beta_col
  float col_eps = 0.0f;                         // 0: exact penetration; >0: distance threshold
  bool lip_lin_blend = false;                   // Legacy 526-vert lip linear-blend soft constraint
  float lip_lin_weight = 1.0f;                  // Legacy slider [0..1] (up to 10.0), scaled by 1000
  float dm_alpha = 0.1f;                        // Eq. (2) temporal inertia weight
  float dm_mu = 0.001f;                         // Eq. (2) weight regularization
  bool pins_topology_dirty = false;
  bool pins_targets_dirty = false;
  int cand_vid = -1;                            // LMB preview bead, confirmed with Q
  Eigen::Vector3d cand_pos;
  Eigen::VectorXd w_prev = Eigen::VectorXd::Zero(M);
  Eigen::MatrixXd X_last(3, int(N));
  for (size_t v = 0; v < N; ++v) X_last.col(int(v)) = neutral.V[v];

  // Project a world point into FBO pixel coordinates of the given rect:
  // NDC -> (0.5n+0.5)*size + org (y flipped: the FBO image is drawn v-flipped).
  auto world_px = [&](const Eigen::Vector3d& p, const Eigen::Matrix4d& V, const Eigen::Matrix4d& P,
                      const ViewRect& r, Eigen::Vector2d& px, double& depth) -> bool {
    Eigen::Vector4d v = V * Eigen::Vector4d(p.x(), p.y(), p.z(), 1.0);
    depth = -v.z();
    if (depth <= 0) return false;
    Eigen::Vector4d c = P * v;
    if (c.w() <= 0) return false;
    px.x() = ((c.x() / c.w()) * 0.5 + 0.5) * r.size.x;  // image/FBO coords
    px.y() = (0.5 - (c.y() / c.w()) * 0.5) * r.size.y;
    return true;
  };
  auto rect_at_mouse = [&]() -> const ViewRect* {
    ImVec2 m = io.MousePos;
    if (rect_nl.valid() && rect_nl.contains(m)) return &rect_nl;
    if (rect_lin.valid() && rect_lin.contains(m)) return &rect_lin;
    return nullptr;
  };
  // nearest pin handle: mouse is converted to FBO coords of the clicked viewport
  auto pick_pin = [&](const ViewRect& r, const ImVec2& mouse) -> int {
    ImVec2 m = r.to_fbo(mouse);
    Eigen::Matrix4d V = cam.view(), P = cam.proj(r.size.x / r.size.y);
    int best = -1;
    double best_d = kPickPx, best_depth = 1e18;
    for (size_t k = 0; k < pin_targets.size(); ++k) {
      Eigen::Vector2d px;
      double depth;
      if (!world_px(pin_targets[k], V, P, r, px, depth)) continue;
      double d = std::hypot(px.x() - m.x, px.y() - m.y);
      if (d <= kPickPx && (best < 0 || d < best_d - 2.0 || (std::abs(d - best_d) <= 2.0 && depth < best_depth))) {
        best = int(k);
        best_d = d;
        best_depth = depth;
      }
    }
    return best;
  };
  // nearest mesh vertex to a click (FBO px), prefer closest to camera
  auto pick_vertex = [&](const ViewRect& r, const ImVec2& mouse) -> int {
    ImVec2 m = r.to_fbo(mouse);
    Eigen::Matrix4d V = cam.view(), P = cam.proj(r.size.x / r.size.y);
    int best = -1;
    double best_score = 1e18;
    for (int v = 0; v < int(N); ++v) {
      Eigen::Vector2d px;
      double depth;
      if (!world_px(X_last.col(v), V, P, r, px, depth)) continue;
      double d = std::hypot(px.x() - m.x, px.y() - m.y);
      if (d > kPickPx) continue;
      double score = d + depth * 0.001;  // screen distance dominates; depth breaks ties
      if (score < best_score) {
        best_score = score;
        best = v;
      }
    }
    return best;
  };

  auto place_candidate = [&](int vid) {
    if (vid < 0) return;
    cand_vid = vid;
    cand_pos = X_last.col(vid);  // preview at the current non-linear surface position
  };
  auto confirm_candidate = [&]() {
    if (cand_vid < 0) return;
    if (int(pin_vids.size()) < kMaxPins &&
        std::find(pin_vids.begin(), pin_vids.end(), cand_vid) == pin_vids.end()) {
      pin_vids.push_back(cand_vid);
      pin_targets.push_back(cand_pos);  // list only: weights get solved from the
      pins_active = true;               // pins every frame (Eq. 2)
      pins_topology_dirty = true;
      dirty = true;
    }
    cand_vid = -1;
  };
  auto remove_last_pin = [&]() {
    if (pin_vids.empty()) return;
    pin_vids.pop_back();
    pin_targets.pop_back();
    if (drag_pin >= int(pin_vids.size())) drag_pin = -1;
    pins_topology_dirty = true;
    dirty = true;  // next solve uses the remaining pins (weights freeze at 0 pins)
  };

  auto upload_pins = [&]() {
    std::vector<float> buf(pin_vids.size() * 3);
    for (size_t k = 0; k < pin_vids.size(); ++k) {
      buf[3 * k + 0] = float(pin_targets[k].x());
      buf[3 * k + 1] = float(pin_targets[k].y());
      buf[3 * k + 2] = float(pin_targets[k].z());
    }
    glBindBuffer(GL_ARRAY_BUFFER, pin_vbo);
    if (!buf.empty())
      glBufferSubData(GL_ARRAY_BUFFER, 0, GLsizeiptr(buf.size() * sizeof(float)), buf.data());
  };
  auto upload_candidate = [&]() {
    if (cand_vid < 0) return;
    float p[3] = {float(cand_pos.x()), float(cand_pos.y()), float(cand_pos.z())};
    glBindBuffer(GL_ARRAY_BUFFER, cand_vbo);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof p, p);
  };

  auto render_points = [&](Target& t, GLuint vao, int count, float r, float g, float b) {
    if (!t.fbo || count <= 0) return;
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, t.w, t.h);
    glUseProgram(prog_pts);
    Eigen::Matrix4d V = cam.view(), P = cam.proj(double(t.w) / t.h);
    Eigen::Matrix4f Vf = V.cast<float>(), Pf = P.cast<float>();
    glUniformMatrix4fv(uView_pts, 1, GL_FALSE, Vf.data());
    glUniformMatrix4fv(uProj_pts, 1, GL_FALSE, Pf.data());
    glUniform4f(uColor_pts, r, g, b, 1.0f);
    glDisable(GL_DEPTH_TEST);  // handles always visible
    glBindVertexArray(vao);
    glDrawArrays(GL_POINTS, 0, count);
    glBindVertexArray(0);
    glUseProgram(0);
  };

  auto render_mesh = [&](Target& t, const GpuMesh& g) {
    if (!t.fbo) return;
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, t.w, t.h);
    glClearColor(0.09f, 0.09f, 0.11f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);  // winding-agnostic, normals are view-flipped in shader
    glUseProgram(prog);
    Eigen::Matrix4d V = cam.view(), P = cam.proj(double(t.w) / t.h);
    Eigen::Matrix4f Vf = V.cast<float>(), Pf = P.cast<float>();
    glUniformMatrix4fv(uView, 1, GL_FALSE, Vf.data());
    glUniformMatrix4fv(uProj, 1, GL_FALSE, Pf.data());
    Eigen::Vector3d eye = cam.eye(), dir = (eye - cam.target).normalized();
    glUniform3f(uEye, float(dir.x()), float(dir.y()), float(dir.z()));
    glBindVertexArray(g.vao);
    glDrawElements(GL_TRIANGLES, g.index_count, GL_UNSIGNED_INT, 0);  // EBO bound in VAO
    glBindVertexArray(0);
    glDisable(GL_DEPTH_TEST);
    glUseProgram(0);
  };

  auto current_w = [&]() {
    Eigen::VectorXd w(M);
    for (int i = 0; i < M; ++i) w(i) = weights[i];
    return w;
  };

  auto recompute = [&]() {
    Eigen::VectorXd w = current_w();
    auto a = now();
    Eigen::MatrixXd X = model.linear(w);
    auto b = now();
    uploadMesh(gpu_lin, X, neutral, stage_pos, stage_nrm);
    auto c = now();
    X = model.nonlinear(w);  // pure reconstruction from w (no pin constraints in the model)
    auto d = now();
    uploadMesh(gpu_nl, X, neutral, stage_pos, stage_nrm);
    X_last = X;
    ms_linear = ms(a, b);
    ms_nonlin = ms(c, d);
  };

  auto draw_viewport = [&](const char* win_title, const char* overlay, Target& t, const GpuMesh& g,
                           ViewRect& rect) {
    ImGui::SetNextWindowSize(ImVec2(640, 800), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints(ImVec2(220, 220), ImVec2(FLT_MAX, FLT_MAX));
    ImGui::Begin(win_title, nullptr, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImVec2 sz = ImGui::GetContentRegionAvail();
    ensureTarget(t, int(sz.x), int(sz.y));  // FBO matches the image rect 1:1
    render_mesh(t, g);
    render_points(t, pin_vao, int(pin_vids.size()), 1.00f, 0.62f, 0.15f);  // confirmed pins: orange
    if (cand_vid >= 0)
      render_points(t, cand_vao, 1, 1.00f, 0.85f, 0.20f);  // candidate: yellow
    glBindFramebuffer(GL_FRAMEBUFFER, 0);  // back to default for the ImGui pass below
    ImGui::Image(ImTextureRef(ImTextureID(uintptr_t(t.tex))), sz, ImVec2(0, 1), ImVec2(1, 0));
    if (ImGui::IsItemHovered()) view_hovered = true;
    rect.org = ImGui::GetItemRectMin();
    rect.size = ImGui::GetItemRectSize();
    ImVec2 pos = rect.org + ImVec2(12, 10);
    ImGui::GetWindowDrawList()->AddText(font_big, 26.0f, pos, IM_COL32(240, 240, 245, 255), overlay);
    ImGui::End();
  };

  bool lmb_down = false;
  ImVec2 lmb_press(0, 0);
  bool lmb_on_pin = false;
  bool orbiting = false;  // RMB orbit in progress (survives cursor leaving the image)
  int frame = 0;
  // selftest countdown starts only once the window really has a size: on
  // X11/XWayland the initial configure/map arrives asynchronously after
  // glfwCreateWindow, and with vsync off 60 frames can finish in ~10ms,
  // before any UI was laid out (DisplaySize == 0 -> empty draw data).
  int ready_frames = 0;
  int exit_code = 0;
  bool selftest_deform_ok = true;  // set false if pin->weights->reconstruction fails (S>=11)
  auto t_start = std::chrono::steady_clock::now();

  while (!glfwWindowShouldClose(win)) {
    glfwPollEvents();
    ImGui_ImplOpenGL3_NewFrame();  // required: renderer per-frame update (font/texture uploads)
    ImGui_ImplGlfw_NewFrame();     // required: DisplaySize/mouse/time from GLFW -- without
    ImGui::NewFrame();             // these the UI lays out at 0x0 (black window)
    ++frame;
    if (selftest_frames && io.DisplaySize.x >= 16 && io.DisplaySize.y >= 16) {
      if (ready_frames == 0)
        VIEWER_LOG("display size %.0fx%.0f after %d frames\n", io.DisplaySize.x, io.DisplaySize.y, frame);
      ++ready_frames;
      // Headless DM exercise matched to weight-only reconstruction:
      // place candidate -> confirm (target on surface: zero displacement) ->
      // simulated drag (target off-surface): weights must become non-zero and
      // nonlinear(w) must move away from neutral -> remove last -> place +
      // confirm again so the final frames render a pin bead.
      if (ready_frames == selftest_frames * 2 / 5 || ready_frames == selftest_frames * 4 / 5 + 5) {
        place_candidate(nose_vid);
        VIEWER_LOG("selftest: place candidate (cand_vid=%d)\n", cand_vid);
      } else if (ready_frames == selftest_frames * 3 / 5 || ready_frames == selftest_frames - 3) {
        confirm_candidate();
        VIEWER_LOG("selftest: confirm -> pins=%zu\n", pin_vids.size());
      } else if (ready_frames == selftest_frames * 3 / 5 + 1) {
        pin_targets[0] += Eigen::Vector3d(0.0, 1.0, 3.0);  // simulated LMB drag
        VIEWER_LOG("selftest: simulated pin drag -> target (%.2f %.2f %.2f)\n", pin_targets[0].x(),
                   pin_targets[0].y(), pin_targets[0].z());
      } else if (ready_frames == selftest_frames * 3 / 5 + 4) {
        double wmax = 0.0, dev = 0.0;
        for (float w : weights) wmax = std::max(wmax, double(w));
        for (size_t v = 0; v < N; ++v) dev = std::max(dev, (X_last.col(int(v)) - neutral.V[v]).norm());
        selftest_deform_ok = wmax > 0.01 && dev > 0.05;
        VIEWER_LOG("selftest: after drag max_weight=%.3f max_deviation_from_neutral=%.3f -> %s\n", wmax, dev,
                   selftest_deform_ok ? "OK" : "FAIL");
      } else if (ready_frames == selftest_frames * 4 / 5) {
        remove_last_pin();
        VIEWER_LOG("selftest: remove last -> pins=%zu\n", pin_vids.size());
      }
    }

    // ---- pin drag: move target in camera image plane at pin depth
    // (pixel<->world scale derived from the image rect = FBO size)
    if (drag_pin >= 0 && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
      if (!drag_rect.valid()) drag_rect = rect_nl.valid() ? rect_nl : rect_lin;
      if ((io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f) && drag_rect.valid()) {
        Eigen::Matrix4d V = cam.view();
        double aspect = drag_rect.size.x / drag_rect.size.y;
        Eigen::Vector3d pn = pin_targets[size_t(drag_pin)];
        double depth = -(V.row(2).head<3>().dot(pn) + V(2, 3));
        double th = std::tan(45.0 * kPi / 180.0 / 2.0);
        Eigen::Vector3d right(V(0, 0), V(0, 1), V(0, 2)), up(V(1, 0), V(1, 1), V(1, 2));
        pin_targets[size_t(drag_pin)] +=
            right * (2.0 * io.MouseDelta.x / drag_rect.size.x * depth * th * aspect) +
            up * (-2.0 * io.MouseDelta.y / drag_rect.size.y * depth * th);
        pins_targets_dirty = true;
        if (enforce_pins) dirty = true;
      }
    } else if (drag_pin >= 0 && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
      drag_pin = -1;
    }

    // ---- camera: RMB drag rotates, wheel zooms (shared camera).
    // Permission is the image-hover flag (set from IsItemHovered() right after
    // each viewport's Image), NOT io.WantCaptureMouse: the docked viewport
    // windows report WantCaptureMouse over the mesh too, which used to block
    // every orbit. Over the slider panel / dock tabs / splitters the image is
    // not hovered, so ImGui keeps the mouse there. An orbit keeps running while
    // RMB stays held even after the cursor leaves the image (orbiting flag).
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Right) && view_hovered) orbiting = true;
    if (ImGui::IsMouseReleased(ImGuiMouseButton_Right)) orbiting = false;
    if ((view_hovered || orbiting) && drag_pin < 0) {
      if (orbiting && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
        cam.yaw -= io.MouseDelta.x * 0.007;
        cam.pitch += io.MouseDelta.y * 0.007;
        cam.pitch = std::clamp(cam.pitch, -1.45, 1.45);
      }
      if (io.MouseWheel != 0.0f)
        cam.dist = std::clamp(cam.dist * std::exp(-double(io.MouseWheel) * 0.12), dist_min, dist_max);
    }
    if (ImGui::IsKeyPressed(ImGuiKey_R)) {
      cam.yaw = 0.0;
      cam.pitch = 0.06;
      cam.dist = 2.2 * cam.radius;
    }

    // ---- click handling (coordinates: image rect / FBO pixels)
    {
      const ViewRect* cur = rect_at_mouse();
      if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && cur) {
        lmb_down = true;
        lmb_press = io.MousePos;
        lmb_on_pin = false;
        int idx = pick_pin(*cur, io.MousePos);
        if (idx >= 0) {  // grab: start dragging this pin (and return to active mode)
          drag_pin = idx;
          drag_rect = *cur;
          lmb_on_pin = true;
          pins_active = true;
          w_prev = current_w();
        }
      }
      if (lmb_down && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
        lmb_down = false;
        float moved = std::hypot(io.MousePos.x - lmb_press.x, io.MousePos.y - lmb_press.y);
        if (drag_pin >= 0) {
          drag_pin = -1;
          dirty = true;  // final solve at released position
        } else if (!lmb_on_pin && moved < kClickPx && cur) {
          // LMB click on mesh: place a yellow *candidate* bead (Q confirms it)
          place_candidate(pick_vertex(*cur, io.MousePos));
        }
      }
      // Q: confirm candidate as pin (setPins path); W: remove last pin.
      // Only when ImGui has no keyboard focus (no text widget active).
      if (!io.WantCaptureKeyboard) {
        if (ImGui::IsKeyPressed(ImGuiKey_Q)) confirm_candidate();
        if (ImGui::IsKeyPressed(ImGuiKey_W)) remove_last_pin();
      }
    }

    // dockspace; initial layout [300px weights | linear | non-linear] applied
    // once the main viewport actually has a size (avoids a 0-size first frame)
    static bool dock_checked = false, dock_needed = false;
    if (!dock_checked) {
      dock_checked = true;  // after first NewFrame, so ini settings are loaded
      dock_needed = ImGui::FindWindowSettingsByID(ImGui::GetID("Blendshape weights")) == nullptr;
    }
    ImGuiID dock_id = ImGui::DockSpaceOverViewport(ImGui::GetID("MainDockSpace"));
    if (dock_needed && ImGui::GetMainViewport()->Size.x > 16.0f) {
      dock_needed = false;
      ImGui::DockBuilderRemoveNode(dock_id);
      ImGui::DockBuilderAddNode(dock_id, ImGuiDockNodeFlags_DockSpace);
      ImGui::DockBuilderSetNodeSize(dock_id, ImGui::GetMainViewport()->Size);
      ImGuiID dock_left, dock_mid, dock_center, dock_right;
      ImGui::DockBuilderSplitNode(dock_id, ImGuiDir_Left, 0.20f, &dock_left, &dock_mid);
      ImGui::DockBuilderSplitNode(dock_mid, ImGuiDir_Right, 0.5f, &dock_right, &dock_center);
      ImGui::DockBuilderDockWindow("Blendshape weights", dock_left);
      ImGui::DockBuilderDockWindow("Linear combination of blendshape", dock_center);
      ImGui::DockBuilderDockWindow("Our method", dock_right);
      ImGui::DockBuilderFinish(dock_id);
    }

    // ---- weights panel
    view_hovered = false;
    ImGui::SetNextWindowSize(ImVec2(300, 800), ImGuiCond_FirstUseEver);
    ImGui::Begin("Blendshape weights");
    ImGui::Text("%d blendshapes", M);
    ImGui::SameLine();
    if (ImGui::SmallButton("reset")) {
      std::fill(weights.begin(), weights.end(), 0.0f);
      dirty = true;
    }
    ImGui::SeparatorText("direct manipulation");
    ImGui::TextDisabled("LMB place candidate · Q confirm · W remove last");
    ImGui::TextDisabled("RMB drag rotate · wheel zoom");
    if (ImGui::Checkbox("Enforce pin constraints (Eq. 5)", &enforce_pins)) {
      if (!enforce_pins)
        model.clearPins();
      else
        pins_topology_dirty = true;
      dirty = true;
    }
    if (ImGui::CollapsingHeader("Solver parameters (Eq. 2 & 5)", ImGuiTreeNodeFlags_DefaultOpen)) {
      if (ImGui::SliderFloat("beta (pin)", &beta_pin, 0.0f, 10000.0f, "%.1f",
                             ImGuiSliderFlags_Logarithmic)) {
        model.setPinBeta(double(beta_pin));
        if (enforce_pins && !pin_vids.empty()) dirty = true;
      }
      bool col_changed = false;
      if (ImGui::Checkbox("Resolve lip collisions (Eq. 5 BVH)", &resolve_collisions))
        col_changed = true;
      if (resolve_collisions) {
        if (ImGui::Checkbox("Exact collision equality (Dirichlet)", &col_hard)) col_changed = true;
        if (!col_hard && ImGui::SliderFloat("beta_col", &beta_col, 0.0f, 100000.0f, "%.1f",
                                            ImGuiSliderFlags_Logarithmic)) {
          col_changed = true;
        }
        if (ImGui::SliderFloat("col eps", &col_eps, 0.0f, 0.05f, "%.4f")) col_changed = true;
      }
      if (col_changed) {
        model.setCollisionHandling(resolve_collisions, double(col_eps), double(beta_col), col_hard);
        dirty = true;
      }
      if (model.numLinearBlendVerts() > 0) {
        char lip_label[64];
        std::snprintf(lip_label, sizeof(lip_label), "Lip linear blend (%d verts)",
                      model.numLinearBlendVerts());
        bool lip_changed = ImGui::Checkbox(lip_label, &lip_lin_blend);
        if (lip_lin_blend) {
          if (ImGui::SliderFloat("lip weight (x1000)", &lip_lin_weight, 0.0f, 10.0f, "%.3f",
                                 ImGuiSliderFlags_Logarithmic)) {
            lip_changed = true;
          }
          ImGui::TextDisabled("  lambda = %.1f (legacy 0..1 -> 0..1000)",
                              double(lip_lin_weight) * 1000.0);
        }
        if (lip_changed) {
          model.setLinearBlend(lip_lin_blend, double(lip_lin_weight) * 1000.0);
          dirty = true;
        }
      }
      if (ImGui::SliderFloat("alpha (Eq.2)", &dm_alpha, 0.0f, 2.0f, "%.3f")) {
        if (pins_active && !pin_vids.empty()) dirty = true;
      }
      if (ImGui::SliderFloat("mu (Eq.2)", &dm_mu, 0.0f, 0.1f, "%.4f",
                             ImGuiSliderFlags_Logarithmic)) {
        if (pins_active && !pin_vids.empty()) dirty = true;
      }
      if (ImGui::SmallButton("reset params")) {
        beta_pin = 100.0f;
        beta_col = 1000.0f;
        col_hard = true;
        col_eps = 0.0f;
        lip_lin_blend = false;
        lip_lin_weight = 1.0f;
        dm_alpha = 0.1f;
        dm_mu = 0.001f;
        model.setPinBeta(double(beta_pin));
        model.setCollisionHandling(resolve_collisions, double(col_eps), double(beta_col), col_hard);
        model.setLinearBlend(false, 1000.0);
        dirty = true;
      }
    }
    if (cand_vid >= 0) ImGui::Text("candidate ready: vid %d (Q to confirm)", cand_vid);
    if (pin_vids.empty()) {
      ImGui::TextUnformatted("pins: none");
    } else {
      ImGui::Text("pins: %d  [%s]", int(pin_vids.size()), pins_active ? "active" : "manual");
      ImGui::SameLine();
      if (ImGui::SmallButton(pins_active ? "manual" : "active")) pins_active = !pins_active;
      ImGui::SameLine();
      if (ImGui::SmallButton("Clear pins")) {
        pin_vids.clear();
        pin_targets.clear();
        drag_pin = -1;
        pins_active = true;
        pins_topology_dirty = true;
        dirty = true;
      }
      ImGui::SameLine();
      if (ImGui::SmallButton("re-solve")) dirty = true;
    }
    if (ImGui::BeginChild("sliders", ImVec2(0, -ImGui::GetTextLineHeightWithSpacing() * 5.5f - 10.0f))) {
      for (int i = 0; i < M; ++i) {
        ImGui::PushID(i);
        if (ImGui::SliderFloat(names[i].c_str(), &weights[i], 0.0f, 1.0f, "%.2f")) {
          dirty = true;
          pins_active = false;  // manual override; pin targets/constraints are kept
        }
        ImGui::PopID();
      }
      if (ImGui::IsKeyPressed(ImGuiKey_Z)) {
        std::fill(weights.begin(), weights.end(), 0.0f);
        dirty = true;
      }
    }
    ImGui::EndChild();
    double w_sum = 0.0;
    for (float wf : weights) w_sum += double(wf);
    ImGui::Text("sum(w):     %.2f", w_sum);
    ImGui::Text("collided:   %d verts (%d pairs)", model.lastCollidedVerts(), model.lastCollidedPairs());
    ImGui::Text("weights:    %.2f ms", ms_weights);
    ImGui::Text("linear:     %.2f ms", ms_linear);
    ImGui::Text("non-linear: %.2f ms", ms_nonlin);
    ImGui::End();

    // ---- direct-manipulation solver: while pins are active, solve weights (Eq. 2)
    // from current pin displacements (target - neutral) with previous solution as inertia
    if (pins_active && !pin_vids.empty()) {
      Eigen::MatrixXd m(int(pin_vids.size()), 3);
      for (size_t k = 0; k < pin_vids.size(); ++k)
        m.row(int(k)) = (pin_targets[k] - neutral.V[size_t(pin_vids[k])]).transpose();
      auto a = now();
      Eigen::VectorXd w =
          model.solveWeights(pin_vids, m, w_prev, double(dm_alpha), double(dm_mu));
      auto b = now();
      ms_weights = ms(a, b);
      if ((w - w_prev).norm() > 1e-5) dirty = true;
      w_prev = w;
      for (int i = 0; i < M; ++i) weights[i] = float(w(i));
    }

    if (enforce_pins) {
      if (pins_topology_dirty) {
        if (pin_vids.empty()) {
          model.clearPins();
        } else {
          Eigen::MatrixXd b(int(pin_vids.size()), 3);
          for (size_t k = 0; k < pin_vids.size(); ++k) b.row(int(k)) = pin_targets[k].transpose();
          model.setPins(pin_vids, b, double(beta_pin));
        }
        pins_topology_dirty = false;
        pins_targets_dirty = false;
        dirty = true;
      } else if (pins_targets_dirty && !pin_vids.empty()) {
        Eigen::MatrixXd b(int(pin_vids.size()), 3);
        for (size_t k = 0; k < pin_vids.size(); ++k) b.row(int(k)) = pin_targets[k].transpose();
        model.updatePinTargets(b);
        pins_targets_dirty = false;
        dirty = true;
      }
    } else {
      pins_topology_dirty = false;
      pins_targets_dirty = false;
    }

    // ---- recompute meshes only when something changed
    if (dirty) {
      recompute();
      dirty = false;
    }
    upload_pins();
    upload_candidate();

    const bool has_pins = !pin_vids.empty();
    draw_viewport("Linear combination of blendshape",
                  has_pins ? "Weights obtained by direct manipulation"
                           : "Linear combination of blendshape",
                  tgt_lin, gpu_lin, rect_lin);
    draw_viewport("Our method",
                  has_pins ? "Weights used by our method" : "Our method",
                  tgt_nl, gpu_nl, rect_nl);

    // ---- ImGui draw data onto the default framebuffer
    ImGui::Render();
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    int fbw, fbh;
    glfwGetFramebufferSize(win, &fbw, &fbh);
    glViewport(0, 0, fbw, fbh);
    glClearColor(0.06f, 0.06f, 0.07f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    // ---- selftest: verify (a) the non-linear viewport FBO actually contains
    // the mesh and (b) the back buffer contains ImGui content, then exit
    if (selftest_frames && ready_frames >= selftest_frames) {
      glcheck("frame");
      bool ok = true;
      if (tgt_nl.fbo) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, tgt_nl.fbo);
        std::vector<unsigned char> buf(size_t(tgt_nl.w) * tgt_nl.h * 4);
        glReadPixels(0, 0, tgt_nl.w, tgt_nl.h, GL_RGBA, GL_UNSIGNED_BYTE, buf.data());
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        double pct = coverage_pct(buf, 23, 23, 28, 12);  // clear color ~ (0.09,0.09,0.11)
        // pins must be visible: check the projected pixel (and a small ring) of
        // every pin is orange-ish (R high, B low) -> proves GL_POINTS beads draw
        int pins_found = 0;
        Eigen::Matrix4d V = cam.view(), P = cam.proj(double(tgt_nl.w) / tgt_nl.h);
        for (size_t k = 0; k < pin_vids.size(); ++k) {
          Eigen::Vector2d px;
          double depth = 0;
          if (!world_px(pin_targets[k], V, P, rect_nl, px, depth)) continue;
          int cx = int(px.x()), cy_gl = int(tgt_nl.h - 1 - px.y());  // readback is bottom-up
          for (int dy = -6; dy <= 6 && pins_found <= int(k); ++dy)
            for (int dx = -6; dx <= 6 && pins_found <= int(k); ++dx) {
              int x = cx + dx, y = cy_gl + dy;
              if (x < 0 || x >= tgt_nl.w || y < 0 || y >= tgt_nl.h) continue;
              const unsigned char* p = buf.data() + 4 * (size_t(y) * tgt_nl.w + x);
              if (p[0] > 180 && p[1] > 90 && p[1] < 200 && p[2] < 90) {
                ++pins_found;
                break;
              }
            }
        }
        std::printf("[selftest] mesh FBO %dx%d coverage: %.1f%% (pins=%zu, drawn=%d)\n", tgt_nl.w, tgt_nl.h,
                    pct, pin_vids.size(), pins_found);
        save_ppm("/tmp/nlbs_selftest_mesh.ppm", tgt_nl.w, tgt_nl.h, buf.data());
        ok = pct > 1.0 && pins_found == int(pin_vids.size()) && selftest_deform_ok;
      } else {
        std::printf("[selftest] mesh FBO not created!\n");
        ok = false;
      }
      {
        int w = std::max(fbw, 16), h = std::max(fbh, 16);
        std::vector<unsigned char> buf(size_t(w) * h * 4);
        glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, buf.data());
        double pct = coverage_pct(buf, 15, 15, 18, 12);  // clear color ~ (0.06,0.06,0.07)
        std::printf("[selftest] back buffer %dx%d coverage (mesh+UI): %.1f%%\n", w, h, pct);
        save_ppm("/tmp/nlbs_selftest.ppm", w, h, buf.data());
        std::printf("[selftest] screenshots: /tmp/nlbs_selftest.ppm (full UI), "
                    "/tmp/nlbs_selftest_mesh.ppm (non-linear viewport FBO)\n");
        ok = ok && pct > 20.0;  // docked windows should cover most of the window
      }
      if (!ok) exit_code = 2;
      glcheck("selftest readback");
      std::printf("[selftest] %s\n", ok ? "OK" : "FAIL");
      glfwSwapBuffers(win);
      break;
    }

    glfwSwapBuffers(win);

    if (selftest_frames && ready_frames == 0 && ms(t_start, now()) > 15000.0) {
      VIEWER_LOG("selftest FAIL: window never received a valid size within 15s\n");
      exit_code = 3;
      break;
    }
    if (selftest_frames == 0 && frame == 1) VIEWER_LOG("first frame swapped\n");
  }

  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  glfwDestroyWindow(win);
  glfwTerminate();
  return exit_code;
}
