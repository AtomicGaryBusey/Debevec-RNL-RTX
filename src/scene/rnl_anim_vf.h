#pragma once

#include "scene/math_types.h"
#include <string>
#include <vector>

namespace rnl {

/// Recomputes Radiance `setview()` camera basis (`vdir`, `hvec`, `vvec`, `hn2`, `vn2`)
/// and exact `normaspect()` reference pixel dimensions (`640x474` on Frame 0, `640x480` on 1..2621).
bool finalizeRadianceView(RnlView& view, const RnlOptrad& optrad, std::string* err = nullptr);

/// Computes exact Radiance `viewray(orig, dir, v, x_norm, y_norm)` where
/// `x_norm` in [0,1] left->right, `y_norm` in [0,1] bottom->top.
void computeRadianceViewRay(const RnlView& view, double xNorm, double yNorm, Vec3& outOrig, Vec3& outDir);

/// Computes ray for top-down image pixel `(px, py)` at subpixel offset `(jx, jy)` in [0,1)^2.
void computePixelRay(const RnlView& view, int width, int height, double px, double py, Vec3& outOrig, Vec3& outDir);

/// Loads `@optrad` options (`rnl_source/optrad`).
bool loadOptrad(const std::string& path, RnlOptrad& out, std::string* err = nullptr);

/// Loads all camera frames from `rnl_source/anim.vf`.
bool loadAnimVf(const std::string& path, const RnlOptrad& optrad, std::vector<RnlView>& outViews, std::string* err = nullptr);

} // namespace rnl
