#pragma once

#include "scene/math_types.h"
#include <string>

namespace rnl {

/// Evaluates a Radiance arithmetic/trig expression containing `t` and `PI`.
bool evaluateRadExpression(const std::string& expr, double t, double& outVal, std::string* err = nullptr);

/// Parses `rnl_scene.rad`, executing `gensup1.sh`, `gensup1a.sh`, `genworm`, `genbox`, and `xform`
/// purely from disk into strictly separated Triangle, Sphere, and LSS geometry lists.
bool loadRnlScene(const std::string& sourceDir, RnlScene& outScene, std::string* err = nullptr);

} // namespace rnl
