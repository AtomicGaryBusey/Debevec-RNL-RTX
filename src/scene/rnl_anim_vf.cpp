#include "scene/rnl_anim_vf.h"

#include <cmath>
#include <fstream>
#include <sstream>

namespace rnl {

namespace {
constexpr double kFtiny = 1e-7;
}

bool finalizeRadianceView(RnlView& view, const RnlOptrad& optrad, std::string* err) {
    Vec3 vd{view.vd[0], view.vd[1], view.vd[2]};
    double vdLen = length(vd);
    if (vdLen <= kFtiny) {
        if (err) *err = "Zero view direction in anim.vf";
        return false;
    }
    vd = vd / vdLen;
    view.vdir[0] = vd.x;
    view.vdir[1] = vd.y;
    view.vdir[2] = vd.z;

    Vec3 vu{view.vu[0], view.vu[1], view.vu[2]};
    if (length(vu) <= kFtiny) {
        if (err) *err = "Zero view up vector in anim.vf";
        return false;
    }
    vu = normalize(vu);

    Vec3 hv = cross(vd, vu);
    double hvLen = length(hv);
    if (hvLen <= kFtiny) {
        if (err) *err = "View up parallel to view direction";
        return false;
    }
    hv = hv / hvLen;
    Vec3 vv = cross(hv, vd);

    if (view.vh <= kFtiny || view.vh >= 180.0 - kFtiny || view.vv <= kFtiny || view.vv >= 180.0 - kFtiny) {
        if (err) *err = "Illegal perspective view FOV";
        return false;
    }

    const double hn2 = 2.0 * std::tan(view.vh * (kPi / 360.0));
    const double vn2 = 2.0 * std::tan(view.vv * (kPi / 360.0));
    view.hn2 = hn2 * hn2;
    view.vn2 = vn2 * vn2;

    view.hvec[0] = hv.x * hn2;
    view.hvec[1] = hv.y * hn2;
    view.hvec[2] = hv.z * hn2;
    view.vvec[0] = vv.x * vn2;
    view.vvec[1] = vv.y * vn2;
    view.vvec[2] = vv.z * vn2;

    // Radiance normaspect(): va = H / W = vn2 / hn2 for VT_PER
    const double va = vn2 / hn2;
    int xr = std::max(1, optrad.xRes);
    int yr = std::max(1, optrad.yRes);
    const double ap = (std::isfinite(optrad.pixelAspect) && optrad.pixelAspect > kFtiny)
        ? optrad.pixelAspect
        : 1.0;
    if (va * xr > ap * yr) {
        xr = std::max(1, static_cast<int>(yr / va * ap + 0.5));
    } else {
        yr = std::max(1, static_cast<int>(xr * va / ap + 0.5));
    }
    view.refWidth = xr;
    view.refHeight = yr;
    return true;
}

void computeRadianceViewRay(const RnlView& view, double xNorm, double yNorm, Vec3& outOrig, Vec3& outDir) {
    const double x = xNorm + view.hoff - 0.5;
    const double y = yNorm + view.voff - 0.5;
    Vec3 dir{
        view.vdir[0] + x * view.hvec[0] + y * view.vvec[0],
        view.vdir[1] + x * view.hvec[1] + y * view.vvec[1],
        view.vdir[2] + x * view.hvec[2] + y * view.vvec[2],
    };
    outOrig = {
        view.vp[0] + dir.x * view.vfore,
        view.vp[1] + dir.y * view.vfore,
        view.vp[2] + dir.z * view.vfore,
    };
    outDir = normalize(dir);
}

void computePixelRay(const RnlView& view, int width, int height, double px, double py, Vec3& outOrig, Vec3& outDir) {
    const double xNorm = px / static_cast<double>(width);
    const double yNorm = (static_cast<double>(height) - py) / static_cast<double>(height);
    computeRadianceViewRay(view, xNorm, yNorm, outOrig, outDir);
}

bool loadOptrad(const std::string& path, RnlOptrad& out, std::string* err) {
    std::ifstream ifs(path);
    if (!ifs) {
        if (err) *err = "Cannot open optrad: " + path;
        return false;
    }
    std::string tok;
    while (ifs >> tok) {
        if (tok == "-x") ifs >> out.xRes;
        else if (tok == "-y") ifs >> out.yRes;
        else if (tok == "-pa") ifs >> out.pixelAspect;
        else if (tok == "-pj") ifs >> out.pixelJitter;
        else if (tok == "-ab") ifs >> out.ambientBounces;
        else if (tok == "-aa") ifs >> out.ambientAccuracy;
        else if (tok == "-ad") ifs >> out.ambientDivisions;
        else if (tok == "-as") ifs >> out.ambientSupersamples;
        else if (tok == "-lr") ifs >> out.maxReflections;
        else if (tok == "-lw") ifs >> out.minWeight;
    }
    return true;
}

bool loadAnimVf(const std::string& path, const RnlOptrad& optrad, std::vector<RnlView>& outViews, std::string* err) {
    std::ifstream ifs(path);
    if (!ifs) {
        if (err) *err = "Cannot open anim.vf: " + path;
        return false;
    }
    outViews.clear();
    std::string line;
    int idx = 0;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string tok;
        RnlView v{};
        v.frameIndex = idx;
        bool hasVp = false;
        while (iss >> tok) {
            if (tok == "-vp") { iss >> v.vp[0] >> v.vp[1] >> v.vp[2]; hasVp = true; }
            else if (tok == "-vd") { iss >> v.vd[0] >> v.vd[1] >> v.vd[2]; }
            else if (tok == "-vu") { iss >> v.vu[0] >> v.vu[1] >> v.vu[2]; }
            else if (tok == "-vh") { iss >> v.vh; }
            else if (tok == "-vv") { iss >> v.vv; }
            else if (tok == "-vo") { iss >> v.vfore; }
            else if (tok == "-va") { iss >> v.vaft; }
            else if (tok == "-vs") { iss >> v.hoff; }
            else if (tok == "-vl") { iss >> v.voff; }
        }
        if (!hasVp) continue;
        if (!finalizeRadianceView(v, optrad, err)) return false;
        outViews.push_back(v);
        ++idx;
    }
    if (outViews.empty()) {
        if (err) *err = "No views parsed from anim.vf: " + path;
        return false;
    }
    return true;
}

} // namespace rnl
