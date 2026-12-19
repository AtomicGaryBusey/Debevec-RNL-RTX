#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace rnl {

constexpr double kPi = 3.14159265358979323846;

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
};

inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

inline double length2(const Vec3& v) { return dot(v, v); }
inline double length(const Vec3& v) { return std::sqrt(length2(v)); }

inline Vec3 normalize(const Vec3& v) {
    double len = length(v);
    if (len <= 0.0) return {0.0, 0.0, 0.0};
    return v / len;
}

struct Float3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Float4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};

/// Rigid similarity transform for Radiance `xform` (-s, -t, -rx/-ry/-rz).
struct XformMatrix {
    double m[4][4] = {
        {1, 0, 0, 0},
        {0, 1, 0, 0},
        {0, 0, 1, 0},
        {0, 0, 0, 1},
    };
    double scaleFactor = 1.0;

    static XformMatrix identity() { return {}; }

    static XformMatrix scale(double s) {
        XformMatrix r;
        r.m[0][0] = s;
        r.m[1][1] = s;
        r.m[2][2] = s;
        r.scaleFactor = std::abs(s);
        return r;
    }

    static XformMatrix translate(double tx, double ty, double tz) {
        XformMatrix r;
        r.m[0][3] = tx;
        r.m[1][3] = ty;
        r.m[2][3] = tz;
        return r;
    }

    static XformMatrix rotateX(double deg) {
        double a = deg * (kPi / 180.0);
        double c = std::cos(a), s = std::sin(a);
        XformMatrix r;
        r.m[1][1] = c; r.m[1][2] = -s;
        r.m[2][1] = s; r.m[2][2] = c;
        return r;
    }

    static XformMatrix rotateY(double deg) {
        double a = deg * (kPi / 180.0);
        double c = std::cos(a), s = std::sin(a);
        XformMatrix r;
        r.m[0][0] = c;  r.m[0][2] = s;
        r.m[2][0] = -s; r.m[2][2] = c;
        return r;
    }

    static XformMatrix rotateZ(double deg) {
        double a = deg * (kPi / 180.0);
        double c = std::cos(a), s = std::sin(a);
        XformMatrix r;
        r.m[0][0] = c; r.m[0][1] = -s;
        r.m[1][0] = s; r.m[1][1] = c;
        return r;
    }

    /// Returns `lhs * rhs` (applies `rhs` first, then `lhs`).
    static XformMatrix mul(const XformMatrix& lhs, const XformMatrix& rhs) {
        XformMatrix r;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                double sum = 0.0;
                for (int k = 0; k < 4; ++k) sum += lhs.m[i][k] * rhs.m[k][j];
                r.m[i][j] = sum;
            }
        }
        r.scaleFactor = lhs.scaleFactor * rhs.scaleFactor;
        return r;
    }

    Vec3 transformPoint(const Vec3& p) const {
        return {
            m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
            m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
            m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
        };
    }
};

enum class MaterialType : uint32_t {
    Plastic = 0,
    Metal = 1,
    Dielectric = 2,
    Glow = 3,
};

enum class TextureKind : uint32_t {
    None = 0,
    MarbleTex = 1,
    EnvProbe = 2,
};

struct RnlMaterial {
    std::string name;
    std::string modifierName;
    MaterialType type = MaterialType::Plastic;
    TextureKind texture = TextureKind::None;
    float color[3] = {0.5f, 0.5f, 0.5f};
    float specularity = 0.0f; // plastic/metal rspec, dielectric IOR
    float roughness = 0.0f;   // plastic/metal rough, dielectric Hartmann
    float maxRadius = 0.0f;   // glow maxrad
};

struct RnlVertex {
    float pos[3];
    uint32_t materialId;
    float normal[3];
    uint32_t objectFlags; // bit 0: isBoxEnv, bit 1: isPedestal
};
static_assert(sizeof(RnlVertex) == 32);

struct RnlSphere {
    float center[3];
    float radius;
    uint32_t materialId;
    std::string name;
};

/// Single Hardware LSS segment with explicit endpoints and radii (VUID-compatible).
struct RnlLssSegment {
    float p0[3];
    float r0;
    float p1[3];
    float r1;
    uint32_t materialId;
    bool roundedCaps = true; // true for genworm, false for genbox edge cylinders (corner spheres handle caps)
};

/// Contiguous LSS chain for VK_NV_ray_tracing_linear_swept_spheres CHAINED_NV / SUCCESSIVE_NV.
struct RnlLssChain {
    std::string name;
    uint32_t materialId = 0;
    bool roundedCaps = true;
    bool closedLoop = false;
    std::vector<Float3> vertices;
    std::vector<float> radii;
};

struct RnlView {
    int frameIndex = 0;
    double vp[3] = {0, 0, 0};
    double vd[3] = {0, 0, 1};
    double vu[3] = {0, 1, 0};
    double vh = 45.0;
    double vv = 45.0;
    double vfore = 0.0;
    double vaft = 0.0;
    double hoff = 0.0; // -vs
    double voff = 0.0; // -vl
    // Derived setview() basis vectors (unit-length vdir; scaled hvec, vvec for VT_PER):
    double vdir[3] = {0, 0, 1};
    double hvec[3] = {1, 0, 0};
    double vvec[3] = {0, 1, 0};
    double hn2 = 0.0;
    double vn2 = 0.0;
    int refWidth = 640;
    int refHeight = 480;
};

struct RnlOptrad {
    int xRes = 640;
    int yRes = 480;
    double pixelAspect = 1.0;
    double pixelJitter = 0.7;
    int ambientBounces = 1;
    double ambientAccuracy = 0.08;
    int ambientDivisions = 1024;
    int ambientSupersamples = 512;
    int maxReflections = 12;
    double minWeight = 0.0005;
};

struct RnlScene {
    std::vector<RnlMaterial> materials;
    // Triangle BLAS geometry (separated cleanly from Spheres and LSS)
    std::vector<RnlVertex> triVertices;
    std::vector<uint32_t> triIndices;
    // Sphere BLAS geometry (10 named spheres + 8 coltop corner spheres)
    std::vector<RnlSphere> spheres;
    // LSS BLAS geometry (31 genworm chains [477 segments] + 12 coltop edge cylinders)
    std::vector<RnlLssChain> lssChains;
    std::vector<RnlLssSegment> lssSegments;
    // World-space bounding box of finite boxenv
    float boxEnvMin[3] = {-250.0f, -18.0f, -250.0f};
    float boxEnvMax[3] = {250.0f, 482.0f, 250.0f};
    uint32_t boxEnvMaterialId = 0;

    int findMaterial(const std::string& name) const {
        for (size_t i = 0; i < materials.size(); ++i) {
            if (materials[i].name == name) return static_cast<int>(i);
        }
        return -1;
    }
};

} // namespace rnl
