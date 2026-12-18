#include "scene/rnl_rad_parser.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace rnl {

namespace {

class ExprParser {
public:
    ExprParser(const std::string& s, double tVal) : src_(s), t_(tVal) {}

    double parse() {
        double v = parseExpr();
        skipWs();
        if (pos_ != src_.size()) {
            throw std::runtime_error("Unexpected token at '" + src_.substr(pos_) + "'");
        }
        return v;
    }

private:
    const std::string& src_;
    size_t pos_ = 0;
    double t_;

    void skipWs() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }

    bool match(char c) {
        skipWs();
        if (pos_ < src_.size() && src_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    double parseExpr() {
        double lhs = parseTerm();
        while (true) {
            if (match('+')) lhs += parseTerm();
            else if (match('-')) lhs -= parseTerm();
            else break;
        }
        return lhs;
    }

    double parseTerm() {
        double lhs = parseFactor();
        while (true) {
            if (match('*')) lhs *= parseFactor();
            else if (match('/')) {
                double rhs = parseFactor();
                lhs /= rhs;
            } else break;
        }
        return lhs;
    }

    double parseFactor() {
        if (match('+')) return parseFactor();
        if (match('-')) return -parseFactor();
        if (match('(')) {
            double v = parseExpr();
            if (!match(')')) throw std::runtime_error("Missing ')'");
            return v;
        }
        skipWs();
        if (pos_ < src_.size() && (std::isdigit(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '.')) {
            const char* start = src_.c_str() + pos_;
            char* endPtr = nullptr;
            double v = std::strtod(start, &endPtr);
            if (endPtr == start) throw std::runtime_error("Invalid number");
            pos_ = static_cast<size_t>(endPtr - src_.c_str());
            return v;
        }
        if (pos_ < src_.size() && (std::isalpha(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '_')) {
            size_t beg = pos_;
            while (pos_ < src_.size() && (std::isalnum(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '_')) {
                ++pos_;
            }
            std::string ident = src_.substr(beg, pos_ - beg);
            if (match('(')) {
                double arg = parseExpr();
                if (!match(')')) throw std::runtime_error("Missing ')' after " + ident);
                if (ident == "sin") return std::sin(arg);
                if (ident == "cos") return std::cos(arg);
                if (ident == "tan") return std::tan(arg);
                if (ident == "sqrt") return std::sqrt(arg);
                if (ident == "abs") return std::abs(arg);
                if (ident == "exp") return std::exp(arg);
                throw std::runtime_error("Unknown function: " + ident);
            }
            if (ident == "t") return t_;
            if (ident == "PI" || ident == "pi") return kPi;
            throw std::runtime_error("Unknown identifier: " + ident);
        }
        throw std::runtime_error("Unexpected character in expression: '" + src_.substr(pos_) + "'");
    }
};

std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::vector<std::string> tokenizeShellArgs(const std::string& line) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        if (i >= line.size()) break;
        if (line[i] == '|') {
            out.emplace_back("|");
            ++i;
            continue;
        }
        std::string tok;
        while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i])) && line[i] != '|') {
            if (line[i] == '"') {
                ++i;
                while (i < line.size() && line[i] != '"') {
                    tok.push_back(line[i++]);
                }
                if (i < line.size() && line[i] == '"') ++i;
            } else {
                tok.push_back(line[i++]);
            }
        }
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

XformMatrix parseXformArgs(const std::vector<std::string>& tokens, size_t startIdx) {
    XformMatrix xf = XformMatrix::identity();
    for (size_t i = startIdx; i < tokens.size(); ++i) {
        const std::string& f = tokens[i];
        if (f == "-s" && i + 1 < tokens.size()) {
            double s = std::stod(tokens[++i]);
            xf = XformMatrix::mul(XformMatrix::scale(s), xf);
        } else if (f == "-t" && i + 3 < tokens.size()) {
            double tx = std::stod(tokens[++i]);
            double ty = std::stod(tokens[++i]);
            double tz = std::stod(tokens[++i]);
            xf = XformMatrix::mul(XformMatrix::translate(tx, ty, tz), xf);
        } else if (f == "-rx" && i + 1 < tokens.size()) {
            double deg = std::stod(tokens[++i]);
            xf = XformMatrix::mul(XformMatrix::rotateX(deg), xf);
        } else if (f == "-ry" && i + 1 < tokens.size()) {
            double deg = std::stod(tokens[++i]);
            xf = XformMatrix::mul(XformMatrix::rotateY(deg), xf);
        } else if (f == "-rz" && i + 1 < tokens.size()) {
            double deg = std::stod(tokens[++i]);
            xf = XformMatrix::mul(XformMatrix::rotateZ(deg), xf);
        }
    }
    return xf;
}

std::string substituteScriptArgs(const std::string& in, const std::vector<std::string>& args) {
    std::string out = in;
    for (int idx = static_cast<int>(args.size()); idx >= 1; --idx) {
        std::string braced = "{$" + std::to_string(idx) + "}";
        std::string bare = "$" + std::to_string(idx);
        const std::string& rep = args[static_cast<size_t>(idx - 1)];
        size_t pos = 0;
        while ((pos = out.find(braced, pos)) != std::string::npos) {
            out.replace(pos, braced.size(), rep);
            pos += rep.size();
        }
        pos = 0;
        while ((pos = out.find(bare, pos)) != std::string::npos) {
            out.replace(pos, bare.size(), rep);
            pos += rep.size();
        }
    }
    return out;
}

bool addGenBox(
    RnlScene& scene,
    const std::string& matName,
    const std::string& objName,
    double size[3],
    bool rev,
    double bevel,
    bool rounde,
    const XformMatrix& xf,
    std::string* err)
{
    int matId = scene.findMaterial(matName);
    if (matId < 0) {
        if (err) *err = "Unknown material in genbox: " + matName;
        return false;
    }

    const bool isBoxEnv = (objName == "boxenv");
    const uint32_t objFlags = isBoxEnv ? 1u : 2u;

    auto getVertex = [&](int v) -> Vec3 {
        double p[3];
        int vv = v;
        for (int i = 0; i < 3; ++i) {
            const bool maxEnd = (((vv & 01) ^ (rev ? 1 : 0)) != 0);
            if (vv & 010) {
                p[i] = maxEnd ? (size[i] - bevel) : bevel;
            } else {
                p[i] = maxEnd ? size[i] : 0.0;
            }
            vv >>= 1;
        }
        return xf.transformPoint({p[0], p[1], p[2]});
    };

    auto emitQuad = [&](int a, int b, int c, int d) {
        Vec3 pa = getVertex(a);
        Vec3 pb = getVertex(b);
        Vec3 pc = getVertex(c);
        Vec3 pd = getVertex(d);
        Vec3 nrm = normalize(cross(pb - pa, pc - pb));
        uint32_t base = static_cast<uint32_t>(scene.triVertices.size());
        auto pushV = [&](const Vec3& p) {
            RnlVertex v{};
            v.pos[0] = static_cast<float>(p.x);
            v.pos[1] = static_cast<float>(p.y);
            v.pos[2] = static_cast<float>(p.z);
            v.normal[0] = static_cast<float>(nrm.x);
            v.normal[1] = static_cast<float>(nrm.y);
            v.normal[2] = static_cast<float>(nrm.z);
            v.materialId = static_cast<uint32_t>(matId);
            v.objectFlags = objFlags;
            scene.triVertices.push_back(v);
        };
        pushV(pa); pushV(pb); pushV(pc); pushV(pd);
        scene.triIndices.push_back(base + 0);
        scene.triIndices.push_back(base + 1);
        scene.triIndices.push_back(base + 2);
        scene.triIndices.push_back(base + 0);
        scene.triIndices.push_back(base + 2);
        scene.triIndices.push_back(base + 3);
    };

    auto emitCyl = [&](int v0, int v1) {
        Vec3 p0 = getVertex(v0);
        Vec3 p1 = getVertex(v1);
        float r = static_cast<float>(bevel * xf.scaleFactor);
        RnlLssChain ch;
        ch.name = objName + ".edge";
        ch.materialId = static_cast<uint32_t>(matId);
        ch.roundedCaps = false;
        ch.vertices.push_back({static_cast<float>(p0.x), static_cast<float>(p0.y), static_cast<float>(p0.z)});
        ch.vertices.push_back({static_cast<float>(p1.x), static_cast<float>(p1.y), static_cast<float>(p1.z)});
        ch.radii.push_back(r);
        ch.radii.push_back(r);
        scene.lssChains.push_back(std::move(ch));

        RnlLssSegment seg{};
        seg.p0[0] = static_cast<float>(p0.x); seg.p0[1] = static_cast<float>(p0.y); seg.p0[2] = static_cast<float>(p0.z);
        seg.r0 = r;
        seg.p1[0] = static_cast<float>(p1.x); seg.p1[1] = static_cast<float>(p1.y); seg.p1[2] = static_cast<float>(p1.z);
        seg.r1 = r;
        seg.materialId = static_cast<uint32_t>(matId);
        seg.roundedCaps = false;
        scene.lssSegments.push_back(seg);
    };

    auto emitCornerSphere = [&](int v0) {
        Vec3 p0 = getVertex(v0);
        RnlSphere s{};
        s.center[0] = static_cast<float>(p0.x);
        s.center[1] = static_cast<float>(p0.y);
        s.center[2] = static_cast<float>(p0.z);
        s.radius = static_cast<float>(bevel * xf.scaleFactor);
        s.materialId = static_cast<uint32_t>(matId);
        s.name = objName + ".corner";
        scene.spheres.push_back(std::move(s));
    };

    if (bevel > 0.0) {
        emitQuad(051, 055, 054, 050);
        emitQuad(064, 066, 062, 060);
        emitQuad(032, 033, 031, 030);
        emitQuad(053, 052, 056, 057);
        emitQuad(065, 061, 063, 067);
        emitQuad(036, 034, 035, 037);
        if (rounde) {
            emitCyl(070, 071); emitCyl(070, 074); emitCyl(070, 072);
            emitCyl(073, 071); emitCyl(073, 072); emitCyl(073, 077);
            emitCyl(075, 071); emitCyl(075, 074); emitCyl(075, 077);
            emitCyl(076, 072); emitCyl(076, 074); emitCyl(076, 077);
            emitCornerSphere(070); emitCornerSphere(071); emitCornerSphere(072); emitCornerSphere(073);
            emitCornerSphere(074); emitCornerSphere(075); emitCornerSphere(076); emitCornerSphere(077);
        }
    } else {
        emitQuad(1, 5, 4, 0);
        emitQuad(4, 6, 2, 0);
        emitQuad(2, 3, 1, 0);
        emitQuad(3, 2, 6, 7);
        emitQuad(5, 1, 3, 7);
        emitQuad(6, 4, 5, 7);
    }

    if (isBoxEnv) {
        Vec3 c0 = xf.transformPoint({0.0, 0.0, 0.0});
        Vec3 c1 = xf.transformPoint({size[0], size[1], size[2]});
        for (int i = 0; i < 3; ++i) {
            double a = (i == 0) ? c0.x : (i == 1 ? c0.y : c0.z);
            double b = (i == 0) ? c1.x : (i == 1 ? c1.y : c1.z);
            scene.boxEnvMin[i] = static_cast<float>(std::min(a, b));
            scene.boxEnvMax[i] = static_cast<float>(std::max(a, b));
        }
        scene.boxEnvMaterialId = static_cast<uint32_t>(matId);
    }
    return true;
}

bool executeGenWorm(
    RnlScene& scene,
    const std::string& matName,
    const std::string& wormName,
    const std::string& xExpr,
    const std::string& yExpr,
    const std::string& zExpr,
    const std::string& rExpr,
    int nseg,
    const XformMatrix& xf,
    std::string* err)
{
    int matId = scene.findMaterial(matName);
    if (matId < 0 || nseg <= 0) {
        if (err) *err = "Invalid genworm parameters for " + wormName;
        return false;
    }

    RnlLssChain chain;
    chain.name = wormName;
    chain.materialId = static_cast<uint32_t>(matId);
    chain.roundedCaps = true;
    chain.vertices.reserve(static_cast<size_t>(nseg + 1));
    chain.radii.reserve(static_cast<size_t>(nseg + 1));

    for (int i = 0; i <= nseg; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(nseg);
        double vx = 0, vy = 0, vz = 0, vr = 0;
        if (!evaluateRadExpression(xExpr, t, vx, err) ||
            !evaluateRadExpression(yExpr, t, vy, err) ||
            !evaluateRadExpression(zExpr, t, vz, err) ||
            !evaluateRadExpression(rExpr, t, vr, err)) {
            return false;
        }
        Vec3 wp = xf.transformPoint({vx, vy, vz});
        float sr = static_cast<float>(vr * xf.scaleFactor);
        chain.vertices.push_back({static_cast<float>(wp.x), static_cast<float>(wp.y), static_cast<float>(wp.z)});
        chain.radii.push_back(sr);

        if (i > 0) {
            RnlLssSegment seg{};
            seg.p0[0] = chain.vertices[i - 1].x;
            seg.p0[1] = chain.vertices[i - 1].y;
            seg.p0[2] = chain.vertices[i - 1].z;
            seg.r0 = chain.radii[i - 1];
            seg.p1[0] = chain.vertices[i].x;
            seg.p1[1] = chain.vertices[i].y;
            seg.p1[2] = chain.vertices[i].z;
            seg.r1 = chain.radii[i];
            seg.materialId = static_cast<uint32_t>(matId);
            seg.roundedCaps = true;
            scene.lssSegments.push_back(seg);
        }
    }

    const Float3& a = chain.vertices.front();
    const Float3& b = chain.vertices.back();
    double d2 = (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z);
    chain.closedLoop = (d2 < 1e-8 && std::abs(chain.radii.front() - chain.radii.back()) < 1e-5f);
    scene.lssChains.push_back(std::move(chain));
    return true;
}

bool executeShScript(
    const std::string& scriptPath,
    const std::vector<std::string>& args,
    const XformMatrix& parentXform,
    RnlScene& scene,
    std::string* err)
{
    std::ifstream ifs(scriptPath);
    if (!ifs) {
        if (err) *err = "Cannot open script: " + scriptPath;
        return false;
    }

    std::string line;
    bool pendingSphereHeader = false;
    std::string sphereMat, sphereName;
    int echoStep = 0;

    while (std::getline(ifs, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        line = substituteScriptArgs(line, args);
        auto tokens = tokenizeShellArgs(line);
        if (tokens.empty()) continue;

        if (tokens[0] == "genworm" && tokens.size() >= 8) {
            XformMatrix localXf = parentXform;
            auto pipeIt = std::find(tokens.begin(), tokens.end(), "|");
            if (pipeIt != tokens.end() && (pipeIt + 1) != tokens.end() && *(pipeIt + 1) == "xform") {
                XformMatrix innerXf = parseXformArgs(tokens, static_cast<size_t>((pipeIt + 2) - tokens.begin()));
                localXf = XformMatrix::mul(parentXform, innerXf);
            }
            int nseg = std::stoi(tokens[7]);
            if (!executeGenWorm(scene, tokens[1], tokens[2], tokens[3], tokens[4], tokens[5], tokens[6], nseg, localXf, err)) {
                return false;
            }
        } else if (tokens[0] == "echo") {
            if (!pendingSphereHeader && tokens.size() >= 4 && tokens[2] == "sphere") {
                pendingSphereHeader = true;
                sphereMat = tokens[1];
                sphereName = tokens[3];
                echoStep = 0;
            } else if (pendingSphereHeader) {
                if (echoStep == 0 || echoStep == 1) {
                    ++echoStep;
                } else if (echoStep == 2 && tokens.size() >= 6) {
                    int matId = scene.findMaterial(sphereMat);
                    if (matId < 0) {
                        if (err) *err = "Unknown sphere material: " + sphereMat;
                        return false;
                    }
                    Vec3 c{std::stod(tokens[2]), std::stod(tokens[3]), std::stod(tokens[4])};
                    double r = std::stod(tokens[5]);
                    Vec3 wc = parentXform.transformPoint(c);
                    RnlSphere s{};
                    s.center[0] = static_cast<float>(wc.x);
                    s.center[1] = static_cast<float>(wc.y);
                    s.center[2] = static_cast<float>(wc.z);
                    s.radius = static_cast<float>(r * parentXform.scaleFactor);
                    s.materialId = static_cast<uint32_t>(matId);
                    s.name = sphereName;
                    scene.spheres.push_back(std::move(s));
                    pendingSphereHeader = false;
                }
            }
        }
    }
    return true;
}

} // namespace

bool evaluateRadExpression(const std::string& expr, double t, double& outVal, std::string* err) {
    try {
        ExprParser parser(expr, t);
        outVal = parser.parse();
        return std::isfinite(outVal);
    } catch (const std::exception& e) {
        if (err) *err = std::string("Expression error in '") + expr + "': " + e.what();
        return false;
    }
}

bool loadRnlScene(const std::string& sourceDir, RnlScene& outScene, std::string* err) {
    std::string radPath = sourceDir + "/rnl_scene.rad";
    std::ifstream ifs(radPath);
    if (!ifs) {
        if (err) *err = "Cannot open rnl_scene.rad: " + radPath;
        return false;
    }

    outScene = RnlScene{};
    std::unordered_map<std::string, TextureKind> modifiers;

    std::string rawLine;
    std::vector<std::string> rawLines;
    while (std::getline(ifs, rawLine)) {
        rawLines.push_back(rawLine);
    }

    auto tokenizeRadWords = [&]() {
        // Re-tokenize non-! lines for Radiance primitive blocks
        std::vector<std::string> words;
        for (const auto& l : rawLines) {
            std::string t = trim(l);
            if (t.empty() || t[0] == '#' || t[0] == '!') continue;
            // Strip inline comments? Radiance comments are whole lines starting with #, handled above.
            std::istringstream iss(t);
            std::string w;
            while (iss >> w) words.push_back(w);
        }
        return words;
    };

    // Pass 1: parse all primitive definitions (materials & colorpict modifiers)
    {
        auto w = tokenizeRadWords();
        size_t idx = 0;
        while (idx + 3 < w.size()) {
            std::string mod = w[idx++];
            std::string type = w[idx++];
            std::string ident = w[idx++];

            int nStr = std::stoi(w[idx++]);
            std::vector<std::string> sArgs(static_cast<size_t>(nStr));
            for (int i = 0; i < nStr && idx < w.size(); ++i) sArgs[static_cast<size_t>(i)] = w[idx++];

            int nInt = std::stoi(w[idx++]);
            idx += static_cast<size_t>(nInt);

            int nFloat = std::stoi(w[idx++]);
            std::vector<float> fArgs(static_cast<size_t>(nFloat));
            for (int i = 0; i < nFloat && idx < w.size(); ++i) fArgs[static_cast<size_t>(i)] = std::stof(w[idx++]);

            if (type == "colorpict") {
                TextureKind tk = TextureKind::None;
                for (const auto& s : sArgs) {
                    if (s.find("marble.hdr") != std::string::npos) tk = TextureKind::MarbleTex;
                    else if (s.find("rnl_probe.hdr") != std::string::npos) tk = TextureKind::EnvProbe;
                }
                modifiers[ident] = tk;
            } else if (type == "plastic" || type == "metal" || type == "dielectric" || type == "glow") {
                RnlMaterial m{};
                m.name = ident;
                m.modifierName = mod;
                if (modifiers.count(mod)) m.texture = modifiers[mod];
                if (type == "plastic") m.type = MaterialType::Plastic;
                else if (type == "metal") m.type = MaterialType::Metal;
                else if (type == "dielectric") m.type = MaterialType::Dielectric;
                else if (type == "glow") m.type = MaterialType::Glow;
                if (fArgs.size() >= 3) {
                    m.color[0] = fArgs[0];
                    m.color[1] = fArgs[1];
                    m.color[2] = fArgs[2];
                }
                if (m.type == MaterialType::Glow && fArgs.size() >= 4) {
                    m.maxRadius = fArgs[3];
                } else if (fArgs.size() >= 5) {
                    m.specularity = fArgs[3];
                    m.roughness = fArgs[4];
                }
                outScene.materials.push_back(std::move(m));
            }
        }
    }

    // Pass 2: execute inline `!sh` and `!genbox` commands
    for (const auto& l : rawLines) {
        std::string t = trim(l);
        if (t.empty() || t[0] != '!') continue;
        std::string cmd = trim(t.substr(1));
        auto tokens = tokenizeShellArgs(cmd);
        if (tokens.empty()) continue;

        XformMatrix xf = XformMatrix::identity();
        auto pipeIt = std::find(tokens.begin(), tokens.end(), "|");
        size_t cmdEnd = (pipeIt == tokens.end()) ? tokens.size() : static_cast<size_t>(pipeIt - tokens.begin());
        if (pipeIt != tokens.end() && (pipeIt + 1) != tokens.end() && *(pipeIt + 1) == "xform") {
            xf = parseXformArgs(tokens, static_cast<size_t>((pipeIt + 2) - tokens.begin()));
        }

        if (tokens[0] == "genbox" && cmdEnd >= 6) {
            std::string mat = tokens[1];
            std::string name = tokens[2];
            double sz[3] = {std::stod(tokens[3]), std::stod(tokens[4]), std::stod(tokens[5])};
            bool rev = false;
            bool rounde = false;
            double bevel = 0.0;
            for (size_t i = 6; i < cmdEnd; ++i) {
                if (tokens[i] == "-i") rev = true;
                else if (tokens[i] == "-r" && i + 1 < cmdEnd) { rounde = true; bevel = std::stod(tokens[++i]); }
                else if (tokens[i] == "-b" && i + 1 < cmdEnd) { rounde = false; bevel = std::stod(tokens[++i]); }
            }
            if (!addGenBox(outScene, mat, name, sz, rev, bevel, rounde, xf, err)) return false;
        } else if (tokens[0] == "sh" && cmdEnd >= 2) {
            std::string scriptPath = sourceDir + "/" + tokens[1];
            std::vector<std::string> shArgs;
            for (size_t i = 2; i < cmdEnd; ++i) shArgs.push_back(tokens[i]);
            if (!executeShScript(scriptPath, shArgs, xf, outScene, err)) return false;
        }
    }

    return true;
}

} // namespace rnl
