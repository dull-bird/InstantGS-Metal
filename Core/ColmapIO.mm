// Copyright 2026 InstantGS-Metal Contributors
// Licensed under the Apache License, Version 2.0

#include "ColmapIO.hpp"
#include "InstantGSMath.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>

#if defined(__APPLE__)
#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <dispatch/dispatch.h>
#endif

namespace fs = std::filesystem;

namespace igs {

namespace {

struct RawColmapCamera {
    uint32_t camera_id = 0;
    int model_id = 0;
    uint64_t width = 0;
    uint64_t height = 0;
    float fx = 0.0f, fy = 0.0f, cx = 0.0f, cy = 0.0f;
    float k1 = 0.0f, k2 = 0.0f, p1 = 0.0f, p2 = 0.0f;
};

struct RawColmapImage {
    uint32_t image_id = 0;
    uint32_t camera_id = 0;
    double qw = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
    double tx = 0.0, ty = 0.0, tz = 0.0;
    std::string name;
};

int colmap_model_num_params(int model_id) {
    switch (model_id) {
        case 0: return 3;  // SIMPLE_PINHOLE: f, cx, cy
        case 1: return 4;  // PINHOLE: fx, fy, cx, cy
        case 2: return 4;  // SIMPLE_RADIAL: f, cx, cy, k
        case 3: return 5;  // RADIAL: f, cx, cy, k1, k2
        case 4: return 8;  // OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
        case 5: return 8;  // OPENCV_FISHEYE
        case 6: return 12; // FULL_OPENCV
        default: return -1;
    }
}

int colmap_model_id_from_name(const std::string& name) {
    if (name == "SIMPLE_PINHOLE") return 0;
    if (name == "PINHOLE")        return 1;
    if (name == "SIMPLE_RADIAL")  return 2;
    if (name == "RADIAL")         return 3;
    if (name == "OPENCV")         return 4;
    if (name == "OPENCV_FISHEYE") return 5;
    if (name == "FULL_OPENCV")    return 6;
    return -1;
}

bool unpack_camera_intrinsics(int model_id, const std::vector<double>& p, RawColmapCamera& cam) {
    if (model_id == 0 && p.size() >= 3) {
        cam.fx = float(p[0]); cam.fy = float(p[0]);
        cam.cx = float(p[1]); cam.cy = float(p[2]);
        return true;
    }
    if (model_id == 1 && p.size() >= 4) {
        cam.fx = float(p[0]); cam.fy = float(p[1]);
        cam.cx = float(p[2]); cam.cy = float(p[3]);
        return true;
    }
    if (model_id == 2 && p.size() >= 4) {
        cam.fx = float(p[0]); cam.fy = float(p[0]);
        cam.cx = float(p[1]); cam.cy = float(p[2]);
        cam.k1 = float(p[3]);
        return true;
    }
    if (model_id == 3 && p.size() >= 5) {
        cam.fx = float(p[0]); cam.fy = float(p[0]);
        cam.cx = float(p[1]); cam.cy = float(p[2]);
        cam.k1 = float(p[3]); cam.k2 = float(p[4]);
        return true;
    }
    if ((model_id == 4 || model_id == 5 || model_id == 6) && p.size() >= 8) {
        cam.fx = float(p[0]); cam.fy = float(p[1]);
        cam.cx = float(p[2]); cam.cy = float(p[3]);
        cam.k1 = float(p[4]); cam.k2 = float(p[5]);
        cam.p1 = float(p[6]); cam.p2 = float(p[7]);
        return true;
    }
    return false;
}

bool read_cameras_bin(const fs::path& path, std::unordered_map<uint32_t, RawColmapCamera>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint64_t num_cams = 0;
    ifs.read(reinterpret_cast<char*>(&num_cams), sizeof(num_cams));
    for (uint64_t i = 0; i < num_cams; ++i) {
        RawColmapCamera c{};
        ifs.read(reinterpret_cast<char*>(&c.camera_id), sizeof(c.camera_id));
        ifs.read(reinterpret_cast<char*>(&c.model_id), sizeof(c.model_id));
        ifs.read(reinterpret_cast<char*>(&c.width), sizeof(c.width));
        ifs.read(reinterpret_cast<char*>(&c.height), sizeof(c.height));
        int np = colmap_model_num_params(c.model_id);
        if (np < 0) return false;
        std::vector<double> params(size_t(np), 0.0);
        ifs.read(reinterpret_cast<char*>(params.data()), std::streamsize(size_t(np) * sizeof(double)));
        if (!ifs || !unpack_camera_intrinsics(c.model_id, params, c)) return false;
        out[c.camera_id] = c;
    }
    return true;
}

bool read_cameras_txt(const fs::path& path, std::unordered_map<uint32_t, RawColmapCamera>& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        RawColmapCamera c{};
        std::string model_str;
        iss >> c.camera_id >> model_str >> c.width >> c.height;
        c.model_id = colmap_model_id_from_name(model_str);
        if (c.model_id < 0) return false;
        std::vector<double> params;
        double v = 0.0;
        while (iss >> v) params.push_back(v);
        if (!unpack_camera_intrinsics(c.model_id, params, c)) return false;
        out[c.camera_id] = c;
    }
    return !out.empty();
}

bool read_images_bin(const fs::path& path, std::vector<RawColmapImage>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint64_t num_imgs = 0;
    ifs.read(reinterpret_cast<char*>(&num_imgs), sizeof(num_imgs));
    out.reserve(size_t(num_imgs));
    for (uint64_t i = 0; i < num_imgs; ++i) {
        RawColmapImage im{};
        ifs.read(reinterpret_cast<char*>(&im.image_id), sizeof(im.image_id));
        ifs.read(reinterpret_cast<char*>(&im.qw), sizeof(double));
        ifs.read(reinterpret_cast<char*>(&im.qx), sizeof(double));
        ifs.read(reinterpret_cast<char*>(&im.qy), sizeof(double));
        ifs.read(reinterpret_cast<char*>(&im.qz), sizeof(double));
        ifs.read(reinterpret_cast<char*>(&im.tx), sizeof(double));
        ifs.read(reinterpret_cast<char*>(&im.ty), sizeof(double));
        ifs.read(reinterpret_cast<char*>(&im.tz), sizeof(double));
        ifs.read(reinterpret_cast<char*>(&im.camera_id), sizeof(im.camera_id));
        char ch = 0;
        while (ifs.get(ch) && ch != '\0') {
            im.name.push_back(ch);
        }
        uint64_t num_pts2d = 0;
        ifs.read(reinterpret_cast<char*>(&num_pts2d), sizeof(num_pts2d));
        // Skip 2D keypoints: (double x, double y, uint64_t point3D_id) = 24 bytes each
        ifs.seekg(std::streamoff(num_pts2d * 24ull), std::ios::cur);
        if (!ifs) return false;
        out.push_back(std::move(im));
    }
    return true;
}

bool read_images_txt(const fs::path& path, std::vector<RawColmapImage>& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        RawColmapImage im{};
        if (!(iss >> im.image_id >> im.qw >> im.qx >> im.qy >> im.qz
                  >> im.tx >> im.ty >> im.tz >> im.camera_id >> im.name)) {
            continue;
        }
        out.push_back(std::move(im));
        // Second line per image holds 2D keypoints; consume and skip it
        std::getline(ifs, line);
    }
    return !out.empty();
}

bool read_points3d_bin(const fs::path& path, std::vector<ColmapPoint3D>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint64_t num_pts = 0;
    ifs.read(reinterpret_cast<char*>(&num_pts), sizeof(num_pts));
    out.reserve(size_t(num_pts));
    for (uint64_t i = 0; i < num_pts; ++i) {
        uint64_t pt_id = 0;
        double xyz[3] = {};
        uint8_t rgb[3] = {};
        double err = 0.0;
        uint64_t track_len = 0;
        ifs.read(reinterpret_cast<char*>(&pt_id), sizeof(pt_id));
        ifs.read(reinterpret_cast<char*>(xyz), sizeof(xyz));
        ifs.read(reinterpret_cast<char*>(rgb), sizeof(rgb));
        ifs.read(reinterpret_cast<char*>(&err), sizeof(err));
        ifs.read(reinterpret_cast<char*>(&track_len), sizeof(track_len));
        // Track entries: (uint32 image_id, uint32 point2D_idx) = 8 bytes each
        ifs.seekg(std::streamoff(track_len * 8ull), std::ios::cur);
        if (!ifs) return false;
        if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) continue;

        ColmapPoint3D p{};
        p.x = float(xyz[0]); p.y = float(xyz[1]); p.z = float(xyz[2]);
        p.r = float(rgb[0]) / 255.0f;
        p.g = float(rgb[1]) / 255.0f;
        p.b = float(rgb[2]) / 255.0f;
        p.init_log_scale = -3.5f;
        out.push_back(p);
    }
    return true;
}

bool read_points3d_txt(const fs::path& path, std::vector<ColmapPoint3D>& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        uint64_t pt_id = 0;
        double x = 0.0, y = 0.0, z = 0.0;
        int r = 128, g = 128, b = 128;
        if (!(iss >> pt_id >> x >> y >> z >> r >> g >> b)) continue;
        ColmapPoint3D p{};
        p.x = float(x); p.y = float(y); p.z = float(z);
        p.r = float(r) / 255.0f;
        p.g = float(g) / 255.0f;
        p.b = float(b) / 255.0f;
        p.init_log_scale = -3.5f;
        out.push_back(p);
    }
    return true;
}

// Area/box downsample RGB float image from (src_w, src_h) to (dst_w, dst_h)
void box_downsample_rgb(
    const std::vector<float>& src,
    uint32_t src_w, uint32_t src_h,
    uint32_t dst_w, uint32_t dst_h,
    std::vector<float>& dst)
{
    dst.assign(size_t(dst_w) * dst_h * 3u, 0.0f);
    float scale_x = float(src_w) / float(dst_w);
    float scale_y = float(src_h) / float(dst_h);

    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        uint32_t sy0 = uint32_t(std::floor(float(dy) * scale_y));
        uint32_t sy1 = std::min(src_h, std::max(sy0 + 1u, uint32_t(std::ceil(float(dy + 1u) * scale_y))));
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            uint32_t sx0 = uint32_t(std::floor(float(dx) * scale_x));
            uint32_t sx1 = std::min(src_w, std::max(sx0 + 1u, uint32_t(std::ceil(float(dx + 1u) * scale_x))));

            float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f;
            uint32_t cnt = 0u;
            for (uint32_t sy = sy0; sy < sy1; ++sy) {
                for (uint32_t sx = sx0; sx < sx1; ++sx) {
                    size_t idx = (size_t(sy) * src_w + sx) * 3u;
                    acc_r += src[idx + 0u];
                    acc_g += src[idx + 1u];
                    acc_b += src[idx + 2u];
                    cnt += 1u;
                }
            }
            float inv = 1.0f / float(std::max(1u, cnt));
            size_t out_idx = (size_t(dy) * dst_w + dx) * 3u;
            dst[out_idx + 0u] = acc_r * inv;
            dst[out_idx + 1u] = acc_g * inv;
            dst[out_idx + 2u] = acc_b * inv;
        }
    }
}

// Sort COLMAP points by 30-bit 3D Morton Z-order over robust [1%, 99%] percentile bounds,
// then estimate exact Euclidean 3-NN log-scales using a pointer-free balanced 3D KD-tree
// with a distance-proportional angular upper clamp (preserves distant sky coverage while
// preventing near-camera blurry pancake floaters).
struct KdFlatNode {
    uint32_t pt_idx = 0u;
    uint8_t  axis   = 0u;
    float    split  = 0.0f;
};

inline float point_axis(const ColmapPoint3D& p, uint8_t axis) {
    return (axis == 0u) ? p.x : ((axis == 1u) ? p.y : p.z);
}

void build_kd_subtree(
    const std::vector<ColmapPoint3D>& pts,
    std::vector<uint32_t>& indices,
    std::vector<KdFlatNode>& nodes,
    size_t lo,
    size_t hi)
{
    if (lo >= hi) return;
    float min_x = 1e30f, min_y = 1e30f, min_z = 1e30f;
    float max_x = -1e30f, max_y = -1e30f, max_z = -1e30f;
    for (size_t k = lo; k < hi; ++k) {
        const ColmapPoint3D& p = pts[indices[k]];
        min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
        min_y = std::min(min_y, p.y); max_y = std::max(max_y, p.y);
        min_z = std::min(min_z, p.z); max_z = std::max(max_z, p.z);
    }
    const float ex = max_x - min_x;
    const float ey = max_y - min_y;
    const float ez = max_z - min_z;
    const uint8_t axis = (ex >= ey && ex >= ez) ? 0u : ((ey >= ez) ? 1u : 2u);
    const size_t mid = lo + (hi - lo) / 2u;

    std::nth_element(
        indices.begin() + std::ptrdiff_t(lo),
        indices.begin() + std::ptrdiff_t(mid),
        indices.begin() + std::ptrdiff_t(hi),
        [&](uint32_t a, uint32_t b) {
            return point_axis(pts[a], axis) < point_axis(pts[b], axis);
        });

    const uint32_t p_idx = indices[mid];
    nodes[mid] = KdFlatNode{p_idx, axis, point_axis(pts[p_idx], axis)};
    build_kd_subtree(pts, indices, nodes, lo, mid);
    build_kd_subtree(pts, indices, nodes, mid + 1u, hi);
}

void query_kd_3nn(
    const std::vector<ColmapPoint3D>& pts,
    const std::vector<KdFlatNode>& nodes,
    size_t lo,
    size_t hi,
    uint32_t query_idx,
    const ColmapPoint3D& q,
    float& best1,
    float& best2,
    float& best3)
{
    if (lo >= hi) return;
    const size_t mid = lo + (hi - lo) / 2u;
    const KdFlatNode& node = nodes[mid];

    if (node.pt_idx != query_idx) {
        const ColmapPoint3D& p = pts[node.pt_idx];
        const float dx = q.x - p.x;
        const float dy = q.y - p.y;
        const float dz = q.z - p.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 1e-16f) {
            if (d2 < best1) { best3 = best2; best2 = best1; best1 = d2; }
            else if (d2 < best2) { best3 = best2; best2 = d2; }
            else if (d2 < best3) { best3 = d2; }
        }
    }

    const float diff = point_axis(q, node.axis) - node.split;
    if (diff <= 0.0f) {
        query_kd_3nn(pts, nodes, lo, mid, query_idx, q, best1, best2, best3);
        if (diff * diff < best3) {
            query_kd_3nn(pts, nodes, mid + 1u, hi, query_idx, q, best1, best2, best3);
        }
    } else {
        query_kd_3nn(pts, nodes, mid + 1u, hi, query_idx, q, best1, best2, best3);
        if (diff * diff < best3) {
            query_kd_3nn(pts, nodes, lo, mid, query_idx, q, best1, best2, best3);
        }
    }
}

void sort_morton_and_estimate_point_scales(
    std::vector<ColmapPoint3D>& pts,
    const float scene_center[3],
    float scene_extent)
{
    (void)scene_center;
    (void)scene_extent;
    if (pts.size() < 4) return;
    sort_points_morton63(pts);

    const size_t n = pts.size();
    std::vector<uint32_t> indices(n);
    for (size_t i = 0; i < n; ++i) indices[i] = uint32_t(i);
    std::vector<KdFlatNode> nodes(n);
    build_kd_subtree(pts, indices, nodes, 0u, n);

    // Exact official InstantGS initialization (storage_kernels.cu createFromPcdCUDA):
    // scale = log(sqrt(max(mean_d2, 1e-7f))) with NO distance clamping!
    constexpr float kMinDist2 = 1e-7f;
    for (size_t i = 0; i < n; ++i) {
        float best1 = 1e30f, best2 = 1e30f, best3 = 1e30f;
        query_kd_3nn(pts, nodes, 0u, n, uint32_t(i), pts[i], best1, best2, best3);

        float dist2_sum = 0.0f;
        int   cnt = 0;
        if (best1 < 1e29f) { dist2_sum += best1; ++cnt; }
        if (best2 < 1e29f) { dist2_sum += best2; ++cnt; }
        if (best3 < 1e29f) { dist2_sum += best3; ++cnt; }
        const float mean_d2 = (cnt > 0) ? (dist2_sum / float(cnt)) : kMinDist2;
        pts[i].init_log_scale = std::log(std::sqrt(std::max(mean_d2, kMinDist2)));
    }
}

IGSCameraParams scale_camera_min16(const IGSCameraParams& base, float factor) {
    IGSCameraParams c = scale_camera_pyramid(base, factor);
    if (c.width < 16u || c.height < 16u) {
        float up = std::max(16.0f / float(std::max(1u, base.width)),
                            16.0f / float(std::max(1u, base.height)));
        c = scale_camera_pyramid(base, std::min(1.0f, std::max(factor, up)));
    }
    return c;
}

#if defined(__APPLE__)
bool decode_image_apple_imageio(
    const std::string& path,
    int max_dim,
    std::vector<float>& out_rgb,
    uint32_t& out_w,
    uint32_t& out_h)
{
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault,
        reinterpret_cast<const UInt8*>(path.c_str()),
        CFIndex(path.size()),
        false);
    if (!url) return false;

    CGImageSourceRef src = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    if (!src) return false;

    CGImageRef cg_img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!cg_img) return false;

    size_t orig_w = CGImageGetWidth(cg_img);
    size_t orig_h = CGImageGetHeight(cg_img);
    if (orig_w == 0 || orig_h == 0) {
        CGImageRelease(cg_img);
        return false;
    }

    size_t target_w = orig_w;
    size_t target_h = orig_h;
    if (max_dim > 0 && int(std::max(orig_w, orig_h)) > max_dim) {
        double ratio = double(max_dim) / double(std::max(orig_w, orig_h));
        target_w = std::max<size_t>(1, size_t(std::lround(double(orig_w) * ratio)));
        target_h = std::max<size_t>(1, size_t(std::lround(double(orig_h) * ratio)));
    }

    std::vector<uint8_t> rgba8(target_w * target_h * 4u, 0u);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba8.data(),
        target_w,
        target_h,
        8,
        target_w * 4u,
        cs,
        CGBitmapInfo(uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big)));
    CGColorSpaceRelease(cs);

    if (!ctx) {
        CGImageRelease(cg_img);
        return false;
    }

    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, CGFloat(target_w), CGFloat(target_h)), cg_img);
    CGContextRelease(ctx);
    CGImageRelease(cg_img);

    out_w = uint32_t(target_w);
    out_h = uint32_t(target_h);
    out_rgb.resize(target_w * target_h * 3u);
    const float inv255 = 1.0f / 255.0f;
    for (size_t p = 0; p < target_w * target_h; ++p) {
        out_rgb[p * 3u + 0u] = float(rgba8[p * 4u + 0u]) * inv255;
        out_rgb[p * 3u + 1u] = float(rgba8[p * 4u + 1u]) * inv255;
        out_rgb[p * 3u + 2u] = float(rgba8[p * 4u + 2u]) * inv255;
    }
    return true;
}
#endif

} // namespace

bool load_colmap_dataset(
    const std::string& scene_dir,
    bool eval_split,
    int max_image_dim,
    ColmapDataset& out_dataset,
    std::string* out_error)
{
    out_dataset = ColmapDataset{};
    fs::path root(scene_dir);
    fs::path sparse_dir;

    const std::array<fs::path, 3> candidates = {
        root / "sparse" / "0",
        root / "sparse",
        root
    };
    for (const auto& c : candidates) {
        if (fs::exists(c / "cameras.bin") || fs::exists(c / "cameras.txt")) {
            sparse_dir = c;
            break;
        }
    }
    if (sparse_dir.empty()) {
        if (out_error) *out_error = "No COLMAP sparse reconstruction found under: " + scene_dir;
        return false;
    }

    fs::path images_dir = root / "images";
    if (!fs::exists(images_dir)) {
        images_dir = root;
    }

    std::unordered_map<uint32_t, RawColmapCamera> raw_cams;
    std::vector<RawColmapImage> raw_imgs;

    bool ok_cam = fs::exists(sparse_dir / "cameras.bin")
        ? read_cameras_bin(sparse_dir / "cameras.bin", raw_cams)
        : read_cameras_txt(sparse_dir / "cameras.txt", raw_cams);
    if (!ok_cam || raw_cams.empty()) {
        if (out_error) *out_error = "Failed to parse COLMAP cameras in: " + sparse_dir.string();
        return false;
    }

    bool ok_img = fs::exists(sparse_dir / "images.bin")
        ? read_images_bin(sparse_dir / "images.bin", raw_imgs)
        : read_images_txt(sparse_dir / "images.txt", raw_imgs);
    if (!ok_img || raw_imgs.empty()) {
        if (out_error) *out_error = "Failed to parse COLMAP images in: " + sparse_dir.string();
        return false;
    }

    if (fs::exists(sparse_dir / "points3D.bin")) {
        read_points3d_bin(sparse_dir / "points3D.bin", out_dataset.points3d);
    } else if (fs::exists(sparse_dir / "points3D.txt")) {
        read_points3d_txt(sparse_dir / "points3D.txt", out_dataset.points3d);
    }

    // Standard Mip-NeRF360 / Tanks & Temples convention: sort lexicographically by image_name
    std::sort(raw_imgs.begin(), raw_imgs.end(), [](const RawColmapImage& a, const RawColmapImage& b) {
        return a.name < b.name;
    });

    out_dataset.frames.resize(raw_imgs.size());
    double cam_center_sum[3] = {0.0, 0.0, 0.0};
    std::vector<std::array<float, 3>> cam_centers(raw_imgs.size());

    for (size_t i = 0; i < raw_imgs.size(); ++i) {
        const auto& im = raw_imgs[i];
        auto it = raw_cams.find(im.camera_id);
        if (it == raw_cams.end()) {
            if (out_error) *out_error = "Image references missing COLMAP camera ID";
            return false;
        }
        const RawColmapCamera& rc = it->second;

        // Normalize quaternion (qw, qx, qy, qz) -> world-to-camera rotation R
        double qn = std::sqrt(im.qw * im.qw + im.qx * im.qx + im.qy * im.qy + im.qz * im.qz);
        double w = im.qw / qn, x = im.qx / qn, y = im.qy / qn, z = im.qz / qn;

        IGSCameraParams base{};
        base.r00 = float(1.0 - 2.0 * (y * y + z * z));
        base.r01 = float(2.0 * (x * y - w * z));
        base.r02 = float(2.0 * (x * z + w * y));
        base.r10 = float(2.0 * (x * y + w * z));
        base.r11 = float(1.0 - 2.0 * (x * x + z * z));
        base.r12 = float(2.0 * (y * z - w * x));
        base.r20 = float(2.0 * (x * z - w * y));
        base.r21 = float(2.0 * (y * z + w * x));
        base.r22 = float(1.0 - 2.0 * (x * x + y * y));

        base.tx = float(im.tx);
        base.ty = float(im.ty);
        base.tz = float(im.tz);

        // Camera world center C = -R^T * t
        base.cam_x = -(base.r00 * base.tx + base.r10 * base.ty + base.r20 * base.tz);
        base.cam_y = -(base.r01 * base.tx + base.r11 * base.ty + base.r21 * base.tz);
        base.cam_z = -(base.r02 * base.tx + base.r12 * base.ty + base.r22 * base.tz);

        base.width   = uint32_t(rc.width);
        base.height  = uint32_t(rc.height);
        base.fx      = rc.fx;
        base.fy      = rc.fy;
        // Convert COLMAP top-left corner origin (pixel (0,0) center at (0.5, 0.5))
        // to integer pixel-center coordinates (pixel (0,0) center at (0.0, 0.0)).
        base.cx      = rc.cx - 0.5f;
        base.cy      = rc.cy - 0.5f;
        base.tan_fovx = float(rc.width) / (2.0f * std::max(1.0f, rc.fx));
        base.tan_fovy = float(rc.height) / (2.0f * std::max(1.0f, rc.fy));
        base.z_near  = IGS_NEAR_PLANE;
        base.z_far   = 2000.0f;
        base.tiles_x = (base.width + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
        base.tiles_y = (base.height + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;

        ColmapFrame& frame = out_dataset.frames[i];
        frame.image_name = im.name;
        frame.image_path = (images_dir / im.name).string();
        frame.is_eval_holdout = (eval_split && (i % 8u == 0u));
        frame.pyramid_cams[3] = base;
        frame.pyramid_cams[2] = scale_camera_min16(base, 0.5f);
        frame.pyramid_cams[1] = scale_camera_min16(base, 0.25f);
        frame.pyramid_cams[0] = scale_camera_min16(base, 0.125f);

        if (frame.is_eval_holdout) {
            out_dataset.eval_indices.push_back(uint32_t(i));
        } else {
            out_dataset.train_indices.push_back(uint32_t(i));
        }

        cam_centers[i] = {base.cam_x, base.cam_y, base.cam_z};
        cam_center_sum[0] += base.cam_x;
        cam_center_sum[1] += base.cam_y;
        cam_center_sum[2] += base.cam_z;
    }

    double inv_nc = 1.0 / double(raw_imgs.size());
    out_dataset.scene_center[0] = float(cam_center_sum[0] * inv_nc);
    out_dataset.scene_center[1] = float(cam_center_sum[1] * inv_nc);
    out_dataset.scene_center[2] = float(cam_center_sum[2] * inv_nc);

    float max_cam_dist = 1.0f;
    for (const auto& cc : cam_centers) {
        float dx = cc[0] - out_dataset.scene_center[0];
        float dy = cc[1] - out_dataset.scene_center[1];
        float dz = cc[2] - out_dataset.scene_center[2];
        max_cam_dist = std::max(max_cam_dist, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    out_dataset.scene_extent = 1.1f * max_cam_dist;
    sort_morton_and_estimate_point_scales(out_dataset.points3d, out_dataset.scene_center, out_dataset.scene_extent);

#if defined(__APPLE__)
    // Parallel zero-Python image decoding via GCD + ImageIO + 3-level progressive pyramid build
    __block bool decode_failed = false;
    ColmapFrame* frames_ptr = out_dataset.frames.data();
    const size_t num_frames = out_dataset.frames.size();

    dispatch_apply(num_frames, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
        ColmapFrame& fr = frames_ptr[idx];
        uint32_t dec_w = 0, dec_h = 0;
        if (!decode_image_apple_imageio(fr.image_path, max_image_dim, fr.pyramid_rgb[3], dec_w, dec_h)) {
            decode_failed = true;
            return;
        }
        // Rescale exact (fx, fy, cx, cy) if actual decoded image differs from COLMAP camera resolution
        IGSCameraParams full_cam = fr.pyramid_cams[3];
        if (dec_w != full_cam.width || dec_h != full_cam.height) {
            float sx = float(dec_w) / float(full_cam.width);
            float sy = float(dec_h) / float(full_cam.height);
            full_cam.width    = dec_w;
            full_cam.height   = dec_h;
            full_cam.fx      *= sx;
            full_cam.fy      *= sy;
            full_cam.cx       = (full_cam.cx + 0.5f) * sx - 0.5f;
            full_cam.cy       = (full_cam.cy + 0.5f) * sy - 0.5f;
            full_cam.tan_fovx = float(dec_w) / (2.0f * std::max(1.0f, full_cam.fx));
            full_cam.tan_fovy = float(dec_h) / (2.0f * std::max(1.0f, full_cam.fy));
            full_cam.tiles_x  = (dec_w + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
            full_cam.tiles_y  = (dec_h + IGS_TILE_SIZE - 1u) / IGS_TILE_SIZE;
            fr.pyramid_cams[3] = full_cam;
        }
        fr.pyramid_cams[2] = scale_camera_min16(full_cam, 0.5f);
        fr.pyramid_cams[1] = scale_camera_min16(full_cam, 0.25f);
        fr.pyramid_cams[0] = scale_camera_min16(full_cam, 0.125f);

        box_downsample_rgb(
            fr.pyramid_rgb[3], full_cam.width, full_cam.height,
            fr.pyramid_cams[2].width, fr.pyramid_cams[2].height,
            fr.pyramid_rgb[2]);
        box_downsample_rgb(
            fr.pyramid_rgb[2], fr.pyramid_cams[2].width, fr.pyramid_cams[2].height,
            fr.pyramid_cams[1].width, fr.pyramid_cams[1].height,
            fr.pyramid_rgb[1]);
        box_downsample_rgb(
            fr.pyramid_rgb[1], fr.pyramid_cams[1].width, fr.pyramid_cams[1].height,
            fr.pyramid_cams[0].width, fr.pyramid_cams[0].height,
            fr.pyramid_rgb[0]);
    });

    if (decode_failed) {
        if (out_error) *out_error = "Failed to decode one or more scene images via ImageIO";
        return false;
    }
#else
    (void)max_image_dim;
    (void)box_downsample_rgb;
#endif

    return true;
}

} // namespace igs
