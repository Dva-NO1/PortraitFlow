#pragma once

#include "portraitflow/graph.hpp"
#include "portraitflow/image.hpp"
#include "portraitflow/types.hpp"

#include <string>

namespace portraitflow {

struct FaceAnalysisResult {
    PortraitLandmarks landmarks;
    ImagePtr skin_mask;   // RGBA32F mask in [0, 1] (stored uniformly in RGBA)
    ImagePtr face_mask;   // RGBA32F face oval mask in [0, 1]
    ImagePtr cheek_mask;  // RGBA32F cheek highlight/blush mask in [0, 1]
    bool detected_by_cnn = false;
    std::string detector_backend;
};

// Deterministic synthetic portrait landmarks matching generate_synthetic_portrait geometry.
PortraitLandmarks generate_synthetic_landmarks(int32_t width, int32_t height);

// Renders a front-facing synthetic portrait with distinct facial contrast features (eyes, brows, nose, lips)
// suitable for both retouching tests and CNN face-detector verification.
ImagePtr generate_detectable_synthetic_portrait(int32_t width, int32_t height, uint32_t seed = 42);

class FaceAnalyzer {
public:
    static bool is_cnn_detector_available();
    static std::string detector_backend_info();

    // Runs real CNN face + 5-landmark detection (libfacedetection) and builds semantic masks.
    // If no face is detected and fallback_synthetic==true, fills synthetic portrait landmarks & masks
    // while accurately setting detected_by_cnn = false.
    static FaceAnalysisResult analyze(const ImageBuffer& linear_img, bool fallback_synthetic = true);
};

// Unified DAG node producing "landmarks", "skin_mask", "face_mask", and "cheek_mask" ports.
class FaceAnalysisNode : public Node {
public:
    explicit FaceAnalysisNode(std::string name = "FaceAnalysis", bool fallback_synthetic = true);

    std::vector<std::string> input_ports() const override { return {"image"}; }
    std::vector<std::string> output_ports() const override {
        return {"landmarks", "skin_mask", "face_mask", "cheek_mask"};
    }
    void execute(const NodeExecutionContext& ctx) override;
};

}  // namespace portraitflow
