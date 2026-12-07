#include "portraitflow/operators.hpp"

#include <stdexcept>
#include <utility>

namespace portraitflow {

FrequencyMergeNode::FrequencyMergeNode(std::string name, float opacity)
    : Node(std::move(name), "FrequencyMerge") {
    params_["opacity"] = opacity;
}

FrequencyMergeParams FrequencyMergeNode::to_merge_params() const {
    FrequencyMergeParams params;
    params.opacity = get_param_float(params_, "opacity", 1.0f);
    return params;
}

void FrequencyMergeNode::execute(const NodeExecutionContext& ctx) {
    ConstImagePtr in_low = ctx.get_input("low");
    ConstImagePtr in_high = ctx.get_input("high");
    if (!in_low || !in_high) {
        throw std::runtime_error("FrequencyMergeNode '" + name_ + "': missing 'low' or 'high' input");
    }
    if (in_low->width() != in_high->width() || in_low->height() != in_high->height()) {
        throw std::runtime_error("FrequencyMergeNode '" + name_ + "': low/high dimensions mismatch");
    }
    if (in_low->width() <= 0 || in_low->height() <= 0) {
        return;
    }

    const FrequencyMergeParams params = to_merge_params();

    ImagePtr out_img = ctx.allocate_output(in_low->width(), in_low->height());
    ctx.backend.frequency_merge(*in_low, *in_high, *out_img, params, ctx.tile_size, ctx.roi);
    ctx.outputs["image"] = std::move(out_img);
}

}  // namespace portraitflow
