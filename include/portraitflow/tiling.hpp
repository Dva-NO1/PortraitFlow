#pragma once

#include "portraitflow/types.hpp"

#include <cstdint>
#include <vector>

namespace portraitflow {

struct Tile {
    int32_t index = 0;
    Rect output_rect;
    Rect input_rect;  // output_rect expanded by halo, clamped to image bounds
};

class TileScheduler {
public:
    static std::vector<Tile> partition(int32_t image_width, int32_t image_height,
                                       int32_t tile_size, int32_t halo = 0,
                                       const Rect& roi = {});
};

}  // namespace portraitflow
