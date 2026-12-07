#include "portraitflow/tiling.hpp"

#include <algorithm>

namespace portraitflow {

std::vector<Tile> TileScheduler::partition(int32_t image_width, int32_t image_height,
                                           int32_t tile_size, int32_t halo,
                                           const Rect& roi) {
    std::vector<Tile> tiles;
    if (image_width <= 0 || image_height <= 0) {
        return tiles;
    }

    const Rect target = roi.empty()
                            ? Rect{0, 0, image_width, image_height}
                            : roi.clamped(image_width, image_height);
    if (target.empty()) {
        return tiles;
    }

    const int32_t safe_halo = std::max<int32_t>(0, halo);

    if (tile_size <= 0) {
        Tile t;
        t.index = 0;
        t.output_rect = target;
        t.input_rect = target.expanded(safe_halo, image_width, image_height);
        tiles.push_back(t);
        return tiles;
    }

    const int32_t cols = (target.width + tile_size - 1) / tile_size;
    const int32_t rows = (target.height + tile_size - 1) / tile_size;
    tiles.reserve(static_cast<size_t>(cols) * static_cast<size_t>(rows));

    int32_t idx = 0;
    for (int32_t y = target.y; y < target.bottom(); y += tile_size) {
        const int32_t th = std::min<int32_t>(tile_size, target.bottom() - y);
        for (int32_t x = target.x; x < target.right(); x += tile_size) {
            const int32_t tw = std::min<int32_t>(tile_size, target.right() - x);
            Tile t;
            t.index = idx++;
            t.output_rect = Rect{x, y, tw, th};
            t.input_rect = t.output_rect.expanded(safe_halo, image_width, image_height);
            tiles.push_back(t);
        }
    }

    return tiles;
}

}  // namespace portraitflow
