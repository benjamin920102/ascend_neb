#pragma once
#include "kep1_layout.h"

namespace kep1 {
struct TileOperands {
    uint32_t left;
    uint32_t right;
    bool shared_right;
};

static __aicore__ inline TileOperands tile_operands(uint32_t tile, bool backward) {
    if (!backward)
        return {tile, tile % DenseTiles, true};

    const uint32_t nonce = tile / BackTiles;
    const uint32_t section = (tile % BackTiles) / DenseTiles;
    const uint32_t column = tile % DenseTiles;
    if (section == 2)
        return {nonce * 3 + section, DenseTiles + column, true};
    return {nonce * 3 + section, nonce * DenseTiles + column, false};
}
}
