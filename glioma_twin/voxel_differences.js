// Compare threshold masks on the same x-fastest, low-bit-first voxel grid.
// The first mask is local. Each subsequent mask gives one comparison panel.
function voxelDifferences(masks, dimensions, origin) {
  const [nx, ny, nz] = dimensions;
  const count = nx * ny * nz;
  const bytes = Math.ceil(count / 8);
  if (masks.length < 2 || masks.some(m => m.length !== bytes)) {
    throw new Error('Masks must share one voxel grid');
  }
  const [local, ...controls] = masks;
  const pairs = controls.map(control => {
    const points = [[], []];
    for (let offset = 0; offset < bytes; offset++) {
      let changed = local[offset] ^ control[offset];
      while (changed) {
        const bit = changed & -changed;
        changed ^= bit;
        const index = 8 * offset + 31 - Math.clz32(bit);
        if (index >= count) throw new Error('Invalid voxel outside the grid');
        const row = Math.floor(index / nx);
        points[local[offset] & bit ? 0 : 1].push([
          origin[0] + index % nx,
          origin[1] + row % ny,
          origin[2] + Math.floor(row / ny)
        ]);
      }
    }
    return points.map(group => ({ points: group, count: group.length }));
  });

  // A selected voxel can become shared by all models or disappear on later
  // days. Read it directly from the masks even when no cube is drawn there.
  function membership(point) {
    const [x, y, z] = point.map((v, i) => v - origin[i]);
    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) {
      return masks.map(() => false);
    }
    const index = (z * ny + y) * nx + x;
    return masks.map(mask => Boolean(mask[index >> 3] & (1 << (index & 7))));
  }
  return { pairs, membership };
}

if (typeof module !== 'undefined' && module.exports) module.exports = voxelDifferences;
