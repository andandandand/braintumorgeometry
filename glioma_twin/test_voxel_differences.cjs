const test = require('node:test');
const assert = require('node:assert/strict');
const differences = require('./voxel_differences.js');

test('identical initial masks have no colored voxels', () => {
  const mask = Uint8Array.of(0x03, 0x01);
  const result = differences([mask, mask, mask], [3, 3, 1], [10, 20, 30]);
  assert.deepEqual(result.pairs.flat().map(part => part.count), [0, 0, 0, 0]);
  assert.deepEqual(result.membership([12, 22, 30]), [true, true, true]);
  assert.deepEqual(result.membership([10, 21, 30]), [false, false, false]);
});

test('each 3D location belongs to the correct side of both comparisons', () => {
  // All eight possible memberships, one in each corner of a 2 by 2 by 2 grid.
  const masks = [0xaa, 0xcc, 0xf0].map(bits => Uint8Array.of(bits));
  const { pairs, membership } = differences(masks, [2, 2, 2], [-3, 5, 7]);
  for (let i = 0; i < 8; i++) {
    const point = [(i & 1) - 3, ((i >> 1) & 1) + 5, ((i >> 2) & 1) + 7];
    const expected = [1, 2, 4].map(bit => Boolean(i & bit));
    assert.deepEqual(membership(point), expected);
    pairs.forEach(([local, other], j) => {
      const has = group => group.points.some(p => p.every((v, k) => point[k] === v));
      assert.equal(has(local), expected[0] && !expected[j + 1]);
      assert.equal(has(other), !expected[0] && expected[j + 1]);
    });
  }
  assert.deepEqual(membership([-1, 5, 7]), [false, false, false]);
});

test('non-cubic grids use the correct row and slice strides across bytes', () => {
  const a = Uint8Array.of(0x80, 0x01, 0);
  const b = Uint8Array.of(0x80, 0, 2);
  const result = differences([a, b], [3, 2, 3], [0, 0, 0]);
  assert.deepEqual(result.pairs[0].map(p => p.points), [[[2, 0, 1]], [[2, 1, 2]]]);
  assert.throws(() => differences([a, b.slice(1)], [3, 2, 3], [0, 0, 0]));
});
