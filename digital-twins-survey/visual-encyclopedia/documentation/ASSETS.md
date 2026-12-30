# NeuroAtlas asset origins and licenses

The offline edition embeds five WOFF2 fonts, two browser libraries and six compressed anatomy files. A separate JavaScript bundle produces MathML at build time. The [build script](../tools/build.py) embeds all eight notices in the HTML, where they appear under **Sources & licenses**. Keep the [license directory](../licenses/) with source distributions.

## Fonts

These are unmodified Fontsource binaries. The version numbers identify the npm packages. Each package link points to the exact archive recorded at build time, and each filename in the third column is relative to that package’s `files/` directory.

| Local file in `assets/` | Font and source package | Original binary | License and credit |
|---|---|---|---|
| `inter.woff2` | [Inter · @fontsource-variable/inter 6.0.2](https://registry.npmjs.org/@fontsource-variable/inter/-/inter-6.0.2.tgz) | `inter-latin-wght-normal.woff2` | [SIL OFL 1.1](../licenses/inter.txt) · The Inter Project Authors |
| `serif.woff2` | [Source Serif 4 · @fontsource-variable/source-serif-4 6.0.3](https://registry.npmjs.org/@fontsource-variable/source-serif-4/-/source-serif-4-6.0.3.tgz) | `source-serif-4-latin-wght-normal.woff2` | [SIL OFL 1.1](../licenses/source-serif-4.txt) · The Source Serif 4 Project Authors |
| `italic.woff2` | [Source Serif 4 Italic · @fontsource-variable/source-serif-4 6.0.3](https://registry.npmjs.org/@fontsource-variable/source-serif-4/-/source-serif-4-6.0.3.tgz) | `source-serif-4-latin-wght-italic.woff2` | [SIL OFL 1.1](../licenses/source-serif-4.txt) · The Source Serif 4 Project Authors |
| `mono.woff2` | [IBM Plex Mono · @fontsource/ibm-plex-mono 6.0.2](https://registry.npmjs.org/@fontsource/ibm-plex-mono/-/ibm-plex-mono-6.0.2.tgz) | `ibm-plex-mono-latin-400-normal.woff2` | [SIL OFL 1.1](../licenses/ibm-plex-mono.txt) · IBM Corp. |
| `math.woff2` | [STIX Two Math · @fontsource/stix-two-math 6.0.0](https://registry.npmjs.org/@fontsource/stix-two-math/-/stix-two-math-6.0.0.tgz) | `stix-two-math-math-400-normal.woff2` | [SIL OFL 1.1](../licenses/stix-two-math.txt) · The STIX Fonts Project Authors |

The licenses record the reserved font names for IBM Plex and STIX. Only the local filenames changed. Inter and Source Serif 4 use the variable weight axis. IBM Plex Mono and STIX Two Math use regular weight.

## JavaScript

| Local file | Source package and original path | Function | License and credit |
|---|---|---|---|
| `assets/fflate.min.js` | [fflate 0.8.4](https://registry.npmjs.org/fflate/-/fflate-0.8.4.tgz) · `umd/index.js` | Decompresses the local anatomy data in the browser. | [MIT](../licenses/fflate.txt) · Arjun Barrett |
| `assets/three.min.js` | [three.js r160 · three 0.160.0](https://registry.npmjs.org/three/-/three-0.160.0.tgz) · `build/three.min.js` | Supplies the 3D geometry, materials and rendering API. | [MIT](../licenses/three.txt) · three.js authors |
| `tools/katex.cjs` | [KaTeX 0.19.6](https://registry.npmjs.org/katex/-/katex-0.19.6.tgz) · `dist/katex.min.js` | Node renders mathematical expressions to MathML before assembly. The offline reader receives the markup. | [MIT](../licenses/katex.txt) · Khan Academy and other contributors |

The npm installation also resolved Commander for the KaTeX command-line interface. The build calls the bundled KaTeX renderer directly. No separate Commander file or KaTeX font package is distributed.

## Reference anatomy

The source is the [McGill University ICBM 152 nonlinear symmetric 2009a atlas](https://www.mcgill.ca/bic/software/tools-data-analysis/anatomical-mri/atlases/icbm152-non-linear-2009), a population-average reference sampled at 1 mm isotropic spacing. The three converted NIfTI files came from [Nilearn’s public data directory](https://github.com/nilearn/nilearn/tree/main/nilearn/datasets/data). Their names distinguish the symmetric 2009a edition from other MNI templates. These files contain reference anatomy. No individual patient scan or tumor image was used.

**Atlas notice.** Copyright (C) 1993–2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University. The [MNI permission and disclaimer](../licenses/MNI.txt) allow use, copying, modification and distribution subject to retention of the copyright notice. Preserve the notice when sharing atlas copies, derived layers or exported views containing this anatomy.

McGill requests citations to Fonov and colleagues’ [2011 atlas paper](https://doi.org/10.1016/j.neuroimage.2010.07.033) and [2009 template report](https://doi.org/10.1016/S1053-8119%2809%2970884-5). The viewer uses its own surface extraction. The separate ANIMAL+INSECT lobe segmentation is outside this release.

### Inputs and integrity

The source path in [tools/anatomy.py](../tools/anatomy.py) follows Nilearn’s `main` branch. The SHA-256 values below identify the exact compressed inputs even if that branch changes. The script checks them before using cached or downloaded data. A mismatch requires reviewing the source revision before updating any expected value.

| Input | SHA-256 of `.nii.gz` |
|---|---|
| [T1-weighted template](https://github.com/nilearn/nilearn/blob/main/nilearn/datasets/data/mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz) | `421a10e872fd6cadae7f61d358dffbcc1795a497d61ee76c5dda2503e1a1e9e6` |
| [Gray matter map](https://github.com/nilearn/nilearn/blob/main/nilearn/datasets/data/mni_icbm152_gm_tal_nlin_sym_09a_converted.nii.gz) | `97a5ca69bd24db37a9cb7b32525e1733a209af904129bf1cd36da06d24243bed` |
| [White matter map](https://github.com/nilearn/nilearn/blob/main/nilearn/datasets/data/mni_icbm152_wm_tal_nlin_sym_09a_converted.nii.gz) | `382d92812de4744f9c86c7a0e4f680dc317a0a50e4da1f0153618a6798c7b7db` |

### Derived files in `assets/`

All six files below derive from the MNI data and carry the same [atlas notice](../licenses/MNI.txt). The builder crops the 197 × 233 × 189 input arrays to 168 × 204 × 160 cells. Coordinates increase toward right, anterior and superior. The first retained voxel center is at (−84, −120, −68) mm.

| File | Derivation | Contents |
|---|---|---|
| `volume.zlib` | Cropped T1 at 1 mm, then white and gray tissue maps sampled every other voxel along each axis | 6,854,400 uncompressed 8-bit values, first dimension varying fastest |
| `cortex.zlib` | Sum of gray and white maps capped at 255, level 120, extraction step 2 | Brain envelope, 45,054 vertices and 90,036 triangles |
| `preview.zlib` | Same field and level, step 3 | Coarser envelope, 19,551 vertices and 39,008 triangles |
| `white.zlib` | White matter map, level 120, step 2 | 68,370 vertices and 136,948 triangles |
| `gray.zlib` | Gray matter map, level 117, step 2 | 106,312 vertices and 212,860 triangles |
| `ventricles.zlib` | Central low-intensity, low-tissue region with an ellipsoidal location constraint and binary closing, level 0.43, step 1 | Approximate fluid spaces, 7,862 vertices and 15,720 triangles |

For each mesh, the builder smooths the source grid with a Gaussian of width 0.94 voxel, retains the largest above-threshold component, extracts a marching-cubes surface and performs three rounds of neighbor smoothing. It packs coordinates at 0.01 mm increments, quantized normals, a shading value and delta-coded indices. Coordinate storage precision exceeds anatomical accuracy. Thresholding and smoothing can remove small structures, close gaps and shift boundaries. The file named `cortex` represents an outer tissue envelope. The ventricular mask is a heuristic approximation. Neither is an expert anatomical delineation.

### Synthetic tissue and display limits

The [anatomy renderer](../source/brain.js) superimposes a warped Gaussian centered near (−44, 14, 31) mm. Level surfaces and prescribed scale factors illustrate necrosis, nonenhancing and enhancing tissue, infiltration, edema, a hypothetical target and a density field. Colored molecular regions are constructed examples. The illustrated day scales the field. The opacity and clipping controls change visibility. None of these operations estimates a biological growth rate, molecular state or dose prescription. The T1 planes retain the reference anatomy with no simulated tumor signal.

The [viewer](../source/anatomy.js) counts thresholded cells in the template box before applying visual clipping. Synthetic shells may extend beyond tissue boundaries, and a clipping plane can leave an open surface. The population average cannot reproduce individual anatomy, registered biopsy positions or treatment effects. The [lab notes](numerics.md) describe the separate synthetic experiments and distinguish 3D display height from anatomical depth.

## Release verification

The five font binaries, three JavaScript bundles and seven corresponding license texts matched their installed npm package files byte for byte. The MNI notice was checked against McGill’s atlas page. All three original volume hashes matched the builder. Independently cropping the original byte arrays and sampling the two tissue maps reproduced the full decompressed volume byte for byte. The five mesh headers, buffer lengths and reconstructed index ranges were checked. All thirteen runtime assets and eight license texts were present in the assembled HTML inspected for this release.

From the encyclopedia directory, the following command checks the vendored file fingerprints against this inventory on systems with `shasum`.

```sh
sed -n '/^[0-9a-f]\{64\}  /p' documentation/ASSETS.md | shasum -a 256 -c -
```

```text
68b38a2638cfa3af9d321b30c5a8c7812585641b4d7bc9a6d32a183ef097b898  assets/cortex.zlib
f1207c7b7730d0138d47f46498c8fcfbf55dcfd0a9c76aeafa3c9c1d8b0abc60  assets/fflate.min.js
2c1e5077b34d8cae3d0241324d6a2ca0a13b69bfd1d9d13d02d8a02160b855af  assets/gray.zlib
6b956daf69c81a610264f0898ea5ba954398ce3459d3bf20e17cfb2ebfd67258  assets/inter.woff2
962e8716c6a69f4c2ec1b29423d4ca05c874f0a4c070a9efb2dfb936c651f450  assets/italic.woff2
8d9f93c643a6155577bfc408686358540450ed93537b979f66441d639128e5d5  assets/math.woff2
8e78b2a9c6e08d97f5a6b1a8a3d1fd6859ee314e52eb23e5097e108e41128dbc  assets/mono.woff2
4844cc189588ac3503cb9f5c7ffc587b4b9974f492f1a528c55dc5a51bdc8ff1  assets/preview.zlib
e8000c959fb0cd87adafadd4d31f0c1eabd847b989f2c55b5104d10a56f2e2fc  assets/serif.woff2
170c6789f43217c96b3170f4b42fafe135de7f7cd48497a4218f9757ee1d49fa  assets/three.min.js
cb72a928ae0e68695880bf14000c65286a966e8e63dd591af35b8290ba07cdbb  assets/ventricles.zlib
7531f014d6c4c4f6ad5323573ad8528cd3e821424d3fd4a14b422d586f3aac21  assets/volume.zlib
4181a6cfb985f8fe9ffcac39446d33b45384ec3b3a5db5b3cb7344e3163e9178  assets/white.zlib
5915d16f84d99c3cedc8290b09da72f6f92e5dde1ba1c9859ee186aa952b66a4  licenses/MNI.txt
0a1df3a083d0c010560aa342e87959c8c1070e6fd54545741f083f22d0c8b551  licenses/fflate.txt
37784b44044a4ffd9256702b7c0982c37e5c8887ba90c6dca0479aea93dc898d  licenses/ibm-plex-mono.txt
5b9321a4298cfeb6b34354164a1c3afc3db114569984c502b9b35d988fd58c57  licenses/inter.txt
766ccc1f306c885aa45542a9846bbd0a505b27a0374f146778171c2254ce18e3  licenses/katex.txt
5f94c3fd3a23131a417ab5a0c8452de57e70c3cfb9f604d88241f7065ebf9fd9  licenses/source-serif-4.txt
0c8825913b60d858aacdb33c4ca6660a7d64b0d6464702efbb19313f5765861a  licenses/stix-two-math.txt
852e0e8699169bf9f6fdc6bda3e682d078dcbc738b5d33e74df594721bff271d  licenses/three.txt
44911655bc66ff7c0e5c0b9b60b6cc9a8f53aafee64c7e3398da672d306c5cf8  tools/katex.cjs
```
