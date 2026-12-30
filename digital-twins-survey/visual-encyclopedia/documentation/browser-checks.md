# Offline browser checks

The test opened the assembled index.html directly in a fresh Chrome 159.0.8154.113 profile under Playwright. Network access was disabled before loading the file. The run used software graphics and disposable browser storage.

**15 of 15 checks passed.**

| Area | Result | Observation |
| --- | --- | --- |
| All dictionary entries, illustrations and evidence links | Pass | 372 mounted entries, figure controls and quiz answers, 372 rendered scenes, 48 interactive equations |
| Entry camera, transparency, enlargement and exports | Pass | Camera reset, 40% opacity, enlarged scene and two offline image downloads |
| Dictionary filters and keyboard search | Pass | Domain, depth, letter, no match, reset, / and Ctrl+K |
| Research frameworks and six benchmark tasks | Pass | 17 code counts checked against embedded study records, plus combined filters |
| Evidence, computational methods and source exports | Pass | 155 studies, 49 method records, 12 datasets, 20 trial links and 20 background sources |
| Equation index, unit lookups and acronyms | Pass | 48 MathML formulas, 197 symbol definitions |
| Curated and custom comparisons | Pass | 39 presets, linked controls, arbitrary term pairing |
| 3D graph navigation, filters and camera | Pass | 372 connected local graphs, global view, recentering, pointer drag, synthetic pinch, wheel, arrows, zoom, reset and opacity |
| Learning paths, assessments and feedback | Pass | All eight paths, one scored assessment, incorrect and correct feedback, four practice modes and a scheduled card |
| Bookmarks, local notes and portable progress | Pass | Reload, JSON backup, rejected malformed import and clean-profile restoration |
| Theme, modes, keyboard and accessibility preferences | Pass | Dark theme, display size, contrast, reduced motion and all four modes |
| Twelve interactive laboratories | Pass | Each lab opened with three prompts and live parameter controls |
| Anatomy display, camera and linked measurements | Pass | 15 layers, six presets, camera navigation, MRI controls, opacity, 5 mm distance, clipping and PNG export |
| Phone viewport, navigation and layout | Pass | 16 routes at 390 × 844 CSS pixels without document overflow |
| Browser errors and external requests | Pass | Zero script errors, console errors or HTTP requests |

## Reproduce

With Chrome and Playwright installed, run `node tests/integration.cjs --report` from the visual-encyclopedia directory. The optional report flag refreshes this file. Set `ATLAS_ALL_SCENES=1` to wait for every individual scene to paint instead of sampling one per domain.

The full dictionary pass uses the public hash router. Interaction checks use the assembled page and its controls. An offline run cannot verify external web destinations. The checks cover interface behavior and content linkage, and leave scientific review and physical-device testing to separate evaluations.
