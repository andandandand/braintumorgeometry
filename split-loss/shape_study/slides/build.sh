#!/usr/bin/env bash
# Build the static Reveal.js deck from a pinned package and the public phantom.
set -euo pipefail
out="${1:?supply an absolute path for a new output directory}"
[[ "$out" == /* ]] || { echo "Use an absolute directory" >&2; exit 1; }
mkdir "$out"
mkdir "$out/vendor"
cd "$(dirname "$0")/../.."
cp shape_study/slides/{index.html,style.css,surface.js,deck.js,results.js} "$out/"
python -m shape_study.slides.synthetic "$out/phantom.js"
vendor="$(mktemp -d)"
cd "$vendor"
npm pack --silent --ignore-scripts reveal.js@6.0.2
tar -xzf reveal.js-6.0.2.tgz
cp package/dist/reveal.{css,js} "$out/vendor/"
cp package/LICENSE "$out/vendor/reveal-LICENSE.txt"
fonts=package/css/theme/fonts/source-sans-pro
cp "$fonts"/source-sans-pro-{regular,semibold}.woff "$out/vendor/"
cp "$fonts/LICENSE" "$out/vendor/font-LICENSE.txt"
echo "Open $out/index.html"
