"""Build a standalone paired 3D report from private simulation archives."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
from skimage.measure import find_contours

from .anatomy_stats import LESIONS
from .prepare_anatomy import fingerprint
from .native_report import render


def outline(region):
    """Trace voxel boundaries with a one-pixel exterior, including closed holes."""
    curves = find_contours(np.pad(region.astype('u1'), 1), .5)
    return ''.join('M' + ' '.join(f'{x-.5:g},{y-.5:g}' for y,x in loop) + 'Z' for loop in curves)


def view(archive, offset=None):
    with np.load(archive, allow_pickle=False) as data:
        if float(data['spacing']) != 1 or not np.array_equal(data['days'], [0,7,14,28,56]):
            raise ValueError("Unexpected grid or time points")
        labels, fields = data['labels'], data['hybrid']
        if fields.shape != (5,*labels.shape) or data['brain'].shape != labels.shape:
            raise ValueError("Unexpected anatomy")
        top = int(np.nonzero(labels)[0].min())
        z = int((fields[0]>=.2).sum(axis=(1,2)).argmax()) if offset is None else top+offset
        # In-plane reverse both axes for anterior up and patient right on screen left.
        a = data['brain'][z, ::-1, ::-1]
        stream = BytesIO()
        Image.fromarray(np.rint(np.clip(a,0,1)*255).astype('u1')).save(stream, format='PNG')
        scan = 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')
        contours, volumes = [], []
        for cut in (.2, .3):
            contours.append([outline(c[z, ::-1, ::-1]>=cut) for c in fields])
            volumes.append([int(np.count_nonzero(c>=cut))/1000 for c in fields])
        item = dict(scan=scan, z=z, w=a.shape[1], h=a.shape[0], tumor=outline(labels[z,::-1,::-1]>0),
                    ml=volumes, curves=contours)
        if 'mask' in data:
            # Unflipped surface coordinates, including the packet's one-voxel border.
            loop = max(find_contours(np.pad(data['mask'][z].astype('u1'),1), .5), key=len)
            item['level'] = loop[:, ::-1].tolist()
        return item, fingerprint(labels), z-top


def paired(native, synthetic):
    left, first, offset = view(native)
    right, second, _ = view(synthetic, offset)
    if first != second or not left['tumor'] or not right['tumor']:
        raise ValueError("Unmatched lesion")
    return [left, right]


def packet_data(root, pairs):
    """Validate display counts at every day, including 0.30 before the endpoint."""
    meta = json.loads((root/'metadata.json').read_text())
    packets = {}
    for case, views in pairs.items():
        for i, (prefix, brain) in enumerate((('native', case),('generated','B01'))):
            name, shell = prefix+'-'+case, 'brain-'+brain
            counts = meta[name]['counts']
            if counts['1:0:0'] <= 0 or meta[shell]['counts']['0:0:0'] <= 0:
                raise ValueError("Missing complete 3D context")
            for j, cut in enumerate((20,30)):
                for t, day in enumerate((0,7,14,28,56)):
                    if counts[f'4:{day}:{cut}'] != round(1000*views[i]['ml'][j][t]):
                        raise ValueError("3D and slice volumes differ")
            for key in (name, shell):
                if meta[key]['offset_xyz_mm'] != [1,1,1]:
                    raise ValueError("Unexpected surface origin")
                if key not in packets:
                    packets[key] = base64.b64encode((root/(key+'.gz')).read_bytes()).decode('ascii')
    return packets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('native','cross','meshes','report','sensitivity','out'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    pairs = {}
    for case in LESIONS:
        roots = [args.native/case, args.cross/'B01'/case]
        pair = paired(*(folder/'comparison.npz' for folder in roots))
        for folder, item in zip(roots, pair):
            audit = json.loads((folder/'checks.json').read_text())
            series = [frame['volume_ml']['hybrid'] for frame in audit['frames']]
            cuts = [frame['volume_ml']['hybrid'] for frame in audit['last_day_cutoffs'][1:3]]
            if (audit['verified'] is not True or not np.allclose(series, item['ml'][0], rtol=0, atol=1e-9)
                    or not np.allclose(cuts, [v[-1] for v in item['ml']], rtol=0, atol=1e-9)):
                raise ValueError("Displayed volumes disagree with independent checks")
        pairs[case] = pair
    page = render(args.report, args.sensitivity)
    template = Path(__file__).with_name('native_slices.html').read_text()
    view = template.replace('__RENDERER__', Path(__file__).with_name('native_renderer.js').read_text())
    view = view.replace('__PAIRS__',json.dumps(pairs, allow_nan=False, separators=(',',':')))
    view = view.replace('__PACKETS__',json.dumps(packet_data(args.meshes, pairs), separators=(',',':')))
    page = page.replace("default-src 'none';", "default-src 'none'; img-src data:;")
    page = page.replace('<section><h2>Local cellular', '<section id="measurements"><h2>Local cellular',1)
    page = page.replace('</header>', '</header>'+view, 1)
    with NamedTemporaryFile('w', dir=args.out.parent, delete=False) as f:
        f.write(page)
    Path(f.name).replace(args.out)


if __name__ == '__main__':
    main()
