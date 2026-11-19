#!/usr/bin/env python3
"""Convert draw.io diagrams to small, git-friendly .drawio.svg files for the docs.

Inputs can be .drawio files or draw.io exports that embed the diagram (.drawio.png,
.drawio.svg). Each input X.drawio.<ext> (or X.drawio) gives X.drawio.svg next to it, or in
--out-dir. The output renders on GitHub and in Sphinx, and stays editable in draw.io (the
diagram is embedded, compressed).

What the script does, compared to a plain draw.io SVG export:
  * Labels become SVG text instead of HTML (<foreignObject>), which PDF converters and some
    viewers can't show. Simple markup is kept as label style: <b>, <i>, <u>, font size and
    color, <div>/<br> line breaks. A label keeps its HTML form, with a warning, when it has
    other markup or when it would need wrapping (plain SVG labels don't wrap).
  * The embedded diagram is stored compressed, and the duplicated CSS, empty groups and the
    "Text is not SVG" fallback of the export are removed.
  * The background is white, so the diagram stays readable with a dark page theme.

Requires the draw.io desktop app (its command line does the export): --drawio, $DRAWIO, the
macOS app or `drawio` on PATH.

Example:
  scripts/doc/drawio_to_svg.py doc/images/EK-Matmul*.drawio.png
"""

import argparse
import base64
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
import zlib

SVG_NS = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG_NS)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')

# Approximate Helvetica glyph widths (fraction of the font size), used to decide whether a label
# fits in its cell without wrapping. Bold text is about 10% wider.
GLYPH_WIDTH = {**{c: 0.28 for c in " .,:;'!|ijlft()[]"}, **{c: 0.33 for c in 'r-"'},
               **{c: 0.83 for c in 'mwMW'}, **{c: 0.67 for c in 'ABCDEFGHIJKLNOPQRSTUVXYZ'}}
DEFAULT_GLYPH_WIDTH = 0.56


def text_width(line, size, bold):
    w = sum(GLYPH_WIDTH.get(c, DEFAULT_GLYPH_WIDTH) for c in line) * size
    return w * 1.1 if bold else w


def find_drawio(arg):
    for c in (arg, os.environ.get('DRAWIO'), '/Applications/draw.io.app/Contents/MacOS/draw.io',
              shutil.which('drawio'), shutil.which('draw.io')):
        if c and os.path.exists(c):
            return c
    sys.exit('draw.io not found: install the draw.io desktop app or pass --drawio')


def run_drawio(drawio, args):
    # draw.io prints Electron noise on stderr; check the output file instead.
    subprocess.run([drawio, '-x', *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------------------------------------
# Labels: HTML to plain text


def parse_style(style):
    items = [p for p in (style or '').split(';') if p]
    return dict(p.split('=', 1) if '=' in p else (p, '') for p in items)


def format_style(d):
    return ''.join(f'{k}={v};' if v != '' else f'{k};' for k, v in d.items())


def html_to_plain(value, st):
    """Return the plain label and updated style, or None if the markup can't be converted."""
    v = value
    font_style = int(st.get('fontStyle', '0') or 0)
    whole = [  # markup around the whole label
        (r'<b>(.*)</b>', 1), (r'<i>(.*)</i>', 2), (r'<u>(.*)</u>', 4),
    ]
    changed = True
    while changed:
        changed = False
        for pat, bit in whole:
            m = re.fullmatch(pat, v, re.S)
            if m:
                v, font_style, changed = m.group(1), font_style | bit, True
        m = re.fullmatch(r'<font([^>]*)>(.*)</font>', v, re.S)
        if m:
            attrs, inner = m.groups()
            size = re.search(r'font-size:\s*(\d+(?:\.\d+)?)px', attrs)
            color = re.search(r'color="(#[0-9A-Fa-f]{3,6})"', attrs) or re.search(
                r'(?<!-)color:\s*(#[0-9A-Fa-f]{3,6})', attrs)
            rest = re.sub(r'style="[^"]*"|color="[^"]*"', '', attrs).strip()
            if rest:
                return None
            if size:
                st['fontSize'] = size.group(1)
            if color:
                st['fontColor'] = color.group(1)
            v, changed = inner, True
    v = re.sub(r'<br\s*/?>', '\n', v)
    v = re.sub(r'<div>(.*?)</div>', r'\n\1', v, flags=re.S)
    if '<' in v:
        return None
    v = html.unescape(v).replace('\xa0', ' ').lstrip('\n')
    if font_style:
        st['fontStyle'] = str(font_style)
    return v, st


def fits(value, st, geom):
    """True if every line of the label fits in the cell width (edges and labels-outside fit)."""
    if geom is None or st.get('whiteSpace') != 'wrap' or geom.get('relative') == '1':
        return True
    width = float(geom.get('width', '0') or 0)
    if not width:
        return True
    size = float(st.get('fontSize', '12'))
    # Wrapping only breaks lines at spaces: a line without spaces renders the same either way.
    bold = int(st.get('fontStyle', '0') or 0) & 1
    return all(' ' not in line.strip() or text_width(line, size, bold) <= width
               for line in value.split('\n'))


def plain_labels(model, name):
    for cell in model.iter('mxCell'):
        st = parse_style(cell.get('style'))
        if st.get('html') != '1':
            continue
        value = cell.get('value') or ''
        res = html_to_plain(value, dict(st)) if '<' in value else (html.unescape(value), dict(st))
        if res is None:
            print(f'{name}: kept HTML label (markup): {value[:60]!r}', file=sys.stderr)
            continue
        plain, new = res
        if not fits(plain, new, cell.find('mxGeometry')):
            print(f'{name}: kept HTML label (needs wrapping): {plain[:60]!r}', file=sys.stderr)
            continue
        new.pop('html')
        new.pop('whiteSpace', None)
        cell.set('style', format_style(new))
        if value:
            cell.set('value', plain)


# ---------------------------------------------------------------------------------------------
# SVG clean-up


def q(tag):
    return '{%s}%s' % (SVG_NS, tag)


def compress_diagram(mxfile):
    for k in ('host', 'agent', 'version', 'etag', 'modified'):
        mxfile.attrib.pop(k, None)
    for d in mxfile.findall('diagram'):
        g = d.find('mxGraphModel')
        if g is None:
            continue
        raw = urllib.parse.quote(ET.tostring(g, encoding='unicode'), safe="~()*!.'")
        co = zlib.compressobj(9, zlib.DEFLATED, -15)
        d.remove(g)
        d.text = base64.b64encode(co.compress(raw.encode()) + co.flush()).decode()


def is_text_warning(e):
    return e.tag == q('switch') and any(
        (t.text or '').startswith('Text is not SVG') for t in e.iter(q('text')))


def clean(e, root):
    e.attrib.pop('data-cell-id', None)
    e.attrib.pop('pointer-events', None)
    st = e.get('style')
    if st is not None and e is not root and e.tag.startswith('{%s}' % SVG_NS):
        # The export repeats fill/stroke/color as CSS (for dark mode): keep the attributes.
        keep = []
        for decl in (x.strip() for x in st.split(';') if x.strip()):
            k, v = (x.strip() for x in decl.split(':', 1))
            if k in ('fill', 'stroke', 'color'):
                if e.get(k) is None:
                    e.set(k, v)
            else:
                keep.append(decl)
        if keep:
            e.set('style', '; '.join(keep))
        else:
            del e.attrib['style']
    for c in list(e):
        clean(c, root)
    i = 0
    while i < len(e):
        c = e[i]
        if is_text_warning(c) or (c.tag == q('g') and len(c) == 0 and not c.attrib):
            e.remove(c)
        elif c.tag == q('g') and not c.attrib:  # unwrap bare groups
            e.remove(c)
            for j, cc in enumerate(list(c)):
                e.insert(i + j, cc)
        elif i > 0 and c.tag == q('g') and e[i - 1].tag == q('g') and c.attrib == e[i - 1].attrib:
            e.remove(c)  # merge into the previous group with the same attributes
            e[i - 1].extend(list(c))
        else:
            i += 1


def minify(svg_path, out_path):
    root = ET.parse(svg_path).getroot()
    mxfile = ET.fromstring(root.get('content'))
    compress_diagram(mxfile)
    root.set('content', ET.tostring(mxfile, encoding='unicode'))
    root.set('style', 'background-color: #ffffff;')
    clean(root, root)
    ET.indent(root, space='')  # one element per line, for readable diffs
    with open(out_path, 'w') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<!-- Do not edit this file with editors other than draw.io -->\n'
                + ET.tostring(root, encoding='unicode') + '\n')


# ---------------------------------------------------------------------------------------------


def output_path(src, out_dir):
    base = os.path.basename(src)
    stem = re.sub(r'\.drawio(\.(png|svg|xml))?$|\.(png|svg|xml)$', '', base)
    return os.path.join(out_dir or os.path.dirname(src) or '.', stem + '.drawio.svg')


def convert(drawio, src, dst, tmp):
    name = os.path.basename(src)
    xml_path = os.path.join(tmp, 'in.drawio')
    run_drawio(drawio, ['-u', '-f', 'xml', '-o', xml_path, src])
    if not os.path.exists(xml_path):
        sys.exit(f'{src}: draw.io could not read a diagram from it')
    tree = ET.parse(xml_path)
    if tree.getroot().find('diagram/mxGraphModel') is None:
        sys.exit(f'{src}: expected an uncompressed diagram from draw.io')
    for model in tree.getroot().iter('mxGraphModel'):
        plain_labels(model, name)
    tree.write(xml_path, encoding='unicode')
    svg_path = os.path.join(tmp, 'out.svg')
    run_drawio(drawio, ['-e', '--theme', 'light', '--embed-svg-fonts', 'false',
                        '-o', svg_path, xml_path])
    if not os.path.exists(svg_path):
        sys.exit(f'{src}: draw.io SVG export failed')
    minify(svg_path, dst)
    os.remove(svg_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('inputs', nargs='+', help='.drawio, .drawio.png or .drawio.svg files')
    ap.add_argument('--out-dir', help='write the .drawio.svg files here (default: next to input)')
    ap.add_argument('--drawio', help='path to the draw.io executable')
    args = ap.parse_args()
    drawio = find_drawio(args.drawio)
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for src in args.inputs:
            dst = output_path(src, args.out_dir)
            convert(drawio, src, dst, tmp)
            print(f'{src} ({os.path.getsize(src)} B) -> {dst} ({os.path.getsize(dst)} B)')


if __name__ == '__main__':
    main()
