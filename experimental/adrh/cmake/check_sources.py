"""Two checks on the ADRH kernel library's sources (experimental/adrh), run by .github/workflows/adrh.yml.

1. Self-contained: every `#include "..."` of a header or source in experimental/adrh names a file in that directory, so the library
   builds from the directory alone (an sdist subset, a Nix src, PETSc's BuildSystem) without proteus's tree beside it.
2. The vendored headers are proteus's: experimental/adrh/equivalent_polynomials*.h are byte-for-byte copies of proteus/equivalent_polynomials*.h
   (mcorr.h's moment fit must stay the code proteus's MCorr.h runs: proteus is the oracle). A change to proteus's copy fails here until
   `python check_sources.py --sync` copies it over. Skipped when proteus/ is not beside experimental/ (a standalone copy of the library).

    python experimental/adrh/cmake/check_sources.py [--sync]
"""
import argparse
import filecmp
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.dirname(HERE)
PROTEUS = os.path.join(os.path.dirname(os.path.dirname(SOURCE)), 'proteus')
VENDORED = ('equivalent_polynomials.h', 'equivalent_polynomials_coefficients.h',
            'equivalent_polynomials_coefficients_quad.h', 'equivalent_polynomials_utils.h')
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def foreign_includes(source=SOURCE):
    """[(file, included name)] for every quoted include that is not a file of `source` itself."""
    bad = []
    for name in sorted(os.listdir(source)):
        if not name.endswith(('.h', '.hpp', '.cpp')):
            continue
        with open(os.path.join(source, name), encoding='utf-8', errors='replace') as f:
            text = f.read()
        for inc in INCLUDE.findall(text):
            if os.path.dirname(inc) or not os.path.isfile(os.path.join(source, inc)):
                bad.append((name, inc))
    return bad


def stale_copies(source=SOURCE, proteus=PROTEUS):
    """The vendored headers that differ from proteus's (None when proteus's tree is not there)."""
    if not os.path.isdir(proteus):
        return None
    return [h for h in VENDORED
            if not os.path.isfile(os.path.join(source, h)) or not filecmp.cmp(os.path.join(source, h), os.path.join(proteus, h), shallow=False)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--sync', action='store_true', help="copy proteus's equivalent_polynomials*.h over the vendored ones")
    a = p.parse_args(argv)
    status = 0
    bad = foreign_includes()
    for f, inc in bad:
        print('%s includes "%s", which is not a file of experimental/adrh' % (f, inc))
    status |= bool(bad)
    stale = stale_copies()
    if stale is None:
        print('proteus/ is not beside experimental/: the vendored headers are not compared')
    elif stale and a.sync:
        for h in stale:
            shutil.copyfile(os.path.join(PROTEUS, h), os.path.join(SOURCE, h))
            print('copied proteus/%s' % h)
    elif stale:
        for h in stale:
            print('experimental/adrh/%s differs from proteus/%s: run python experimental/adrh/cmake/check_sources.py --sync' % (h, h))
        status = 1
    if not status:
        print('experimental/adrh is self-contained; the vendored equivalent_polynomials headers are proteus\'s')
    return status


if __name__ == '__main__':
    sys.exit(main())
