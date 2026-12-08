"""Exercise the notebook's actual embedded JS harness against an exported HTML.

Usage: python tests/run_explorer_smoke.py /path/to/kalman_explorer.html
Requires Node.js with native DecompressionStream (tested with Node 26).
This is a DOM/canvas stand-in, not a real-browser layout check.
"""
import argparse
import subprocess
from notebook_loader import load_notebook

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('html')
    args = parser.parse_args()
    with open(args.html, 'rb') as source:
        subprocess.run(['node', '-e', load_notebook()['_INTERACTION_HARNESS']],
                       stdin=source, check=True)
