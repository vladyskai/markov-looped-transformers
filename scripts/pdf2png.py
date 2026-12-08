"""Render a PDF page to PNG for visual inspection: python scripts/pdf2png.py in.pdf out.png [page] [zoom]"""
import sys
import pymupdf
doc = pymupdf.open(sys.argv[1])
page = doc[int(sys.argv[3]) if len(sys.argv) > 3 else 0]
z = float(sys.argv[4]) if len(sys.argv) > 4 else 2.5
page.get_pixmap(matrix=pymupdf.Matrix(z, z)).save(sys.argv[2])
