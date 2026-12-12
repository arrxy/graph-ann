# Project report

`main.tex` is the final report for the CS GY 6913 project "Learned Early Stopping for Graph ANN".
Figures come from `../results/` (300-dpi PDFs written by the notebooks) and `figures/`; the tables in
`tables/` and `figures/frontier_k100.pdf` are generated from the result CSVs:

    pip install pandas matplotlib
    python report/make_assets.py          # from the repository root

Build the PDF (TeX Live with booktabs, natbib, subcaption):

    cd report
    pdflatex main && bibtex main && pdflatex main && pdflatex main
