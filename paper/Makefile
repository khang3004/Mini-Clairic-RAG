.PHONY: all clean view

all: main.pdf

main.pdf: main.tex generated_metrics.tex references.bib tables/table1_main.tex tables/table2_ablation.tex ../docs/figures/fig1_reliability_diagram.png ../docs/figures/fig2_hallucination_latency_pareto.png ../docs/figures/fig3_hl_gauss_examples.png
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C
	rm -f main.bbl main.blg main.run.xml main.fls main.fdb_latexmk

view: main.pdf
	open main.pdf
