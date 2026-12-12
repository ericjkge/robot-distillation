# make: build main.pdf; make clean: remove build files
main.pdf: main.tex $(wildcard figures/*)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
clean:
	latexmk -C
