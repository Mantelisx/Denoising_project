TEX_NAME:=main.tex
OUT_DIR:=out
LATEXMK_FLAGS:=-lualatex -file-line-error -halt-on-error -cd -outdir=$(OUT_DIR)

.PHONY: pdf
pdf:
	latexmk $(LATEXMK_FLAGS) $(TEX_NAME)

.PHONY: watch
watch: pdf
	latexmk $(LATEXMK_FLAGS) -interaction=nonstopmode -pvc -view=none $(TEX_NAME)

.PHONY: ubuntu
ubuntu:
	@echo "Diegiamas LaTeX (LuaTeX, XeTeX ir kt.)"
	sudo apt-get install texlive-full

.PHONY: wordcount
wordcount:
	texcount -total -utf8 $(TEX_NAME)

.PHONY: check
check:
	chktex $(TEX_NAME)

.PHONY: clean
clean:
	latexmk -C -outdir=$(OUT_DIR) $(TEX_NAME)
	rm -rf $(OUT_DIR)/
	rm -f $(wildcard *.out *.run.xml *.log *.blg *.bbl *.aux \
	*.toc *.bcf *.synctex.gz *.fdb_latexmk *.fls *.xdv *.nav *.snm)
