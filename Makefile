.PHONY: all pdf data check

all: pdf

pdf:
	mkdir -p .build
	latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=.build Group35_Final_Report.tex
	cp .build/Group35_Final_Report.pdf Group35_Final_Report.pdf

data:
	mkdir -p .build
	python3 simulate.py > .build/results.json
	PYTHONDONTWRITEBYTECODE=1 python3 report_data.py < .build/results.json
	cp .build/results.json results.json

check:
	python3 simulate.py --check-only
