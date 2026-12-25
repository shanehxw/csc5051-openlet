# Final report source

**Task-Aware but Timing-Mismatched: Diagnosing Remote Inference Latency in a Frozen-Vision VLA for Pick-and-Place**

- `CSC5051_Final_Report_Xingwei_Huang_226040574.pdf`: final report (8 pages total; 6 pages of main text, 1 page of statements/references, 1 page appendix).
- `report.tex`, `refs.bib`, `neurips_2024.sty`: LaTeX source using the course template style.
- `figures/`: vector PDFs and PNG previews for the pipeline/adaptation diagram and the behavior/validation-loss figure.
- `data/validation_metrics.csv`: LoRA validation losses at steps 0 to 10,000 (100 fixed batches per evaluation).
- `data/action_traces.csv`: executed elbow and hand action traces for the OpenLET-40k h=50 and zero-shot LET diagnostic episodes.
- `scripts/make_figures.py`: regenerates both figures from the two CSV files (requires matplotlib).

## Rebuild

```bash
python -m pip install matplotlib
python -X utf8 scripts/make_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

The PDF was built with TeX Live 2026 (pdfTeX 1.40.29). The main text ends on page 6; statements, references, and appendix follow. The report deliberately frames remote-inference/local-simulation latency as the leading explanation, not a causally proven root cause, and makes no post-LoRA simulator success claim.
