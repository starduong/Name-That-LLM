# make data && make eda && make train MODEL=char_lr && make eval
PY ?= .venv/Scripts/python.exe
MODEL ?= cpu

.PHONY: download data eda train ablations ensemble eval final report notebooks all
download:   ; $(PY) -m src.cli download
data:       ; $(PY) -m src.cli data
eda:        ; $(PY) -m src.cli eda
train:      ; $(PY) -m src.cli train $(MODEL)
ablations:  ; $(PY) -m src.cli ablations
ensemble:   ; $(PY) -m src.cli ensemble
eval:       ; $(PY) -m src.cli eval
final:      ; $(PY) -m src.cli eval --final
report:     ; $(PY) -m src.cli report
notebooks:  ; $(PY) -m src.cli notebooks
all: download data train ensemble ablations eda final report
