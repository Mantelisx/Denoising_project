# Run from this folder (steps/).
#
#   make setup                                     create .venv and install requirements
#   make list                                      show runnable steps
#   make generate                                  run every step
#   make generate OUTPUTS="apply_filters"          run selected steps (python file names without .py)
#   make generate OUTPUTS=apply_filters FILES="p232_001 p232_010"
#                                                  FILES is passed to the step as --files
#   make generate OUTPUTS=neural_training           train with early stopping
#   make generate OUTPUTS=neural_evaluation CHECKPOINT_DIR="../steps_output/neural_training/<run>"
#   make clean OUTPUTS="apply_filters"             delete result/<step>
#
# Most steps write to ../result/<name>/. Neural training uses ../steps_output/.

ifeq ($(OS),Windows_NT)
  BOOT_PYTHON ?= python
  VENV_PYTHON := .venv/Scripts/python.exe
else
  BOOT_PYTHON ?= python3
  VENV_PYTHON := .venv/bin/python
endif

SCRIPTS := $(sort $(basename $(wildcard *.py)))
OUTPUTS ?= $(filter-out neural_evaluation literature_cnn literature_rnn literature_gan literature_evaluation park_cnn park_rnn,$(SCRIPTS))
FILES ?=
TRAIN_MODE ?= full
QUICK_TRAIN_SAMPLES ?= 16
MAX_EPOCHS ?= 50
PATIENCE ?= 5
MIN_DELTA ?= 0.0001
SEED ?= 42
CHECKPOINT_DIR ?=
CHECKPOINT ?=
BASELINE_CSV ?=

.PHONY: help setup list generate clean
.DEFAULT_GOAL := help

help:
	@echo Targets: setup, list, generate, clean
	@echo Example: make generate OUTPUTS="apply_filters" FILES="p232_001 p232_010"

list:
	@echo $(SCRIPTS)

setup: .venv/.installed

.venv/.installed: requirements.txt
	$(BOOT_PYTHON) -m venv .venv
	$(VENV_PYTHON) -m pip install --upgrade pip
	$(VENV_PYTHON) -m pip install -r requirements.txt
	$(VENV_PYTHON) -c "open('.venv/.installed', 'w').close()"

generate: $(addprefix run-,$(OUTPUTS))

run-%: .venv/.installed
	$(if $(filter $*,$(SCRIPTS)),,$(error Unknown step '$*'. Available: $(SCRIPTS)))
	$(VENV_PYTHON) $*.py $(if $(filter neural_training literature_cnn literature_rnn literature_gan park_cnn park_rnn,$*),--mode $(TRAIN_MODE) --quick-train-samples $(QUICK_TRAIN_SAMPLES) --max-epochs $(MAX_EPOCHS) --patience $(PATIENCE) --min-delta $(MIN_DELTA) --seed $(SEED),$(if $(filter neural_evaluation,$*),--checkpoint-dir "$(CHECKPOINT_DIR)",$(if $(filter literature_evaluation,$*),--checkpoint "$(CHECKPOINT)" $(if $(strip $(BASELINE_CSV)),--baseline-csv "$(BASELINE_CSV)"),$(if $(strip $(FILES)),--files $(FILES)))))

clean: .venv/.installed
	$(VENV_PYTHON) -m denoise_lib.clean $(OUTPUTS)
