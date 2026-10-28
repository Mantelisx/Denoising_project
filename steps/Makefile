# Run from this folder (steps/).
#
#   make setup                                     create .venv and install requirements
#   make list                                      show runnable steps
#   make generate                                  run every step
#   make generate OUTPUTS="apply_filters"          run selected steps (python file names without .py)
#   make generate OUTPUTS=apply_filters FILES="p232_001 p232_010"
#                                                  FILES is passed to the step as --files
#   make clean OUTPUTS="apply_filters"             delete result/<step>
#
# A step is any steps/<name>.py; its output goes to ../result/<name>/.

ifeq ($(OS),Windows_NT)
  BOOT_PYTHON ?= python
  VENV_PYTHON := .venv/Scripts/python.exe
else
  BOOT_PYTHON ?= python3
  VENV_PYTHON := .venv/bin/python
endif

SCRIPTS := $(sort $(basename $(wildcard *.py)))
OUTPUTS ?= $(SCRIPTS)
FILES ?=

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
	$(VENV_PYTHON) $*.py $(if $(strip $(FILES)),--files $(FILES))

clean: .venv/.installed
	$(VENV_PYTHON) -m denoise_lib.clean $(OUTPUTS)
