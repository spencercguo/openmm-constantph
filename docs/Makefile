# Makefile for OpenMM Constant pH Sphinx + Doxygen documentation

SPHINXOPTS    ?= -W --keep-going
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = .
BUILDDIR      = _build

.PHONY: help html doxygen clean

help:
	@echo "Available targets:"
	@echo "  html     Build HTML documentation (runs Doxygen + Sphinx)"
	@echo "  doxygen  Generate Doxygen XML for C++ API reference"
	@echo "  clean    Remove generated build artifacts"

doxygen:
	mkdir -p $(BUILDDIR)/doxygen
	doxygen Doxyfile

html: doxygen
	$(SPHINXBUILD) -b html $(SOURCEDIR) $(BUILDDIR)/html $(SPHINXOPTS)

clean:
	rm -rf $(BUILDDIR) api/generated
