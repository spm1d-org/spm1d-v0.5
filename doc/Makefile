#  Minimal makefile for Sphinx documentation

SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR      = source
BUILDDIR       = build

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

#  -n  nitpicky;  -W  turn warnings into errors
strict:
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" -n -W $(SPHINXOPTS) $(O)

#  live preview;  also rebuilds when a docstring in ../src changes.  The
#  files that sphinx-gallery writes into source on every build (the gallery
#  pages and the temporary *.new copies of sg_execution_times.rst and the
#  index pages) are ignored, or each build would trigger the next one
livehtml:
	sphinx-autobuild "$(SOURCEDIR)" "$(BUILDDIR)/html" --watch ../src --re-ignore "__pycache__|/gallery(/|$$)|\.new$$|sg_execution_times\.rst$$" $(SPHINXOPTS) $(O)

.PHONY: help strict livehtml Makefile

%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
