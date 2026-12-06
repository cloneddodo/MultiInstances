# Docs

`three-modes.svg` is the schematic shown in the top-level README.

Generated reports are written here and are not kept in version control:

    python -m bench report          # docs/report.html, one GPU and engine
    python -m bench consolidated    # docs/MultiInstances-report.html, the whole study

Per-vendor setup guides (time-slice, MPS and MIG for NVIDIA; time-slice and
MI300X CPX/NPS4 partitioning for AMD) are still to be written. Until then
`python -m bench plan` prints the launch commands for any mode and N, and is
the executable form of those guides.
