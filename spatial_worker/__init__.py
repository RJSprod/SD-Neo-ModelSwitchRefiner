"""The isolated spatial worker: pose and depth, through OpenVINO.

A package so the parent can import the protocol constants without importing
OpenVINO: everything in ``worker.py`` above the engine is safe to read from the
host interpreter, and nothing below it is reached there. See docs/30-spatial.md,
section 10.
"""
