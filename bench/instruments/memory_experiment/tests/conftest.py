"""Set up the product's package name once, before any test of this folder imports it."""

from bench.instruments.history_card.run import load_cells

load_cells()
