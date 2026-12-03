"""TITAN — budget-constrained inference configuration search with auditable evidence.

The package is organised by responsibility:

* specification: :mod:`config`, :mod:`searchspace`, :mod:`workload`
* evaluation:    :mod:`backends` (synthetic, replay, llama.cpp/vLLM/endpoint, AIPerf)
* optimisation:  :mod:`optimizers` (random, grid, TPE, transfer warm start)
* state:         :mod:`storage`, :mod:`budgets`, :mod:`procs`, :mod:`study`
* analysis:      :mod:`metrics`, :mod:`stats`, :mod:`transfer_study`
* interface:     :mod:`cli`, :mod:`reporting`, :mod:`verify`, :mod:`doctor`
"""

__version__ = "0.2.0.dev0"
