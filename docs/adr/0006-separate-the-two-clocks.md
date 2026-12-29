# Keep the biological clock independent of numerical retries

Resampling patch decisions when a numerical step fails would let the solver change the biological realization under study. The automaton will update once per biological interval and keep that decision during numerical subdivision, rollback and restart. This permits a failed step to be replayed against the same accepted substeps without confounding accuracy with a different stochastic history.

See [Q71](../glioma-benchmarks-round-7.md#q71--when-does-the-automaton-draw-a-new-state) and the [restart tests in Q75](../glioma-benchmarks-round-7.md#q75--which-synthetic-examples-should-establish-correctness).
