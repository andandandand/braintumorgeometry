# Keep the biological state separate from imaging and rendering

The same MRI abnormality can contain edema and infiltrating cells, and a single observation does not identify their individual evolution. We will initialize overlapping fields from uncertain priors, retain the original annotation and generate imaging appearances through a separate observation model. This lets us change a display transfer function or challenge an observation assumption without silently redefining the biological endpoint.

See [Q6, Q15–16, Q21 and Q33](../glioma-simulator-decisions.md) and the [mask-definition sensitivity experiment](../../glioma_inverse/README.md#sensitivity-to-mask-definitions).
