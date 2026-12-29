# Private six-field placement

**Objective** — Reproduce a locked BraTS training placement in its original NV-Generate-MR-Brain T1. Run the existing four-arm equations on the full brain support. Keep the case, measurements, images and identifiers in an owner-only workspace.

**Design** — Verify the independently rebuilt pilot at native 1 mm spacing before cropping empty margins. Use the fixed viable field and the [register](../../glioma-parameter-register.md) for initialization. The tissue mask blocks transport, edema and oxygen flux at its surface. Match imposed switching rates over tissue and within the original eight baseline groups. Use seed 42 for all daily fields and 43–49 for the remaining paired summaries. Apply the accepted balance and oxygen tolerances before interpretation.

1. Check the original arrays, sidecar, spacing, affine, coverage, connectivity and integer placement. Test deliberately mismatched inputs and round-trip the crop.
2. On irregular synthetic masks, test closed transport, implicit fluid and oxygen against reference solves. Check permutation, matching and zero contrast before launching the CUDA worker.
3. Save day 0 through day 56. Audit fields against the logs, check no state escapes the host, preserve the replay, and report completed draws, warnings and limitations.
4. Verify native RTX controls and offline WebGL playback independently, including alignment and a time change. Keep control evidence and the full report private. Publish only generic instructions and tests.
