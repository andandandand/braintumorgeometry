# Glioma growth and imaging

These terms distinguish what an image shows, what a model assumes and what a simulation predicts. The [design record](docs/glioma-simulator-decisions.md) explains the choices behind the model.

## Anatomy and observations

**Source annotation** — A set of regions delineated on an MRI examination. Each label describes an imaging appearance and may cover a mixture of biological states.

**Host anatomy** — The brain in which a lesion is placed for an experiment. A generated host and a **source annotation** can have different origins.

**Placement** — One lesion located in one **host anatomy** by a specified spatial transformation. Placements can share a lesion or a host.

**Baseline region** — The whole **source annotation** after placement, fixed at day zero for measuring spread beyond its boundary.
_Avoid_ — Day-zero density contour, evolving tumor mask

**Observation model** — A mapping from a **biological state** to an expected imaging appearance or segmentation. Its uncertainty affects how a simulation can be compared with an acquired image.

## Biological state

**Biological state** — The spatial distributions of cell populations, tissue damage, fluid and microenvironmental conditions at a simulated time.

**Proliferating tumor** — Viable cells in a growth-favoring phenotype. Enhancement on MRI is a distinct observation.

**Infiltrating tumor** — Viable cells in a migration-favoring phenotype. Such cells may be present inside or outside the **baseline region**.

**Necrotic occupancy** — The fraction of tissue capacity occupied by dead tumor material. Death is irreversible even when dead material subsequently clears.

**Remaining capacity** — The local fraction of tissue capacity left after accounting for **proliferating tumor**, **infiltrating tumor** and **necrotic occupancy**. Fluid, oxygen and vascular abundance have separate scales.

**Edema** — Excess tissue fluid that can coexist with viable tumor or necrotic material. A fluid-sensitive MRI abnormality can have other contributors.

**Oxygen availability** — Local oxygen accessible to cells after supply, transport and consumption.

**Vascular abundance** — A measure of the local amount of vasculature. Effective blood supply and fluid leakage are distinct properties.
_Avoid_ — Perfusion, permeability

**Viable burden** — The spatial integral of the combined **proliferating tumor** and **infiltrating tumor** densities. With fractional occupancy and physical voxel volumes, its unit is equivalent occupied volume.

**External viable burden** — **Viable burden** outside the fixed **baseline region**. It can change through migration, division or death.
_Avoid_ — Migration rate, outward flux

**Outward cellular flux** — The positive part of the local net viable flux normal to the boundary of the **baseline region**, per unit time and area. Its integral measures outward passage and can include repeat passage, without identifying individual cells.

**Net outward transport** — Cumulative outward crossings minus inward crossings over the same time interval. This signed quantity enters the balance of **external viable burden** along with division and death.

## Experiments and displays

**Paired draw** — Simulations for one **placement** with shared initial conditions and specified common random inputs. The pairing permits within-draw contrasts between model arms.

**Local automaton** — A collection of local states whose transitions depend on nearby states, the microenvironment and chance. A state biases a biological process rather than representing an individual cell.

**Patch switch** — A change in the local tendency to favor migration or proliferation. A patch switch can occur in an empty region without creating or moving cells.

**Phenotype transfer** — Conversion between **proliferating tumor** and **infiltrating tumor** at the same location. The transfer preserves their combined occupancy.
_Avoid_ — Patch switch, cell division

**Imposed transition rate** — The rate coefficient assigned to one direction of **phenotype transfer** before the receiving simulation applies its local biological response. The actual amount transferred also depends on the available source population.

**Neighborhood ablation** — A paired experiment that removes the influence of adjacent patch states on a **patch switch** while retaining the other local cues.

**Effective transition rate** — The local coefficient for **phenotype transfer** after the **imposed transition rate** has been modified by the biological response. The amount transferred also depends on the available source population and elapsed time.

**Shuffle disruption** — The fraction of tissue volume and time within the fixed **baseline region** for which the local and permuted patch states differ. A change in coefficient magnitude alone does not count as a change in patch state.

**Local preference reversal** — A change in which direction of **phenotype transfer** has the larger imposed coefficient after the regional matching correction at a location. Equal coefficients are a tie.
_Avoid_ — Threshold reversal

**Threshold reversal** — The historical pattern in which the mean local-minus-regional difference in day-56 volume is negative at 0.20 and positive at 0.30. A tie at either cutoff does not qualify.

**Global control** — A shuffled counterpart of the **local automaton** with selected rate means matched across all modeled tissue.

**Regional control** — A shuffled counterpart with selected rate means matched separately within fixed groups of baseline voxels. A group can contain disconnected locations.
_Avoid_ — Anatomical atlas region

**Pre-feedback matching** — Matching the rates supplied by the **local automaton** before each simulation's biological feedback modifies them.

**Post-feedback matching** — Matching selected effective rates after feedback in each simulation. This intervention can suppress differences that feedback would otherwise produce.

**Analysis cutoff** — A numerical rule for including voxels in a reported region. It is independent of the settings used to display the region.

**Transfer function** — A mapping from field values to display color and opacity. Changing it leaves the underlying measurements unchanged.

**Saved state** — The fields retained from a particular simulation at a specified model time. A fixed **source annotation** shown alongside a saved state still describes the initial examination.
_Avoid_ — Follow-up scan

**Pinned location** — A point in the physical coordinate system of a **placement** that stays fixed across changes in opacity, time and registered model views.

**Change from baseline** — The value at the selected time minus the initial value for the same field, arm and draw. For spatial comparisons both values refer to the same physical location.

**Signed difference** — The value of a specified quantity in the first arm minus its value in the second arm at the same time and **paired draw**. For a spatial field, both values refer to the same physical location.
_Avoid_ — Prediction error

**Ensemble exceedance frequency** — The fraction of specified draws in which a field reaches an **analysis cutoff** at a location and time. Its interpretation depends on which sources of variation were sampled.
_Avoid_ — Patient risk, calibrated tumor probability
