"""Replay split and split-plus-curvature fits against the three-arm shape study."""
from shape_study import verify

STUDY = verify.Study(
    arms=("split", "combined"),
    calibration=("base", "split", "curvature", "combined"),
    sources=verify.SHAPE.sources | {"combined/train.py"},
    prior_arms=verify.ARMS,
)


if __name__ == "__main__":
    verify.replay(study=STUDY)
