window.study={
  "heading": "Local splits had the highest mean Dice",
  "note": "Green marks the best mean in each row. Higher Dice is better. Lower distances, errors and detached false-positive volume are better. None of the 60 predicted masks was empty.",
  "conclusion": "Keep local splits as the reference.",
  "interpretation": "Neither new loss clearly improved local shape. Curvature came closest on Dice, but its mean HD95 was 31.10 mm worse than that of local splits.",
  "audit": "MRI-only replay reproduced all 60 masks exactly. All 20 split masks also matched the original pilot.",
  "url": "https://github.com/andandandand/braintumorgeometry/tree/codex/brats-curvature-roughness/split-loss/shape_study",
  "stats": {
    "arms": {
      "split": {
        "dice": {
          "mean": 0.7841284122878205
        },
        "surface_dice_2mm": {
          "mean": 0.6553019773841496
        },
        "hd95_mm": {
          "mean": 45.24137415823868
        },
        "local_error": {
          "mean": 0.09886180786225043
        },
        "rough_error": {
          "mean": 6.415952461825147
        },
        "detached_fp_ml": {
          "mean": 20.74465
        },
        "curvature_error": {
          "mean": 0.06833406127089232
        }
      },
      "curvature": {
        "dice": {
          "mean": 0.7718740570573915
        },
        "surface_dice_2mm": {
          "mean": 0.6239597699239479
        },
        "hd95_mm": {
          "mean": 76.33802151506626
        },
        "local_error": {
          "mean": 0.10274592630698834
        },
        "rough_error": {
          "mean": 7.056080194009587
        },
        "detached_fp_ml": {
          "mean": 23.4152
        },
        "curvature_error": {
          "mean": 0.0679335966273951
        }
      },
      "roughness": {
        "dice": {
          "mean": 0.7163459645731813
        },
        "surface_dice_2mm": {
          "mean": 0.5790809530913807
        },
        "hd95_mm": {
          "mean": 77.27096840402405
        },
        "local_error": {
          "mean": 0.10311445622553939
        },
        "rough_error": {
          "mean": 6.9137785797302085
        },
        "detached_fp_ml": {
          "mean": 52.201800000000006
        },
        "curvature_error": {
          "mean": 0.06837606843742952
        }
      }
    },
    "curvature_minus_split": {
      "dice": {
        "n": 20,
        "mean": -0.012254355230428787,
        "ci95": [
          -0.03437040443769092,
          0.009294164798262821
        ],
        "wins": 9,
        "ties": 0,
        "losses": 11
      },
      "surface_dice_2mm": {
        "n": 20,
        "mean": -0.031342207460201776,
        "ci95": [
          -0.08648801192719319,
          0.016020596236310056
        ],
        "wins": 9,
        "ties": 0,
        "losses": 11
      },
      "hd95_mm": {
        "n": 20,
        "mean": 31.09664735682759,
        "ci95": [
          10.005164971304856,
          54.4501394825073
        ],
        "wins": 8,
        "ties": 0,
        "losses": 12
      },
      "local_error": {
        "n": 20,
        "mean": 0.003884118444737912,
        "ci95": [
          -0.000789912701129217,
          0.008885559314469643
        ],
        "wins": 8,
        "ties": 0,
        "losses": 12
      },
      "rough_error": {
        "n": 20,
        "mean": 0.640127732184439,
        "ci95": [
          -1.0162829900383634,
          2.5308499181385624
        ],
        "wins": 8,
        "ties": 0,
        "losses": 12
      },
      "detached_fp_ml": {
        "n": 20,
        "mean": 2.67055,
        "ci95": [
          -3.6911949999999973,
          9.193664999999998
        ],
        "wins": 10,
        "ties": 0,
        "losses": 10
      },
      "curvature_error": {
        "n": 20,
        "mean": -0.00040046464349723,
        "ci95": [
          -0.00546508340717574,
          0.004771780923251244
        ],
        "wins": 12,
        "ties": 0,
        "losses": 8
      }
    },
    "roughness_minus_split": {
      "dice": {
        "n": 20,
        "mean": -0.0677824477146389,
        "ci95": [
          -0.14097836349157847,
          -0.007730207826143072
        ],
        "wins": 9,
        "ties": 0,
        "losses": 11
      },
      "surface_dice_2mm": {
        "n": 20,
        "mean": -0.07622102429276893,
        "ci95": [
          -0.16602537318565785,
          -0.0044440919363082955
        ],
        "wins": 8,
        "ties": 0,
        "losses": 12
      },
      "hd95_mm": {
        "n": 20,
        "mean": 32.029594245785376,
        "ci95": [
          11.300435899945597,
          55.28601646543627
        ],
        "wins": 9,
        "ties": 1,
        "losses": 10
      },
      "local_error": {
        "n": 20,
        "mean": 0.004252648363288969,
        "ci95": [
          -0.0009361326313160868,
          0.010592498155812903
        ],
        "wins": 8,
        "ties": 0,
        "losses": 12
      },
      "rough_error": {
        "n": 20,
        "mean": 0.4978261179050622,
        "ci95": [
          -1.1023268604614493,
          2.296282328628372
        ],
        "wins": 9,
        "ties": 0,
        "losses": 11
      },
      "detached_fp_ml": {
        "n": 20,
        "mean": 31.457149999999995,
        "ci95": [
          3.7457724999999997,
          68.18083374999998
        ],
        "wins": 11,
        "ties": 0,
        "losses": 9
      },
      "curvature_error": {
        "n": 20,
        "mean": 0.00004200716653718923,
        "ci95": [
          -0.00466584457098405,
          0.005059811906800283
        ],
        "wins": 9,
        "ties": 0,
        "losses": 11
      }
    }
  }
};
