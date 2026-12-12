"""Canonical model and direction identities shared by qualification and G32."""
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import read, require, write

from .access import DESIGN, ROOT


PILOT_ARCHIVE = ROOT / "validation/RQ03_S3_REF_SAMPLER_PILOT01_EXEC01"
DIRECTION_IDS = frozenset(str(i) for i in range(1, 65))


def identity(assets, weights):
    return {
        "model_revision": assets["model_revision"],
        "model_asset_sha256": assets["model_asset_sha256"],
        "reference_configuration_sha256": assets["design_sha256"],
        "direction_bank_sha256": assets["direction_bank_sha256"],
        "weight_sha256": weights["promoted_fp32"]["sha256"],
        "target_parameter_sha256": weights["promoted_fp32"]["target_sha256"],
        "numeric_controls": weights["controls"],
    }


def approved_pilot_reference():
    design = read(DESIGN)["reference"]
    pilot = read(PILOT_ARCHIVE / "numerical_results.json")
    require(pilot["c4_score"]["status"] == "PASS", "PILOT_REFERENCE_NOT_VERIFIED")
    score = pilot["stage_records"]["score"]
    reference = identity(score["input_manifest"], score["weights"])
    require(reference["model_revision"] == design["model_revision"]
            and reference["reference_configuration_sha256"] == design["sha256"]
            and reference["direction_bank_sha256"] == design["direction_bank_sha256"],
            "PREREGISTERED_REFERENCE_IDENTITY_MISMATCH")
    return reference, pilot["c4_score"]["direction_hashes"]


def verified_score_preparer(prepared, expected, *, report=None):
    """Check every actually constructed direction before exposing its VJP callable."""
    prepare, actual = prepared
    different = sorted(key for key in DIRECTION_IDS | actual.keys() | expected.keys()
                       if key not in DIRECTION_IDS or key not in actual or key not in expected
                       or actual[key] != expected[key])
    passed = set(actual) == set(expected) == DIRECTION_IDS and not different
    if report is not None:
        write(report, {"status": "PASS" if passed else "STOPPED",
                       "different_direction_ids": different,
                       "expected_direction_sha256": expected, "actual_direction_sha256": actual},
              durable=True)
    require(passed, "ACTUAL_DIRECTION_HASH_MISMATCH")
    return prepare
