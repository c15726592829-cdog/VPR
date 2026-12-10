"""Construct only the proposed fixed low-dimensional directions, with no model access."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

SEED=2026121033
WIDTH=1536
RANK=64
ARTIFACT="S3_PRE01_DIRECTION_BANK.npy"
MANIFEST="S3_PRE01_DIRECTION_BANK_MANIFEST.json"


def canonical_basis(raw):
    Q,R = np.linalg.qr(raw,mode="reduced")
    return Q * np.where(np.diag(R)<0,-1.0,1.0)


def make_bank(width=WIDTH, rank=RANK, seed=SEED):
    rng = np.random.Generator(np.random.PCG64(seed))
    return np.ascontiguousarray([canonical_basis(rng.standard_normal((width,rank)))
                                 for _ in range(2)],dtype="<f8")


def run(destination):
    destination.mkdir(parents=True,exist_ok=True)
    bank = make_bank()
    path = destination/ARTIFACT
    with path.open("xb") as out:
        np.save(out,bank,allow_pickle=False)
    U,V = bank
    gram = (U.T@U)*(V.T@V)
    error = float(np.max(np.abs(gram - np.eye(RANK))))
    if error > 1e-12:
        raise ArithmeticError("Outer directions are not Frobenius orthonormal")
    directions = []
    for i in range(RANK):
        outer = np.ascontiguousarray(np.outer(U[:,i],V[:,i]),dtype="<f8")
        directions.append({"index_zero_based":i,"outer_fp64_le_c_order_sha256":hashlib.sha256(outer.tobytes()).hexdigest()})
    description = {"status":"PROPOSED_PENDING_PI","reference_model":"Qwen/Qwen2.5-1.5B-Instruct",
                   "model_revision":"989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                   "parameter":"model.layers.27.self_attn.o_proj.weight",
                   "tensor_shape":[WIDTH,WIDTH],"seed":SEED,"rng":"NumPy PCG64 standard_normal; U matrix then V matrix",
                   "qr":"numpy.linalg.qr, reduced Householder; flip Q columns if corresponding R diagonal is negative",
                   "layout":"NumPy .npy, C-order little-endian FP64 [U/V, row, index]; D_i=U[:,i] V[:,i]^T",
                   "bank_file":ARTIFACT,"bank_file_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                   "canonical_factor_payload_sha256":hashlib.sha256(bank.tobytes()).hexdigest(),"factor_shape":list(bank.shape),
                   "outer_gram_max_abs_error":error,"orthogonality_tolerance":1e-12,
                   "direction_order":directions,"prefix_dimensions":[16,32,64],
                   "environment":{"numpy":np.__version__,"python":platform.python_version(),"device":"cpu"},
                   "model_loads":0,"GPU_requests":0}
    (destination/MANIFEST).write_text(json.dumps(description,indent=2)+"\n",encoding="utf-8",newline="\n")
    print("Frozen factored basis SHA-256",description["bank_file_sha256"],"; Frobenius Gram max error",error)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    run(p.parse_args().output)
