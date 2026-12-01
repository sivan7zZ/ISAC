"""Use the v3.4.0 trainer with the orthonormal merge determinant fallback."""
import functools

import torch

import train_pup_rir_compression
from utils import adaptive_mutation


native_merge = adaptive_mutation.moment_match_pairs
native_det = torch.linalg.det
cpu_det_required = False


def merge_eigenvector_det(matrix):
    global cpu_det_required
    if not matrix.is_cuda or matrix.shape[-2:] != (3, 3):
        return native_det(matrix)
    if not cpu_det_required:
        try:
            return native_det(matrix)
        except RuntimeError as error:
            if 'cusparseCreate' not in str(error):
                raise
            cpu_det_required = True
            print('Using CPU determinant sign for 3 × 3 merge eigenbases.', flush=True)
    determinant = native_det(matrix.detach().cpu())
    if not (torch.isfinite(determinant) & ((determinant.abs() - 1).abs() < 1e-4)).all():
        raise RuntimeError('Expected an orthonormal merge eigenbasis')
    return determinant.to(matrix.device)


@functools.wraps(native_merge)
def merge(*args, **kwargs):
    # The merge uses only the sign of the eigenbasis determinant.
    torch.linalg.det = merge_eigenvector_det
    try:
        return native_merge(*args, **kwargs)
    finally:
        torch.linalg.det = native_det


if __name__ == '__main__':
    adaptive_mutation.moment_match_pairs = merge
    train_pup_rir_compression.main()
