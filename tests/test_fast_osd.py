"""Unit tests for FastGpuJobsOSD and UnifiedSoftPriorDecoder soft-LLR calibration."""

import unittest

import numpy as np
import torch

from training_data.planar_488.atomic_layout import ATOMIC_COLORED_EMBEDDING
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.bp_cleanup import fault_matrices
from training_data.planar_488.fast_osd import FastGpuJobsOSD, _bitpack_syndromes_gpu, _bitpack_syndromes_np
from training_data.planar_488.soft_handoff import atomic_class_to_dem_columns, probabilities_to_llr
from training_data.planar_488.unified_decoder import prepare_soft_llrs


def _textbook_osd0(H_csc, syndrome: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Exact textbook GF(2) OSD-0 solver for small reference verification."""
    M, N = H_csc.shape
    order = np.argsort(scores, kind="stable")
    basis = {}
    piv_cols = []
    for col in order:
        vec = set(H_csc.indices[H_csc.indptr[col] : H_csc.indptr[col + 1]].tolist())
        while vec:
            p = min(vec)
            if p in basis:
                vec ^= basis[p]
            else:
                basis[p] = vec
                piv_cols.append(int(col))
                break
        if len(piv_cols) == M:
            break
    A = H_csc[:, piv_cols].toarray().astype(np.uint8)
    b = syndrome.astype(np.uint8).copy()
    row_idx = 0
    piv_rows = []
    for c in range(len(piv_cols)):
        ones = np.flatnonzero(A[row_idx:, c])
        if len(ones) == 0:
            continue
        r = row_idx + int(ones[0])
        if r != row_idx:
            A[[row_idx, r]] = A[[r, row_idx]]
            b[[row_idx, r]] = b[[r, row_idx]]
        flip = np.flatnonzero(A[:, c])
        flip = flip[flip != row_idx]
        A[flip] ^= A[row_idx]
        b[flip] ^= b[row_idx]
        piv_rows.append((row_idx, c))
        row_idx += 1
    e = np.zeros(N, dtype=np.uint8)
    for r, c in piv_rows:
        e[piv_cols[c]] = b[r]
    return e


class FastOsdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = build_atomic_training_cases(7, 7, 0.003, embedding=ATOMIC_COLORED_EMBEDDING)[0]
        cls.dem = cls.case.physical_case.circuit.detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=True,
        )
        cls.matrices = fault_matrices(cls.dem)

    def test_bitpacking_matches_numpy_including_sign_bit_63(self):
        syn = torch.randint(0, 2, (12, 231), dtype=torch.bool)
        syn[:, 63] = True
        syn[:, 127] = True
        syn[:, 191] = True
        p_torch = _bitpack_syndromes_gpu(syn, 4).numpy().view(np.uint64)
        p_np = _bitpack_syndromes_np(syn.numpy(), 4)
        np.testing.assert_array_equal(p_torch, p_np)

    def test_cpu_early_exit_osd0_is_bit_exact_and_parity_valid(self):
        sampler = self.dem.compile_sampler(seed=20261210)
        dets, _, _ = sampler.sample(shots=32)
        dets = dets[dets.any(axis=1)][:8]
        rng = np.random.default_rng(42)
        scores = rng.normal(loc=5.0, scale=4.0, size=(self.matrices.detectors.shape[1], len(dets))).astype(np.float32)

        osd = FastGpuJobsOSD(self.matrices, device="cpu")
        res = osd.decode_from_llrs(
            torch.from_numpy(dets), torch.from_numpy(scores), draws=1, cs_order=0, return_errors=True,
        )
        self.assertTrue(bool(res["solved"].all()))

        H_csc = self.matrices.detectors.tocsc()
        L_csc = self.matrices.logical.tocsc()
        for i in range(len(dets)):
            e_ours = res["errors"][i].numpy()
            rec = (H_csc @ e_ours) % 2
            np.testing.assert_array_equal(rec, dets[i].astype(np.uint8))
            log_expected = ((L_csc @ e_ours) % 2).astype(bool)
            np.testing.assert_array_equal(res["pred_logical"][i].numpy(), log_expected)
            e_ref = _textbook_osd0(H_csc, dets[i], scores[:, i])
            np.testing.assert_array_equal(e_ours, e_ref)

        res_cs = osd.decode_from_llrs(
            torch.from_numpy(dets), torch.from_numpy(scores), draws=1, cs_order=128, return_errors=True,
        )
        self.assertTrue(bool(res_cs["solved"].all()))
        for i in range(len(dets)):
            e_cs = res_cs["errors"][i].numpy()
            np.testing.assert_array_equal((H_csc @ e_cs) % 2, dets[i].astype(np.uint8))
            np.testing.assert_array_equal(res_cs["pred_logical"][i].numpy(), ((L_csc @ e_cs) % 2).astype(bool))
            self.assertLessEqual(float(res_cs["best_weight"][i]), float(res["best_weight"][i]) + 1e-3)

    def test_multi_draw_picks_minimum_physical_dem_weight(self):
        sampler = self.dem.compile_sampler(seed=20261211)
        dets, _, _ = sampler.sample(shots=16)
        dets = dets[dets.any(axis=1)][:4]
        base_llr = probabilities_to_llr(self.matrices.probabilities, eps=1e-7).astype(np.float32)
        scores = np.broadcast_to(base_llr[:, None], (len(base_llr), len(dets))).copy()

        osd = FastGpuJobsOSD(self.matrices, device="cpu")
        r1 = osd.decode_from_llrs(torch.from_numpy(dets), torch.from_numpy(scores), draws=1)
        r4 = osd.decode_from_llrs(torch.from_numpy(dets), torch.from_numpy(scores), draws=4, noise_sigma=1.5)
        self.assertTrue(bool(r4["solved"].all()))
        # Multi-draw includes Draw 0 exact scores, so best physical weight must be <= Draw 0 weight.
        self.assertTrue(bool((r4["best_weight"] <= r1["best_weight"] + 1e-4).all()))

    def test_prepare_soft_llrs_one_sided_cap_blocks_false_negative_inflation(self):
        cls_to_col = torch.as_tensor(atomic_class_to_dem_columns(self.case, self.matrices), dtype=torch.long)
        base_llr = torch.as_tensor(probabilities_to_llr(self.matrices.probabilities, eps=1e-7), dtype=torch.float32)
        # Extreme negative logits (false negatives: q -> 0) and positive logits (true faults: q -> 1)
        logits = torch.full((2, len(cls_to_col)), -20.0, dtype=torch.float32)
        logits[:, 0] = 10.0

        uncapped = prepare_soft_llrs(logits, base_llr, cls_to_col, alpha=1.0, cap_delta=None)
        capped = prepare_soft_llrs(logits, base_llr, cls_to_col, alpha=1.0, cap_delta=0.0)
        # Uncapped inflates false negatives to +13.8155 > base_llr
        self.assertGreater(float(uncapped.max().item()), float(base_llr.max().item()) + 1.0)
        # Capped never exceeds base_llr anywhere, while keeping strong negative LLR on likely fault
        self.assertTrue(bool((capped <= base_llr[:, None] + 1e-5).all()))
        self.assertLess(float(capped[cls_to_col[0], 0].item()), -5.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GPU OSD-CS parity test")
    def test_gpu_cuda_osd_cs_matches_cpu_bit_exact(self):
        """Verify warp-parallel CUDA sm_80 OSD-0 and OSD-CS128 match CPU OpenMP bit-for-bit."""
        sampler = self.dem.compile_sampler(seed=20261212)
        dets, _, _ = sampler.sample(shots=32)
        dets = dets[dets.any(axis=1)][:8]
        rng = np.random.default_rng(20261212)
        base_llr = probabilities_to_llr(self.matrices.probabilities, eps=1e-7).astype(np.float32)
        scores = base_llr[:, None] + rng.normal(0.0, 1.5, size=(len(base_llr), len(dets))).astype(np.float32)

        osd_cpu = FastGpuJobsOSD(self.matrices, device="cpu")
        osd_gpu = FastGpuJobsOSD(self.matrices, device="cuda:0")
        syn_cpu = torch.from_numpy(dets)
        scr_cpu = torch.from_numpy(scores)
        syn_gpu = syn_cpu.to("cuda:0")
        scr_gpu = scr_cpu.to("cuda:0")

        for cs_order in (0, 128):
            r_cpu = osd_cpu.decode_from_llrs(syn_cpu, scr_cpu, draws=1, cs_order=cs_order, return_errors=True)
            r_gpu = osd_gpu.decode_from_llrs(syn_gpu, scr_gpu, draws=1, cs_order=cs_order, return_errors=True)
            self.assertTrue(bool(r_gpu["solved"].all().item()))
            np.testing.assert_array_equal(r_gpu["pred_logical"].cpu().numpy(), r_cpu["pred_logical"].numpy())
            np.testing.assert_allclose(
                r_gpu["best_weight"].cpu().numpy(), r_cpu["best_weight"].numpy(), rtol=1e-5, atol=1e-4,
            )
            np.testing.assert_array_equal(r_gpu["errors"].cpu().numpy(), r_cpu["errors"].numpy())


if __name__ == "__main__":
    unittest.main()
