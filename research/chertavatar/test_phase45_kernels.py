import unittest

try:
    import pandas
except ImportError:
    pandas = None


@unittest.skipIf(pandas is None, "Needs pandas for kernel statistics")
class Census(unittest.TestCase):
    def test_named_device_events(self):
        from phase45.kernel_report import family

        cases = [
            ("nvjet_tst_192x192_64x4_2x1_v_bz_coopB_bias_TNN", "nvjet"),
            ("sm90_xmma_fprop_implicit_gemm_bf16", "convolution"),
            ("void pytorch_flash::flash_fwd_kernel", "attention"),
            ("void denominator<Packed>", "norm"),
            ("apply_rotation(__nv_bfloat16*,", "rotary"),
            ("grouped(Packed*,Packed*)", "grouped"),
            ("void at::native::CatArrayBatchedCopy_co", "copy"),
            ("void attention_gemm_kernel", "attention"),
            ("void nvjet_unknown", "other"),
        ]
        for sym, tag in cases:
            self.assertEqual(family(sym), tag)


if __name__ == "__main__":
    unittest.main()
