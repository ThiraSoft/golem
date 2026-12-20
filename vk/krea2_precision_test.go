package vk

import "testing"

func TestK2PrecisionDispatch(t *testing.T) {
	for _, tc := range []struct {
		precision  K2Precision
		small, big k2Kernel
	}{
		{"", k2MM8H, k2MM8HB}, {K2FP16, k2MM8H, k2MM8HB}, {K2FP8Native, k2Native128, k2Native256}, {K2FP8Dynamic, k2Dynamic128, k2Dynamic256},
	} {
		k := K2{precision: tc.precision}
		for from, want := range map[k2Kernel]k2Kernel{k2MM8H: tc.small, k2MM8HB: tc.big, k2MM8: k2MM8, k2MM16H: k2MM16H, k2MM16HB: k2MM16HB} {
			if got := k.productKernel(from, 0); got != want || got.tile() != from.tile() {
				t.Errorf("%q kernel %d: got %d want %d", tc.precision, from, got, want)
			}
			if k.productKernel(from, 32) != from {
				t.Errorf("%q replaced LoRA kernel %d", tc.precision, from)
			}
		}
	}
	k := K2{d: &Device{}}
	if k.SetPrecision(K2FP8Dynamic) == nil || k.SetPrecision(K2FP8Native) == nil {
		t.Fatal("FP8 accepted on unsupported device")
	}
}
