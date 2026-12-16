package statekit_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/statekit"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/testutil"
	"github.com/yuuka-ai/yuuka/backend/cpu"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

func ropeReference(vec []float32, heads, stride, headDim, rotDim, pos int, base float64) []float64 {
	out := make([]float64, len(vec))
	for i, v := range vec {
		out[i] = float64(v)
	}
	half := rotDim / 2
	for i := 0; i < half; i++ {
		theta := float64(pos) * math.Pow(base, -2*float64(i)/float64(rotDim))
		c, s := math.Cos(theta), math.Sin(theta)
		for h := 0; h < heads; h++ {
			off := h*stride + i
			x0, x1 := out[off], out[off+half]
			out[off] = x0*c - x1*s
			out[off+half] = x0*s + x1*c
		}
	}
	return out
}

func relRotErr(cand []float32, ref []float64, cfg *qwen35.Config) float64 {
	var num, den float64
	half := cfg.RoPEDim / 2
	for h := 0; h < cfg.KVHeadCount; h++ {
		for d := 0; d < cfg.RoPEDim; d++ {
			idx := h*cfg.HeadDim + d
			if d >= half {
				// still part of the rotating pair; included via second half
			}
			diff := float64(cand[idx]) - ref[idx]
			num += diff * diff
			den += ref[idx] * ref[idx]
		}
	}
	return math.Sqrt(num) / math.Sqrt(den)
}

func relErrF32(a, b []float32, cfg *qwen35.Config) float64 {
	var num, den float64
	for h := 0; h < cfg.KVHeadCount; h++ {
		for d := 0; d < cfg.RoPEDim; d++ {
			idx := h*cfg.HeadDim + d
			diff := float64(a[idx]) - float64(b[idx])
			num += diff * diff
			den += float64(b[idx]) * float64(b[idx])
		}
	}
	return math.Sqrt(num) / math.Sqrt(den)
}

func TestDeltaRoPEAgainstIndependentFP64(t *testing.T) {
	cfg := testutil.Geometry4B()
	limit := 16 * math.Ldexp(1, -24)
	limitF16 := limit + 4*math.Ldexp(1, -11)
	rng := rand.New(rand.NewSource(41))
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	for _, delta := range []int{64, 256, 1024} {
		for _, pos := range []int{delta, delta + 7, 2 * delta} {
			orig := make([]float32, kvDim)
			for h := 0; h < cfg.KVHeadCount; h++ {
				for d := 0; d < cfg.RoPEDim; d++ {
					orig[h*cfg.HeadDim+d] = float32(rng.Float64()*2 - 1)
				}
				// non-rotating dims with arbitrary finite values that must stay fixed
				for d := cfg.RoPEDim; d < cfg.HeadDim; d++ {
					orig[h*cfg.HeadDim+d] = float32(d)*0.5 - 7
				}
			}
			ref := ropeReference(orig, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, pos-delta, cfg.RoPEFreqBase)
			direct := append([]float32(nil), orig...)
			cpu.ApplyRoPE(direct, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, pos-delta, cfg.RoPEFreqBase)
			composite := append([]float32(nil), orig...)
			cpu.ApplyRoPE(composite, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, pos, cfg.RoPEFreqBase)
			statekit.ApplyDeltaRoPE(composite, cfg, delta)
			eDirect := relRotErr(direct, ref, cfg)
			eComp := relRotErr(composite, ref, cfg)
			eBetween := relErrF32(composite, direct, cfg)
			if eDirect > limit || eComp > limit || eBetween > limit {
				t.Fatalf("delta=%d pos=%d rope error direct=%g comp=%g between=%g limit=%g", delta, pos, eDirect, eComp, eBetween, limit)
			}
			// Non-rotating dims must be bitwise unchanged by both paths.
			for h := 0; h < cfg.KVHeadCount; h++ {
				for d := cfg.RoPEDim; d < cfg.HeadDim; d++ {
					idx := h*cfg.HeadDim + d
					if math.Float32bits(composite[idx]) != math.Float32bits(orig[idx]) ||
						math.Float32bits(direct[idx]) != math.Float32bits(orig[idx]) {
						t.Fatalf("non-rotating dim %d/%d changed", h, d)
					}
				}
			}
			// Negative controls: wrong sign and shuffled rotating halves must be rejected.
			wrongSign := append([]float32(nil), orig...)
			cpu.ApplyRoPE(wrongSign, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, pos, cfg.RoPEFreqBase)
			cpu.ApplyRoPE(wrongSign, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, delta, cfg.RoPEFreqBase)
			if relErrF32(wrongSign, direct, cfg) <= limit {
				t.Fatalf("wrong-sign negative control not rejected")
			}
			shuffled := append([]float32(nil), composite...)
			half := cfg.RoPEDim / 2
			for h := 0; h < cfg.KVHeadCount; h++ {
				for i := 0; i < half; i++ {
					a, b := h*cfg.HeadDim+i, h*cfg.HeadDim+half+i
					shuffled[a], shuffled[b] = shuffled[b], shuffled[a]
				}
			}
			if relErrF32(shuffled, direct, cfg) <= limit {
				t.Fatalf("shuffled-dim negative control not rejected")
			}
		}
	}
	// F16 real KV row encode/decode path: H(R(-delta) H(R(p) K)) vs H(R(p-delta) K).
	synth := *cfg
	synth.BlockCount = 1
	synth.FullAttentionInterval = 1
	pool, err := qwen35.NewKVPoolWithFormat(&synth, 1, 16, qwen35.KVF16)
	if err != nil {
		t.Fatal(err)
	}
	alloc, err := memory.NewAllocator(1, 16)
	if err != nil {
		t.Fatal(err)
	}
	table := memory.NewTable(alloc)
	if err := table.Cover(16); err != nil {
		t.Fatal(err)
	}
	defer table.Release()
	k := make([]float32, kvDim)
	for h := 0; h < cfg.KVHeadCount; h++ {
		for d := 0; d < cfg.RoPEDim; d++ {
			k[h*cfg.HeadDim+d] = float32(rng.Float64()*2 - 1)
		}
	}
	vzero := make([]float32, kvDim)
	for _, delta := range []int{64, 256, 1024} {
		pos := 2 * delta
		rotP := append([]float32(nil), k...)
		cpu.ApplyRoPE(rotP, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, pos, cfg.RoPEFreqBase)
		writeRead := func(slot int, row []float32) []float32 {
			if err := pool.WriteRow(0, table, slot, row, vzero); err != nil {
				t.Fatal(err)
			}
			out := make([]float32, kvDim)
			if err := pool.ReadK(0, table, slot, out); err != nil {
				t.Fatal(err)
			}
			return out
		}
		srcH := writeRead(0, rotP)
		compH := append([]float32(nil), srcH...)
		statekit.ApplyDeltaRoPE(compH, cfg, delta)
		outH := writeRead(1, compH)
		target := append([]float32(nil), k...)
		cpu.ApplyRoPE(target, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, pos-delta, cfg.RoPEFreqBase)
		targetH := writeRead(2, target)
		e := relErrF32(outH, targetH, cfg)
		if e > limitF16 {
			t.Fatalf("F16 delta=%d rope error=%g limit=%g", delta, e, limitF16)
		}
	}
}

func TestDeltaRoPEZeroAndHeadIndependence(t *testing.T) {
	cfg := testutil.TinyConfig()
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	orig := make([]float32, kvDim)
	for i := range orig {
		orig[i] = float32(i) * 0.25
	}
	got := append([]float32(nil), orig...)
	statekit.ApplyDeltaRoPE(got, cfg, 0)
	for i := range orig {
		if math.Float32bits(got[i]) != math.Float32bits(orig[i]) {
			t.Fatalf("delta=0 changed index %d", i)
		}
	}
	// Rotating only head 0 keys with scaled copy should rotate each head independently.
	statekit.ApplyDeltaRoPE(got, cfg, 3)
	want := append([]float32(nil), orig...)
	cpu.ApplyRoPE(want, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, -3, cfg.RoPEFreqBase)
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("head/rotation mismatch at %d", i)
		}
	}
}
