package selfcheck

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/statekit"
	"github.com/yuuka-ai/yuuka/backend/cpu"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

// Preset engineering limits from phase-1a.md section 7.1.
func TRopeLimit() float64    { return 16 * math.Ldexp(1, -24) }
func TRopeF16Limit() float64 { return TRopeLimit() + 4*math.Ldexp(1, -11) }

// RecomputeAtol is the pre-agreed FP64 scalar verification tolerance.
const RecomputeAtol = 1e-10

type ropeSample struct {
	Seed               int64   `json:"seed"`
	Delta              int     `json:"delta"`
	Position           int     `json:"position"`
	VectorKind         string  `json:"vector_kind"`
	FP32DirectVsFP64   float64 `json:"fp32_direct_vs_fp64"`
	FP32CompositeVsFP64 float64 `json:"fp32_composite_vs_fp64"`
	FP32CompositeVsDirect float64 `json:"fp32_composite_vs_direct"`
	F16CompositeVsTarget float64 `json:"f16_composite_vs_f16_target"`
	F16TargetVsFP64    float64 `json:"f16_target_vs_fp64"`
	NegWrongSign       float64 `json:"negative_wrong_sign_err"`
	NegShuffle         float64 `json:"negative_shuffle_err"`
}

// ropeCalibrationResult is stored as item #4 raw/controls.
type ropeCalibrationResult struct {
	Raw                map[string]any `json:"raw"`
	Pass               bool           `json:"pass"`
	TRope              float64        `json:"T_rope"`
	TRopeF16           float64        `json:"T_rope_f16"`
	NegativeControlsOK bool           `json:"negative_controls_ok"`
}

func ropeFP64(vec []float32, heads, stride, headDim, rotDim, pos int, base float64) []float64 {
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

func rotatingDims(cfg *qwen35.Config, fn func(off, i int)) {
	half := cfg.RoPEDim / 2
	for h := 0; h < cfg.KVHeadCount; h++ {
		for i := 0; i < half; i++ {
			fn(h*cfg.HeadDim+i, i)
			fn(h*cfg.HeadDim+half+i, i+half)
		}
	}
}

func relErrFP32VsFP64(cand []float32, ref []float64, cfg *qwen35.Config) (float64, error) {
	var num, den float64
	rotatingDims(cfg, func(off, _ int) {
		d := float64(cand[off]) - ref[off]
		num += d * d
		den += ref[off] * ref[off]
	})
	if den == 0 {
		return 0, fmt.Errorf("rope calibration: zero reference norm")
	}
	return math.Sqrt(num) / math.Sqrt(den), nil
}

func relErrFP32(cand, ref []float32, cfg *qwen35.Config) (float64, error) {
	var num, den float64
	rotatingDims(cfg, func(off, _ int) {
		d := float64(cand[off]) - float64(ref[off])
		num += d * d
		den += float64(ref[off]) * float64(ref[off])
	})
	if den == 0 {
		return 0, fmt.Errorf("rope calibration: zero target norm")
	}
	return math.Sqrt(num) / math.Sqrt(den), nil
}

func shuffleRotatingDims(v []float32, cfg *qwen35.Config) []float32 {
	out := append([]float32(nil), v...)
	half := cfg.RoPEDim / 2
	for h := 0; h < cfg.KVHeadCount; h++ {
		for i := 0; i < half; i++ {
			out[h*cfg.HeadDim+i], out[h*cfg.HeadDim+half+i] = out[h*cfg.HeadDim+half+i], out[h*cfg.HeadDim+i]
		}
	}
	return out
}

func makeRopeVector(cfg *qwen35.Config, rng *rand.Rand, kind string) []float32 {
	v := make([]float32, cfg.KVHeadCount*cfg.HeadDim)
	half := cfg.RoPEDim / 2
	switch kind {
	case "basis":
		// One unit basis vector in each head's rotating subspace, normalized
		// over the whole rotating part.
		scale := float32(1.0 / math.Sqrt(float64(cfg.KVHeadCount)))
		for h := 0; h < cfg.KVHeadCount; h++ {
			v[h*cfg.HeadDim] = scale
		}
	case "normalized_random":
		var sum float64
		for h := 0; h < cfg.KVHeadCount; h++ {
			for i := 0; i < cfg.RoPEDim; i++ {
				val := float64(rng.Float32()*2 - 1)
				off := h*cfg.HeadDim + i
				if i >= cfg.RoPEDim {
					_ = off
				}
				v[off] = float32(val)
				sum += val * val
			}
		}
		// Put a small non-zero value into the second half of each head's
		// rotating dims if rng happened to produce low values; normalization
		// ensures unit rotating norm.
		if sum == 0 {
			v[0] = 1
			sum = 1
		}
		scale := float32(1.0 / math.Sqrt(sum))
		for h := 0; h < cfg.KVHeadCount; h++ {
			for i := 0; i < cfg.RoPEDim; i++ {
				v[h*cfg.HeadDim+i] *= scale
			}
		}
		for h := 0; h < cfg.KVHeadCount; h++ {
			for i := 0; i < cfg.RoPEDim; i++ {
				if i >= half {
					_ = i
				}
			}
		}
	default:
		panic("unknown rope vector kind")
	}
	return v
}

func f16RowEncodeDecode(pool *qwen35.KVPool, table *memory.Table, pos int, k []float32) ([]float32, error) {
	vZero := make([]float32, len(k))
	if err := pool.WriteRow(0, table, pos, k, vZero); err != nil {
		return nil, err
	}
	out := make([]float32, len(k))
	if err := pool.ReadK(0, table, pos, out); err != nil {
		return nil, err
	}
	return out, nil
}

// runRopeCalibration implements selfcheck #4 using an independent FP64 rotary
// reference, FP32 direct/composite paths, a real F16 KV row encode/decode
// path, and wrong-sign/shuffled-dimension negative controls.
func runRopeCalibration(cfg *qwen35.Config, seeds []int64) (ropeCalibrationResult, error) {
	res := ropeCalibrationResult{TRope: TRopeLimit(), TRopeF16: TRopeF16Limit()}
	if cfg == nil {
		return res, fmt.Errorf("rope calibration: nil config")
	}
	synth := *cfg
	synth.BlockCount = 1
	synth.FullAttentionInterval = 1
	pool, err := qwen35.NewKVPoolWithFormat(&synth, 1, 16, qwen35.KVF16)
	if err != nil {
		return res, fmt.Errorf("rope calibration: create F16 KV pool: %w", err)
	}
	alloc, err := memory.NewAllocator(1, 16)
	if err != nil {
		return res, fmt.Errorf("rope calibration: allocator: %w", err)
	}
	table := memory.NewTable(alloc)
	if err := table.Cover(16); err != nil {
		return res, fmt.Errorf("rope calibration: table cover: %w", err)
	}
	defer table.Release()

	deltas := []int{64, 256, 1024}
	positionsFor := func(delta int) []int {
		return []int{delta, delta + 1, delta + 7, 2 * delta, 4 * delta}
	}
	var samples []ropeSample
	maxDirect, maxComp, maxCompDirect, maxF16Comp, maxF16Target := 0.0, 0.0, 0.0, 0.0, 0.0
	maxNegSign, maxNegShuffle := 0.0, 0.0
	var maxDirectWhere, maxCompWhere, maxCompDirectWhere, maxF16Where, maxNegSignWhere, maxNegShuffleWhere map[string]any
	for _, seed := range seeds {
		rng := rand.New(rand.NewSource(seed))
		for _, delta := range deltas {
			for _, pos := range positionsFor(delta) {
				for _, kind := range []string{"basis", "normalized_random"} {
					orig := makeRopeVector(cfg, rng, kind)
					ref := ropeFP64(orig, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, pos-delta, cfg.RoPEFreqBase)
					direct := append([]float32(nil), orig...)
					cpu.ApplyRoPE(direct, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, pos-delta, cfg.RoPEFreqBase)
					comp := append([]float32(nil), orig...)
					cpu.ApplyRoPE(comp, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, pos, cfg.RoPEFreqBase)
					statekit.ApplyDeltaRoPE(comp, cfg, delta)

					eDirect, err := relErrFP32VsFP64(direct, ref, cfg)
					if err != nil {
						return res, err
					}
					eComp, err := relErrFP32VsFP64(comp, ref, cfg)
					if err != nil {
						return res, err
					}
					eCompDirect, err := relErrFP32(comp, direct, cfg)
					if err != nil {
						return res, err
					}

					// Real F16 KV row path: H(R(-delta) H(R(p) K)) vs H(R(p-delta) K).
					rotP := append([]float32(nil), orig...)
					cpu.ApplyRoPE(rotP, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, pos, cfg.RoPEFreqBase)
					srcH, err := f16RowEncodeDecode(pool, table, 0, rotP)
					if err != nil {
						return res, err
					}
					compH := append([]float32(nil), srcH...)
					statekit.ApplyDeltaRoPE(compH, cfg, delta)
					outH, err := f16RowEncodeDecode(pool, table, 1, compH)
					if err != nil {
						return res, err
					}
					targetH, err := f16RowEncodeDecode(pool, table, 2, direct)
					if err != nil {
						return res, err
					}
					eF16Comp, err := relErrFP32(outH, targetH, cfg)
					if err != nil {
						return res, err
					}
					eF16Target, err := relErrFP32VsFP64(targetH, ref, cfg)
					if err != nil {
						return res, err
					}

					// Negative controls: wrong sign and shuffled rotating dims.
					wrongSign := append([]float32(nil), rotP...)
					cpu.ApplyRoPE(wrongSign, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, delta, cfg.RoPEFreqBase)
					eNegSign, err := relErrFP32(wrongSign, direct, cfg)
					if err != nil {
						return res, err
					}
					shuffled := shuffleRotatingDims(comp, cfg)
					eNegShuffle, err := relErrFP32(shuffled, direct, cfg)
					if err != nil {
						return res, err
					}

					sample := ropeSample{
						Seed: seed, Delta: delta, Position: pos, VectorKind: kind,
						FP32DirectVsFP64: eDirect, FP32CompositeVsFP64: eComp, FP32CompositeVsDirect: eCompDirect,
						F16CompositeVsTarget: eF16Comp, F16TargetVsFP64: eF16Target,
						NegWrongSign: eNegSign, NegShuffle: eNegShuffle,
					}
					samples = append(samples, sample)
					where := map[string]any{"seed": seed, "delta": delta, "position": pos, "vector_kind": kind}
					if eDirect > maxDirect {
						maxDirect, maxDirectWhere = eDirect, where
					}
					if eComp > maxComp {
						maxComp, maxCompWhere = eComp, where
					}
					if eCompDirect > maxCompDirect {
						maxCompDirect, maxCompDirectWhere = eCompDirect, where
					}
					if eF16Comp > maxF16Comp {
						maxF16Comp, maxF16Where = eF16Comp, where
					}
					if eF16Target > maxF16Target {
						maxF16Target = eF16Target
					}
					if eNegSign > maxNegSign {
						maxNegSign, maxNegSignWhere = eNegSign, where
					}
					if eNegShuffle > maxNegShuffle {
						maxNegShuffle, maxNegShuffleWhere = eNegShuffle, where
					}
				}
			}
		}
	}
	limit := TRopeLimit()
	limitF16 := TRopeF16Limit()
	fp32Max := math.Max(maxDirect, math.Max(maxComp, maxCompDirect))
	f16Max := math.Max(maxF16Comp, maxF16Target)
	negSignRejected := maxNegSign > limit
	negShuffleRejected := maxNegShuffle > limit
	pass := fp32Max <= limit && f16Max <= limitF16 && negSignRejected && negShuffleRejected
	res.Pass = pass
	res.NegativeControlsOK = negSignRejected && negShuffleRejected
	res.Raw = map[string]any{
		"t_rope_limit":                 limit,
		"t_rope_f16_limit":             limitF16,
		"seeds":                        seeds,
		"fp32_max_error":               fp32Max,
		"fp32_direct_vs_fp64_max":      maxDirect,
		"fp32_direct_vs_fp64_where":    maxDirectWhere,
		"fp32_composite_vs_fp64_max":   maxComp,
		"fp32_composite_vs_fp64_where": maxCompWhere,
		"fp32_composite_vs_direct_max": maxCompDirect,
		"fp32_composite_vs_direct_where": maxCompDirectWhere,
		"f16_max_error":                f16Max,
		"f16_composite_vs_target_max":  maxF16Comp,
		"f16_composite_vs_target_where": maxF16Where,
		"f16_target_vs_fp64_max":       maxF16Target,
		"negative_sign_max_error":      maxNegSign,
		"negative_sign_where":          maxNegSignWhere,
		"negative_shuffle_max_error":   maxNegShuffle,
		"negative_shuffle_where":       maxNegShuffleWhere,
		"samples":                      samples,
	}
	res.Raw["negative_sign_rejected"] = negSignRejected
	res.Raw["negative_shuffle_rejected"] = negShuffleRejected
	return res, nil
}
