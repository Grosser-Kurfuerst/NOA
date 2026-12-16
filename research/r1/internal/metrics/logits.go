package metrics

import (
	"fmt"
	"math"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
)

// Groups are the only valid four-group keys.
var Groups = []string{"A", "B", "C", "D"}

// CaseMetrics holds all per-case first-step metrics defined by the R1 spec.
type CaseMetrics struct {
	KLA float64
	KLB float64
	KLC float64
	KLD float64

	KVIncrement    float64
	RecIncrement   float64
	JointIncrement float64
	MKV            float64
	MS             float64
	Interaction    float64
	G              float64
	KVRestoreDelta float64
	KLDToAdd       float64
	KLAToAdd       float64
	NegativeClamps int

	Top1A int32
	Top1B int32
	Top1C int32
	Top1D int32

	Top1MismatchA int
	Top1MismatchB int
	Top1MismatchC int
	Top1MismatchD int
}

// Top1 returns the earliest index with the largest logit.
func Top1(logits []float32) (int32, error) {
	if len(logits) == 0 {
		return 0, fmt.Errorf("%w: empty logits", modelio.ErrInvalid)
	}
	best := 0
	bestVal := logits[0]
	if math.IsNaN(float64(bestVal)) || math.IsInf(float64(bestVal), 0) {
		return 0, fmt.Errorf("%w: non-finite logit at 0", modelio.ErrInvalid)
	}
	for i := 1; i < len(logits); i++ {
		v := logits[i]
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, fmt.Errorf("%w: non-finite logit at %d", modelio.ErrInvalid, i)
		}
		if v > bestVal {
			bestVal = v
			best = i
		}
	}
	return int32(best), nil
}

// LogSoftmaxFP64 computes log-softmax using float64 accumulation after reading
// float32 logits. It rejects empty or non-finite vectors.
func LogSoftmaxFP64(logits []float32) ([]float64, error) {
	if len(logits) == 0 {
		return nil, fmt.Errorf("%w: empty logits", modelio.ErrInvalid)
	}
	maxVal := math.Inf(-1)
	for i, v := range logits {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("%w: non-finite logit at %d", modelio.ErrInvalid, i)
		}
		if f > maxVal {
			maxVal = f
		}
	}
	sum := 0.0
	for _, v := range logits {
		sum += math.Exp(float64(v) - maxVal)
	}
	if sum <= 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		return nil, fmt.Errorf("%w: invalid softmax denominator", modelio.ErrInvalid)
	}
	logSum := maxVal + math.Log(sum)
	out := make([]float64, len(logits))
	for i, v := range logits {
		lp := float64(v) - logSum
		if math.IsNaN(lp) || math.IsInf(lp, 0) {
			return nil, fmt.Errorf("%w: non-finite log probability at %d", modelio.ErrInvalid, i)
		}
		out[i] = lp
	}
	return out, nil
}

func validateVectorPair(ref, other []float32) error {
	if len(ref) == 0 || len(other) == 0 {
		return fmt.Errorf("%w: empty logits", modelio.ErrInvalid)
	}
	if len(ref) != len(other) {
		return fmt.Errorf("%w: logits length mismatch %d vs %d", modelio.ErrInvalid, len(ref), len(other))
	}
	for i := range ref {
		a, b := float64(ref[i]), float64(other[i])
		if math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(b) || math.IsInf(b, 0) {
			return fmt.Errorf("%w: non-finite logit at %d", modelio.ErrInvalid, i)
		}
	}
	return nil
}

func klWithClamp(ref, other []float32) (float64, bool, error) {
	if err := validateVectorPair(ref, other); err != nil {
		return 0, false, err
	}
	lp, err := LogSoftmaxFP64(ref)
	if err != nil {
		return 0, false, err
	}
	lg, err := LogSoftmaxFP64(other)
	if err != nil {
		return 0, false, err
	}
	var sum float64
	for i := range lp {
		sum += math.Exp(lp[i]) * (lp[i] - lg[i])
	}
	if math.IsNaN(sum) || math.IsInf(sum, 0) {
		return 0, false, fmt.Errorf("%w: non-finite KL", modelio.ErrInvalid)
	}
	if sum < -1e-12 {
		return 0, false, fmt.Errorf("%w: KL below -1e-12: %g", modelio.ErrInvalid, sum)
	}
	if sum < 0 {
		return 0, true, nil
	}
	return sum, false, nil
}

// KL returns KL(p_ref || p_other) computed in float64 from float32 logits.
func KL(ref, other []float32) (float64, error) {
	v, _, err := klWithClamp(ref, other)
	return v, err
}

// AdditiveLogits computes z_add = (B + C) - A in float32 element order.
func AdditiveLogits(a, b, c []float32) ([]float32, error) {
	if len(a) == 0 || len(b) == 0 || len(c) == 0 {
		return nil, fmt.Errorf("%w: empty logits", modelio.ErrInvalid)
	}
	if len(a) != len(b) || len(a) != len(c) {
		return nil, fmt.Errorf("%w: additive logits length mismatch", modelio.ErrInvalid)
	}
	out := make([]float32, len(a))
	for i := range out {
		for name, v := range map[string]float32{"A": a[i], "B": b[i], "C": c[i]} {
			f := float64(v)
			if math.IsNaN(f) || math.IsInf(f, 0) {
				return nil, fmt.Errorf("%w: non-finite %s logit at %d", modelio.ErrInvalid, name, i)
			}
		}
		v := (b[i] + c[i]) - a[i]
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("%w: non-finite additive logit at %d", modelio.ErrInvalid, i)
		}
		out[i] = v
	}
	return out, nil
}

// ComputeCaseMetrics computes all first-step metrics from exactly A/B/C/D
// logits vectors.
func ComputeCaseMetrics(logits map[string][]float32) (CaseMetrics, error) {
	var m CaseMetrics
	if len(logits) != 4 {
		return m, fmt.Errorf("%w: expected exactly A/B/C/D logits, got %d entries", modelio.ErrInvalid, len(logits))
	}
	for _, g := range Groups {
		if _, ok := logits[g]; !ok {
			return m, fmt.Errorf("%w: missing group %s logits", modelio.ErrInvalid, g)
		}
	}
	a, b, c, d := logits["A"], logits["B"], logits["C"], logits["D"]
	if err := validateVectorPair(a, b); err != nil {
		return m, err
	}
	if err := validateVectorPair(a, c); err != nil {
		return m, err
	}
	if err := validateVectorPair(a, d); err != nil {
		return m, err
	}
	ea, clampA, err := klWithClamp(a, a)
	if err != nil {
		return m, err
	}
	if ea != 0 {
		return m, fmt.Errorf("%w: E_A must be zero, got %g", modelio.ErrInvalid, ea)
	}
	m.NegativeClamps += boolInt(clampA)
	eb, cb, err := klWithClamp(a, b)
	if err != nil {
		return m, err
	}
	ec, cc, err := klWithClamp(a, c)
	if err != nil {
		return m, err
	}
	ed, cd, err := klWithClamp(a, d)
	if err != nil {
		return m, err
	}
	m.NegativeClamps += boolInt(cb) + boolInt(cc) + boolInt(cd)
	m.KLA, m.KLB, m.KLC, m.KLD = 0, eb, ec, ed
	m.KVIncrement = eb - ea
	m.RecIncrement = ec - ea
	m.JointIncrement = ed - ea
	m.MKV = ((eb - ea) + (ed - ec)) / 2
	m.MS = ((ec - ea) + (ed - eb)) / 2
	m.Interaction = ed - eb - ec + ea
	m.G = ed - ec
	m.KVRestoreDelta = m.G

	ta, err := Top1(a)
	if err != nil {
		return m, err
	}
	tb, err := Top1(b)
	if err != nil {
		return m, err
	}
	tc, err := Top1(c)
	if err != nil {
		return m, err
	}
	td, err := Top1(d)
	if err != nil {
		return m, err
	}
	m.Top1A, m.Top1B, m.Top1C, m.Top1D = ta, tb, tc, td
	m.Top1MismatchA = 0
	m.Top1MismatchB = boolInt(tb != ta)
	m.Top1MismatchC = boolInt(tc != ta)
	m.Top1MismatchD = boolInt(td != ta)

	zadd, err := AdditiveLogits(a, b, c)
	if err != nil {
		return m, err
	}
	// KL(p_D || p_add) and KL(p_A || p_add); first argument is reference.
	kda, clampDA, err := klWithClamp(d, zadd)
	if err != nil {
		return m, err
	}
	kaa, clampAA, err := klWithClamp(a, zadd)
	if err != nil {
		return m, err
	}
	m.NegativeClamps += boolInt(clampDA) + boolInt(clampAA)
	m.KLDToAdd = kda
	m.KLAToAdd = kaa
	return m, nil
}

func boolInt(v bool) int {
	if v {
		return 1
	}
	return 0
}
