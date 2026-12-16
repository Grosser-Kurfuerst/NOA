package metrics

import (
	"errors"
	"math"
	"testing"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
)

func vec(vals ...float32) []float32 { return vals }

func TestKLAndTop1Basics(t *testing.T) {
	if got, err := Top1(vec(1, 3, 3, 2)); err != nil || got != 1 {
		t.Fatalf("tie earliest top1=%d err=%v", got, err)
	}
	if got, err := Top1(vec(-1, -3)); err != nil || got != 0 {
		t.Fatalf("top1=%d err=%v", got, err)
	}
	if _, err := Top1(nil); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("empty top1 err=%v", err)
	}
	if _, err := Top1(vec(float32(math.NaN()), 1)); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("nan top1 err=%v", err)
	}
	kl, err := KL(vec(0, 0), vec(0, 0))
	if err != nil || kl != 0 {
		t.Fatalf("identical KL=%g err=%v", kl, err)
	}
	if _, err := KL(vec(0, 0), vec(0)); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("shape mismatch err=%v", err)
	}
	if _, err := KL(nil, nil); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("empty err=%v", err)
	}
	if _, err := KL(vec(0, float32(math.Inf(1))), vec(0, 0)); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("inf err=%v", err)
	}
	// Analytic two-class example: p=(2/3,1/3), q=(1/3,2/3).
	p := vec(0, 0)
	q := vec(float32(math.Log(2)), 0)
	got, err := KL(p, q)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got-0.5*math.Log(9.0/8.0)) > 1e-6 {
		t.Fatalf("analytic KL=%g", got)
	}
}

func TestComputeCaseMetricsIdenticalAndAnalytic(t *testing.T) {
	z := vec(0, 0)
	m, err := ComputeCaseMetrics(map[string][]float32{"A": z, "B": z, "C": z, "D": z})
	if err != nil {
		t.Fatal(err)
	}
	if m.KLA != 0 || m.KLB != 0 || m.KLC != 0 || m.KLD != 0 || m.Interaction != 0 || m.G != 0 {
		t.Fatalf("identical metrics nonzero: %+v", m)
	}
	if m.Top1A != 0 || m.Top1B != 0 || m.Top1C != 0 || m.Top1D != 0 || m.Top1MismatchB != 0 {
		t.Fatalf("top1 mismatch on identical: %+v", m)
	}
	if m.KLDToAdd != 0 || m.KLAToAdd != 0 || m.NegativeClamps != 0 {
		t.Fatalf("additive nonzero: %+v", m)
	}
	// Analytic zA=zC=zD=(0,0), zB=(ln 3,0): KL(p_A||p_B) = log(4/3) - log(2)? compute directly.
	a := vec(0, 0)
	b := vec(float32(math.Log(3)), 0)
	m2, err := ComputeCaseMetrics(map[string][]float32{"A": a, "B": b, "C": a, "D": a})
	if err != nil {
		t.Fatal(err)
	}
	// p_A=(1/2,1/2), p_B=(3/4,1/4); KL=0.5*ln(2/3)+0.5*ln(2)=0.5*ln(4/3)=0.14384103622589045.
	wantKL := 0.5 * math.Log(4.0/3.0)
	if math.Abs(m2.KLB-wantKL) > 1e-6 {
		t.Fatalf("KLB=%g want ~%g", m2.KLB, wantKL)
	}
	// z_add = B, so both additive KLs equal KL(A||B).
	if math.Abs(m2.KLDToAdd-wantKL) > 1e-6 || math.Abs(m2.KLAToAdd-wantKL) > 1e-6 {
		t.Fatalf("additive KL mismatch: %+v", m2)
	}
	// z_A=z_C, z_D=z_B => z_add=z_B=z_D, kl_D_to_add=0.
	m3, err := ComputeCaseMetrics(map[string][]float32{"A": a, "B": b, "C": a, "D": b})
	if err != nil {
		t.Fatal(err)
	}
	if m3.KLDToAdd != 0 {
		t.Fatalf("kl_D_to_add=%g want 0", m3.KLDToAdd)
	}
	if math.Abs(m3.KLDToAdd) > 1e-12 {
		t.Fatalf("kl_D_to_add=%g", m3.KLDToAdd)
	}
	// Negative interaction example: B and C deviate in opposite directions, D=A.
	b2 := vec(float32(math.Log(2)), 0)
	c2 := vec(float32(-math.Log(2)), 0)
	m4, err := ComputeCaseMetrics(map[string][]float32{"A": a, "B": b2, "C": c2, "D": a})
	if err != nil {
		t.Fatal(err)
	}
	if !(m4.Interaction < 0) {
		t.Fatalf("expected negative interaction, got %+v", m4)
	}
	if math.Abs(m4.KLDToAdd) > 1e-12 || math.Abs(m4.KLAToAdd) > 1e-12 {
		t.Fatalf("additive KL should be zero in symmetric cancellation: %+v", m4)
	}
	if math.Abs(m4.MKV-m4.MS) > 1e-12 {
		t.Fatalf("M_KV and M_S should match under swapped equal channels: %+v", m4)
	}
	// Swapping B and C leaves I unchanged and swaps MKV/MS.
	m5, err := ComputeCaseMetrics(map[string][]float32{"A": a, "B": c2, "C": b2, "D": a})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(m4.Interaction-m5.Interaction) > 1e-12 {
		t.Fatalf("interaction not symmetric")
	}
	if math.Abs(m4.MKV-m5.MS) > 1e-12 || math.Abs(m4.MS-m5.MKV) > 1e-12 {
		t.Fatalf("MKV/MS did not swap")
	}
	if math.Float64bits(m4.Interaction) != math.Float64bits(m5.Interaction) {
		// mathematically equal; FP64 summation order may differ slightly? check close is enough
		if math.Abs(m4.Interaction-m5.Interaction) > 1e-12 {
			t.Fatalf("interaction mismatch")
		}
	}
}

func TestComputeCaseMetricsValidation(t *testing.T) {
	a := vec(0, 0)
	cases := []map[string][]float32{
		{"A": a, "B": a, "C": a},
		{"A": a, "B": a, "C": a, "D": a, "E": a},
		{"A": a, "B": vec(0), "C": a, "D": a},
		{"A": a, "B": vec(0, float32(math.NaN())), "C": a, "D": a},
		{"A": a, "B": a, "C": vec(0, float32(math.Inf(-1))), "D": a},
		{"A": nil, "B": a, "C": a, "D": a},
	}
	for i, c := range cases {
		if _, err := ComputeCaseMetrics(c); !errors.Is(err, modelio.ErrInvalid) {
			t.Fatalf("case %d err=%v", i, err)
		}
	}
	if _, err := AdditiveLogits(a, vec(0), a); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("additive mismatch err=%v", err)
	}
	if _, err := LogSoftmaxFP64(nil); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("empty logsoftmax err=%v", err)
	}
	if _, err := LogSoftmaxFP64(vec(float32(math.NaN()))); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("nan logsoftmax err=%v", err)
	}
}

func TestStatsMeanMedianBootstrap(t *testing.T) {
	if v, err := Mean([]float64{1, 2, 3}); err != nil || v != 2 {
		t.Fatalf("mean=%g err=%v", v, err)
	}
	if _, err := Mean(nil); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("empty mean err=%v", err)
	}
	if _, err := Mean([]float64{1, math.NaN()}); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("nan mean err=%v", err)
	}
	if v, err := Median([]float64{3, 1, 2}); err != nil || v != 2 {
		t.Fatalf("median=%g err=%v", v, err)
	}
	if v, err := Median([]float64{4, 1, 3, 2}); err != nil || v != 2.5 {
		t.Fatalf("median even=%g err=%v", v, err)
	}
	if _, err := Median(nil); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("empty median err=%v", err)
	}
	obs := []Observation{
		{TaskID: "t1", Value: 1}, {TaskID: "t1", Value: 3},
		{TaskID: "t2", Value: 5}, {TaskID: "t3", Value: 7},
	}
	ci1, err := BootstrapTaskCI(obs, 42, 500)
	if err != nil {
		t.Fatal(err)
	}
	ci2, err := BootstrapTaskCI(obs, 42, 500)
	if err != nil {
		t.Fatal(err)
	}
	if !ci1.Estimable || ci1.Tasks != 3 || ci1.Observations != 4 || ci1.Point != 4 {
		t.Fatalf("unexpected CI summary: %+v", ci1)
	}
	if ci1.Low != ci2.Low || ci1.High != ci2.High || ci1.Low > ci1.Point || ci1.High < ci1.Point {
		t.Fatalf("bootstrap not deterministic/valid: %+v vs %+v", ci1, ci2)
	}
	single, err := BootstrapTaskCI([]Observation{{TaskID: "t1", Value: 2}, {TaskID: "t1", Value: 4}}, 42, 100)
	if err != nil {
		t.Fatal(err)
	}
	if single.Estimable || single.Low != 3 || single.High != 3 {
		t.Fatalf("single task CI: %+v", single)
	}
	if _, err := BootstrapTaskCI(nil, 42, 10); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("empty obs err=%v", err)
	}
	if _, err := BootstrapTaskCI(obs, 42, 0); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("zero resamples err=%v", err)
	}
	if _, err := BootstrapTaskCI([]Observation{{TaskID: "", Value: 1}}, 42, 10); !errors.Is(err, modelio.ErrInvalid) {
		t.Fatalf("empty task err=%v", err)
	}
}
