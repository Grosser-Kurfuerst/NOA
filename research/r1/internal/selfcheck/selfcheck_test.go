package selfcheck

import (
	"encoding/binary"
	"errors"
	"math"
	"path/filepath"
	"testing"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/statekit"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/testutil"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

func TestRopeLimitsPreset(t *testing.T) {
	if TRopeLimit() != 16*math.Ldexp(1, -24) {
		t.Fatalf("T_rope=%g", TRopeLimit())
	}
	if TRopeF16Limit() != TRopeLimit()+4*math.Ldexp(1, -11) {
		t.Fatalf("T_rope_f16=%g", TRopeF16Limit())
	}
	if RecomputeAtol != 1e-10 {
		t.Fatalf("recompute_atol=%g", RecomputeAtol)
	}
}

func TestRunRopeCalibrationPassesAndRejectsNegatives(t *testing.T) {
	cfg := testutil.Geometry4B()
	res, err := runRopeCalibration(cfg, []int64{41, 42})
	if err != nil {
		t.Fatalf("calibration: %v", err)
	}
	if !res.Pass || !res.NegativeControlsOK {
		t.Fatalf("calibration did not pass: %+v", res)
	}
	if res.Raw["negative_sign_rejected"] != true || res.Raw["negative_shuffle_rejected"] != true {
		t.Fatalf("negative controls not rejected: %+v", res.Raw)
	}
	fp32Max, _ := res.Raw["fp32_max_error"].(float64)
	f16Max, _ := res.Raw["f16_max_error"].(float64)
	if fp32Max > TRopeLimit() || f16Max > TRopeF16Limit() {
		t.Fatalf("calibration errors exceed limits: fp32=%g f16=%g", fp32Max, f16Max)
	}
	if _, err := runRopeCalibration(nil, []int64{41}); err == nil {
		t.Fatalf("nil cfg accepted")
	}
}

func TestPerturbSingleGDNHeadAndConvChangesOutputRepeatably(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	_ = testutil.BuildTinyGGUF(t, path)
	loaded, err := modelio.LoadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer loaded.Close()
	cfg := loaded.Model.Config
	layout := loaded.Layout
	prefix := []int32{1, 2, 3, 4, 5, 6}
	query := []int32{65, 66}
	base, err := statekit.NewGroupState(cfg, 16, qwen35.KVF16)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := loaded.Model.Prefill(prefix, base, false); err != nil {
		t.Fatal(err)
	}
	baseSnap := append([]byte(nil), base.Snapshot()...)
	if err := statekit.ParseSnapshot(layout, baseSnap); err != nil {
		t.Fatal(err)
	}
	probeFromRaw := func(raw []byte) ([]float32, error) {
		st, err := statekit.NewGroupState(cfg, 16, qwen35.KVF16)
		if err != nil {
			return nil, err
		}
		if err := st.Restore(append([]byte(nil), raw...)); err != nil {
			return nil, err
		}
		if err := st.SetPos(len(prefix)); err != nil {
			return nil, err
		}
		// Copy KV from base so attention is identical across perturbed states.
		if err := statekit.CopyExactKV(st, base, cfg, 0, 0, len(prefix)); err != nil {
			// st already has restored recurrent state; CopyExactKV writes KV only.
			return nil, err
		}
		if err := st.Restore(append([]byte(nil), raw...)); err != nil {
			return nil, err
		}
		if err := st.SetPos(len(prefix)); err != nil {
			return nil, err
		}
		if _, err := loaded.Model.Forward(query, st); err != nil {
			return nil, err
		}
		return append([]float32(nil), loaded.Model.LastHidden(st)...), nil
	}
	// Compare full first-step logits instead of hidden for direct output effect.
	probeLogits := func(raw []byte) ([]float32, error) {
		st, err := statekit.NewGroupState(cfg, 16, qwen35.KVF16)
		if err != nil {
			return nil, err
		}
		if err := statekit.CopyExactKV(st, base, cfg, 0, 0, len(prefix)); err != nil {
			return nil, err
		}
		if err := st.Restore(append([]byte(nil), raw...)); err != nil {
			return nil, err
		}
		if err := st.SetPos(len(prefix)); err != nil {
			return nil, err
		}
		out, err := loaded.Model.Forward(query, st)
		if err != nil {
			return nil, err
		}
		return append([]float32(nil), out...), nil
	}
	_ = probeFromRaw
	baseLogits, err := probeLogits(baseSnap)
	if err != nil {
		t.Fatal(err)
	}
	// Perturb one GDN head in layer 0 by writing a finite delta into snapshot.
	slot := layout.Slots[0]
	headBytes := int(float64(layout.StateSize*layout.StateSize) * 4)
	gdnPert := append([]byte(nil), baseSnap...)
	for i := 0; i < headBytes; i += 4 {
		off := (slot.SOffset)*4 + i
		v := math.Float32frombits(binary.LittleEndian.Uint32(gdnPert[off:]))
		binary.LittleEndian.PutUint32(gdnPert[off:], math.Float32bits(v+2.0))
	}
	gdnLogits1, err := probeLogits(gdnPert)
	if err != nil {
		t.Fatal(err)
	}
	gdnLogits2, err := probeLogits(gdnPert)
	if err != nil {
		t.Fatal(err)
	}
	gdnMax, err := maxAbsDiff(baseLogits, gdnLogits1)
	if err != nil {
		t.Fatal(err)
	}
	if gdnMax == 0 || !bitsEqual(gdnLogits1, gdnLogits2) {
		t.Fatalf("GDN perturbation not observable/repeatable: maxAbs=%g repeat=%v", gdnMax, bitsEqual(gdnLogits1, gdnLogits2))
	}
	// Perturb Conv vector for the same recurrent layer.
	convPert := append([]byte(nil), baseSnap...)
	for i := 0; i < slot.ConvLen; i++ {
		off := slot.ConvOffset*4 + i*4
		v := math.Float32frombits(binary.LittleEndian.Uint32(convPert[off:]))
		binary.LittleEndian.PutUint32(convPert[off:], math.Float32bits(v+2.0))
	}
	convLogits1, err := probeLogits(convPert)
	if err != nil {
		t.Fatal(err)
	}
	convLogits2, err := probeLogits(convPert)
	if err != nil {
		t.Fatal(err)
	}
	convMax, err := maxAbsDiff(baseLogits, convLogits1)
	if err != nil {
		t.Fatal(err)
	}
	if convMax == 0 || !bitsEqual(convLogits1, convLogits2) {
		t.Fatalf("Conv perturbation not observable/repeatable: maxAbs=%g repeat=%v", convMax, bitsEqual(convLogits1, convLogits2))
	}
	if _, _, _, err := statekit.ConvRelativeFrobenius(layout, baseSnap, gdnPert, slot.Layer); err != nil {
		t.Fatalf("snapshot parse after perturbation: %v", err)
	}
	if !errors.Is(statekit.ParseSnapshot(layout, baseSnap), nil) {
		t.Fatalf("base snapshot invalid")
	}
}
