package statekit_test

import (
	"bytes"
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

func mustLayout(t *testing.T, cfg *qwen35.Config) modelio.SnapshotLayout {
	t.Helper()
	layout, err := modelio.BuildSnapshotLayout(cfg)
	if err != nil {
		t.Fatalf("layout: %v", err)
	}
	return layout
}

func bitsOf(v []float32) []uint32 {
	out := make([]uint32, len(v))
	for i := range v {
		out[i] = math.Float32bits(v[i])
	}
	return out
}

func equalBits(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

func fillKV(t *testing.T, st *qwen35.State, cfg *qwen35.Config, positions int) {
	t.Helper()
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	for _, layer := range cfg.FullAttentionLayers() {
		for pos := 0; pos < positions; pos++ {
			k := make([]float32, kvDim)
			v := make([]float32, kvDim)
			for i := range k {
				k[i] = float32(pos+1)*0.25 + float32(i%5)*0.125
				v[i] = -float32(pos+1)*0.5 + float32(i%3)*0.25
			}
			if err := st.Pool().WriteRow(layer, st.Table(), pos, k, v); err != nil {
				t.Fatalf("write row: %v", err)
			}
		}
	}
}

func TestCopyExactKVAndF16BitRoundTrip(t *testing.T) {
	cfg := testutil.TinyConfig()
	layout := mustLayout(t, cfg)
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	for _, format := range []qwen35.KVFormat{qwen35.KVF16, qwen35.KVF32} {
		src, err := statekit.NewGroupState(cfg, 8, format)
		if err != nil {
			t.Fatal(err)
		}
		dst, err := statekit.NewGroupState(cfg, 8, format)
		if err != nil {
			t.Fatal(err)
		}
		// Include values that must round-trip exactly in F16: +/-0, subnormals,
		// powers of two, and a negative value.
		vals := []float32{0, float32(math.Copysign(0, -1)), float32(math.Ldexp(1, -24)), float32(3 * math.Ldexp(1, -24)), 1, -1.5, 65504, float32(math.Ldexp(1, -14))}
		for _, layer := range cfg.FullAttentionLayers() {
			for pos := 0; pos < 6; pos++ {
				k := make([]float32, kvDim)
				v := make([]float32, kvDim)
				for i := range k {
					k[i] = vals[(pos+i)%len(vals)]
					v[i] = vals[(pos+2*i+1)%len(vals)]
				}
				if err := src.Pool().WriteRow(layer, src.Table(), pos, k, v); err != nil {
					t.Fatal(err)
				}
			}
		}
		if err := src.SetPos(6); err != nil {
			t.Fatal(err)
		}
		if err := statekit.CopyExactKV(dst, src, cfg, 1, 0, 4); err != nil {
			t.Fatalf("format %s copy exact: %v", format, err)
		}
		for _, layer := range cfg.FullAttentionLayers() {
			for i := 0; i < 4; i++ {
				sk, sv := make([]float32, kvDim), make([]float32, kvDim)
				dk, dv := make([]float32, kvDim), make([]float32, kvDim)
				if err := src.Pool().ReadK(layer, src.Table(), 1+i, sk); err != nil {
					t.Fatal(err)
				}
				if err := src.Pool().ReadV(layer, src.Table(), 1+i, sv); err != nil {
					t.Fatal(err)
				}
				if err := dst.Pool().ReadK(layer, dst.Table(), i, dk); err != nil {
					t.Fatal(err)
				}
				if err := dst.Pool().ReadV(layer, dst.Table(), i, dv); err != nil {
					t.Fatal(err)
				}
				if !equalBits(sk, dk) || !equalBits(sv, dv) {
					t.Fatalf("format %s row %d not bitwise equal", format, i)
				}
			}
		}
		if err := statekit.CopyExactKV(dst, src, cfg, 5, 0, 2); !errors.Is(err, modelio.ErrInvalidEdit) {
			t.Fatalf("out-of-range source expected ErrInvalidEdit, got %v", err)
		}
		if err := statekit.CopyExactKV(dst, src, cfg, 0, 7, 2); !errors.Is(err, modelio.ErrInvalidEdit) {
			t.Fatalf("out-of-range dst expected ErrInvalidEdit, got %v", err)
		}
		_ = layout
	}
}

func TestCopyDeletedKVSemantics(t *testing.T) {
	cfg := testutil.TinyConfig()
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	for _, format := range []qwen35.KVFormat{qwen35.KVF16, qwen35.KVF32} {
		pLen, delta, sLen := 4, 12, 4
		src, err := statekit.NewGroupState(cfg, pLen+delta+sLen, format)
		if err != nil {
			t.Fatal(err)
		}
		fillKV(t, src, cfg, pLen+delta+sLen)
		if err := src.SetPos(pLen + delta + sLen); err != nil {
			t.Fatal(err)
		}
		dst, err := statekit.NewGroupState(cfg, pLen+sLen, format)
		if err != nil {
			t.Fatal(err)
		}
		stats, err := statekit.CopyDeletedKV(dst, src, cfg, pLen, delta, sLen)
		if err != nil {
			t.Fatalf("CopyDeletedKV %s: %v", format, err)
		}
		if stats.PLen != pLen || stats.Delta != delta || stats.SLen != sLen || stats.TargetLen != pLen+sLen {
			t.Fatalf("bad stats: %+v", stats)
		}
		if !stats.Rotated || stats.RotatedRows != stats.FullLayers*sLen || stats.RotatedDims != cfg.RoPEDim {
			t.Fatalf("bad rotation stats: %+v", stats)
		}
		rotatingChanged := false
		for _, layer := range cfg.FullAttentionLayers() {
			for i := 0; i < pLen; i++ {
				sk, sv := make([]float32, kvDim), make([]float32, kvDim)
				dk, dv := make([]float32, kvDim), make([]float32, kvDim)
				_ = src.Pool().ReadK(layer, src.Table(), i, sk)
				_ = src.Pool().ReadV(layer, src.Table(), i, sv)
				_ = dst.Pool().ReadK(layer, dst.Table(), i, dk)
				_ = dst.Pool().ReadV(layer, dst.Table(), i, dv)
				if !equalBits(sk, dk) || !equalBits(sv, dv) {
					t.Fatalf("prefix changed at layer %d pos %d", layer, i)
				}
			}
			for j := 0; j < sLen; j++ {
				sp, dp := pLen+delta+j, pLen+j
				sk, sv := make([]float32, kvDim), make([]float32, kvDim)
				dk, dv := make([]float32, kvDim), make([]float32, kvDim)
				_ = src.Pool().ReadK(layer, src.Table(), sp, sk)
				_ = src.Pool().ReadV(layer, src.Table(), sp, sv)
				_ = dst.Pool().ReadK(layer, dst.Table(), dp, dk)
				_ = dst.Pool().ReadV(layer, dst.Table(), dp, dv)
				if !equalBits(sv, dv) {
					t.Fatalf("suffix value changed at layer %d j %d", layer, j)
				}
				for h := 0; h < cfg.KVHeadCount; h++ {
					base := h * cfg.HeadDim
					for d := cfg.RoPEDim; d < cfg.HeadDim; d++ {
						if math.Float32bits(sk[base+d]) != math.Float32bits(dk[base+d]) {
							t.Fatalf("non-rotating dim changed at layer %d j %d d %d", layer, j, d)
						}
					}
					for d := 0; d < cfg.RoPEDim; d++ {
						if math.Float32bits(sk[base+d]) != math.Float32bits(dk[base+d]) {
							rotatingChanged = true
						}
					}
				}
			}
		}
		if !rotatingChanged {
			t.Fatalf("rotation had no effect")
		}
		if dst.Pos != 0 {
			t.Fatalf("CopyDeletedKV must not change dst.Pos, got %d", dst.Pos)
		}
		// delta=0: all rows/dims bitwise identical and no rotation.
		src0, err := statekit.NewGroupState(cfg, pLen+sLen, format)
		if err != nil {
			t.Fatal(err)
		}
		fillKV(t, src0, cfg, pLen+sLen)
		if err := src0.SetPos(pLen + sLen); err != nil {
			t.Fatal(err)
		}
		dst0, err := statekit.NewGroupState(cfg, pLen+sLen, format)
		if err != nil {
			t.Fatal(err)
		}
		stats0, err := statekit.CopyDeletedKV(dst0, src0, cfg, pLen, 0, sLen)
		if err != nil {
			t.Fatalf("delta0: %v", err)
		}
		if stats0.Rotated || stats0.RotatedRows != 0 {
			t.Fatalf("delta0 stats: %+v", stats0)
		}
		for _, layer := range cfg.FullAttentionLayers() {
			for pos := 0; pos < pLen+sLen; pos++ {
				sk, sv := make([]float32, kvDim), make([]float32, kvDim)
				dk, dv := make([]float32, kvDim), make([]float32, kvDim)
				_ = src0.Pool().ReadK(layer, src0.Table(), pos, sk)
				_ = src0.Pool().ReadV(layer, src0.Table(), pos, sv)
				_ = dst0.Pool().ReadK(layer, dst0.Table(), pos, dk)
				_ = dst0.Pool().ReadV(layer, dst0.Table(), pos, dv)
				if !equalBits(sk, dk) || !equalBits(sv, dv) {
					t.Fatalf("delta0 row %d changed", pos)
				}
			}
		}
		if _, err := statekit.CopyDeletedKV(dst0, src, cfg, pLen, delta+1, sLen); !errors.Is(err, modelio.ErrInvalidEdit) {
			t.Fatalf("source pos mismatch expected ErrInvalidEdit, got %v", err)
		}
		dstNonZero, err := statekit.NewGroupState(cfg, pLen+sLen, format)
		if err != nil {
			t.Fatal(err)
		}
		if err := dstNonZero.SetPos(1); err != nil {
			t.Fatal(err)
		}
		if _, err := statekit.CopyDeletedKV(dstNonZero, src, cfg, pLen, delta, sLen); !errors.Is(err, modelio.ErrInvalidEdit) {
			t.Fatalf("nonzero dst pos expected ErrInvalidEdit, got %v", err)
		}
	}
}

func TestCopyDeletedKVRejectsSharedStateAndSetsStatsZero(t *testing.T) {
	cfg := testutil.TinyConfig()
	st, err := statekit.NewGroupState(cfg, 8, qwen35.KVF16)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := statekit.CopyDeletedKV(st, st, cfg, 0, 0, 0); !errors.Is(err, modelio.ErrInvalidEdit) {
		t.Fatalf("same state error=%v", err)
	}
	if _, err := statekit.NewGroupState(cfg, 0, qwen35.KVF16); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("capacity zero error=%v", err)
	}
	if _, err := statekit.NewGroupState(cfg, cfg.ContextLength+1, qwen35.KVF16); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("capacity over context error=%v", err)
	}
	if _, err := statekit.NewGroupState(cfg, 4, qwen35.KVFormat(99)); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("bad format error=%v", err)
	}
}

func TestCloneStateIndependentAndPreservesSource(t *testing.T) {
	cfg := testutil.TinyConfig()
	layout := mustLayout(t, cfg)
	src, err := statekit.NewGroupState(cfg, 16, qwen35.KVF16)
	if err != nil {
		t.Fatal(err)
	}
	fillKV(t, src, cfg, 10)
	raw := make([]byte, layout.Bytes)
	for i := 0; i < layout.Elements; i++ {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(float32(i%7)*0.125))
	}
	if err := src.Restore(raw); err != nil {
		t.Fatal(err)
	}
	if err := src.SetPos(10); err != nil {
		t.Fatal(err)
	}
	srcSnapBefore := append([]byte(nil), src.Snapshot()...)
	srcDigestBefore, err := statekit.KVStateDigest(src, cfg)
	if err != nil {
		t.Fatal(err)
	}
	clone, err := statekit.CloneState(src, cfg, 20, qwen35.KVF16)
	if err != nil {
		t.Fatalf("clone: %v", err)
	}
	if clone == src || clone.Pool() == src.Pool() || clone.Table() == src.Table() {
		t.Fatalf("clone shares pointers with source")
	}
	if clone.Pos != src.Pos || !bytes.Equal(clone.Snapshot(), srcSnapBefore) {
		t.Fatalf("clone snapshot/pos mismatch")
	}
	cloneDigest, err := statekit.KVStateDigest(clone, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if cloneDigest != srcDigestBefore {
		t.Fatalf("clone KV digest mismatch")
	}
	// Mutate clone at a row and ensure source is unchanged.
	k := make([]float32, cfg.KVHeadCount*cfg.HeadDim)
	v := make([]float32, len(k))
	if err := clone.Pool().WriteRow(cfg.FullAttentionLayers()[0], clone.Table(), 0, k, v); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(src.Snapshot(), srcSnapBefore) {
		t.Fatalf("source snapshot modified")
	}
	srcDigestAfter, _ := statekit.KVStateDigest(src, cfg)
	if srcDigestAfter != srcDigestBefore {
		t.Fatalf("source KV modified")
	}
	if _, err := statekit.CloneState(src, cfg, 9, qwen35.KVF16); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("clone capacity too small error=%v", err)
	}
	if _, err := statekit.CloneState(src, cfg, 20, qwen35.KVF32); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("clone format mismatch error=%v", err)
	}
}

func TestApplyDeltaRoPENonRotatingAndValue(t *testing.T) {
	cfg := testutil.TinyConfig()
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	keys := make([]float32, kvDim)
	for i := range keys {
		keys[i] = float32(i+1) * 0.25
	}
	orig := append([]float32(nil), keys...)
	statekit.ApplyDeltaRoPE(keys, cfg, 0)
	if !equalBits(keys, orig) {
		t.Fatalf("delta=0 must be bitwise identity")
	}
	statekit.ApplyDeltaRoPE(keys, cfg, 64)
	for h := 0; h < cfg.KVHeadCount; h++ {
		base := h * cfg.HeadDim
		for d := cfg.RoPEDim; d < cfg.HeadDim; d++ {
			if math.Float32bits(keys[base+d]) != math.Float32bits(orig[base+d]) {
				t.Fatalf("non-rot dim %d changed", d)
			}
		}
	}
}

func makeRawSnapshot(t *testing.T, layout modelio.SnapshotLayout, fill func(layer, head, idx int) float32) []byte {
	t.Helper()
	raw := make([]byte, layout.Bytes)
	for _, slot := range layout.Slots {
		for i := 0; i < slot.ConvLen; i++ {
			v := fill(slot.Layer, -1, i)
			binary.LittleEndian.PutUint32(raw[(slot.ConvOffset+i)*4:], math.Float32bits(v))
		}
		headSize := layout.StateSize * layout.StateSize
		for h := 0; h < layout.Rank; h++ {
			for i := 0; i < headSize; i++ {
				v := fill(slot.Layer, h, i)
				binary.LittleEndian.PutUint32(raw[(slot.SOffset+h*headSize+i)*4:], math.Float32bits(v))
			}
		}
	}
	return raw
}

func TestSnapshotParseAndHeadStats(t *testing.T) {
	cfg := testutil.TinyConfig()
	layout := mustLayout(t, cfg)
	oldRaw := makeRawSnapshot(t, layout, func(layer, head, idx int) float32 {
		return float32(layer+1) + float32(head+2)*0.5 + float32(idx%5)*0.25
	})
	exactRaw := makeRawSnapshot(t, layout, func(layer, head, idx int) float32 {
		return float32(layer+2) + float32(head+2)*0.25 + float32(idx%3)*0.125
	})
	if err := statekit.ParseSnapshot(layout, oldRaw); err != nil {
		t.Fatalf("parse valid: %v", err)
	}
	if err := statekit.ParseSnapshot(layout, oldRaw[:len(oldRaw)-1]); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("wrong length error=%v", err)
	}
	if statekit.SnapshotEqual(oldRaw, exactRaw) {
		t.Fatalf("different snapshots reported equal")
	}
	if statekit.SnapshotEqual(oldRaw, append([]byte(nil), oldRaw...)) != true {
		t.Fatalf("equal snapshot reported different")
	}
	d := statekit.SnapshotSHA256(oldRaw)
	if d.Bytes != len(oldRaw) || len(d.SHA256) != 64 {
		t.Fatalf("bad digest: %+v", d)
	}
	rows, err := statekit.HeadStatsRows("c1", "t1", "KIND", "model", "f16", 4, layout, oldRaw, exactRaw)
	if err != nil {
		t.Fatalf("HeadStatsRows: %v", err)
	}
	if len(rows) != layout.GDNHeads+layout.ConvLayers {
		t.Fatalf("rows=%d want %d", len(rows), layout.GDNHeads+layout.ConvLayers)
	}
	if rows[0].Channel != "conv" || rows[0].Head != -1 || rows[1].Channel != "gdn" || rows[1].Head != 0 {
		t.Fatalf("unexpected row order: %+v %+v", rows[0], rows[1])
	}
	for _, r := range rows {
		if r.CaseID != "c1" || r.TaskID != "t1" || r.Kind != "KIND" || r.Model != "model" || r.KVFormat != "f16" || r.Distance != 4 {
			t.Fatalf("metadata mismatch: %+v", r)
		}
		wantRel := r.Num / math.Max(r.Den, 1e-8)
		if math.Abs(r.Rel-wantRel) > 1e-12 {
			t.Fatalf("rel mismatch %+v", r)
		}
		if r.Den < 0 || r.Num < 0 || r.Rel < 0 {
			t.Fatalf("negative stat %+v", r)
		}
	}
	// Known single-head calculation.
	num, den, rel, err := statekit.GDNHeadRelativeFrobenius(layout, oldRaw, exactRaw, layout.Slots[0].Layer, 0)
	if err != nil {
		t.Fatal(err)
	}
	var sd, se float64
	headSize := layout.StateSize * layout.StateSize
	slot := layout.Slots[0]
	for i := 0; i < headSize; i++ {
		o := float64(math.Float32frombits(binary.LittleEndian.Uint32(oldRaw[(slot.SOffset+i)*4:])))
		e := float64(math.Float32frombits(binary.LittleEndian.Uint32(exactRaw[(slot.SOffset+i)*4:])))
		sd += (o - e) * (o - e)
		se += e * e
	}
	if math.Abs(num-math.Sqrt(sd)) > 1e-9 || math.Abs(den-math.Sqrt(se)) > 1e-9 || math.Abs(rel-num/math.Max(den, 1e-8)) > 1e-9 {
		t.Fatalf("known head mismatch: %g %g %g vs %g %g", num, den, rel, math.Sqrt(sd), math.Sqrt(se))
	}
	if _, _, _, err := statekit.GDNHeadRelativeFrobenius(layout, oldRaw, exactRaw, 1, 0); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("missing layer error=%v", err)
	}
	if _, _, _, err := statekit.GDNHeadRelativeFrobenius(layout, oldRaw, exactRaw, slot.Layer, 1); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("bad head error=%v", err)
	}
	// Non-finite snapshot must fail.
	nanRaw := append([]byte(nil), oldRaw...)
	binary.LittleEndian.PutUint32(nanRaw[0:], math.Float32bits(float32(math.NaN())))
	if _, _, _, err := statekit.ConvRelativeFrobenius(layout, nanRaw, exactRaw, slot.Layer); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("non-finite error=%v", err)
	}
	if _, err := statekit.HeadStatsRows("", "t1", "K", "m", "f16", 0, layout, oldRaw, exactRaw); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("empty case id error=%v", err)
	}
}

func TestBuildFourGroupsIndependentAndSourceImmutable(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	_ = testutil.BuildTinyGGUF(t, path)
	_, model, _ := testutil.OpenTiny(t, path)
	cfg := model.Config
	layout := mustLayout(t, cfg)
	pLen, delta, sLen, qLen, maxNew := 4, 6, 4, 2, 2
	oldCap, exactCap := pLen+delta+sLen, pLen+sLen
	oldSt, err := statekit.NewGroupState(cfg, oldCap, qwen35.KVF16)
	if err != nil {
		t.Fatal(err)
	}
	exactSt, err := statekit.NewGroupState(cfg, exactCap, qwen35.KVF16)
	if err != nil {
		t.Fatal(err)
	}
	fillKV(t, oldSt, cfg, oldCap)
	fillKV(t, exactSt, cfg, exactCap)
	oldRaw := makeRawSnapshot(t, layout, func(layer, head, idx int) float32 { return float32(idx%5) * 0.5 })
	exactRaw := makeRawSnapshot(t, layout, func(layer, head, idx int) float32 { return float32(idx%7) * 0.25 })
	if err := oldSt.Restore(oldRaw); err != nil {
		t.Fatal(err)
	}
	if err := oldSt.SetPos(oldCap); err != nil {
		t.Fatal(err)
	}
	if err := exactSt.Restore(exactRaw); err != nil {
		t.Fatal(err)
	}
	if err := exactSt.SetPos(exactCap); err != nil {
		t.Fatal(err)
	}
	spec := statekit.KVRequestSpec{PLen: pLen, Delta: delta, SLen: sLen, QLen: qLen, MaxNewTokens: maxNew, Capacity: exactCap + qLen + maxNew}
	groups, err := statekit.BuildFourGroups(model, oldSt, exactSt, qwen35.KVF16, spec)
	if err != nil {
		t.Fatalf("BuildFourGroups: %v", err)
	}
	states := []*qwen35.State{groups.A, groups.B, groups.C, groups.D}
	for i := range states {
		if states[i].Pos != exactCap {
			t.Fatalf("group %d pos=%d", i, states[i].Pos)
		}
		for j := i + 1; j < len(states); j++ {
			if states[i] == states[j] || states[i].Pool() == states[j].Pool() || states[i].Table() == states[j].Table() {
				t.Fatalf("groups %d/%d share pointers", i, j)
			}
		}
	}
	digests := make([][32]byte, 4)
	for i, st := range states {
		d, err := statekit.KVStateDigest(st, cfg)
		if err != nil {
			t.Fatal(err)
		}
		digests[i] = d
	}
	if digests[0] != digests[2] || digests[1] != digests[3] {
		t.Fatalf("A/C or B/D KV digests differ")
	}
	if !bytes.Equal(oldSt.Snapshot(), oldRaw) || !bytes.Equal(exactSt.Snapshot(), exactRaw) {
		t.Fatalf("source snapshot mutated")
	}
	if oldSt.Pos != oldCap || exactSt.Pos != exactCap {
		t.Fatalf("source pos mutated")
	}
	// Invalid capacity and source position checks.
	badSpec := spec
	badSpec.Capacity = spec.Capacity - 1
	if _, err := statekit.BuildFourGroups(model, oldSt, exactSt, qwen35.KVF16, badSpec); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("bad capacity error=%v", err)
	}
	badSpec = spec
	badSpec.PLen++
	if _, err := statekit.BuildFourGroups(model, oldSt, exactSt, qwen35.KVF16, badSpec); !errors.Is(err, modelio.ErrInvalidState) {
		t.Fatalf("bad source len error=%v", err)
	}
}

func TestKVStateDigestDetectsChange(t *testing.T) {
	cfg := testutil.TinyConfig()
	st, err := statekit.NewGroupState(cfg, 4, qwen35.KVF16)
	if err != nil {
		t.Fatal(err)
	}
	fillKV(t, st, cfg, 2)
	if err := st.SetPos(2); err != nil {
		t.Fatal(err)
	}
	d1, err := statekit.KVStateDigest(st, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.SetPos(1); err != nil {
		t.Fatal(err)
	}
	d2, err := statekit.KVStateDigest(st, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if d1 == d2 {
		t.Fatalf("digest did not change with position")
	}
	if statekit.DigestHex(d1) == statekit.DigestHex(d2) {
		t.Fatalf("hex digest did not change")
	}
}
