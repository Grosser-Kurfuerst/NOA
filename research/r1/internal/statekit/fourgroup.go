package statekit

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"time"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

// GroupTimings records internal durations for paired output diagnostics.
type GroupTimings struct {
	SnapshotOldS    float64
	SnapshotEditedS float64
	DropS           float64
	RestoreS        map[string]float64
	RestoreTotalS   float64
}

// FourGroups owns four completely independent states built from immutable
// source states.
type FourGroups struct {
	A, B, C, D  *qwen35.State
	Spec        KVRequestSpec
	Drop        DropStats
	OldRecSHA   string
	ExactRecSHA string
	Timings     GroupTimings
}

func snapshotCopy(st *qwen35.State, layout modelio.SnapshotLayout) ([]byte, error) {
	raw := append([]byte(nil), st.Snapshot()...)
	if err := ParseSnapshot(layout, raw); err != nil {
		return nil, err
	}
	return raw, nil
}

func ptrSetDistinct(states ...*qwen35.State) bool {
	pools := make(map[*qwen35.KVPool]struct{}, len(states))
	tables := make(map[*memory.Table]struct{}, len(states))
	for i := 0; i < len(states); i++ {
		if states[i] == nil || states[i].Pool() == nil || states[i].Table() == nil {
			return false
		}
		for j := 0; j < i; j++ {
			if states[i] == states[j] {
				return false
			}
		}
		if _, dup := pools[states[i].Pool()]; dup {
			return false
		}
		pools[states[i].Pool()] = struct{}{}
		if _, dup := tables[states[i].Table()]; dup {
			return false
		}
		tables[states[i].Table()] = struct{}{}
	}
	return true
}

// BuildFourGroups builds A/B/C/D from immutable oldState and exactState.
func BuildFourGroups(
	model *qwen35.Model,
	oldState, exactState *qwen35.State,
	format qwen35.KVFormat,
	spec KVRequestSpec,
) (*FourGroups, error) {
	if model == nil || model.Config == nil {
		return nil, fmt.Errorf("%w: nil model", modelio.ErrInvalidState)
	}
	cfg := model.Config
	if format != qwen35.KVF16 && format != qwen35.KVF32 {
		return nil, fmt.Errorf("%w: unsupported KV format %s", modelio.ErrInvalidState, format)
	}
	if oldState == nil || exactState == nil {
		return nil, fmt.Errorf("%w: nil source state", modelio.ErrInvalidState)
	}
	if spec.PLen < 0 || spec.Delta < 0 || spec.SLen < 0 || spec.QLen <= 0 || spec.MaxNewTokens < 0 {
		return nil, fmt.Errorf("%w: invalid request lengths %+v", modelio.ErrInvalidState, spec)
	}
	targetLen := spec.PLen + spec.SLen
	if oldState.Pos != targetLen+spec.Delta {
		return nil, fmt.Errorf("%w: old state pos %d != PLen+Delta+SLen %d",
			modelio.ErrInvalidState, oldState.Pos, targetLen+spec.Delta)
	}
	if exactState.Pos != targetLen {
		return nil, fmt.Errorf("%w: exact state pos %d != PLen+SLen %d",
			modelio.ErrInvalidState, exactState.Pos, targetLen)
	}
	requiredCap := targetLen + spec.QLen + spec.MaxNewTokens
	if spec.Capacity < requiredCap || spec.Capacity > cfg.ContextLength {
		return nil, fmt.Errorf("%w: capacity %d must be in [%d,%d]",
			modelio.ErrInvalidState, spec.Capacity, requiredCap, cfg.ContextLength)
	}
	if oldState.Pool() == nil || exactState.Pool() == nil ||
		oldState.Pool().Format() != format || exactState.Pool().Format() != format {
		return nil, fmt.Errorf("%w: source KV format does not match %s", modelio.ErrInvalidState, format)
	}
	layout, err := modelio.BuildSnapshotLayout(cfg)
	if err != nil {
		return nil, err
	}

	t0 := time.Now()
	oldRaw, err := snapshotCopy(oldState, layout)
	if err != nil {
		return nil, err
	}
	snapOldS := time.Since(t0).Seconds()
	t0 = time.Now()
	exactRaw, err := snapshotCopy(exactState, layout)
	if err != nil {
		return nil, err
	}
	snapEditedS := time.Since(t0).Seconds()
	oldSHA := SnapshotSHA256(oldRaw).SHA256
	exactSHA := SnapshotSHA256(exactRaw).SHA256
	oldPos := oldState.Pos
	exactPos := exactState.Pos
	oldDigestBefore, err := KVStateDigest(oldState, cfg)
	if err != nil {
		return nil, err
	}
	exactDigestBefore, err := KVStateDigest(exactState, cfg)
	if err != nil {
		return nil, err
	}

	groups := &FourGroups{Spec: spec, OldRecSHA: oldSHA, ExactRecSHA: exactSHA}
	groups.Timings.SnapshotOldS = snapOldS
	groups.Timings.SnapshotEditedS = snapEditedS
	groups.Timings.RestoreS = make(map[string]float64, 4)
	restoreTotal := 0.0
	dropTotal := 0.0

	makeGroup := func(name string, kvKind string) (*qwen35.State, error) {
		st, err := NewGroupState(cfg, spec.Capacity, format)
		if err != nil {
			return nil, err
		}
		start := time.Now()
		switch kvKind {
		case "exact":
			if targetLen > 0 {
				if err := CopyExactKV(st, exactState, cfg, 0, 0, targetLen); err != nil {
					return nil, err
				}
			}
		case "deleted":
			d0 := time.Now()
			if _, err := CopyDeletedKV(st, oldState, cfg, spec.PLen, spec.Delta, spec.SLen); err != nil {
				return nil, err
			}
			dropTotal += time.Since(d0).Seconds()
		default:
			return nil, fmt.Errorf("%w: unknown KV source %q", modelio.ErrInvalidState, kvKind)
		}
		rec := exactRaw
		if name == "C" || name == "D" {
			rec = oldRaw
		}
		if err := st.Restore(rec); err != nil {
			return nil, fmt.Errorf("%w: %s restore: %v", modelio.ErrInvalidState, name, err)
		}
		if err := st.SetPos(targetLen); err != nil {
			return nil, fmt.Errorf("%w: %s set pos: %v", modelio.ErrInvalidState, name, err)
		}
		if st.Pos != targetLen {
			return nil, fmt.Errorf("%w: %s pos %d != %d", modelio.ErrInvalidState, name, st.Pos, targetLen)
		}
		dur := time.Since(start).Seconds()
		groups.Timings.RestoreS[name] = dur
		restoreTotal += dur
		return st, nil
	}

	if groups.A, err = makeGroup("A", "exact"); err != nil {
		return nil, err
	}
	// B and D are created independently with identical deleted KV; record the
	// statistics from the first call and verify the second agrees.
	bStart := time.Now()
	groups.B, err = NewGroupState(cfg, spec.Capacity, format)
	if err != nil {
		return nil, err
	}
	dropStart := time.Now()
	dropB, err := CopyDeletedKV(groups.B, oldState, cfg, spec.PLen, spec.Delta, spec.SLen)
	if err != nil {
		return nil, err
	}
	dropTotal += time.Since(dropStart).Seconds()
	if err := groups.B.Restore(exactRaw); err != nil {
		return nil, fmt.Errorf("%w: B restore: %v", modelio.ErrInvalidState, err)
	}
	if err := groups.B.SetPos(targetLen); err != nil {
		return nil, fmt.Errorf("%w: B set pos: %v", modelio.ErrInvalidState, err)
	}
	groups.Timings.RestoreS["B"] = time.Since(bStart).Seconds()
	restoreTotal += groups.Timings.RestoreS["B"]

	if groups.C, err = makeGroup("C", "exact"); err != nil {
		return nil, err
	}
	dStart := time.Now()
	groups.D, err = NewGroupState(cfg, spec.Capacity, format)
	if err != nil {
		return nil, err
	}
	dropStart = time.Now()
	dropD, err := CopyDeletedKV(groups.D, oldState, cfg, spec.PLen, spec.Delta, spec.SLen)
	if err != nil {
		return nil, err
	}
	dropTotal += time.Since(dropStart).Seconds()
	if dropD != dropB {
		return nil, fmt.Errorf("%w: B and D drop statistics differ", modelio.ErrInvalidState)
	}
	if err := groups.D.Restore(oldRaw); err != nil {
		return nil, fmt.Errorf("%w: D restore: %v", modelio.ErrInvalidState, err)
	}
	if err := groups.D.SetPos(targetLen); err != nil {
		return nil, fmt.Errorf("%w: D set pos: %v", modelio.ErrInvalidState, err)
	}
	groups.Timings.RestoreS["D"] = time.Since(dStart).Seconds()
	restoreTotal += groups.Timings.RestoreS["D"]
	groups.Drop = dropB
	groups.Timings.DropS = dropTotal
	groups.Timings.RestoreTotalS = restoreTotal

	all := []*qwen35.State{groups.A, groups.B, groups.C, groups.D}
	if !ptrSetDistinct(all...) {
		return nil, fmt.Errorf("%w: four groups do not have distinct state/pool/table pointers", modelio.ErrInvalidState)
	}
	for i, st := range all {
		if st == oldState || st == exactState || st.Pool() == oldState.Pool() || st.Pool() == exactState.Pool() ||
			st.Table() == oldState.Table() || st.Table() == exactState.Table() {
			return nil, fmt.Errorf("%w: group %d shares storage with a source state", modelio.ErrInvalidState, i)
		}
	}
	// A/C must produce identical KV, B/D must produce identical KV.
	digests := make(map[string][32]byte, 4)
	for i, name := range []string{"A", "B", "C", "D"} {
		d, err := KVStateDigest(all[i], cfg)
		if err != nil {
			return nil, err
		}
		digests[name] = d
	}
	if digests["A"] != digests["C"] {
		return nil, fmt.Errorf("%w: A and C KV digests differ", modelio.ErrInvalidState)
	}
	if digests["B"] != digests["D"] {
		return nil, fmt.Errorf("%w: B and D KV digests differ", modelio.ErrInvalidState)
	}
	// Source states must not have been modified in any way we can observe.
	if oldState.Pos != oldPos || exactState.Pos != exactPos {
		return nil, fmt.Errorf("%w: source position changed", modelio.ErrSourceMutated)
	}
	oldRawAfter := append([]byte(nil), oldState.Snapshot()...)
	exactRawAfter := append([]byte(nil), exactState.Snapshot()...)
	if !bytes.Equal(oldRaw, oldRawAfter) || !bytes.Equal(exactRaw, exactRawAfter) {
		return nil, fmt.Errorf("%w: source recurrent snapshot changed", modelio.ErrSourceMutated)
	}
	if SnapshotSHA256(oldRaw).SHA256 != oldSHA || SnapshotSHA256(exactRaw).SHA256 != exactSHA {
		return nil, fmt.Errorf("%w: source snapshot hash changed", modelio.ErrSourceMutated)
	}
	if sha256.Sum256(oldRaw) != sha256.Sum256(oldRawAfter) || sha256.Sum256(exactRaw) != sha256.Sum256(exactRawAfter) {
		return nil, fmt.Errorf("%w: source snapshot hash changed", modelio.ErrSourceMutated)
	}
	oldDigestAfter, err := KVStateDigest(oldState, cfg)
	if err != nil {
		return nil, err
	}
	exactDigestAfter, err := KVStateDigest(exactState, cfg)
	if err != nil {
		return nil, err
	}
	if oldDigestBefore != oldDigestAfter || exactDigestBefore != exactDigestAfter {
		return nil, fmt.Errorf("%w: source KV digest changed", modelio.ErrSourceMutated)
	}
	return groups, nil
}
