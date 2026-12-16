package statekit

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
)

// SnapshotDigest is a SHA-256 digest and byte size for a snapshot buffer.
type SnapshotDigest struct {
	SHA256 string
	Bytes  int
}

// StateRow is one row of states.csv.
type StateRow struct {
	CaseID   string  `json:"case_id"`
	TaskID   string  `json:"task_id"`
	Kind     string  `json:"kind"`
	Distance int     `json:"distance"`
	Model    string  `json:"model"`
	KVFormat string  `json:"kv_format"`
	Channel  string  `json:"channel"`
	Layer    int     `json:"layer"`
	Head     int     `json:"head"`
	Num      float64 `json:"num"`
	Den      float64 `json:"den"`
	Rel      float64 `json:"rel"`
}

func validateLayout(layout modelio.SnapshotLayout) error {
	if layout.Elements <= 0 || layout.Bytes != layout.Elements*4 || len(layout.Slots) == 0 {
		return fmt.Errorf("%w: invalid snapshot layout", modelio.ErrInvalidState)
	}
	if layout.Rank <= 0 || layout.StateSize <= 0 || layout.GDNHeads != len(layout.Slots)*layout.Rank {
		return fmt.Errorf("%w: invalid snapshot layout head geometry", modelio.ErrInvalidState)
	}
	prevLayer := -1
	expectedOffset := 0
	for _, slot := range layout.Slots {
		if slot.Layer <= prevLayer {
			return fmt.Errorf("%w: snapshot slots are not ordered by layer", modelio.ErrInvalidState)
		}
		if slot.ConvOffset != expectedOffset || slot.ConvLen <= 0 || slot.SOffset != expectedOffset+slot.ConvLen || slot.SLen <= 0 {
			return fmt.Errorf("%w: snapshot slot offsets are not contiguous at layer %d", modelio.ErrInvalidState, slot.Layer)
		}
		expectedOffset = slot.SOffset + slot.SLen
		prevLayer = slot.Layer
	}
	if expectedOffset != layout.Elements {
		return fmt.Errorf("%w: snapshot layout elements mismatch", modelio.ErrInvalidState)
	}
	if layout.ConvLayers != len(layout.Slots) {
		return fmt.Errorf("%w: snapshot layout conv count mismatch", modelio.ErrInvalidState)
	}
	return nil
}

// ParseSnapshot validates a raw snapshot byte buffer against layout without
// copying or reading it into another structure.
func ParseSnapshot(layout modelio.SnapshotLayout, raw []byte) error {
	if err := validateLayout(layout); err != nil {
		return err
	}
	if len(raw) != layout.Bytes {
		return fmt.Errorf("%w: snapshot is %d bytes, want %d", modelio.ErrInvalidState, len(raw), layout.Bytes)
	}
	return nil
}

// SnapshotSHA256 returns the SHA-256 and byte length of raw.
func SnapshotSHA256(raw []byte) SnapshotDigest {
	sum := sha256.Sum256(raw)
	return SnapshotDigest{SHA256: hex.EncodeToString(sum[:]), Bytes: len(raw)}
}

// SnapshotEqual compares two snapshot buffers byte-for-byte.
func SnapshotEqual(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func findSlot(layout modelio.SnapshotLayout, layer int) (modelio.RecurrentSlot, bool) {
	for _, slot := range layout.Slots {
		if slot.Layer == layer {
			return slot, true
		}
	}
	return modelio.RecurrentSlot{}, false
}

func snapshotFloats(raw []byte, offset, length int) ([]float32, error) {
	if offset < 0 || length <= 0 || offset+length > len(raw)/4 {
		return nil, fmt.Errorf("%w: snapshot slice [%d,%d) is out of range", modelio.ErrInvalidState, offset, offset+length)
	}
	out := make([]float32, length)
	for i := range out {
		v := math.Float32frombits(binary.LittleEndian.Uint32(raw[(offset+i)*4:]))
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("%w: snapshot contains non-finite value at element %d", modelio.ErrInvalidState, offset+i)
		}
		out[i] = v
	}
	return out, nil
}

func relativeFrobeniusFromSlices(oldVals, exactVals []float32) (num, den, rel float64, err error) {
	if len(oldVals) != len(exactVals) || len(oldVals) == 0 {
		return 0, 0, 0, fmt.Errorf("%w: slice lengths do not match", modelio.ErrInvalidState)
	}
	var sumDiff, sumExact float64
	for i := range oldVals {
		o := float64(oldVals[i])
		e := float64(exactVals[i])
		if math.IsNaN(o) || math.IsInf(o, 0) || math.IsNaN(e) || math.IsInf(e, 0) {
			return 0, 0, 0, fmt.Errorf("%w: non-finite snapshot value", modelio.ErrInvalidState)
		}
		d := o - e
		sumDiff += d * d
		sumExact += e * e
	}
	num = math.Sqrt(sumDiff)
	den = math.Sqrt(sumExact)
	relDen := den
	if relDen < 1e-8 {
		relDen = 1e-8
	}
	rel = num / relDen
	if math.IsNaN(rel) || math.IsInf(rel, 0) {
		return 0, 0, 0, fmt.Errorf("%w: non-finite relative Frobenius", modelio.ErrInvalidState)
	}
	return num, den, rel, nil
}

// GDNHeadRelativeFrobenius returns the relative Frobenius difference for one
// GDN head matrix (stateSize x stateSize) at layer.
func GDNHeadRelativeFrobenius(layout modelio.SnapshotLayout, oldRaw, exactRaw []byte, layer, head int) (num, den, rel float64, err error) {
	if err := ParseSnapshot(layout, oldRaw); err != nil {
		return 0, 0, 0, err
	}
	if err := ParseSnapshot(layout, exactRaw); err != nil {
		return 0, 0, 0, err
	}
	slot, ok := findSlot(layout, layer)
	if !ok {
		return 0, 0, 0, fmt.Errorf("%w: missing recurrent layer %d", modelio.ErrInvalidState, layer)
	}
	if head < 0 || head >= layout.Rank {
		return 0, 0, 0, fmt.Errorf("%w: GDN head %d out of range for layer %d", modelio.ErrInvalidState, head, layer)
	}
	size := layout.StateSize * layout.StateSize
	offset := slot.SOffset + head*size
	oldVals, err := snapshotFloats(oldRaw, offset, size)
	if err != nil {
		return 0, 0, 0, err
	}
	exactVals, err := snapshotFloats(exactRaw, offset, size)
	if err != nil {
		return 0, 0, 0, err
	}
	return relativeFrobeniusFromSlices(oldVals, exactVals)
}

// ConvRelativeFrobenius returns the relative Frobenius difference for one
// recurrent layer's Conv vector.
func ConvRelativeFrobenius(layout modelio.SnapshotLayout, oldRaw, exactRaw []byte, layer int) (num, den, rel float64, err error) {
	if err := ParseSnapshot(layout, oldRaw); err != nil {
		return 0, 0, 0, err
	}
	if err := ParseSnapshot(layout, exactRaw); err != nil {
		return 0, 0, 0, err
	}
	slot, ok := findSlot(layout, layer)
	if !ok {
		return 0, 0, 0, fmt.Errorf("%w: missing recurrent layer %d", modelio.ErrInvalidState, layer)
	}
	oldVals, err := snapshotFloats(oldRaw, slot.ConvOffset, slot.ConvLen)
	if err != nil {
		return 0, 0, 0, err
	}
	exactVals, err := snapshotFloats(exactRaw, slot.ConvOffset, slot.ConvLen)
	if err != nil {
		return 0, 0, 0, err
	}
	return relativeFrobeniusFromSlices(oldVals, exactVals)
}

// HeadStatsRows computes one GDN row per head and one Conv row per recurrent
// layer. Missing layers/heads, non-finite values and duplicate keys fail.
func HeadStatsRows(caseID, taskID, kind, model, kvFormat string, distance int, layout modelio.SnapshotLayout, oldRaw, exactRaw []byte) ([]StateRow, error) {
	if caseID == "" || taskID == "" {
		return nil, fmt.Errorf("%w: case_id and task_id are required", modelio.ErrInvalidState)
	}
	if err := ParseSnapshot(layout, oldRaw); err != nil {
		return nil, err
	}
	if err := ParseSnapshot(layout, exactRaw); err != nil {
		return nil, err
	}
	rows := make([]StateRow, 0, layout.GDNHeads+layout.ConvLayers)
	seen := make(map[string]struct{}, layout.GDNHeads+layout.ConvLayers)
	add := func(channel string, layer, head int, num, den, rel float64) error {
		key := fmt.Sprintf("%d/%d/%s", layer, head, channel)
		if _, dup := seen[key]; dup {
			return fmt.Errorf("%w: duplicate state row key %s", modelio.ErrInvalidState, key)
		}
		seen[key] = struct{}{}
		rows = append(rows, StateRow{
			CaseID: caseID, TaskID: taskID, Kind: kind, Distance: distance,
			Model: model, KVFormat: kvFormat, Channel: channel, Layer: layer, Head: head,
			Num: num, Den: den, Rel: rel,
		})
		return nil
	}
	for _, slot := range layout.Slots {
		num, den, rel, err := ConvRelativeFrobenius(layout, oldRaw, exactRaw, slot.Layer)
		if err != nil {
			return nil, err
		}
		if err := add("conv", slot.Layer, -1, num, den, rel); err != nil {
			return nil, err
		}
		for head := 0; head < layout.Rank; head++ {
			num, den, rel, err := GDNHeadRelativeFrobenius(layout, oldRaw, exactRaw, slot.Layer, head)
			if err != nil {
				return nil, err
			}
			if err := add("gdn", slot.Layer, head, num, den, rel); err != nil {
				return nil, err
			}
		}
	}
	if len(rows) != layout.GDNHeads+layout.ConvLayers {
		return nil, fmt.Errorf("%w: state row count %d != expected %d",
			modelio.ErrInvalidState, len(rows), layout.GDNHeads+layout.ConvLayers)
	}
	return rows, nil
}
