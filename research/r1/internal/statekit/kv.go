package statekit

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
	"github.com/yuuka-ai/yuuka/backend/cpu"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

// KVRequestSpec describes the token lengths and capacities for one four-group
// construction.
type KVRequestSpec struct {
	PLen, Delta, SLen int
	QLen, MaxNewTokens int
	Capacity           int
}

// DropStats reports what CopyDeletedKV did.
type DropStats struct {
	PLen             int
	Delta            int
	SLen             int
	TargetLen        int
	FullLayers       int
	CopiedPrefixRows int
	CopiedSuffixRows int
	Rotated          bool
	RotatedRows      int
	RotatedDims      int
}

func validateKVConfig(cfg *qwen35.Config) ([]int, int, error) {
	if cfg == nil {
		return nil, 0, fmt.Errorf("%w: nil config", modelio.ErrInvalidEdit)
	}
	if cfg.KVHeadCount <= 0 || cfg.HeadDim <= 0 {
		return nil, 0, fmt.Errorf("%w: invalid KV head geometry", modelio.ErrInvalidEdit)
	}
	if cfg.RoPEDim <= 0 || cfg.RoPEDim%2 != 0 || cfg.RoPEDim > cfg.HeadDim {
		return nil, 0, fmt.Errorf("%w: invalid RoPE dimension %d for head dim %d",
			modelio.ErrInvalidEdit, cfg.RoPEDim, cfg.HeadDim)
	}
	full := cfg.FullAttentionLayers()
	if len(full) == 0 {
		return nil, 0, fmt.Errorf("%w: model has no full-attention layers", modelio.ErrInvalidEdit)
	}
	kvDim := cfg.KVHeadCount * cfg.HeadDim
	return full, kvDim, nil
}

func validateStatesForKV(dst, src *qwen35.State, cfg *qwen35.Config) ([]int, int, error) {
	full, kvDim, err := validateKVConfig(cfg)
	if err != nil {
		return nil, 0, err
	}
	if dst == nil || src == nil {
		return nil, 0, fmt.Errorf("%w: nil state", modelio.ErrInvalidEdit)
	}
	if dst == src {
		return nil, 0, fmt.Errorf("%w: destination and source state are identical", modelio.ErrInvalidEdit)
	}
	if dst.Pool() == nil || src.Pool() == nil || dst.Table() == nil || src.Table() == nil {
		return nil, 0, fmt.Errorf("%w: missing KV pool or table", modelio.ErrInvalidEdit)
	}
	if dst.Pool() == src.Pool() || dst.Table() == src.Table() {
		return nil, 0, fmt.Errorf("%w: destination and source share KV pool or table", modelio.ErrInvalidEdit)
	}
	if dst.Pool().Format() != src.Pool().Format() {
		return nil, 0, fmt.Errorf("%w: KV formats differ (%s vs %s)",
			modelio.ErrInvalidEdit, dst.Pool().Format(), src.Pool().Format())
	}
	if dst.Pool().KVDim() != kvDim || src.Pool().KVDim() != kvDim {
		return nil, 0, fmt.Errorf("%w: KV dim %d/%d != %d",
			modelio.ErrInvalidEdit, dst.Pool().KVDim(), src.Pool().KVDim(), kvDim)
	}
	return full, kvDim, nil
}

func checkFiniteRow(row []float32, what string) error {
	for i, v := range row {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("%w: non-finite value in %s at %d", modelio.ErrInvalidEdit, what, i)
		}
	}
	return nil
}

// NewGroupState creates a fresh independent state with its own KV pool, table,
// recurrent arrays and scratch buffers.
func NewGroupState(cfg *qwen35.Config, capacity int, format qwen35.KVFormat) (*qwen35.State, error) {
	if cfg == nil {
		return nil, fmt.Errorf("%w: nil config", modelio.ErrInvalidState)
	}
	if format != qwen35.KVF16 && format != qwen35.KVF32 {
		return nil, fmt.Errorf("%w: R1 only supports F16/F32 KV, got %s", modelio.ErrInvalidState, format)
	}
	if capacity <= 0 || capacity > cfg.ContextLength {
		return nil, fmt.Errorf("%w: invalid capacity %d (context %d)", modelio.ErrInvalidState, capacity, cfg.ContextLength)
	}
	st, err := qwen35.NewStateWithFormat(cfg, capacity, format)
	if err != nil {
		return nil, fmt.Errorf("%w: create state: %v", modelio.ErrInvalidState, err)
	}
	return st, nil
}

// CloneState creates an independent state holding a copy of src's KV,
// recurrent snapshot and position; src is never modified.
func CloneState(src *qwen35.State, cfg *qwen35.Config, capacity int, format qwen35.KVFormat) (*qwen35.State, error) {
	if src == nil || cfg == nil {
		return nil, fmt.Errorf("%w: nil state or config", modelio.ErrInvalidState)
	}
	if capacity < src.Pos || capacity <= 0 || capacity > cfg.ContextLength {
		return nil, fmt.Errorf("%w: clone capacity %d cannot hold pos %d (context %d)",
			modelio.ErrInvalidState, capacity, src.Pos, cfg.ContextLength)
	}
	if src.Pool() == nil {
		return nil, fmt.Errorf("%w: source has no pool", modelio.ErrInvalidState)
	}
	if src.Pool().Format() != format {
		return nil, fmt.Errorf("%w: clone format %s != source format %s",
			modelio.ErrInvalidState, format, src.Pool().Format())
	}
	dst, err := NewGroupState(cfg, capacity, format)
	if err != nil {
		return nil, err
	}
	if src.Pos > 0 {
		if err := CopyExactKV(dst, src, cfg, 0, 0, src.Pos); err != nil {
			return nil, err
		}
	}
	raw := append([]byte(nil), src.Snapshot()...)
	if err := dst.Restore(raw); err != nil {
		return nil, fmt.Errorf("%w: restore clone snapshot: %v", modelio.ErrInvalidState, err)
	}
	if err := dst.SetPos(src.Pos); err != nil {
		return nil, fmt.Errorf("%w: clone set pos: %v", modelio.ErrInvalidState, err)
	}
	if dst.Pos != src.Pos {
		return nil, fmt.Errorf("%w: clone pos %d != %d", modelio.ErrInvalidState, dst.Pos, src.Pos)
	}
	return dst, nil
}

// CopyExactKV copies n rows from src starting at srcOffset to dst starting at
// dstOffset without rotation.
func CopyExactKV(dst, src *qwen35.State, cfg *qwen35.Config, srcOffset, dstOffset, n int) error {
	full, kvDim, err := validateStatesForKV(dst, src, cfg)
	if err != nil {
		return err
	}
	if srcOffset < 0 || dstOffset < 0 || n < 0 {
		return fmt.Errorf("%w: negative copy range", modelio.ErrInvalidEdit)
	}
	if srcOffset+n > src.Pos {
		return fmt.Errorf("%w: source copy range [%d,%d) exceeds pos %d",
			modelio.ErrInvalidEdit, srcOffset, srcOffset+n, src.Pos)
	}
	if dstOffset+n > dst.Capacity {
		return fmt.Errorf("%w: destination range [%d,%d) exceeds capacity %d",
			modelio.ErrInvalidEdit, dstOffset, dstOffset+n, dst.Capacity)
	}
	kBuf := make([]float32, kvDim)
	vBuf := make([]float32, kvDim)
	for _, layer := range full {
		for i := 0; i < n; i++ {
			if err := src.Pool().ReadK(layer, src.Table(), srcOffset+i, kBuf); err != nil {
				return fmt.Errorf("%w: read K layer %d pos %d: %v", modelio.ErrInvalidEdit, layer, srcOffset+i, err)
			}
			if err := src.Pool().ReadV(layer, src.Table(), srcOffset+i, vBuf); err != nil {
				return fmt.Errorf("%w: read V layer %d pos %d: %v", modelio.ErrInvalidEdit, layer, srcOffset+i, err)
			}
			if err := checkFiniteRow(kBuf, "K"); err != nil {
				return err
			}
			if err := checkFiniteRow(vBuf, "V"); err != nil {
				return err
			}
			if err := dst.Pool().WriteRow(layer, dst.Table(), dstOffset+i, kBuf, vBuf); err != nil {
				return fmt.Errorf("%w: write KV layer %d pos %d: %v", modelio.ErrInvalidEdit, layer, dstOffset+i, err)
			}
		}
	}
	return nil
}

// ApplyDeltaRoPE applies the inverse suffix rotation R(-delta) to every head's
// rotating dimensions. Contract violations panic only for programmer errors;
// CopyDeletedKV validates all arguments before calling this helper.
func ApplyDeltaRoPE(keys []float32, cfg *qwen35.Config, delta int) {
	if cfg == nil || delta < 0 || len(keys) != cfg.KVHeadCount*cfg.HeadDim ||
		cfg.RoPEDim <= 0 || cfg.RoPEDim%2 != 0 || cfg.RoPEDim > cfg.HeadDim {
		panic(fmt.Sprintf("statekit: invalid ApplyDeltaRoPE arguments (delta=%d len=%d)", delta, len(keys)))
	}
	cpu.ApplyRoPE(keys, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, -delta, cfg.RoPEFreqBase)
}

// CopyDeletedKV constructs the deleted-history KV in a fresh destination
// state: prefix unchanged, suffix shifted by -delta and suffix keys rotated by
// R(-delta); values and non-rotating dimensions are unchanged.
func CopyDeletedKV(dst, src *qwen35.State, cfg *qwen35.Config, pLen, delta, sLen int) (DropStats, error) {
	var stats DropStats
	full, kvDim, err := validateStatesForKV(dst, src, cfg)
	if err != nil {
		return stats, err
	}
	if pLen < 0 || delta < 0 || sLen < 0 {
		return stats, fmt.Errorf("%w: negative lengths", modelio.ErrInvalidEdit)
	}
	if src.Pos != pLen+delta+sLen {
		return stats, fmt.Errorf("%w: source pos %d != P+Delta+S %d",
			modelio.ErrInvalidEdit, src.Pos, pLen+delta+sLen)
	}
	if dst.Pos != 0 {
		return stats, fmt.Errorf("%w: destination pos %d must be 0", modelio.ErrInvalidEdit, dst.Pos)
	}
	targetLen := pLen + sLen
	if targetLen > dst.Capacity {
		return stats, fmt.Errorf("%w: target length %d exceeds capacity %d",
			modelio.ErrInvalidEdit, targetLen, dst.Capacity)
	}
	if targetLen > cfg.ContextLength {
		return stats, fmt.Errorf("%w: target length %d exceeds context %d",
			modelio.ErrInvalidEdit, targetLen, cfg.ContextLength)
	}
	rotated := delta > 0 && sLen > 0
	kBuf := make([]float32, kvDim)
	vBuf := make([]float32, kvDim)
	copyRow := func(layer, srcPos, dstPos int, rotateKey bool) error {
		if err := src.Pool().ReadK(layer, src.Table(), srcPos, kBuf); err != nil {
			return fmt.Errorf("%w: read K layer %d pos %d: %v", modelio.ErrInvalidEdit, layer, srcPos, err)
		}
		if err := src.Pool().ReadV(layer, src.Table(), srcPos, vBuf); err != nil {
			return fmt.Errorf("%w: read V layer %d pos %d: %v", modelio.ErrInvalidEdit, layer, srcPos, err)
		}
		if err := checkFiniteRow(kBuf, "K"); err != nil {
			return err
		}
		if err := checkFiniteRow(vBuf, "V"); err != nil {
			return err
		}
		if rotateKey {
			ApplyDeltaRoPE(kBuf, cfg, delta)
			if err := checkFiniteRow(kBuf, "rotated K"); err != nil {
				return err
			}
		}
		if err := dst.Pool().WriteRow(layer, dst.Table(), dstPos, kBuf, vBuf); err != nil {
			return fmt.Errorf("%w: write KV layer %d pos %d: %v", modelio.ErrInvalidEdit, layer, dstPos, err)
		}
		return nil
	}
	for _, layer := range full {
		for i := 0; i < pLen; i++ {
			if err := copyRow(layer, i, i, false); err != nil {
				return stats, err
			}
		}
		if sLen > 0 {
			for j := 0; j < sLen; j++ {
				if err := copyRow(layer, pLen+delta+j, pLen+j, rotated); err != nil {
					return stats, err
				}
			}
		}
	}
	stats = DropStats{
		PLen:             pLen,
		Delta:            delta,
		SLen:             sLen,
		TargetLen:        targetLen,
		FullLayers:       len(full),
		CopiedPrefixRows: len(full) * pLen,
		CopiedSuffixRows: len(full) * sLen,
		Rotated:          rotated,
		RotatedRows:      0,
		RotatedDims:      cfg.RoPEDim,
	}
	if rotated {
		stats.RotatedRows = len(full) * sLen
	}
	return stats, nil
}

// KVStateDigest hashes st.Pos, the full-attention layer set and all decoded KV
// rows up to st.Pos (for each layer: all K positions then all V positions).
func KVStateDigest(st *qwen35.State, cfg *qwen35.Config) ([32]byte, error) {
	var out [32]byte
	full, kvDim, err := validateKVConfig(cfg)
	if err != nil {
		return out, err
	}
	if st == nil || st.Pool() == nil || st.Table() == nil {
		return out, fmt.Errorf("%w: nil state", modelio.ErrInvalidState)
	}
	if st.Pool().KVDim() != kvDim {
		return out, fmt.Errorf("%w: KV dim %d != %d", modelio.ErrInvalidState, st.Pool().KVDim(), kvDim)
	}
	h := sha256.New()
	var tmp [8]byte
	binary.LittleEndian.PutUint64(tmp[:], uint64(st.Pos))
	h.Write(tmp[:])
	binary.LittleEndian.PutUint32(tmp[:4], uint32(len(full)))
	h.Write(tmp[:4])
	row := make([]float32, kvDim)
	writeRow := func(vals []float32) {
		for _, v := range vals {
			binary.LittleEndian.PutUint32(tmp[:4], math.Float32bits(v))
			h.Write(tmp[:4])
		}
	}
	for _, layer := range full {
		binary.LittleEndian.PutUint32(tmp[:4], uint32(layer))
		h.Write(tmp[:4])
		for pos := 0; pos < st.Pos; pos++ {
			if err := st.Pool().ReadK(layer, st.Table(), pos, row); err != nil {
				return out, fmt.Errorf("%w: digest read K layer %d pos %d: %v", modelio.ErrInvalidState, layer, pos, err)
			}
			if err := checkFiniteRow(row, "K"); err != nil {
				return out, err
			}
			writeRow(row)
		}
		for pos := 0; pos < st.Pos; pos++ {
			if err := st.Pool().ReadV(layer, st.Table(), pos, row); err != nil {
				return out, fmt.Errorf("%w: digest read V layer %d pos %d: %v", modelio.ErrInvalidState, layer, pos, err)
			}
			if err := checkFiniteRow(row, "V"); err != nil {
				return out, err
			}
			writeRow(row)
		}
	}
	sum := h.Sum(nil)
	copy(out[:], sum)
	return out, nil
}

func DigestHex(d [32]byte) string { return hex.EncodeToString(d[:]) }
