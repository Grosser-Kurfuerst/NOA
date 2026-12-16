package modelio

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/model/qwen35"
)

// RecurrentSlot locates one recurrent layer's Conv and S arrays inside a
// State.Snapshot() little-endian float32 byte buffer.
type RecurrentSlot struct {
	Layer      int
	ConvOffset int
	ConvLen    int
	SOffset    int
	SLen       int
}

// SnapshotLayout describes the exact byte layout produced by
// qwen35.State.Snapshot(), which serializes only non-nil recurrent layers in
// ascending model layer order: Conv followed by S, little-endian float32.
type SnapshotLayout struct {
	Slots      []RecurrentSlot
	Elements   int
	Bytes      int
	Rank       int
	StateSize  int
	GDNHeads   int
	ConvLayers int
	TopHeads   int
}

// BuildSnapshotLayout derives the recurrent snapshot layout from cfg without
// any hard-coded model dimensions.
func BuildSnapshotLayout(cfg *qwen35.Config) (SnapshotLayout, error) {
	if cfg == nil {
		return SnapshotLayout{}, fmt.Errorf("%w: nil config", ErrInvalidState)
	}
	if cfg.SSMInnerSize != cfg.SSMTimeStepRank*cfg.SSMStateSize {
		return SnapshotLayout{}, fmt.Errorf("%w: ssm inner size %d != rank %d * state %d",
			ErrInvalidState, cfg.SSMInnerSize, cfg.SSMTimeStepRank, cfg.SSMStateSize)
	}
	if cfg.SSMConvKernel < 2 {
		return SnapshotLayout{}, fmt.Errorf("%w: invalid SSM conv kernel %d", ErrInvalidState, cfg.SSMConvKernel)
	}
	if cfg.SSMStateSize <= 0 || cfg.SSMTimeStepRank <= 0 || cfg.SSMGroupCount <= 0 {
		return SnapshotLayout{}, fmt.Errorf("%w: invalid SSM geometry", ErrInvalidState)
	}
	if cfg.BlockCount <= 0 || cfg.FullAttentionInterval <= 0 {
		return SnapshotLayout{}, fmt.Errorf("%w: invalid block geometry", ErrInvalidState)
	}
	convLen := (cfg.SSMConvKernel - 1) * (2*cfg.SSMGroupCount*cfg.SSMStateSize + cfg.SSMInnerSize)
	sLen := cfg.SSMInnerSize * cfg.SSMStateSize
	if convLen <= 0 || sLen <= 0 {
		return SnapshotLayout{}, fmt.Errorf("%w: invalid snapshot lengths", ErrInvalidState)
	}
	layout := SnapshotLayout{
		Rank:      cfg.SSMTimeStepRank,
		StateSize: cfg.SSMStateSize,
	}
	offset := 0
	for layer := 0; layer < cfg.BlockCount; layer++ {
		if !cfg.IsRecurrent(layer) {
			continue
		}
		slot := RecurrentSlot{
			Layer:      layer,
			ConvOffset: offset,
			ConvLen:    convLen,
			SOffset:    offset + convLen,
			SLen:       sLen,
		}
		layout.Slots = append(layout.Slots, slot)
		offset += convLen + sLen
	}
	if len(layout.Slots) == 0 {
		return SnapshotLayout{}, fmt.Errorf("%w: model has no recurrent layers", ErrInvalidState)
	}
	layout.Elements = offset
	layout.Bytes = offset * 4
	layout.ConvLayers = len(layout.Slots)
	layout.GDNHeads = layout.ConvLayers * layout.Rank
	layout.TopHeads = (5*layout.GDNHeads + 99) / 100
	if layout.TopHeads < 1 {
		layout.TopHeads = 1
	}
	return layout, nil
}
