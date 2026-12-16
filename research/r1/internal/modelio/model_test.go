package modelio

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/testutil"
)

func TestBuildSnapshotLayoutLargeGeometries(t *testing.T) {
	cfg4 := testutil.Geometry4B()
	layout, err := BuildSnapshotLayout(cfg4)
	if err != nil {
		t.Fatalf("4B layout: %v", err)
	}
	if layout.ConvLayers != 24 || layout.GDNHeads != 768 || layout.Rank != 32 || layout.StateSize != 128 {
		t.Fatalf("4B geometry mismatch: %+v", layout)
	}
	if layout.Bytes != 52690944 || layout.Elements*4 != layout.Bytes {
		t.Fatalf("4B bytes=%d elements=%d", layout.Bytes, layout.Elements)
	}
	if layout.Slots[0].ConvLen != 24576 || layout.Slots[0].SLen != 524288 {
		t.Fatalf("4B slot lengths: %+v", layout.Slots[0])
	}
	if layout.TopHeads != 39 {
		t.Fatalf("4B top heads=%d want 39", layout.TopHeads)
	}
	cfg35 := testutil.Geometry35B()
	layout35, err := BuildSnapshotLayout(cfg35)
	if err != nil {
		t.Fatalf("35B layout: %v", err)
	}
	if layout35.ConvLayers != 30 || layout35.GDNHeads != 960 || layout35.Bytes != 65863680 || layout35.TopHeads != 48 {
		t.Fatalf("35B geometry mismatch: %+v", layout35)
	}
	// Slots must be contiguous and ordered by absolute model layer.
	off := 0
	for _, s := range layout.Slots {
		if s.ConvOffset != off || s.SOffset != off+s.ConvLen {
			t.Fatalf("non-contiguous slot %+v at %d", s, off)
		}
		off = s.SOffset + s.SLen
	}
}

func TestBuildSnapshotLayoutRejectsInvalid(t *testing.T) {
	if _, err := BuildSnapshotLayout(nil); !errors.Is(err, ErrInvalidState) {
		t.Fatalf("nil config error=%v", err)
	}
	cfg := testutil.TinyConfig()
	bad := *cfg
	bad.SSMInnerSize = 99
	if _, err := BuildSnapshotLayout(&bad); !errors.Is(err, ErrInvalidState) {
		t.Fatalf("bad inner size error=%v", err)
	}
	bad = *cfg
	bad.SSMConvKernel = 1
	if _, err := BuildSnapshotLayout(&bad); !errors.Is(err, ErrInvalidState) {
		t.Fatalf("bad conv kernel error=%v", err)
	}
}

func TestQuantizationLabel(t *testing.T) {
	if got := QuantizationLabel(15); got != "Q4_K_M" {
		t.Fatalf("15 -> %s", got)
	}
	if got := QuantizationLabel(7); got != "Q8_0" {
		t.Fatalf("7 -> %s", got)
	}
	if got := QuantizationLabel(99); got != "file_type_99" {
		t.Fatalf("unknown -> %s", got)
	}
}

func TestInspectAndLoadModelTinyGGUF(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	cfg := testutil.BuildTinyGGUF(t, path)
	if cfg.VocabSize != 257 {
		t.Fatalf("tiny vocab=%d", cfg.VocabSize)
	}
	info, layout, err := InspectModel(path)
	if err != nil {
		t.Fatalf("InspectModel: %v", err)
	}
	if info.Architecture != "qwen35" || info.Quantization != "ALL_F32" || info.VocabSize != 257 || info.EOS != testutil.EOSID {
		t.Fatalf("info mismatch: %+v", info)
	}
	if len(info.FullLayers) != 1 || info.FullLayers[0] != 1 || len(info.RecurrentLayers) != 1 || info.RecurrentLayers[0] != 0 {
		t.Fatalf("layer partition: full=%v rec=%v", info.FullLayers, info.RecurrentLayers)
	}
	if info.TokenizerModel != "gpt2" || info.TokenizerPre != "qwen2" || info.TemplateSHA256 == "" || info.YuukaCommit != YuukaCommit {
		t.Fatalf("metadata mismatch: %+v", info)
	}
	wantTpl := sha256.Sum256([]byte("synthetic-{{messages}}"))
	if info.TemplateSHA256 != hex.EncodeToString(wantTpl[:]) {
		t.Fatalf("template sha mismatch")
	}
	if layout.Bytes != 40 || layout.GDNHeads != 1 || layout.Slots[0].Layer != 0 {
		t.Fatalf("layout mismatch: %+v", layout)
	}
	if info.GGUFVersion != 3 {
		t.Fatalf("gguf version=%d", info.GGUFVersion)
	}
	loaded, err := LoadModel(path)
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	if loaded.Model == nil || loaded.Tokenizer == nil || loaded.Info.SHA256 != info.SHA256 {
		t.Fatalf("loaded mismatch")
	}
	if err := ValidateTensorsSupported(loaded.Reader.Tensors()); err != nil {
		t.Fatalf("tensors supported: %v", err)
	}
	// LoadModel must not execute a forward or mutate state.
	if loaded.Reader.Version() != 3 {
		t.Fatalf("reader version=%d", loaded.Reader.Version())
	}
	if err := loaded.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
}

func TestInspectModelMissingBlocked(t *testing.T) {
	_, _, err := InspectModel(filepath.Join(t.TempDir(), "missing.gguf"))
	if !errors.Is(err, ErrBlocked) {
		t.Fatalf("missing model error=%v", err)
	}
	bad := filepath.Join(t.TempDir(), "bad.gguf")
	if err := os.WriteFile(bad, []byte("not a gguf"), 0644); err != nil {
		t.Fatal(err)
	}
	_, _, err = InspectModel(bad)
	if err == nil {
		t.Fatalf("expected error for malformed gguf")
	}
}

func TestFileSHA256(t *testing.T) {
	p := filepath.Join(t.TempDir(), "x")
	if err := os.WriteFile(p, []byte("abc"), 0644); err != nil {
		t.Fatal(err)
	}
	got, err := FileSHA256(p)
	if err != nil {
		t.Fatal(err)
	}
	want := sha256.Sum256([]byte("abc"))
	if got != hex.EncodeToString(want[:]) {
		t.Fatalf("sha=%s", got)
	}
}
