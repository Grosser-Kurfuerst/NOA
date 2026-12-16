package modelio

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"runtime/debug"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

// YuukaCommit is the pinned yuuka revision used by R1-1A.
const YuukaCommit = "8d76d5e236da3934d12b7eb197acf0868c4eacf4"

// ModelInfo is the JSON-serializable model summary recorded in manifests.
type ModelInfo struct {
	Path            string        `json:"path"`
	SHA256          string        `json:"sha256"`
	GGUFVersion     uint32        `json:"gguf_version"`
	Architecture    string        `json:"architecture"`
	Quantization    string        `json:"quantization"`
	Config          qwen35.Config `json:"config"`
	FullLayers      []int         `json:"full_layers"`
	RecurrentLayers []int         `json:"recurrent_layers"`
	VocabSize       int           `json:"vocab_size"`
	EOS             int32         `json:"eos"`
	TokenizerModel  string        `json:"tokenizer_model"`
	TokenizerPre    string        `json:"tokenizer_pre"`
	TemplateSHA256  string        `json:"template_sha256"`
	YuukaCommit     string        `json:"yuuka_commit"`
}

// Loaded owns the open GGUF reader, model view, tokenizer and derived layout.
type Loaded struct {
	Reader    *gguf.Reader
	Model     *qwen35.Model
	Tokenizer *tokenizer.Tokenizer
	Info      ModelInfo
	Layout    SnapshotLayout
}

// FileSHA256 computes the SHA-256 of a file by streaming.
func FileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// QuantizationLabel maps general.file_type to a known GGUF file type label;
// unknown values are reported as file_type_<N> without guessing.
func QuantizationLabel(raw uint64) string {
	switch raw {
	case 0:
		return "ALL_F32"
	case 1:
		return "MOSTLY_F32"
	case 2:
		return "MOSTLY_F16"
	case 3:
		return "MOSTLY_Q4_0"
	case 4:
		return "MOSTLY_Q4_1"
	case 5:
		return "MOSTLY_Q5_0"
	case 6:
		return "MOSTLY_Q5_1"
	case 7:
		return "Q8_0"
	case 10:
		return "Q2_K"
	case 11:
		return "Q3_K_S"
	case 12:
		return "Q3_K_M"
	case 13:
		return "Q3_K_L"
	case 14:
		return "Q4_K_S"
	case 15:
		return "Q4_K_M"
	case 16:
		return "Q5_K_S"
	case 17:
		return "Q5_K_M"
	case 18:
		return "Q6_K"
	default:
		return fmt.Sprintf("file_type_%d", raw)
	}
}

func readModelInfo(path string, r *gguf.Reader, tok *tokenizer.Tokenizer, cfg *qwen35.Config) (ModelInfo, error) {
	sha, err := FileSHA256(path)
	if err != nil {
		return ModelInfo{}, fmt.Errorf("%w: hash model: %v", ErrBlocked, err)
	}
	quant := "unknown"
	if v, ok := r.MetadataValue("general.file_type"); ok {
		raw, err := v.AsUint()
		if err != nil {
			return ModelInfo{}, fmt.Errorf("%w: general.file_type: %v", ErrInvalidModel, err)
		}
		quant = QuantizationLabel(raw)
	}
	tokModel := ""
	if v, ok := r.MetadataValue("tokenizer.ggml.model"); ok {
		s, err := v.AsString()
		if err != nil {
			return ModelInfo{}, fmt.Errorf("%w: tokenizer.ggml.model: %v", ErrInvalidModel, err)
		}
		tokModel = s
	}
	tokPre := ""
	if v, ok := r.MetadataValue("tokenizer.ggml.pre"); ok {
		s, err := v.AsString()
		if err != nil {
			return ModelInfo{}, fmt.Errorf("%w: tokenizer.ggml.pre: %v", ErrInvalidModel, err)
		}
		tokPre = s
	}
	tpl := sha256.Sum256([]byte(tok.ChatTemplate()))
	full := cfg.FullAttentionLayers()
	recurrent := make([]int, 0, cfg.BlockCount-len(full))
	for i := 0; i < cfg.BlockCount; i++ {
		if cfg.IsRecurrent(i) {
			recurrent = append(recurrent, i)
		}
	}
	if len(full)+len(recurrent) != cfg.BlockCount {
		return ModelInfo{}, fmt.Errorf("%w: layer partition does not cover %d layers", ErrInvalidModel, cfg.BlockCount)
	}
	info := ModelInfo{
		Path:            path,
		SHA256:          sha,
		GGUFVersion:     r.Version(),
		Architecture:    cfg.Architecture,
		Quantization:    quant,
		Config:          *cfg,
		FullLayers:      full,
		RecurrentLayers: recurrent,
		VocabSize:       tok.VocabSize(),
		EOS:             tok.EOSToken(),
		TokenizerModel:  tokModel,
		TokenizerPre:    tokPre,
		TemplateSHA256:  hex.EncodeToString(tpl[:]),
		YuukaCommit:     YuukaCommit,
	}
	return info, nil
}

// InspectModel loads metadata, tokenizer and model tensor views without any
// forward pass, then closes the reader.
func InspectModel(path string) (ModelInfo, SnapshotLayout, error) {
	if _, err := os.Stat(path); err != nil {
		return ModelInfo{}, SnapshotLayout{}, fmt.Errorf("%w: model file: %v", ErrBlocked, err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		return ModelInfo{}, SnapshotLayout{}, fmt.Errorf("%w: open gguf: %v", ErrInvalidModel, err)
	}
	defer reader.Close()
	arch, err := reader.String("general.architecture")
	if err != nil {
		return ModelInfo{}, SnapshotLayout{}, fmt.Errorf("%w: architecture: %v", ErrInvalidModel, err)
	}
	if arch != qwen35.Architecture && arch != qwen35.MoEArchitecture {
		return ModelInfo{}, SnapshotLayout{}, fmt.Errorf("%w: architecture %q", ErrUnsupportedModel, arch)
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		return ModelInfo{}, SnapshotLayout{}, fmt.Errorf("%w: tokenizer: %v", ErrInvalidModel, err)
	}
	if tok.EOSToken() < 0 || int(tok.EOSToken()) >= tok.VocabSize() {
		return ModelInfo{}, SnapshotLayout{}, fmt.Errorf("%w: invalid EOS token %d for vocab %d",
			ErrInvalidModel, tok.EOSToken(), tok.VocabSize())
	}
	for _, t := range reader.Tensors() {
		if !t.DType.Supported() {
			return ModelInfo{}, SnapshotLayout{}, fmt.Errorf("%w: tensor %s has unsupported dtype %s",
				ErrUnsupportedModel, t.Name, t.DType)
		}
	}
	model, err := qwen35.Load(reader)
	if err != nil {
		return ModelInfo{}, SnapshotLayout{}, fmt.Errorf("%w: load model: %v", ErrInvalidModel, err)
	}
	if model.Config.VocabSize != tok.VocabSize() {
		return ModelInfo{}, SnapshotLayout{}, fmt.Errorf("%w: model vocab %d != tokenizer vocab %d",
			ErrInvalidModel, model.Config.VocabSize, tok.VocabSize())
	}
	layout, err := BuildSnapshotLayout(model.Config)
	if err != nil {
		return ModelInfo{}, SnapshotLayout{}, err
	}
	info, err := readModelInfo(path, reader, tok, model.Config)
	if err != nil {
		return ModelInfo{}, SnapshotLayout{}, err
	}
	return info, layout, nil
}

// LoadModel opens and validates the model, tokenizer and snapshot layout.
func LoadModel(path string) (*Loaded, error) {
	if _, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("%w: model file: %v", ErrBlocked, err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		return nil, fmt.Errorf("%w: open gguf: %v", ErrInvalidModel, err)
	}
	fail := func(e error) (*Loaded, error) {
		_ = reader.Close()
		return nil, e
	}
	arch, err := reader.String("general.architecture")
	if err != nil {
		return fail(fmt.Errorf("%w: architecture: %v", ErrInvalidModel, err))
	}
	if arch != qwen35.Architecture && arch != qwen35.MoEArchitecture {
		return fail(fmt.Errorf("%w: architecture %q", ErrUnsupportedModel, arch))
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		return fail(fmt.Errorf("%w: tokenizer: %v", ErrInvalidModel, err))
	}
	if tok.EOSToken() < 0 || int(tok.EOSToken()) >= tok.VocabSize() {
		return fail(fmt.Errorf("%w: invalid EOS token %d for vocab %d", ErrInvalidModel, tok.EOSToken(), tok.VocabSize()))
	}
	for _, t := range reader.Tensors() {
		if !t.DType.Supported() {
			return fail(fmt.Errorf("%w: tensor %s has unsupported dtype %s", ErrUnsupportedModel, t.Name, t.DType))
		}
	}
	model, err := qwen35.Load(reader)
	if err != nil {
		return fail(fmt.Errorf("%w: load model: %v", ErrInvalidModel, err))
	}
	if model.Config.VocabSize != tok.VocabSize() {
		return fail(fmt.Errorf("%w: model vocab %d != tokenizer vocab %d",
			ErrInvalidModel, model.Config.VocabSize, tok.VocabSize()))
	}
	layout, err := BuildSnapshotLayout(model.Config)
	if err != nil {
		return fail(err)
	}
	info, err := readModelInfo(path, reader, tok, model.Config)
	if err != nil {
		return fail(err)
	}
	// Record build info if available without consulting the network.
	if bi, ok := debug.ReadBuildInfo(); ok && info.YuukaCommit == "" {
		info.YuukaCommit = YuukaCommit
		_ = bi
	}
	return &Loaded{Reader: reader, Model: model, Tokenizer: tok, Info: info, Layout: layout}, nil
}

// Close releases the GGUF reader; the model must not be used afterwards.
func (m *Loaded) Close() error {
	if m == nil || m.Reader == nil {
		return nil
	}
	err := m.Reader.Close()
	m.Reader = nil
	m.Model = nil
	m.Tokenizer = nil
	return err
}

// ValidateTensorsSupported is kept small and explicit for tests.
func ValidateTensorsSupported(tensors []*gguf.Tensor) error {
	for _, t := range tensors {
		if !t.DType.Supported() {
			return fmt.Errorf("%w: tensor %s dtype %s", ErrUnsupportedModel, t.Name, t.DType)
		}
	}
	return nil
}

var _ = tensor.F32
